"""KVHawk v0.7.0 CPU Test Suite: KVH-025 Single-Row K=V, KVH-027 BF16 Sink Guard, KVH-028 FCA Stair Schedule."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
_EVAL_SCRIPT = _REPO_ROOT / "benchmarks" / "v070" / "eval_kvh025_fca_cpu.py"


def _dual_kv_attention_ref(q, k, v, *, scale: float, causal: bool = False):
    import torch

    b, h_q, q_len, _ = q.shape
    _, h_kv, n_kv, _ = k.shape
    n_rep = h_q // h_kv
    k_rep = k.unsqueeze(2).expand(b, h_kv, n_rep, n_kv, -1).reshape(b, h_q, n_kv, -1).float()
    v_rep = v.unsqueeze(2).expand(b, h_kv, n_rep, n_kv, -1).reshape(b, h_q, n_kv, -1).float()
    scores = torch.matmul(q.float(), k_rep.transpose(-2, -1)) * float(scale)
    if causal and q_len > 1:
        q_pos = torch.arange(n_kv - q_len, n_kv, device=q.device).unsqueeze(1)
        k_pos = torch.arange(0, n_kv, device=q.device).unsqueeze(0)
        scores = scores.masked_fill(~(k_pos <= q_pos).view(1, 1, q_len, n_kv), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_rep).to(q.dtype)


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch Top-Level Import Purity
# ---------------------------------------------------------------------------
def test_zero_pytorch_import_purity_subprocess():
    """Importing kvhawk.keqv_single_row and calling build_fca_stair_schedule must NEVER import torch/triton/transformers."""
    code = (
        "import sys\n"
        "import kvhawk.keqv_single_row as KSR\n"
        "s1 = KSR.build_fca_stair_schedule(16, [8, 12, 10], query_len=2, max_rope_gap=8192)\n"
        "assert s1.attention_mask.shape == (s1.total_len, s1.total_len)\n"
        "s2 = KSR.build_fca_stair_schedule(2048, [4096] * 32, query_len=8, max_rope_gap=8192)\n"
        "assert s2.base_pos == 2048 and s2.can_attend(s2.span_slices[0].span_start, 0)\n"
        "assert not s2.can_attend(s2.span_slices[1].span_start, s2.span_slices[0].span_start)\n"
        "leaked = [m for m in ('torch', 'triton', 'transformers') if m in sys.modules]\n"
        "assert leaked == [], f'Forbidden GPU imports leaked: {leaked}'\n"
        "print('CLEAN')\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_SRC_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CLEAN" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Part A: KVH-025 Exact 640-Dim Single-Row Global KV Cache + Triton Kernel
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("regime", ["none", "cond_1_0", "cond_5_0", "signed_mixed"])
@pytest.mark.parametrize("rotary_layout", ["prefix", "gemma4_neox"])
def test_single_row_kv_cache_exact_parity_and_views(regime: str, rotary_layout: str):
    torch = pytest.importorskip("torch")
    import kvhawk.keqv_single_row as KSR

    torch.manual_seed(101)
    h_kv, h_q, n_prefill, n_dec, head_dim, rot_dim = 2, 16, 20, 4, 512, 128
    n_tot = n_prefill + n_dec
    scale = head_dim ** -0.5

    raw = torch.randn(1, h_kv, n_tot, head_dim, dtype=torch.float32)
    v = raw * torch.pow(raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6, -0.5)
    cos, sin = KSR.build_partial_rope_cos_sin(
        torch.arange(n_tot), head_dim=head_dim, rot_dim=rot_dim, rotary_layout=rotary_layout
    )

    if regime == "none":
        w_k = None
        w_eff = torch.ones(head_dim, dtype=torch.float32)
    elif regime == "cond_1_0":
        w_k = torch.full((head_dim,), 1.75, dtype=torch.float32)
        w_eff = w_k
    elif regime == "cond_5_0":
        w_k = torch.linspace(0.5, 2.5, head_dim, dtype=torch.float32)
        w_eff = w_k
    else:
        w_k = torch.linspace(-2.0, 2.0, head_dim, dtype=torch.float32)
        w_k[w_k.abs() < 0.2] = 0.35
        w_eff = w_k

    cache = KSR.Gemma4SingleRowKVCache(
        max_seq_len=32,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        k_norm_weight=w_k,
        dtype=torch.float32,
        rotary_layout=rotary_layout,
    )
    assert cache.row.shape == (1, h_kv, 32, 640)
    assert abs(cache.memory_savings_ratio() - 1.60) < 1e-12
    assert abs(cache.memory_reduction_pct() - 37.5) < 1e-12
    assert cache.bytes_per_token() == h_kv * 640 * 4

    # Prefill chunk + 1-by-1 incremental decode appends
    cache.append(v[:, :, :n_prefill, :], cos[:, :n_prefill, :], sin[:, :n_prefill, :])
    for t in range(n_prefill, n_tot):
        cache.append(v[:, :, t : t + 1, :], cos[:, t : t + 1, :], sin[:, t : t + 1, :])
    assert cache.length == n_tot

    # Zero-copy view pointer checks inside single slab
    slab_lo = cache.row.data_ptr()
    slab_hi = slab_lo + cache.memory_bytes()
    storage_ptr = cache.row.untyped_storage().data_ptr()
    elem_bytes = cache.row.element_size()

    assert cache.k_rot_view.untyped_storage().data_ptr() == storage_ptr
    assert cache.v_view.untyped_storage().data_ptr() == storage_ptr
    assert slab_lo <= cache.k_rot_view.data_ptr() < slab_hi
    assert slab_lo <= cache.v_view.data_ptr() < slab_hi
    assert cache.k_rot_view.data_ptr() == slab_lo
    assert cache.v_view.data_ptr() == slab_lo + rot_dim * elem_bytes

    if rotary_layout == "prefix":
        assert cache.k_nope_view.untyped_storage().data_ptr() == storage_ptr
        assert slab_lo <= cache.k_nope_view.data_ptr() < slab_hi
        assert cache.k_nope_view.data_ptr() == slab_lo + 2 * rot_dim * elem_bytes
        assert tuple(cache.k_nope_view.shape) == (1, h_kv, n_tot, 384)
    else:
        nope_vs = cache.k_nope_views()
        assert len(nope_vs) == 2
        for nv in nope_vs:
            assert nv.untyped_storage().data_ptr() == storage_ptr
            assert slab_lo <= nv.data_ptr() < slab_hi

    # Verify exact reconstructed K vs full partial-RoPE reference
    k_ref = KSR.apply_partial_rope_full(
        v * w_eff.view(1, 1, 1, head_dim), cos, sin, rot_dim=rot_dim, rotary_layout=rotary_layout
    )
    assert float((cache.reconstruct_full_k() - k_ref).abs().max().item()) < 1e-5

    # Exact decode (Q=1) and causal chunk (Q=4) attention parity against standard dual (K, V)
    for q_len, causal in ((1, False), (4, True), (n_tot, True)):
        q = torch.randn(1, h_q, q_len, head_dim, dtype=torch.float32)
        out_sr = cache.attend(q, scale=scale, causal=causal, use_triton=False)
        out_ref = _dual_kv_attention_ref(q, k_ref, v, scale=scale, causal=causal)
        diff = float((out_sr - out_ref).abs().max().item())
        assert diff < 1e-5, f"Single-row mismatch ({regime}, {rotary_layout}, q={q_len}): {diff}"


def test_single_row_kv_cache_triton_decode_parity_cpu():
    os.environ.setdefault("TRITON_INTERPRET", "1")
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    import kvhawk.keqv_single_row as KSR

    torch.manual_seed(2027)
    h_kv, h_q, n_kv, head_dim, rot_dim = 2, 16, 37, 512, 128  # non-power-of-2 n_kv across block_n=16 tiles
    scale = head_dim ** -0.5

    v = torch.randn(1, h_kv, n_kv, head_dim, dtype=torch.float32)
    w_k = torch.linspace(0.4, 2.4, head_dim, dtype=torch.float32)
    cos, sin = KSR.build_partial_rope_cos_sin(torch.arange(n_kv), head_dim=head_dim, rot_dim=rot_dim)

    cache = KSR.Gemma4SingleRowKVCache(
        max_seq_len=64,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        k_norm_weight=w_k,
        dtype=torch.float32,
    )
    cache.append(v, cos, sin)

    k_ref = KSR.apply_partial_rope_full(v * w_k.view(1, 1, 1, head_dim), cos, sin, rot_dim=rot_dim)

    # 1. Decode Q_len = 1 (FP32)
    q1 = torch.randn(1, h_q, 1, head_dim, dtype=torch.float32)
    out_tr1 = cache.attend(q1, scale=scale, causal=False, use_triton=True, block_n=16)
    out_ref1 = _dual_kv_attention_ref(q1, k_ref, v, scale=scale, causal=False)
    assert float((out_tr1 - out_ref1).abs().max().item()) < 1e-5

    # 2. Multi-token causal Q_len = 5 (FP32)
    q5 = torch.randn(1, h_q, 5, head_dim, dtype=torch.float32)
    out_tr5 = cache.attend(q5, scale=scale, causal=True, use_triton=True, block_n=16)
    out_ref5 = _dual_kv_attention_ref(q5, k_ref, v, scale=scale, causal=True)
    assert float((out_tr5 - out_ref5).abs().max().item()) < 1e-5

    # 3. BF16 slab + BF16 query through Triton matches PyTorch single-row within 1 BF16 ULP
    cache_bf16 = KSR.Gemma4SingleRowKVCache(
        max_seq_len=64,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        k_norm_weight=w_k,
        dtype=torch.bfloat16,
    )
    cache_bf16.append(v.to(torch.bfloat16), cos, sin)
    q1_bf16 = q1.to(torch.bfloat16)
    out_tr_bf16 = cache_bf16.attend(q1_bf16, scale=scale, causal=False, use_triton=True, block_n=16)
    out_pt_bf16 = cache_bf16.attend(q1_bf16, scale=scale, causal=False, use_triton=False)
    assert float((out_tr_bf16.float() - out_pt_bf16.float()).abs().max().item()) <= 2e-3


def test_single_row_kv_cache_error_guards():
    torch = pytest.importorskip("torch")
    import kvhawk.keqv_single_row as KSR

    cache = KSR.Gemma4SingleRowKVCache(max_seq_len=8, num_kv_heads=2, head_dim=512, rot_dim=128)
    q = torch.randn(1, 4, 1, 512)
    with pytest.raises(ValueError, match="empty"):
        cache.attend(q)

    v = torch.randn(1, 2, 10, 512)
    cos, sin = KSR.build_partial_rope_cos_sin(torch.arange(10), 512, 128)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        cache.append(v, cos, sin)

    cache.append(v[:, :, :4, :], cos[:, :4, :], sin[:, :4, :])
    with pytest.raises(ValueError, match="q_len"):
        cache.attend(torch.randn(1, 4, 6, 512), causal=True)

    cache.reset()
    assert cache.length == 0


# ---------------------------------------------------------------------------
# 3. Part B: KVH-025 Partial-128 3-Bit Paging + KVH-027 Exact BF16 Sink Guard
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rot_bits", [16, 3])
@pytest.mark.parametrize("rotary_layout", ["prefix", "gemma4_neox"])
def test_single_row_3bit_paged_cache_cosine_lift_and_online_softmax_merge(rot_bits: int, rotary_layout: str):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    import kvhawk.keqv_single_row as KSR

    torch.manual_seed(303)
    h_kv, h_q, n_seq, n_pool1, head_dim, rot_dim = 2, 8, 40, 6, 512, 128
    n_sinks = 4
    scale = head_dim ** -0.5

    raw = torch.randn(1, h_kv, n_seq + n_pool1, head_dim, dtype=torch.float32)
    v_all = raw * torch.pow(raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6, -0.5)
    w_k = torch.linspace(0.7, 1.5, head_dim, dtype=torch.float32)
    cos, sin = KSR.build_partial_rope_cos_sin(
        torch.arange(n_seq + n_pool1), head_dim=head_dim, rot_dim=rot_dim, rotary_layout=rotary_layout
    )

    v_codec = TQ.TurboQuantCodec(dim=head_dim, k_mse_bits=2, v_mse_bits=3, seed=555)
    cache = KSR.SingleRow3BitPagedCache(
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rot_bits=rot_bits,
        n_bf16_sinks=n_sinks,
        k_norm_weight=w_k,
        v_codec=v_codec,
        seed=555,
        rotary_layout=rotary_layout,
    )

    # Ingest [4 exact BF16 sinks + 36 3-bit Pool 0 body] then append 6 dense BF16 Pool 1 tail tokens
    stats = cache.ingest_sequence(v_all[:, :, :n_seq, :], cos[:, :n_seq, :], sin[:, :n_seq, :])
    cache.append_pool1_tail(v_all[:, :, n_seq:, :], cos[:, n_seq:, :], sin[:, n_seq:, :])
    assert stats["n_sinks"] == n_sinks
    assert stats["n_body"] == n_seq - n_sinks
    assert stats["repack_compute_reduction"] == 4.0
    assert cache.total_tokens == n_seq + n_pool1

    # Verify bytes_per_token() accounting
    bpt = cache.bytes_per_token()
    assert bpt["v_payload_bytes_per_head"] == 192
    assert bpt["v_bytes_per_head"] == 194
    if rot_bits == 16:
        assert bpt["rot_payload_bytes_per_head"] == 256
        assert bpt["rot_bytes_per_head"] == 256
        assert bpt["body_bytes_per_head"] == 450
    else:
        assert bpt["rot_payload_bytes_per_head"] == 48
        assert bpt["rot_bytes_per_head"] == 50
        assert bpt["body_bytes_per_head"] == 244

    # Verify cosine lift on Pool 0 body vs naive full-512 double-quantized repack
    v_body_true = v_all[:, :, n_sinks:n_seq, :]
    k_body_true = KSR.apply_partial_rope_full(
        v_body_true * w_k.view(1, 1, 1, head_dim),
        cos[:, n_sinks:n_seq, :],
        sin[:, n_sinks:n_seq, :],
        rot_dim=rot_dim,
        rotary_layout=rotary_layout,
    )
    k_body_p128 = cache.reconstruct_body_k()
    cos_p128 = float(F.cosine_similarity(k_body_p128, k_body_true, dim=-1).mean().item())

    # Naive full-512 double-quantized repack baseline
    v_deq_body = v_codec.pi_v.inverse(
        v_codec.v_centroids[TQ.unpack_3bit(cache.body_v_idx)] * cache.body_v_norm.float()
    )
    k_from_v = KSR.apply_partial_rope_full(
        v_deq_body * w_k.view(1, 1, 1, head_dim),
        cos[:, n_sinks:n_seq, :],
        sin[:, n_sinks:n_seq, :],
        rot_dim=rot_dim,
        rotary_layout=rotary_layout,
    )
    kp_naive = v_codec.quantize_keys(k_from_v)
    k_naive = v_codec.pi_k.inverse(
        (
            v_codec.k_centroids[TQ.unpack_2bit(kp_naive["idx_p"])]
            + v_codec.s_qjl.inverse(TQ.unpack_1bit_signs(kp_naive["qjl_p"]))
            * (v_codec.qjl_const * kp_naive["r_norm"].float())
        )
        * kp_naive["k_norm"].float()
    )
    cos_naive = float(F.cosine_similarity(k_naive, k_body_true, dim=-1).mean().item())
    assert (cos_p128 - cos_naive) >= 0.025, f"Insufficient cosine lift: p128={cos_p128}, naive={cos_naive}"
    if rot_bits == 16:
        assert cos_p128 >= 0.980, f"Expected >= 0.980 for rot_bits=16, got {cos_p128}"

    # Verify exact online softmax merge (BF16 sinks + 3-bit Pool 0 + dense BF16 Pool 1) against reconstructed dense KV!
    k_recon_all, v_recon_all = cache.reconstruct_all_kv()
    for q_len, causal in ((1, False), (n_seq + n_pool1, True)):
        q = torch.randn(1, h_q, q_len, head_dim, dtype=torch.float32)
        out_paged = cache.attend(q, scale=scale, causal=causal)
        out_ref = _dual_kv_attention_ref(q, k_recon_all, v_recon_all, scale=scale, causal=causal)
        assert torch.isfinite(out_paged).all(), "NaN/Inf in online softmax merge!"
        diff = float((out_paged - out_ref).abs().max().item())
        assert diff < 1e-5, f"Online softmax merge diff {diff} >= 1e-5 (rot_bits={rot_bits}, q={q_len})"


def test_kvh027_bf16_sink_guard_under_50x_spike():
    torch = pytest.importorskip("torch")
    import kvhawk.keqv_single_row as KSR

    torch.manual_seed(404)
    h_kv, h_q, seq_len, head_dim, rot_dim, n_sinks = 2, 8, 32, 512, 128, 4
    scale = head_dim ** -0.5

    v = torch.randn(1, h_kv, seq_len, head_dim, dtype=torch.bfloat16)
    v[:, :, :n_sinks, :] = (v[:, :, :n_sinks, :].float() * 50.0).to(torch.bfloat16)
    cos, sin = KSR.build_partial_rope_cos_sin(torch.arange(seq_len), head_dim=head_dim, rot_dim=rot_dim)

    guarded = KSR.SingleRow3BitPagedCache(
        num_kv_heads=h_kv, head_dim=head_dim, rot_dim=rot_dim, rot_bits=16, n_bf16_sinks=n_sinks, seed=77
    )
    unguarded = KSR.SingleRow3BitPagedCache(
        num_kv_heads=h_kv, head_dim=head_dim, rot_dim=rot_dim, rot_bits=16, n_bf16_sinks=0, seed=77
    )
    guarded.ingest_sequence(v, cos, sin)
    unguarded.ingest_sequence(v, cos, sin)

    k_sinks_ref = KSR.apply_partial_rope_full(
        v[:, :, :n_sinks, :].float(), cos[:, :n_sinks, :], sin[:, :n_sinks, :], rot_dim=rot_dim
    ).to(torch.bfloat16)

    k_sg, v_sg = guarded.reconstruct_sink_kv()
    assert float((k_sg - k_sinks_ref.float()).abs().max().item()) == 0.0
    assert float((v_sg - v[:, :, :n_sinks, :].float()).abs().max().item()) == 0.0

    _, v_bu = unguarded.reconstruct_body_kv()
    assert float((v_bu[:, :, :n_sinks, :] - v[:, :, :n_sinks, :].float()).abs().max().item()) > 10.0

    # Short sequence (< n_bf16_sinks) edge case: all tokens stay in exact BF16 sinks, body empty
    short_cache = KSR.SingleRow3BitPagedCache(num_kv_heads=h_kv, head_dim=head_dim, rot_dim=rot_dim, n_bf16_sinks=4)
    short_cache.ingest_sequence(v[:, :, :2, :], cos[:, :2, :], sin[:, :2, :])
    assert short_cache.n_sinks == 2 and short_cache.n_body == 0
    q_s = torch.randn(1, h_q, 1, head_dim, dtype=torch.bfloat16)
    out_s = short_cache.attend(q_s, scale=scale)
    assert out_s.shape == (1, h_q, 1, head_dim) and torch.isfinite(out_s).all()


# ---------------------------------------------------------------------------
# 4. Part C: KVH-028 FCA Stair Position Schedule & Zero Cross-Span Bleed
# ---------------------------------------------------------------------------
def test_fca_stair_schedule_invariants_and_bounded_rope_gap():
    import kvhawk.keqv_single_row as KSR

    # 1. Large 128K-span schedule (M = 32 spans x 4096 tokens = 131,072 tokens) — must NOT OOM!
    sched_128k = KSR.build_fca_stair_schedule(
        pool0_len=2048,
        span_lengths=[4096] * 32,
        query_len=16,
        max_rope_gap=8192,
    )
    assert sched_128k.num_spans == 32
    assert sched_128k.base_pos == 2048
    assert sched_128k.base_pos <= 8192
    assert sum(sched_128k.span_lengths) == 131_072
    assert sched_128k.total_len == 2048 + 32 * (4096 + 16)
    for sp in sched_128k.span_slices:
        assert int(sched_128k.position_ids[sp.span_start]) == 2048
        assert int(sched_128k.position_ids[sp.query_start]) == 2048 + 4096
        assert int(sched_128k.position_ids[sp.query_end - 1]) == 2048 + 4096 + 15

    # 2. When pool0_len > max_rope_gap, base_pos is strictly capped at max_rope_gap!
    sched_capped = KSR.build_fca_stair_schedule(
        pool0_len=16384,
        span_lengths=[1024] * 4,
        query_len=4,
        max_rope_gap=8192,
    )
    assert sched_capped.base_pos == 8192
    assert sched_capped.max_span_start_rope_gap <= 8192

    # 3. Exhaustive mask check vs O(1) can_attend() predicate
    sched_sm = KSR.build_fca_stair_schedule(pool0_len=5, span_lengths=[4, 6, 3], query_len=2, max_rope_gap=8192)
    mask = sched_sm.attention_mask
    assert mask.shape == (sched_sm.total_len, sched_sm.total_len)
    for qi in range(sched_sm.total_len):
        for ki in range(sched_sm.total_len):
            assert bool(mask[qi, ki]) == sched_sm.can_attend(qi, ki)
    # Verify exact zero cross-span entries
    for si in sched_sm.span_slices:
        for sj in sched_sm.span_slices:
            if si.span_index != sj.span_index:
                assert not mask[si.block_start : si.block_end, sj.block_start : sj.block_end].any()
        # Every span token and query token attends to all of Pool 0
        assert mask[si.block_start : si.block_end, :5].all()
    # Pool 0 never attends to any span
    assert not mask[:5, 5:].any()


def test_fca_stair_schedule_invalid_input_guards():
    import kvhawk.keqv_single_row as KSR

    with pytest.raises(ValueError, match="pool0_len"):
        KSR.build_fca_stair_schedule(-1, [4, 4])
    with pytest.raises(ValueError, match="non-empty"):
        KSR.build_fca_stair_schedule(4, [])
    with pytest.raises(ValueError, match="> 0"):
        KSR.build_fca_stair_schedule(4, [8, 0, 4])
    with pytest.raises(ValueError, match="> 0"):
        KSR.build_fca_stair_schedule(4, [8, -2])
    with pytest.raises(ValueError, match="query_len"):
        KSR.build_fca_stair_schedule(4, [8], query_len=-1)
    with pytest.raises(ValueError, match="max_rope_gap"):
        KSR.build_fca_stair_schedule(4, [8], max_rope_gap=0)


def test_fca_parallel_span_attention_zero_cross_span_bleed_and_cached_pool0():
    torch = pytest.importorskip("torch")
    import kvhawk.keqv_single_row as KSR

    torch.manual_seed(505)
    pool0_len = 12
    span_lengths = [6, 9, 5, 11, 7, 8]
    query_len = 3
    sched = KSR.build_fca_stair_schedule(
        pool0_len=pool0_len, span_lengths=span_lengths, query_len=query_len, max_rope_gap=8192
    )

    b, h_q, h_kv, d = 2, 8, 2, 64
    q = torch.randn(b, h_q, sched.total_len, d, dtype=torch.float32)
    k = torch.randn(b, h_kv, sched.total_len, d, dtype=torch.float32)
    v = torch.randn(b, h_kv, sched.total_len, d, dtype=torch.float32)

    out_bs = KSR.fca_parallel_span_attention(q, k, v, sched, mode="block_sparse")
    out_dm = KSR.fca_parallel_span_attention(q, k, v, sched, mode="dense_mask")
    assert float((out_bs - out_dm).abs().max().item()) < 1e-5

    # Cached Pool 0 KV mode must match full-packed active slice!
    out_cached = KSR.fca_parallel_span_attention(
        q[:, :, pool0_len:, :],
        k[:, :, pool0_len:, :],
        v[:, :, pool0_len:, :],
        sched,
        k_pool0=k[:, :, :pool0_len, :],
        v_pool0=v[:, :, :pool0_len, :],
        mode="block_sparse",
    )
    assert float((out_cached - out_bs[:, :, pool0_len:, :]).abs().max().item()) == 0.0

    # Adversarial perturbation: corrupt span 2 (finite huge spike + NaN test in block_sparse)
    victim = sched.span_slices[2]
    k_big = k.clone()
    v_big = v.clone()
    k_big[:, :, victim.block_start : victim.block_end, :] = 1e4
    v_big[:, :, victim.block_start : victim.block_end, :] = -1e4

    out_bs_big = KSR.fca_parallel_span_attention(q, k_big, v_big, sched, mode="block_sparse")
    out_dm_big = KSR.fca_parallel_span_attention(q, k_big, v_big, sched, mode="dense_mask")

    for sp in sched.span_slices:
        if sp.span_index == victim.span_index:
            # Victim span itself MUST have changed
            assert float((out_bs_big[:, :, sp.block_start : sp.block_end, :] - out_bs[:, :, sp.block_start : sp.block_end, :]).abs().max().item()) > 1.0
            continue
        assert float((out_bs_big[:, :, sp.block_start : sp.block_end, :] - out_bs[:, :, sp.block_start : sp.block_end, :]).abs().max().item()) == 0.0
        assert float((out_dm_big[:, :, sp.block_start : sp.block_end, :] - out_dm[:, :, sp.block_start : sp.block_end, :]).abs().max().item()) == 0.0
    assert float((out_bs_big[:, :, :pool0_len, :] - out_bs[:, :, :pool0_len, :]).abs().max().item()) == 0.0
    assert float((out_dm_big[:, :, :pool0_len, :] - out_dm[:, :, :pool0_len, :]).abs().max().item()) == 0.0

    # Even NaN injection into span 2 produces 0.0 bleed on all other spans in block_sparse mode!
    k_nan = k.clone()
    v_nan = v.clone()
    k_nan[:, :, victim.block_start : victim.block_end, :] = float("nan")
    v_nan[:, :, victim.block_start : victim.block_end, :] = float("nan")
    out_bs_nan = KSR.fca_parallel_span_attention(q, k_nan, v_nan, sched, mode="block_sparse")
    for sp in sched.span_slices:
        if sp.span_index == victim.span_index:
            continue
        sl = out_bs_nan[:, :, sp.block_start : sp.block_end, :]
        assert torch.isfinite(sl).all()
        assert float((sl - out_bs[:, :, sp.block_start : sp.block_end, :]).abs().max().item()) == 0.0

    # pool0_len == 0 edge case
    sched_p0 = KSR.build_fca_stair_schedule(pool0_len=0, span_lengths=[5, 7], query_len=2)
    q0 = torch.randn(1, 4, sched_p0.total_len, 32)
    k0 = torch.randn(1, 2, sched_p0.total_len, 32)
    v0 = torch.randn(1, 2, sched_p0.total_len, 32)
    assert float(
        (
            KSR.fca_parallel_span_attention(q0, k0, v0, sched_p0, mode="block_sparse")
            - KSR.fca_parallel_span_attention(q0, k0, v0, sched_p0, mode="dense_mask")
        )
        .abs()
        .max()
        .item()
    ) < 1e-5


def test_scalar_knorm_and_triton_neox_batched_strided_parity():
    """Verify scalar k_norm_weight, native Triton gemma4_neox, B>1 batching, and zero-copy strided NaN-tail safety."""
    os.environ.setdefault("TRITON_INTERPRET", "1")
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    import kvhawk.keqv_single_row as KSR

    torch.manual_seed(606)
    h_kv, h_q, n_kv, head_dim, rot_dim = 2, 8, 19, 512, 128
    scale = head_dim ** -0.5

    # 1. Scalar k_norm_weight (float, 0-D tensor, 1-element tensor) must match full constant vector exactly
    v = torch.randn(1, h_kv, n_kv, head_dim, dtype=torch.float32)
    q = torch.randn(1, h_q, 3, head_dim, dtype=torch.float32)
    cos, sin = KSR.build_partial_rope_cos_sin(torch.arange(n_kv), head_dim=head_dim, rot_dim=rot_dim)

    w_vec = torch.full((head_dim,), 1.75, dtype=torch.float32)
    c_vec = KSR.Gemma4SingleRowKVCache(32, h_kv, head_dim, rot_dim, k_norm_weight=w_vec, dtype=torch.float32)
    c_vec.append(v, cos, sin)
    ref = c_vec.attend(q, scale=scale, causal=True)

    for wk in (1.75, torch.tensor(1.75), torch.tensor([1.75])):
        c_sc = KSR.Gemma4SingleRowKVCache(32, h_kv, head_dim, rot_dim, k_norm_weight=wk, dtype=torch.float32)
        c_sc.append(v, cos, sin)
        assert float((c_sc.attend(q, scale=scale, causal=True, use_triton=False) - ref).abs().max().item()) == 0.0
        assert float((c_sc.attend(q, scale=scale, causal=True, use_triton=True, block_n=8) - ref).abs().max().item()) < 1e-5

        p_sc = KSR.SingleRow3BitPagedCache(
            num_kv_heads=h_kv, head_dim=head_dim, rot_dim=rot_dim, rot_bits=16, n_bf16_sinks=4, k_norm_weight=wk
        )
        p_sc.ingest_sequence(v, cos, sin)
        assert torch.isfinite(p_sc.attend(q, scale=scale, causal=True)).all()

    # 2. Native Triton gemma4_neox with cond=5.0 + poisoned NaN tail beyond kv_len (zero-copy strided row view)
    w_cond5 = torch.linspace(0.5, 2.5, head_dim, dtype=torch.float32)
    cos_n, sin_n = KSR.build_partial_rope_cos_sin(
        torch.arange(n_kv), head_dim=head_dim, rot_dim=rot_dim, rotary_layout="gemma4_neox"
    )
    c_neox = KSR.Gemma4SingleRowKVCache(
        max_seq_len=64,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        k_norm_weight=w_cond5,
        dtype=torch.float32,
        rotary_layout="gemma4_neox",
    )
    c_neox.row.fill_(float("nan"))
    c_neox.append(v, cos_n, sin_n)
    assert not c_neox.row[:, :, :n_kv, :].is_contiguous()
    k_ref_neox = KSR.apply_partial_rope_full(
        v * w_cond5.view(1, 1, 1, head_dim), cos_n, sin_n, rot_dim=rot_dim, rotary_layout="gemma4_neox"
    )
    for ql, caus in ((1, False), (4, True), (n_kv, True)):
        qn = torch.randn(1, h_q, ql, head_dim, dtype=torch.float32)
        out_tr = c_neox.attend(qn, scale=scale, causal=caus, use_triton=True, block_n=8)
        out_ref = _dual_kv_attention_ref(qn, k_ref_neox, v, scale=scale, causal=caus)
        assert torch.isfinite(out_tr).all()
        assert float((out_tr - out_ref).abs().max().item()) < 1e-5

    # 3. Batched B=2 Triton parity for both prefix and gemma4_neox
    for layout in ("prefix", "gemma4_neox"):
        row_b2 = torch.randn(2, h_kv, 24, head_dim + rot_dim, dtype=torch.float32)
        q_b2 = torch.randn(2, h_q, 4, head_dim, dtype=torch.float32)
        out_pt = KSR.single_row_keqv_attention(
            q_b2, row_b2, kv_len=17, k_norm_weight=w_cond5, scale=scale, causal=True, rotary_layout=layout
        )
        out_tr = KSR.single_row_keqv_decode_triton(
            q_b2, row_b2, kv_len=17, k_norm_weight=w_cond5, scale=scale, causal=True, block_n=8, rotary_layout=layout
        )
        assert float((out_tr - out_pt).abs().max().item()) < 1e-5


def test_paged_cache_edge_cases_and_validation_guards():
    """Cover Pool1-only attend, total_n=0 reset, float64 byte accounting, and invalid geometry/shape guards."""
    torch = pytest.importorskip("torch")
    import kvhawk.keqv_single_row as KSR

    with pytest.raises(ValueError, match="num_kv_heads"):
        KSR.SingleRow3BitPagedCache(num_kv_heads=0)
    with pytest.raises(ValueError, match="power-of-2"):
        KSR.SingleRow3BitPagedCache(num_kv_heads=2, head_dim=384, rot_dim=96, rot_bits=3)
    with pytest.raises(ValueError, match="power-of-2"):
        KSR.SingleRow3BitPagedCache(num_kv_heads=2, head_dim=512, rot_dim=96, rot_bits=3)
    with pytest.raises(ValueError, match="Invalid geometry"):
        KSR.Gemma4SingleRowKVCache(max_seq_len=8, num_kv_heads=2, head_dim=511, rot_dim=128, rotary_layout="gemma4_neox")

    v = torch.randn(1, 2, 8, 512, dtype=torch.float32)
    cos, sin = KSR.build_partial_rope_cos_sin(torch.arange(8), 512, 128)
    with pytest.raises(ValueError, match="ndim mismatch"):
        KSR.apply_partial_rope_rot_only(v, None, cos, sin[0], rot_dim=128)

    # Bad v_norm shape rejected instead of silently broadcasting
    p = KSR.SingleRow3BitPagedCache(num_kv_heads=2, head_dim=512, rot_dim=128, n_bf16_sinks=0)
    pkg = p.v_codec.quantize_values(v)
    with pytest.raises(ValueError, match="v_norm shape"):
        p.page_in_body_from_v3bit({"idx_p": pkg["idx_p"], "v_norm": pkg["v_norm"][:, :, :1, :]}, cos, sin)

    # Pool 1-only attend (n_sinks=0, n_body=0, n_pool1>0) matches dense reference
    p_only1 = KSR.SingleRow3BitPagedCache(num_kv_heads=2, head_dim=512, rot_dim=128, n_bf16_sinks=0)
    p_only1.append_pool1_tail(v[:, :, :6, :], cos[:, :6, :], sin[:, :6, :])
    assert p_only1.n_sinks == 0 and p_only1.n_body == 0 and p_only1.n_pool1 == 6
    q = torch.randn(1, 8, 2, 512, dtype=torch.float32)
    k_rec, v_rec = p_only1.reconstruct_all_kv()
    out_p1 = p_only1.attend(q, causal=True)
    ref_p1 = _dual_kv_attention_ref(q, k_rec, v_rec, scale=512 ** -0.5, causal=True)
    assert float((out_p1 - ref_p1).abs().max().item()) < 1e-5

    # Empty ingest resets rotary repack counters consistently
    p_empty = KSR.SingleRow3BitPagedCache(num_kv_heads=2, head_dim=512, rot_dim=128, n_bf16_sinks=4)
    p_empty.ingest_sequence(v, cos, sin)
    assert p_empty.rotary_elements_repacked > 0
    v0 = torch.empty(1, 2, 0, 512)
    c0, s0 = KSR.build_partial_rope_cos_sin(torch.arange(0), 512, 128)
    st0 = p_empty.ingest_sequence(v0, c0, s0)
    assert st0["n_body"] == 0 and st0["rotary_elements_repacked"] == 0 and st0["repack_compute_reduction"] == 1.0
    assert p_empty.rotary_elements_repacked == 0 and p_empty.full_elements_avoided == 0

    # Exact sink_dtype byte accounting for float64 (8 B/elem)
    p64 = KSR.SingleRow3BitPagedCache(num_kv_heads=2, head_dim=512, rot_dim=128, n_bf16_sinks=4, sink_dtype=torch.float64)
    p64.ingest_sequence(v[:, :, :4, :].double(), cos[:, :4, :], sin[:, :4, :])
    assert p64.bytes_per_token()["sink_total_bytes"] == p64.sink_row.numel() * p64.sink_row.element_size() == 40960


def test_fca_stair_rope_end_to_end_standalone_equivalence_and_immutability():
    """Verify FCA stair RoPE matches standalone [Pool 0 + Span m] pass AND read-only schedule arrays cannot be mutated."""
    torch = pytest.importorskip("torch")
    import kvhawk.keqv_single_row as KSR

    torch.manual_seed(707)
    pool0_len = 16
    span_lengths = [10, 14, 10]
    query_len = 3
    sched = KSR.build_fca_stair_schedule(pool0_len, span_lengths, query_len=query_len, max_rope_gap=8192)

    # Read-only schedule invariants
    with pytest.raises(ValueError):
        sched.position_ids[0] = 999
    with pytest.raises(ValueError):
        sched.block_ids[0] = 999
    with pytest.raises(ValueError):
        sched.attention_mask[0, 0] = False

    h_q, h_kv, head_dim, rot_dim = 8, 2, 512, 128
    scale = head_dim ** -0.5
    q_pre = torch.randn(1, h_q, sched.total_len, head_dim, dtype=torch.float32)
    k_pre = torch.randn(1, h_kv, sched.total_len, head_dim, dtype=torch.float32)
    v_all = torch.randn(1, h_kv, sched.total_len, head_dim, dtype=torch.float32)

    # Duplicate span 0 verbatim into span 2: under stair RoPE, outputs MUST be bit-identical (0.0 diff)!
    s0, s2 = sched.span_slices[0], sched.span_slices[2]
    q_pre[:, :, s2.block_start : s2.block_end, :] = q_pre[:, :, s0.block_start : s0.block_end, :]
    k_pre[:, :, s2.block_start : s2.block_end, :] = k_pre[:, :, s0.block_start : s0.block_end, :]
    v_all[:, :, s2.block_start : s2.block_end, :] = v_all[:, :, s0.block_start : s0.block_end, :]

    cos_s, sin_s = KSR.build_partial_rope_cos_sin(sched.position_ids, head_dim=head_dim, rot_dim=rot_dim)
    q_rot = KSR.apply_partial_rope_full(q_pre, cos_s, sin_s, rot_dim=rot_dim)
    k_rot = KSR.apply_partial_rope_full(k_pre, cos_s, sin_s, rot_dim=rot_dim)
    out_fca = KSR.fca_parallel_span_attention(q_rot, k_rot, v_all, sched, scale=scale, mode="block_sparse")

    assert float(
        (out_fca[:, :, s2.block_start : s2.block_end, :] - out_fca[:, :, s0.block_start : s0.block_end, :])
        .abs()
        .max()
        .item()
    ) == 0.0

    # Compare every span m against an independent standalone [Pool 0 + Span m + Query m] causal attention pass!
    for sp in sched.span_slices:
        q_solo_pre = torch.cat((q_pre[:, :, :pool0_len, :], q_pre[:, :, sp.block_start : sp.block_end, :]), dim=2)
        k_solo_pre = torch.cat((k_pre[:, :, :pool0_len, :], k_pre[:, :, sp.block_start : sp.block_end, :]), dim=2)
        v_solo = torch.cat((v_all[:, :, :pool0_len, :], v_all[:, :, sp.block_start : sp.block_end, :]), dim=2)
        solo_len = pool0_len + sp.block_len
        cos_solo, sin_solo = KSR.build_partial_rope_cos_sin(torch.arange(solo_len), head_dim=head_dim, rot_dim=rot_dim)
        q_solo = KSR.apply_partial_rope_full(q_solo_pre, cos_solo, sin_solo, rot_dim=rot_dim)
        k_solo = KSR.apply_partial_rope_full(k_solo_pre, cos_solo, sin_solo, rot_dim=rot_dim)
        out_solo = _dual_kv_attention_ref(q_solo, k_solo, v_solo, scale=scale, causal=True)
        diff = float(
            (out_fca[:, :, sp.block_start : sp.block_end, :] - out_solo[:, :, pool0_len:, :]).abs().max().item()
        )
        assert diff < 1e-5, f"Span {sp.span_index} FCA vs standalone [Pool 0 + Span m] diff={diff}"


# ---------------------------------------------------------------------------
# 5. Benchmark Harness Clean Exit & Path Hygiene (0 Hardcoded User Paths)
# ---------------------------------------------------------------------------
def test_eval_kvh025_fca_cpu_cli_and_path_hygiene(tmp_path: Path):
    pytest.importorskip("torch")
    forbidden_prefix = "/" + "home" + "/"

    # Static path hygiene check across all three v0.7.0 deliverable files
    deliverables = [
        _SRC_DIR / "kvhawk" / "keqv_single_row.py",
        _EVAL_SCRIPT,
        Path(__file__).resolve(),
    ]
    for path in deliverables:
        text = path.read_text(encoding="utf-8")
        assert forbidden_prefix not in text, f"Hardcoded user path leak ({forbidden_prefix}) in {path.name}"

    json_out = tmp_path / "eval_kvh025_fca_cpu.json"
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, str(_EVAL_SCRIPT), "--json-out", str(json_out)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"eval_kvh025_fca_cpu.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert forbidden_prefix not in proc.stdout
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["all_passed"] is True
    assert report["compute_units"] == 0.0
    assert report["kvh025_single_row_exact"]["passed"] is True
    assert report["kvh025_partial128_3bit_paging"]["passed"] is True
    assert report["kvh027_bf16_sink_guard"]["passed"] is True
    assert report["kvh028_fca_stair_schedule"]["passed"] is True


@pytest.mark.parametrize("rotary_layout", ["prefix", "gemma4_neox"])
def test_single_row_keqv_decode_triton_splitk_parity(rotary_layout: str):
    """Verify fused Split-K single-row Triton decode parity under TRITON_INTERPRET=1 across layouts & edge cases."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    import kvhawk.keqv_single_row as KSR

    torch.manual_seed(707)
    h_kv, h_q, seq_len, head_dim, rot_dim = 2, 8, 37, 256, 64  # non-divisible seq_len across splits/tiles
    scale = head_dim ** -0.5
    v = torch.randn(1, h_kv, seq_len, head_dim, dtype=torch.float32)
    q = torch.randn(1, h_q, 1, head_dim, dtype=torch.float32)
    w_k = torch.linspace(0.5, 2.5, head_dim, dtype=torch.float32)
    cos, sin = KSR.build_partial_rope_cos_sin(
        torch.arange(seq_len), head_dim=head_dim, rot_dim=rot_dim, rotary_layout=rotary_layout
    )
    cache = KSR.Gemma4SingleRowKVCache(
        max_seq_len=64,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        k_norm_weight=w_k,
        dtype=torch.float32,
        rotary_layout=rotary_layout,
    )
    cache.row.fill_(float("nan"))  # NaN-poisoned tail beyond kv_len must never leak!
    cache.append(v, cos, sin)
    ref = cache.attend(q, scale=scale, use_triton=False)

    # 1. Non-power-of-2 num_splits=6 through Gemma4SingleRowKVCache.attend(..., num_splits=6)
    out_sk = cache.attend(q, scale=scale, use_triton=True, block_n=16, num_splits=6)
    assert torch.isfinite(out_sk).all()
    assert float((out_sk - ref).abs().max().item()) < 1e-5

    # 2. kv_len < num_splits clamping (e.g. kv_len=3 with num_splits=8) + k_norm_weight=None
    out_small = KSR.single_row_keqv_decode_triton(
        q,
        cache.row,
        kv_len=3,
        k_norm_weight=None,
        rot_dim=rot_dim,
        scale=scale,
        rotary_layout=rotary_layout,
        block_n=16,
        num_splits=8,
    )
    ref_small = KSR.single_row_keqv_attention(
        q, cache.row, kv_len=3, k_norm_weight=None, rot_dim=rot_dim, scale=scale, rotary_layout=rotary_layout
    )
    assert torch.isfinite(out_small).all()
    assert float((out_small - ref_small).abs().max().item()) < 1e-5

    # 3. Batched B=2 BF16 Split-K decode with NaN-poisoned tail
    row_b2 = torch.full((2, h_kv, 48, head_dim + rot_dim), float("nan"), dtype=torch.bfloat16)
    row_b2[:, :, :seq_len, :] = torch.randn(2, h_kv, seq_len, head_dim + rot_dim, dtype=torch.bfloat16)
    q_b2 = torch.randn(2, h_q, 1, head_dim, dtype=torch.bfloat16)
    out_b2 = KSR.single_row_keqv_decode_triton(
        q_b2,
        row_b2,
        kv_len=seq_len,
        k_norm_weight=w_k,
        rot_dim=rot_dim,
        scale=scale,
        rotary_layout=rotary_layout,
        block_n=16,
        num_splits=4,
    )
    ref_b2 = KSR.single_row_keqv_attention(
        q_b2, row_b2, kv_len=seq_len, k_norm_weight=w_k, rot_dim=rot_dim, scale=scale, rotary_layout=rotary_layout
    )
    assert out_b2.dtype == torch.bfloat16 and torch.isfinite(out_b2).all()
    assert float((out_b2.float() - ref_b2.float()).abs().max().item()) <= 1e-2

    # 4. Invalid num_splits guards
    with pytest.raises(ValueError, match="num_splits"):
        KSR.single_row_keqv_decode_triton(q, cache.row, kv_len=seq_len, rot_dim=rot_dim, num_splits=0)
    with pytest.raises(ValueError, match="bool"):
        KSR.single_row_keqv_decode_triton(q, cache.row, kv_len=seq_len, rot_dim=rot_dim, num_splits=True)
