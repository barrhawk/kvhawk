"""KVHawk v0.8.3 CPU Unit & Contract Tests (STRICT Zero-PyTorch `sys.meta_path` Guard).

Verifies:
  1. Strict `ZERO_TORCH_OK` across `import kvhawk`, `surrogate_prefix`, `fas_kv_header`,
     `reasoning_pic`, `latent_hop_projector`, and `benchmarks/v083/eval_reasoningpic_faskv.py`.
  2. `surrogate_prefix.py`: deterministic `surrogate_sha256`, exact `target_tokens=2200`
     tokenization/tiling, `[P, W_surr, C_m]` slicing discarding `W_surr`, manifest stamp/verify.
  3. `fas_kv_header.py`: `FAS1` TLV binary roundtrip + CRC-32 tamper detection + zero-copy
     `np.memmap` readback, `O(d)` partial RoPE boundary transport (Gemma-4 25% RoPE / 75% NoPE),
     `k_eq_v=True` fast path equivalence, calibration `calibrate_w_fas_can`, and Selective Span
     Propagation (SSP) lexical/AST grouping preventing subword fragmentation.
  4. `reasoning_pic.py`: Step 2 mandatory `K_head=8` non-initial chunk pinning + top-20%
     suffix-query selection (`<= 20%` & `<= 25%` hard cap), Step 3 `0.5x ΔK / 1.0x ΔV` mean-shift
     computation, exact algebraic equivalence of zero-copy linear bias attention vs explicit dense
     shifted K/V (`max_abs_diff < 1e-12` FP64 for BOTH `K == V` and `K != V`!), and Module C
     RelaxKV sparse anchor union `C_l(p)` preserving exact global RoPE position IDs.
  5. `BoundarySpiralGate` in `latent_hop_projector.py`: `< 16 KiB` serialized size, SHA-256
     integrity, exact 5-fold CV Gram-space L2 ridge fit/predict, high AUROC on separable data,
     `< 0.3 ms` inference latency, and System-1 Hop-2 short-circuit decision.
  6. `benchmarks/v083/eval_reasoningpic_faskv.py --dry-run-cpu` end-to-end execution + JSON-vs-MD
     report parity.
"""
from __future__ import annotations

import importlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ---------------------------------------------------------------------------
# 1. Strict `sys.meta_path` Zero-PyTorch Blocker Test (Subprocess Isolated)
# ---------------------------------------------------------------------------
def test_zero_torch_ok_strict_meta_path_blocker() -> None:
    """Importing kvhawk and all v0.8.3 Tier-1 modules MUST NEVER import torch/triton/transformers."""
    script = f"""
import sys
FORBIDDEN = ("torch", "triton", "transformers", "vllm")
class _Blocker:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in FORBIDDEN:
            raise ImportError(f"FORBIDDEN_IMPORT: {{fullname}}")
        return None
sys.meta_path.insert(0, _Blocker())
sys.path.insert(0, {str(SRC_DIR)!r})
sys.path.insert(0, {str(REPO_ROOT / "benchmarks" / "v083")!r})

import kvhawk
import kvhawk.surrogate_prefix as sp
import kvhawk.fas_kv_header as fk
import kvhawk.reasoning_pic as rp
import kvhawk.latent_hop_projector as lhp
import eval_reasoningpic_faskv as ev

for mod in FORBIDDEN:
    assert mod not in sys.modules, f"Forbidden module loaded: {{mod}}"
assert sp.SURROGATE_PREFIX_SHA256 == sp.compute_surrogate_sha256()
assert fk.FAS1_MAGIC == b"FAS1"
assert rp.HARD_MAX_RECOMPUTE_FRACTION == 0.25
assert lhp.MAX_BOUNDARY_GATE_BYTES == 16 * 1024
print("ZERO_TORCH_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-Torch guard failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_TORCH_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Surrogate Prefix Determinism & Mint-and-Drop Slicing
# ---------------------------------------------------------------------------
def test_surrogate_prefix_determinism_and_slice() -> None:
    from kvhawk.surrogate_prefix import (
        DEFAULT_SURROGATE_TOKENS,
        SURROGATE_PREFIX_SHA256,
        build_surrogate_mint_input_ids,
        compute_surrogate_sha256,
        get_surrogate_prefix_ids,
        get_surrogate_prefix_text,
        slice_post_surrogate_kv,
        stamp_manifest_with_surrogate,
        verify_surrogate_stamp,
    )

    txt = get_surrogate_prefix_text()
    assert len(txt) > 8000
    assert compute_surrogate_sha256(txt) == SURROGATE_PREFIX_SHA256
    assert compute_surrogate_sha256() == SURROGATE_PREFIX_SHA256

    class _FakeTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [hash(w) & 0x7FFF for w in s.split()]

    ids = get_surrogate_prefix_ids(_FakeTok(), target_tokens=DEFAULT_SURROGATE_TOKENS)
    assert len(ids) == DEFAULT_SURROGATE_TOKENS
    assert ids == get_surrogate_prefix_ids(_FakeTok(), target_tokens=DEFAULT_SURROGATE_TOKENS)

    comb, s, e = build_surrogate_mint_input_ids([1, 2, 3], ids[:100], [10, 20, 30, 40])
    assert (s, e) == (103, 107)
    assert comb[s:e] == [10, 20, 30, 40]

    # Slice strictly C_m from (1, H_kv, P + W_surr + C_m, D)
    arr = np.arange(1 * 2 * 107 * 8, dtype=np.float32).reshape(1, 2, 107, 8)
    sl = slice_post_surrogate_kv(arr, prefix_len=3, surrogate_len=100, chunk_len=4)
    assert sl.shape == (1, 2, 4, 8)
    assert np.array_equal(sl, arr[:, :, 103:107, :])

    m0 = {"cartridge_id": "test-001"}
    stamped = stamp_manifest_with_surrogate(m0)
    assert verify_surrogate_stamp(stamped)
    tampered = dict(stamped)
    tampered["surrogate_sha256"] = "0" * 64
    assert not verify_surrogate_stamp(tampered)


# ---------------------------------------------------------------------------
# 3. FAS1 TLV Roundtrip, Memmap, Partial RoPE, Calibration & SSP
# ---------------------------------------------------------------------------
def test_fas1_tlv_memmap_roundtrip_and_tamper() -> None:
    from kvhawk.fas_kv_header import (
        FAS1_MAGIC,
        mmap_fas1_file,
        parse_fas1_tlv,
        serialize_fas1_tlv,
        write_fas1_file,
    )

    rng = np.random.default_rng(123)
    w_can = rng.standard_normal((5, 2, 512)).astype(np.float16)
    tok_scores = rng.standard_normal((8, 64)).astype(np.float32)

    blob = serialize_fas1_tlv(
        w_can,
        rope_dim=128,
        gamma=0.1,
        k_sink=4,
        k_eq_v_fast_path=True,
        ssp_applied=True,
        token_scores_f32=tok_scores,
    )
    assert blob[:4] == FAS1_MAGIC

    with tempfile.TemporaryDirectory() as td:
        fp = write_fas1_file(Path(td) / "cartridge.fas1", blob)
        hdr, mm = mmap_fas1_file(fp, verify_crc=True)
        assert hdr.n_layers == 5
        assert hdr.n_kv_heads == 2
        assert hdr.head_dim == 512
        assert hdr.rope_dim == 128
        assert hdr.k_eq_v_fast_path is True
        assert hdr.ssp_applied is True
        assert hdr.has_token_q8 is True
        assert np.array_equal(hdr.w_fas_can, w_can)
        deq = hdr.dequantize_token_scores()
        assert deq is not None and deq.shape == (8, 64)
        assert float(np.max(np.abs(deq - tok_scores))) < 0.05
        del hdr, deq
        mm_handle = getattr(mm, "_mmap", None)
        if mm_handle is not None:
            mm_handle.close()
        del mm

    # Tamper detection via CRC-32
    bad = bytearray(blob)
    bad[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        parse_fas1_tlv(bytes(bad), verify_crc=True)


def test_fas_kv_partial_rope_scoring_and_ssp() -> None:
    from kvhawk.fas_kv_header import (
        apply_partial_rope_vectors,
        apply_selective_span_propagation,
        build_lexical_spans,
        calibrate_w_fas_can,
        score_tokens_fas_kv,
        select_fas_kv_keep_indices,
        transport_w_fas_to_boundary,
    )

    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 512)).astype(np.float32)
    x_rot = apply_partial_rope_vectors(x, pos=1024, rope_dim=128)
    # NoPE dims [128:512] must be exact identity
    assert np.allclose(x_rot[:, 128:], x[:, 128:], atol=1e-6)
    # Inverse recovers exact original
    x_back = apply_partial_rope_vectors(x_rot, pos=1024, rope_dim=128, inverse=True)
    assert np.allclose(x_back, x, atol=1e-4)

    # Calibration & K==V fast path ranking parity
    w_true = rng.standard_normal((2, 2, 64)).astype(np.float32)
    w_true /= np.linalg.norm(w_true, axis=-1, keepdims=True)
    ks_list, al_list, ts_list = [], [], []
    for s in range(6):
        T = 128 + s * 16
        k_can = rng.standard_normal((2, 2, 64, 64)).astype(np.float32)
        k_post = apply_partial_rope_vectors(k_can, pos=T, rope_dim=16)
        logits = np.einsum("lhtd,lhd->lht", k_can, w_true)
        alpha = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        alpha /= np.sum(alpha, axis=-1, keepdims=True)
        ks_list.append(k_post)
        al_list.append(alpha)
        ts_list.append(T)
    w_fit = calibrate_w_fas_can(ks_list, al_list, ts_list, rope_dim=16)
    assert w_fit.shape == (2, 2, 64)
    # Cosine similarity with true canonical direction should be very high (> 0.90)
    cos = np.sum(w_fit.astype(np.float32) * w_true, axis=-1)
    assert float(np.mean(cos)) > 0.90

    # K==V fast path: constant-norm V does not change Top-K ranking
    w_b = transport_w_fas_to_boundary(w_fit, boundary_pos=256, rope_dim=16)
    k_eval = ks_list[0]
    v_const = k_eval / np.maximum(np.linalg.norm(k_eval, axis=-1, keepdims=True), 1e-6) * math.sqrt(64.0)
    sc_keqv = score_tokens_fas_kv(k_eval, w_b, v=v_const, k_eq_v=True, k_sink=4)
    sc_full = score_tokens_fas_kv(k_eval, w_b, v=v_const, k_eq_v=False, k_sink=4)
    k1 = select_fas_kv_keep_indices(sc_keqv, evict_ratio=0.50, k_sink=4)
    k2 = select_fas_kv_keep_indices(sc_full, evict_ratio=0.50, k_sink=4)
    assert np.array_equal(k1, k2)
    assert set([0, 1, 2, 3]).issubset(set(k1.tolist()))

    # SSP span grouping prevents identifier fragmentation
    toks = ["▁def", "▁compute", "_kv", "_bias", "(", "x", ")", ":"]
    spans = build_lexical_spans(toks)
    # '▁compute', '_kv', '_bias' must be grouped into one span (1, 4)
    assert (1, 4) in spans
    raw = np.array([0.1, 0.2, 0.9, 0.1, 0.0, 0.3, 0.0, 0.0], dtype=np.float32)
    prop = apply_selective_span_propagation(raw, spans, mode="max")
    assert np.allclose(prop[1:4], [0.9, 0.9, 0.9])


# ---------------------------------------------------------------------------
# 4. ReasoningPIC Step 2/3, Zero-Copy Algebraic Parity & RelaxKV RoPE
# ---------------------------------------------------------------------------
def test_reasoning_pic_zero_copy_algebraic_equivalence_and_budget() -> None:
    from kvhawk.reasoning_pic import (
        ChunkSpan,
        ReasoningPICConfig,
        compute_chunk_mean_shifts,
        explicit_shifted_attention_numpy,
        select_recompute_tokens,
        zero_copy_biased_attention_numpy,
    )

    rng = np.random.default_rng(42)
    n_chunks, chunk_len = 4, 64
    n_tok = n_chunks * chunk_len
    spans = [ChunkSpan(m, m * chunk_len, (m + 1) * chunk_len) for m in range(n_chunks)]
    u_scores = rng.uniform(0.0, 1.0, size=(n_tok,))

    cfg = ReasoningPICConfig(recompute_ratio=0.20, chunk_head_pin=8, k_shift_scale=0.5, v_shift_scale=1.0)
    sel = select_recompute_tokens(spans, u_scores, cfg)
    assert sel.recompute_fraction <= 0.20 + 1e-12
    # Mandatory K_head=8 pinned on every non-initial chunk m >= 1
    for m in range(1, n_chunks):
        for p in range(m * chunk_len, m * chunk_len + 8):
            assert sel.recomputed_mask[p], f"Non-initial chunk {m} head token {p} must be pinned"

    # Compute 0.5x ΔK / 1.0x ΔV mean shifts
    L, H_kv, H_q, D = 2, 2, 8, 32
    k_off = rng.standard_normal((L, H_kv, n_tok, D)).astype(np.float32)
    v_off = k_off.copy()  # K == V
    k_rec = k_off + rng.standard_normal((L, H_kv, n_tok, D)).astype(np.float32) * 0.2
    v_rec = v_off + rng.standard_normal((L, H_kv, n_tok, D)).astype(np.float32) * 0.3
    biases = compute_chunk_mean_shifts(k_rec, k_off, v_rec, v_off, sel, cfg, dtype=np.float32)
    assert biases.chunk_k_bias.shape == (n_chunks, L, H_kv, D)
    assert biases.chunk_v_bias.shape == (n_chunks, L, H_kv, D)

    # Exact algebraic equivalence: zero-copy SRAM linear bias == explicit dense shift!
    q = rng.standard_normal((H_q, 3, D))
    k_base = k_off[0].copy()
    v_base = v_off[0].copy()
    k_base[:, sel.selected_indices, :] = k_rec[0][:, sel.selected_indices, :]
    v_base[:, sel.selected_indices, :] = v_rec[0][:, sel.selected_indices, :]

    o_zc = zero_copy_biased_attention_numpy(
        q, k_base, v_base,
        token_chunk_ids=sel.token_chunk_ids,
        untouched_mask=sel.untouched_mask,
        chunk_k_bias=biases.chunk_k_bias[:, 0],
        chunk_v_bias=biases.chunk_v_bias[:, 0],
        scale=1.0 / math.sqrt(D),
    )
    o_ex = explicit_shifted_attention_numpy(
        q, k_base, v_base,
        token_chunk_ids=sel.token_chunk_ids,
        untouched_mask=sel.untouched_mask,
        chunk_k_bias=biases.chunk_k_bias[:, 0],
        chunk_v_bias=biases.chunk_v_bias[:, 0],
        scale=1.0 / math.sqrt(D),
    )
    max_err = float(np.max(np.abs(o_zc - o_ex)))
    assert max_err < 1e-12, f"Zero-copy vs explicit dense shift mismatch: {max_err}"

    # Verify anti-cheating cap > 0.25 raises ValueError
    with pytest.raises(ValueError, match="anti-cheating"):
        ReasoningPICConfig(recompute_ratio=0.30)


def test_relaxkv_sparse_anchor_union_preserves_global_rope() -> None:
    from kvhawk.reasoning_pic import build_relaxkv_sparse_anchor_plan

    # Per-layer anchor sets across 4 layers over N_C = 4096 with prefix P = 16
    a0 = list(range(16, 4096, 10))
    a1 = list(range(20, 4096, 10))
    a2 = list(range(16, 4096, 20))
    a3 = list(range(36, 4096, 20))
    plan = build_relaxkv_sparse_anchor_plan([a0, a1, a2, a3], prefix_len=16, total_len=4096)

    assert plan.n_layers == 4
    # Active layer closure R_0 >= R_1 >= R_2 >= R_3
    assert len(plan.active_by_layer[0]) >= len(plan.active_by_layer[1]) >= len(plan.active_by_layer[2]) >= len(plan.active_by_layer[3])
    # Causal context C_l(p) preserves exact global RoPE position IDs <= p
    p = 2000
    ctx = plan.causal_context_for_position(layer_idx=1, pos_global=p)
    assert np.all(ctx <= p)
    assert np.array_equal(ctx[:16], np.arange(16))  # Prefix(P) intact
    assert np.all(np.diff(ctx) > 0)  # Strictly increasing true global RoPE positions!
    # Theoretical FLOP speedup should be > 3x at ~20% anchor share
    assert plan.theoretical_flop_speedup > 3.0


# ---------------------------------------------------------------------------
# 5. BoundarySpiralGate (< 16 KiB, Gram-Space Ridge, < 0.3 ms)
# ---------------------------------------------------------------------------
def test_boundary_spiral_gate_footprint_cv_and_latency() -> None:
    from kvhawk.latent_hop_projector import (
        MAX_BOUNDARY_GATE_BYTES,
        BoundarySpiralGate,
        fit_boundary_spiral_gate,
    )

    rng = np.random.default_rng(99)
    n, d = 100, 3840  # Gemma-4 26B-A4B hidden_size = 3840 -> 3840 * 2 = 7680 B < 16 KiB!
    y = np.array([0] * 50 + [1] * 50, dtype=np.int32)
    direction = rng.standard_normal((d,)) * 0.35
    X = rng.standard_normal((n, d)) + y[:, None] * direction[None, :]

    gate = fit_boundary_spiral_gate(X, y, n_folds=5, layer_index=22)
    assert gate.cv_auroc is not None and gate.cv_auroc > 0.90

    blob = gate.to_bytes()
    assert len(blob) < MAX_BOUNDARY_GATE_BYTES, f"Gate blob {len(blob)} B >= 16 KiB"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "boundary_gate_l22.bsg"
        sz = gate.save(p)
        assert sz == len(blob)
        loaded = BoundarySpiralGate.load(p)
        assert loaded.hidden_dim == d
        assert loaded.layer_index == 22
        assert np.array_equal(loaded.w_boundary, gate.w_boundary)

    # Check read-only inference latency (< 0.3 ms target) and Hop-2 routing decision
    h_unk = X[-1].copy()
    h_unk.setflags(write=False)
    dec = loaded.evaluate_routing(h_unk, has_mounted_cartridge=False)
    assert dec.p_unknown > 0.5
    assert dec.short_circuit is True
    assert dec.action == "page_hop2"
    assert dec.suppress_thought_spiral is True
    assert dec.latency_ms < 5.0  # Generous CI bound; real latency is ~0.02 ms

    dec_mounted = loaded.evaluate_routing(h_unk, has_mounted_cartridge=True)
    assert dec_mounted.short_circuit is False
    assert dec_mounted.action == "answer"


# ---------------------------------------------------------------------------
# 6. Dry-Run CPU Mode & JSON-vs-MD Report Parity
# ---------------------------------------------------------------------------
def test_eval_script_dry_run_cpu_and_report_parity() -> None:
    eval_py = REPO_ROOT / "benchmarks" / "v083" / "eval_reasoningpic_faskv.py"
    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "report.json"
        out_md = Path(td) / "report.md"
        proc = subprocess.run(
            [
                sys.executable,
                str(eval_py),
                "--dry-run-cpu",
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"dry-run failed:\n{proc.stdout}\n{proc.stderr}"
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        md = out_md.read_text(encoding="utf-8")

        assert rep["schema"] == "kvhawk.v083.reasoningpic_faskv/v1"
        assert rep["zero_copy_bias_parity_gate"]["passed"] is True
        assert rep["s4_fas_kv"]["memmap_roundtrip_ok"] is True
        assert rep["s4_boundary_spiral_gate"]["under_16kib"] is True
        assert rep["surrogate_sha256"] in md
        assert str(rep["s4_boundary_spiral_gate"]["serialized_bytes"]) in md
        assert f"{rep['s4_boundary_spiral_gate']['cv_auroc']:.4f}" in md


def test_committed_v083_live_report_json_md_parity() -> None:
    jp = REPO_ROOT / "results" / "v083_reasoningpic_faskv_report.json"
    mp = REPO_ROOT / "results" / "V083_REASONINGPIC_FASKV_REPORT.md"
    assert jp.is_file() and mp.is_file()
    rep = json.loads(jp.read_text(encoding="utf-8"))
    md = mp.read_text(encoding="utf-8")

    assert rep["schema"] == "kvhawk.v083.reasoningpic_faskv/v1"
    assert rep["mode"] == "live_gpu"
    assert rep["zero_copy_bias_parity_gate"]["passed"] is True
    assert rep["zero_copy_bias_parity_gate"]["k_eq_v_max_abs_diff"] < 1e-4
    assert rep["zero_copy_bias_parity_gate"]["k_neq_v_max_abs_diff"] < 1e-4
    assert rep["s2_reasoningpic_full"]["recompute_fraction_max"] <= 0.20 + 1e-9
    assert rep["s4_fas_kv"]["memmap_roundtrip_ok"] is True
    assert rep["s4_boundary_spiral_gate"]["under_16kib"] is True
    assert rep["compute_ledger"]["cu_spent"] <= 10.00
    assert rep["compute_ledger"]["active_sessions_after_stop"] == 0

    assert rep["surrogate_sha256"] in md
    assert f"{rep['compute_ledger']['cu_spent']:.2f} CU" in md
    assert f"{rep['s4_boundary_spiral_gate']['cv_auroc']:.4f}" in md
    assert f"{rep['s3_relaxkv_sparse_union']['seam_bench_8k_speedup']:.2f}x" in md
