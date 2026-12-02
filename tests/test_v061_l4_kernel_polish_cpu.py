"""Zero-PyTorch-safe CPU release & kernel regression suite for KVHawk v0.6.1 L4 Kernel Polish.

Verifies:
  1. Pure-Python Zero-PyTorch checks (run even without torch/triton installed):
     - Default import purity (no torch/triton/transformers/modal on default kvhawk import)
     - `results/v061_l4_kernel_polish_report.json` schema, before/after invariants, honest miss disclosure,
       Colab-only CU ledger (`<= 3.50 CU`, `modal_used == False`, `0` leaked `v061-l4-*` sessions),
       and exact digit-for-digit parity with `results/V061_L4_KERNEL_POLISH_REPORT.md`
     - Strict CI path/IP/secret hygiene across all v0.6.1 artifacts, benchmarks, tests, and engine source
  2. Guarded CPU + `TRITON_INTERPRET=1` kernel & fusion parity tests (skipped cleanly if torch/triton absent):
     - Split-K W4A16 GEMV (`M == 1`) & Matmul (`M in {5, 20}`) numerical parity (`< 1e-3`) across aligned,
       unaligned (`K % group_size != 0`), and odd `K`
     - Split-K MoE static-grid GEMV (`M == 1`) & Grouped-Expert (`M >= 4`) parity (`< 1e-3`)
     - Zero-extra-VRAM fused `QKV` (sliding `q+k+v` / global `K==V` `q+k`) & shared MLP `gate_up`
       with exact output parity on `Gemma4CudaGraphDecodeRunner` and `Gemma4System1Runner` (`0.0` bleed)
     - Unified `C=1..64` Triton GQA decode/verify attention parity (incl. sliding window eviction)
     - Fused single-kernel Triton `Gemma4RMSNorm` parity (`with_scale=True` & `with_scale=False`).
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = REPO_ROOT / "results" / "v061_l4_kernel_polish_report.json"
REPORT_MD = REPO_ROOT / "results" / "V061_L4_KERNEL_POLISH_REPORT.md"
BENCH_SCRIPT = REPO_ROOT / "benchmarks" / "v061" / "eval_v061_l4_polish.py"

_HAS_TORCH_TRITON = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("triton") is not None
    and importlib.util.find_spec("transformers") is not None
)


def _load_report() -> dict:
    assert REPORT_JSON.is_file(), f"Missing canonical v0.6.1 report JSON: {REPORT_JSON}"
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch Report, Ledger & Hygiene Tests
# ---------------------------------------------------------------------------
def test_v061_zero_pytorch_default_import_purity() -> None:
    """Default import of kvhawk core/CLI/system1 surfaces must never pull torch, triton, transformers, or modal."""
    code = (
        "import sys\n"
        "import kvhawk\n"
        "import kvhawk.cli\n"
        "import kvhawk.server\n"
        "import kvhawk.system1_judge\n"
        "import kvhawk.system1_contracts\n"
        "banned = [m for m in ('torch', 'triton', 'transformers', 'modal') if m in sys.modules]\n"
        "assert not banned, f'Forbidden GPU/cloud imports loaded by default: {banned}'\n"
        "print('V061_ZERO_TORCH_OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"Zero-PyTorch check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "V061_ZERO_TORCH_OK" in proc.stdout


def test_v061_report_schema_gates_and_cu_ledger() -> None:
    data = _load_report()
    assert data["schema"] == "kvhawk.v061.l4_kernel_polish_report/v1"
    assert data["version"] == "0.6.1"
    assert data["baseline_commit"] == "9105055"

    hw = data["hardware"]
    assert hw["provider"] == "google_colab_only"
    assert hw["modal_used"] is False
    assert "L4" in hw["gpu_name"]

    ledger = data["compute_ledger"]
    assert ledger["provider"] == "google_colab_only"
    assert ledger["modal_used"] is False
    assert ledger["hard_cap_cu"] == 3.50
    assert 0.0 < ledger["total_cu_spent"] <= 3.50
    assert ledger["within_cap"] is True
    assert ledger["active_v061_sessions_after_stop"] == 0
    assert ledger["concurrent_external_sessions_untouched"] is True
    session_sum = round(sum(float(s["cu_spent"]) for s in ledger["sessions"]), 4)
    assert abs(session_sum - float(ledger["total_cu_spent"])) < 1e-3
    for s in ledger["sessions"]:
        assert str(s["session_name"]).startswith("v061-l4-")

    # Decode configs: all 4 configs exact_match=True (0 drift), MH32=32/32, cfg_C >= 45.0 & >= 55.0 tok/s
    cfgs = data["before_after_decode_configs"]
    for cname in ("cfg_A", "cfg_B", "cfg_C_untied", "cfg_C_tied"):
        c = cfgs[cname]
        assert c["v061_adaptive_k_exact_match"] is True
        assert c["v061_adaptive_k_token_drift"] == 0
        assert c["v061_mh32_exact_hits"] == 32
        assert c["v061_mh32_n_queries"] == 32
        assert c["v061_1x1_tok_s"] > c["v060_1x1_tok_s"]
        assert c["v061_single_pool_all_shared"] is True
        assert c["v061_single_pool_allocations"] <= 1
    assert cfgs["cfg_C_untied"]["v061_1x1_tok_s"] >= 55.0
    assert cfgs["cfg_C_untied"]["v061_quantized_linear_modules"] == 205
    assert cfgs["cfg_C_tied"]["v061_1x1_tok_s"] >= 55.0

    # Pinned 32K Pool 0 /v1/judge invariants
    j = data["before_after_judge_32k_pool0"]
    assert j["pool0_tokens"] == 32768
    assert j["v061_1q_p50_ms"] <= 70.0
    assert j["1q_gate_le_70ms_pass"] is True
    assert j["v061_16q_total_p50_ms"] < 220.0
    assert j["v061_16q_total_p50_ms"] < j["v060_pass2_16q_total_p50_ms"]
    assert j["16q_target_lt_220ms_pass"] is True
    assert j["16q_legacy_le_135ms_pass"] is False
    assert j["16q_max_cross_question_bleed"] == 0.0
    assert j["16q_adversarial_slot0_logit_bleed"] == 0.0
    assert j["16q_zero_bleed_pass"] is True
    assert j["graph_pool_stats"]["all_entries_share_single_pool"] is True
    assert j["graph_pool_stats"]["pool_allocations"] == 1
    assert len(j["graph_pool_stats"]["captured_shapes"]) == 7
    assert "sliding_judge_attn" in data["kernel_bandwidth_bench"]

    # Gate scorecard & transparent legacy <= 135ms honest miss disclosure
    sc = data["gate_scorecard"]
    assert sc["cuda_graph_1x1_tok_s_ge_45"]["passed"] is True
    assert sc["fixed_cuda_graph_decode_runner_0_drift_all_4_configs"]["passed"] is True
    assert sc["judge_1q_p50_le_70ms_at_32k"]["passed"] is True
    assert sc["judge_16q_zero_adversarial_bleed_at_32k"]["passed"] is True
    assert sc["judge_16q_latency_cut_at_32k"]["v061_target_lt_220ms_passed"] is True
    assert sc["judge_16q_latency_cut_at_32k"]["legacy_v060_le_135ms_passed"] is False
    assert len(data["honest_misses"]) >= 1


def test_v061_report_markdown_digit_parity_and_hygiene() -> None:
    data = _load_report()
    md = REPORT_MD.read_text(encoding="utf-8")

    expected_tokens = [
        f"{data['compute_ledger']['total_cu_spent']:.4f}",
        f"{data['before_after_decode_configs']['cfg_C_untied']['v061_1x1_tok_s']:.2f}",
        f"{data['before_after_decode_configs']['cfg_C_tied']['v061_1x1_tok_s']:.2f}",
        f"{data['before_after_decode_configs']['cfg_C_untied']['v061_adaptive_k_tok_s']:.2f}",
        f"{data['before_after_judge_32k_pool0']['v061_1q_p50_ms']:.3f}",
        f"{data['before_after_judge_32k_pool0']['v061_16q_total_p50_ms']:.3f}",
        "32/32",
        "HONEST MISS",
        "9105055",
    ]
    for tok in expected_tokens:
        assert tok in md, f"Missing expected verified metric {tok!r} in {REPORT_MD.name}"

    forbidden_patterns = (
        re.compile(r"/home/[A-Za-z0-9_.-]+/"),
        re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
        re.compile(r"\b100\.68\.\d+\.\d+\b"),
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    )
    for path in (REPORT_JSON, REPORT_MD, BENCH_SCRIPT, Path(__file__), REPO_ROOT / "src" / "kvhawk" / "gemma4_26b_engine.py"):
        assert path.is_file(), f"Missing hygiene scan target: {path}"
        txt = path.read_text(encoding="utf-8")
        for rx in forbidden_patterns:
            m = rx.search(txt)
            assert m is None, f"Forbidden pattern {rx.pattern} matched {m.group(0)!r} in {path}"


# ---------------------------------------------------------------------------
# 2. Guarded CPU + TRITON_INTERPRET=1 Kernel & Fusion Parity Tests
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not _HAS_TORCH_TRITON, reason="Requires torch, triton, and transformers")
def test_v061_splitk_w4a16_linear_and_moe_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    import torch
    import torch.nn.functional as F
    from kvhawk.gemma4_26b_engine import (
        _dequantize_w4a16_sym,
        _quantize_w4a16_sym,
        _triton_w4a16_matmul,
        _triton_w4a16_moe_proj,
    )

    torch.manual_seed(6101)
    for (M, N, K, gs) in [
        (1, 32, 128, 32),
        (1, 40, 192, 128),  # unaligned K % gs != 0 (like down_proj 2112 / 704)
        (1, 16, 35, 32),    # odd K
        (5, 32, 192, 64),
        (20, 48, 192, 128), # 1q shape M=20
    ]:
        w = torch.randn(N, K, dtype=torch.float32) * 0.2
        x = torch.randn(M, K, dtype=torch.float32)
        qw, sc = _quantize_w4a16_sym(w, group_size=gs)
        y_ref = F.linear(x, _dequantize_w4a16_sym(qw, sc, K, group_size=gs, dtype=torch.float32))
        for sk in (1, 2, 4):
            y_tri = _triton_w4a16_matmul(x, qw, sc, K, gs, use_bf16_dot=False, split_k=sk)
            assert float((y_tri - y_ref).abs().max().item()) < 1e-3

    # MoE static-grid Split-K GEMV (M=1) & Grouped-Expert Split-K (M=6)
    E, N_m, K_m, gs_m, top_k = 6, 32, 192, 64, 2
    w_moe = torch.randn(E, N_m, K_m, dtype=torch.float32) * 0.2
    qw_m, sc_m = _quantize_w4a16_sym(w_moe, group_size=gs_m)
    for M in (1, 6):
        x_m = torch.randn(M, K_m, dtype=torch.float32)
        idx_m = torch.randint(0, E, (M, top_k), dtype=torch.long)
        ref_m = torch.zeros(M, top_k, N_m, dtype=torch.float32)
        for ti in range(M):
            for ki in range(top_k):
                e_id = int(idx_m[ti, ki].item())
                we = _dequantize_w4a16_sym(qw_m[e_id], sc_m[e_id], K_m, group_size=gs_m, dtype=torch.float32)
                ref_m[ti, ki] = F.linear(x_m[ti], we)
        gmeta = None
        if M >= 4:
            flat_idx = idx_m.reshape(-1)
            order = torch.argsort(flat_idx).to(torch.int32)
            counts = torch.zeros((E,), dtype=torch.int32)
            counts.scatter_add_(0, flat_idx.to(torch.long), torch.ones_like(flat_idx, dtype=torch.int32))
            offsets = (torch.cumsum(counts, dim=0) - counts).to(torch.int32)
            gmeta = (order, counts, offsets)
        for sk in (1, 2):
            tri_m = _triton_w4a16_moe_proj(x_m, idx_m, qw_m, sc_m, K_m, gs_m, grouped_meta=gmeta, split_k=sk)
            assert float((tri_m - ref_m).abs().max().item()) < 1e-3


@pytest.mark.skipif(not _HAS_TORCH_TRITON, reason="Requires torch, triton, and transformers")
def test_v061_fused_qkv_gate_up_rmsnorm_and_gqa_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk.block_speculation import (
        ActiveCartridgeSuffixDrafter,
        AdaptiveMoEDraftPolicy,
        TwoPointerModelKVCache,
    )
    from kvhawk.gemma4_26b_engine import (
        Gemma4CudaGraphDecodeRunner,
        Gemma4System1Runner,
        _fused_gqa_decode_c1_kernel,
        patch_gemma4_fused_rmsnorm,
        quantize_gemma4_26b_experts_w4a16,
    )
    from kvhawk.system1_contracts import EngineForwardSpec
    from kvhawk.triton_twoptr_attn import PackedKVSlab

    torch.manual_seed(6102)

    # 1. Fused RMSNorm exact parity (with_scale=True & False)
    for (d_rms, ws) in [(256, True), (256, False), (512, True), (2816, True)]:
        rn_ref = Gemma4RMSNorm(d_rms, eps=1e-6, with_scale=ws).to(torch.bfloat16)
        rn_tri = copy.deepcopy(rn_ref)
        assert patch_gemma4_fused_rmsnorm(torch.nn.Sequential(rn_tri)) == 1
        xr = torch.randn((2, 3, d_rms), dtype=torch.bfloat16)
        assert float((rn_ref(xr).float() - rn_tri(xr).float()).abs().max().item()) < 1e-3

    # 2. Unified C=1..64 Triton GQA decode/verify kernel parity (incl. sliding window eviction + C=1 vs C=4 exactness)
    H_q, H_kv, D, SW, max_seq = 4, 2, 32, 16, 48
    k = torch.randn((H_kv, max_seq, D), dtype=torch.bfloat16)
    v = torch.randn((H_kv, max_seq, D), dtype=torch.bfloat16)
    q4 = torch.randn((H_q, 4, D), dtype=torch.bfloat16)
    pos4 = torch.tensor([0, 7, 15, 25], dtype=torch.long)
    out4 = torch.empty((4, H_q, D), dtype=torch.bfloat16)
    scale = D ** -0.5
    _fused_gqa_decode_c1_kernel[(H_q, 4)](
        q4, k, v, pos4, out4, scale,
        q4.stride(0), q4.stride(1), q4.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        out4.stride(0), out4.stride(1), out4.stride(2),
        N_REP=H_q // H_kv, HEAD_DIM=D, SW=SW, BLOCK_N=16, num_warps=4, num_stages=1,
    )
    # Bit-identical between C=4 batch and C=1 single-token launch at every position!
    for ci in range(4):
        q1 = q4[:, ci : ci + 1, :].contiguous()
        p1 = pos4[ci : ci + 1].contiguous()
        o1 = torch.empty((1, H_q, D), dtype=torch.bfloat16)
        _fused_gqa_decode_c1_kernel[(H_q, 1)](
            q1, k, v, p1, o1, scale,
            q1.stride(0), q1.stride(1), q1.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o1.stride(0), o1.stride(1), o1.stride(2),
            N_REP=H_q // H_kv, HEAD_DIM=D, SW=SW, BLOCK_N=16, num_warps=4, num_stages=1,
        )
        assert float((out4[ci] - o1[0]).abs().max().item()) == 0.0

    # 3. Fused QKV + gate_up zero-extra-VRAM & end-to-end Decode + System1Runner parity
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=192,
        moe_intermediate_size=64,
        num_hidden_layers=4,
        num_kv_shared_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        hidden_size_per_layer_input=0,
        sliding_window=16,
        max_position_embeddings=256,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
    )
    m_base = Gemma4ForCausalLM(cfg).to(torch.bfloat16).eval()
    m_u = copy.deepcopy(m_base)
    m_f = copy.deepcopy(m_base)
    st_u = quantize_gemma4_26b_experts_w4a16(
        m_u, group_size=64, quant_attn_shared=True, lm_head_bits=8, fuse_projections=False, fuse_rmsnorm=False
    )
    st_f = quantize_gemma4_26b_experts_w4a16(
        m_f, group_size=64, quant_attn_shared=True, lm_head_bits=8, fuse_projections=True, fuse_rmsnorm=False
    )
    assert st_f["fused_projections"]["fused_qkv_sliding_layers"] == 3
    assert st_f["fused_projections"]["fused_qk_global_layers"] == 1
    assert st_f["fused_projections"]["fused_gate_up_layers"] == 4
    assert st_f["total_model_bytes"] == st_u["total_model_bytes"]

    r_u = Gemma4CudaGraphDecodeRunner(m_u, max_seq_len=64)
    r_f = Gemma4CudaGraphDecodeRunner(m_f, max_seq_len=64)
    prompt = [5, 11, 23, 42, 77, 19]
    out_u = r_u.decode_1x1(prompt, max_new_tokens=8)
    out_f = r_f.decode_1x1(prompt, max_new_tokens=8)
    assert out_u["generated_ids"] == out_f["generated_ids"]

    drafter = ActiveCartridgeSuffixDrafter(
        min_n=2, max_n=4, max_draft_k=8, kvimage_blocks=[("blk", prompt[-3:] + out_f["generated_ids"])]
    )
    out_spec = r_f.speculative_decode(
        prompt, drafter, max_new_tokens=8, adaptive_policy=AdaptiveMoEDraftPolicy(allowed_ks=(4, 8))
    )
    assert out_spec["generated_ids"] == out_f["generated_ids"]

    cd = TQ.TurboQuantCodec(64, k_mse_bits=2, v_mse_bits=2, seed=1003)
    p0 = PackedKVSlab.from_dense(torch.randn((1, 1, 12, 64)), None, cd, k_eq_v=True, read_only=True)
    s_u = Gemma4System1Runner(m_u, TwoPointerModelKVCache(m_u, pool0_slabs={3: p0}, codecs={3: cd}, pool1_mode="packed", k_eq_v=True))
    s_f = Gemma4System1Runner(m_f, TwoPointerModelKVCache(m_f, pool0_slabs={3: p0}, codecs={3: cd}, pool1_mode="packed", k_eq_v=True))
    spec = EngineForwardSpec(
        quant_mode="w4a16_all",
        lm_head_mode="w8a16_untied",
        answer_token_ids=(3, 7, 15),
        block_diag_lengths=(4, 5),
        extract_layer_offset=-1,
    )
    j_u = s_u.forward_judge_batch([1, 2, 3, 4, 10, 11, 12, 13, 14], [3, 8], spec)
    j_f = s_f.forward_judge_batch([1, 2, 3, 4, 10, 11, 12, 13, 14], [3, 8], spec)
    j_adv = s_f.forward_judge_batch([91, 92, 93, 94, 10, 11, 12, 13, 14], [3, 8], spec)
    assert float((j_u["logits"] - j_f["logits"]).abs().max().item()) < 1e-3
    assert float((j_f["logits"][1] - j_adv["logits"][1]).abs().max().item()) == 0.0


@pytest.mark.skipif(not _HAS_TORCH_TRITON, reason="Requires torch, triton, and transformers")
def test_v061_deepcopy_isolation_streaming_accounting_empty_moe_and_sliding_judge_triton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression coverage for deepcopy MethodType isolation, quantized_linear_modules counting,
    empty-batch MoE guard, zero-cat sliding judge FlashAttention, Gemma4-E2B KV-shared + PLI,
    and GQA decode at cur_pos >= 1024."""
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk.block_speculation import SharedCudaGraphPoolManager, TwoPointerModelKVCache
    from kvhawk.gemma4_26b_engine import (
        Gemma4CudaGraphDecodeRunner,
        Gemma4System1Runner,
        _fused_gqa_decode_c1_kernel,
        _triton_sliding_judge_attn,
        _triton_w4a16_moe_proj,
        quantize_gemma4_26b_experts_w4a16,
    )
    from kvhawk.system1_contracts import EngineForwardSpec
    from kvhawk.triton_twoptr_attn import PackedKVSlab

    torch.manual_seed(6103)

    # 1. Empty-batch MoE guard (zero-grid safety)
    qw_e = torch.full((4, 32, 16), 0x88, dtype=torch.uint8)
    sc_e = torch.ones((4, 32, 1), dtype=torch.bfloat16)
    out_empty = _triton_w4a16_moe_proj(
        torch.empty((0, 32), dtype=torch.bfloat16),
        torch.empty((0, 2), dtype=torch.long),
        qw_e,
        sc_e,
        32,
        32,
        out_dtype=torch.float32,
    )
    assert out_empty.shape == (0, 2, 32) and out_empty.dtype == torch.float32

    # 2. Deepcopy isolation for MethodType fused MLP & RMSNorm + re-quantize linear module accounting
    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_kv_shared_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        hidden_size_per_layer_input=0,
        sliding_window=16,
        max_position_embeddings=128,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
    )
    m = Gemma4ForCausalLM(cfg).to(torch.bfloat16).eval()
    st1 = quantize_gemma4_26b_experts_w4a16(
        m, group_size=32, quant_attn_shared=True, lm_head_bits=8, fuse_projections=True, fuse_rmsnorm=True
    )
    st2 = quantize_gemma4_26b_experts_w4a16(
        m, group_size=32, quant_attn_shared=True, lm_head_bits=8, fuse_projections=True, fuse_rmsnorm=True
    )
    assert st1["quantized_linear_modules"] == 13 and st2["quantized_linear_modules"] == 13

    m_copy = copy.deepcopy(m)
    x_dc = torch.randn((1, 3, 64), dtype=torch.bfloat16)
    mlp_before = m_copy.model.layers[0].mlp(x_dc).clone()
    rms_before = m_copy.model.layers[0].input_layernorm(x_dc).clone()
    with torch.no_grad():
        m.model.layers[0].mlp.gate_up_proj.scales.zero_()
        m.model.layers[0].input_layernorm.weight.zero_()
    assert float((mlp_before - m_copy.model.layers[0].mlp(x_dc)).abs().max().item()) == 0.0
    assert float((rms_before - m_copy.model.layers[0].input_layernorm(x_dc)).abs().max().item()) == 0.0

    # 3. Zero-cat sliding judge Triton FlashAttention parity & 0.0 cross-question bleed across BLOCK_M=16 boundaries
    H_q, H_kv, D, SW = 4, 2, 32, 16
    for s_p0, blk_lens in [(0, (12, 10, 8)), (10, (12, 10, 8)), (16, (20, 14))]:
        T_cur = sum(blk_lens)
        q = torch.randn((1, H_q, T_cur, D), dtype=torch.float32)
        k1 = torch.randn((1, H_kv, T_cur, D), dtype=torch.float32)
        v1 = torch.randn((1, H_kv, T_cur, D), dtype=torch.float32)
        p0_k = torch.randn((1, H_kv, s_p0, D), dtype=torch.float32) if s_p0 > 0 else None
        p0_v = torch.randn((1, H_kv, s_p0, D), dtype=torch.float32) if s_p0 > 0 else None
        loc_l, bid_l, klo_l, khi_l = [], [], [], []
        cur = 0
        for bi, bl in enumerate(blk_lens):
            for loc in range(bl):
                tp = cur + loc
                loc_l.append(loc)
                bid_l.append(bi)
                klo_l.append(max(cur, tp - SW + 1))
                khi_l.append(tp + 1)
            cur += bl
        loc_i32 = torch.tensor(loc_l, dtype=torch.int32)
        klo_i32 = torch.tensor(klo_l, dtype=torch.int32)
        khi_i32 = torch.tensor(khi_l, dtype=torch.int32)

        tri_out = _triton_sliding_judge_attn(
            q, p0_k, p0_v, k1, v1, loc_i32, klo_i32, khi_i32, sw=SW, scale=1.0, use_bf16_dot=False
        )
        ka = torch.cat([p0_k, k1], dim=2) if s_p0 > 0 else k1
        va = torch.cat([p0_v, v1], dim=2) if s_p0 > 0 else v1
        bid_t = torch.tensor(bid_l)
        qi = torch.arange(T_cur)[:, None]
        ki = torch.arange(T_cur)[None, :]
        p1_v = (ki <= qi) & (bid_t[:, None] == bid_t[None, :]) & ((qi - ki) < SW)
        if s_p0 > 0:
            p0_v_m = ((s_p0 + torch.tensor(loc_l)[:, None]) - torch.arange(s_p0)[None, :]) < SW
            vmask = torch.cat([p0_v_m, p1_v], dim=1)
        else:
            vmask = p1_v
        scores = torch.matmul(q, ka.repeat_interleave(H_q // H_kv, dim=1).transpose(-1, -2))
        scores = scores.masked_fill(~vmask[None, None, :, :], float("-inf"))
        ref_out = torch.matmul(torch.softmax(scores, dim=-1), va.repeat_interleave(H_q // H_kv, dim=1))
        assert float((tri_out - ref_out).abs().max().item()) < 1e-4

        b0 = blk_lens[0]
        q_adv, k1_adv, v1_adv = q.clone(), k1.clone(), v1.clone()
        q_adv[:, :, :b0, :] *= -4.0
        k1_adv[:, :, :b0, :] *= -4.0
        v1_adv[:, :, :b0, :] *= -4.0
        tri_adv = _triton_sliding_judge_attn(
            q_adv, p0_k, p0_v, k1_adv, v1_adv, loc_i32, klo_i32, khi_i32, sw=SW, scale=1.0, use_bf16_dot=False
        )
        assert float((tri_out[:, :, b0:, :] - tri_adv[:, :, b0:, :]).abs().max().item()) == 0.0

    # End-to-end static padded System1Runner with populated slide_k/slide_v
    cd = TQ.TurboQuantCodec(64, k_mse_bits=2, v_mse_bits=2, seed=1001)
    p0 = PackedKVSlab.from_dense(torch.randn((1, 1, 16, 64)), None, cd, k_eq_v=True, read_only=True)
    tp = TwoPointerModelKVCache(m_copy, pool0_slabs={1: p0}, codecs={1: cd}, pool1_mode="packed", k_eq_v=True)
    tp.slide_k[0] = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    tp.slide_v[0] = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    pm = SharedCudaGraphPoolManager(judge_shapes={"1q": 20, "16q": 32}, enable_cuda_graph=False)
    runner = Gemma4System1Runner(m_copy, tp, graph_pool_manager=pm)
    spec = EngineForwardSpec(
        quant_mode="w4a16_all",
        lm_head_mode="w8a16_untied",
        answer_token_ids=(3, 7, 15),
        block_diag_lengths=(12, 10),
        extract_layer_offset=-1,
        use_cuda_graph=True,
    )
    r_pad = runner.forward_judge_batch(list(range(1, 23)), [11, 21], spec, _force_static_padded=True)
    r_adv = runner.forward_judge_batch([99] * 12 + list(range(13, 23)), [11, 21], spec, _force_static_padded=True)
    r_eag = runner.forward_judge_batch(list(range(1, 23)), [11, 21], spec, _force_static_padded=False)
    assert float((r_pad["logits"] - r_eag["logits"]).abs().max().item()) < 1e-4
    assert float((r_pad["logits"][1] - r_adv["logits"][1]).abs().max().item()) == 0.0

    # 4. Gemma4-E2B style KV-shared + per-layer-input fusion parity & GQA decode at cur_pos >= 1024
    cfg_e2b = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_kv_shared_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        hidden_size_per_layer_input=16,
        sliding_window=8,
        max_position_embeddings=128,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        enable_moe_block=False,
    )
    m_e2b = Gemma4ForCausalLM(cfg_e2b).to(torch.bfloat16).eval()
    m_e2b_u, m_e2b_f = copy.deepcopy(m_e2b), copy.deepcopy(m_e2b)
    su = quantize_gemma4_26b_experts_w4a16(
        m_e2b_u, group_size=32, quant_attn_shared=True, lm_head_bits=8, fuse_projections=False, fuse_rmsnorm=False
    )
    sf = quantize_gemma4_26b_experts_w4a16(
        m_e2b_f, group_size=32, quant_attn_shared=True, lm_head_bits=8, fuse_projections=True, fuse_rmsnorm=False
    )
    assert sf["total_model_bytes"] == su["total_model_bytes"]
    assert sf["fused_projections"]["fused_qkv_sliding_layers"] == 1
    assert sf["fused_projections"]["fused_qk_global_layers"] == 1
    assert sf["fused_projections"]["fused_gate_up_layers"] == 4
    assert (
        Gemma4CudaGraphDecodeRunner(m_e2b_u, max_seq_len=64).decode_1x1([1, 2, 3, 4, 5, 6], max_new_tokens=5)[
            "generated_ids"
        ]
        == Gemma4CudaGraphDecodeRunner(m_e2b_f, max_seq_len=64).decode_1x1([1, 2, 3, 4, 5, 6], max_new_tokens=5)[
            "generated_ids"
        ]
    )
    from kvhawk.gemma4_26b_engine import patch_gemma4_fused_rmsnorm

    assert patch_gemma4_fused_rmsnorm(m_e2b_f) > 0
    with torch.no_grad():
        inp_e2b = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        assert float((m_e2b_u(inp_e2b).logits.float() - m_e2b_f(inp_e2b).logits.float()).abs().max().item()) < 0.1

    k_long = torch.randn((2, 1100, 32), dtype=torch.bfloat16)
    v_long = torch.randn((2, 1100, 32), dtype=torch.bfloat16)
    q_long = torch.randn((4, 3, 32), dtype=torch.bfloat16)
    pos_long = torch.tensor([0, 1023, 1050], dtype=torch.long)
    out_long = torch.empty((3, 4, 32), dtype=torch.float32)
    _fused_gqa_decode_c1_kernel[(4, 3)](
        q_long, k_long, v_long, pos_long, out_long, 1.0,
        q_long.stride(0), q_long.stride(1), q_long.stride(2),
        k_long.stride(0), k_long.stride(1), k_long.stride(2),
        v_long.stride(0), v_long.stride(1), v_long.stride(2),
        out_long.stride(0), out_long.stride(1), out_long.stride(2),
        N_REP=2, HEAD_DIM=32, SW=16, BLOCK_N=16, num_warps=4, num_stages=1,
    )
    for ci, qp in enumerate(pos_long.tolist()):
        ks = max(0, qp - 15)
        for hq in range(4):
            sc_ref = k_long[hq // 2, ks : qp + 1].float() @ q_long[hq, ci].float()
            ref_v = (torch.softmax(sc_ref, dim=0)[:, None] * v_long[hq // 2, ks : qp + 1].float()).sum(dim=0)
            assert float((out_long[ci, hq] - ref_v).abs().max().item()) < 1e-4
