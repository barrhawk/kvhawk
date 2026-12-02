#!/usr/bin/env python3
"""KVHawk v0.6.1 NVIDIA L4 Kernel Polish & Fixed `Gemma4CudaGraphDecodeRunner` Verification Harness.

Modes:
  - `--dry-run-cpu`: 0.00 CU local CPU + `TRITON_INTERPRET=1` verification of:
      1. Split-K W4A16 GEMV (`M == 1`) & Split-K W4A16 TensorCore Matmul (`M = 5, 20`) parity (< 1e-3)
      2. Split-K W4A16 MoE static-grid GEMV (`M == 1`) & Grouped-Expert (`M >= 4`) parity (< 1e-3)
      3. Zero-extra-VRAM fused `QKV` (sliding `q+k+v` / global `K==V` `q+k`) & shared MLP `gate_up`
      4. Fixed `Gemma4CudaGraphDecodeRunner` (`0`-drift `cuda_graph_adaptive_k_exact_match == True`)
      5. `Gemma4System1Runner` sliced `lm_head` & `0.0` cross-question bleed parity
  - `--live-cuda`: Live Colab `NVIDIA L4 24GB` silicon verification on `google/gemma-4-26B-A4B-it`:
      1. Isolated W4A16 HBM bandwidth microbenchmark (v0.6.0 unfused vs v0.6.1 fused + Split-K)
      2. Fixed `Gemma4CudaGraphDecodeRunner` across `cfg_C_untied`, `cfg_C_tied`, `cfg_B`, `cfg_A`:
         - `cuda_graph_1x1_tok_s` (`>= 45.0` gate, targeting `55–65+ tok/s`)
         - `cuda_graph_adaptive_k_exact_match == True` (`0`-token drift!) & `cuda_graph_adaptive_k_tok_s`
         - `MH32` (`32/32`) with true HF global `V` cache
      3. Pinned `32,768`-token Pool 0 `/v1/judge` on `cfg_C_untied` (inside the SAME shared CUDA graph pool):
         - `1q` (`20` tok) CUDA-Graphed sliced `lm_head` p50 (`<= 70.0 ms` gate)
         - `16q` (`320` tok) CUDA-Graphed sliced `lm_head` total p50 & per-q ms (`< 220 ms` target)
         - Adversarial slot-0 cross-question bleed (`0.0` exact)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from kvhawk.block_speculation import (
    DEFAULT_JUDGE_GRAPH_SHAPES,
    DEFAULT_SPEC_GRAPH_SHAPES,
    ActiveCartridgeSuffixDrafter,
    AdaptiveMoEDraftPolicy,
    SharedCudaGraphPoolManager,
    TwoPointerModelKVCache,
)
from kvhawk.system1_contracts import EngineForwardSpec

EVAL_SCHEMA = "kvhawk.v061.eval_l4_polish/v1"

CONFIG_PRESETS: dict[str, dict[str, Any]] = {
    "cfg_A": {"quant_attn_shared": False, "lm_head_bits": 16, "tied_lm_head": False},
    "cfg_B": {"quant_attn_shared": True, "lm_head_bits": 16, "tied_lm_head": False},
    "cfg_C_untied": {"quant_attn_shared": True, "lm_head_bits": 8, "tied_lm_head": False},
    "cfg_C_tied": {"quant_attn_shared": True, "lm_head_bits": 8, "tied_lm_head": True},
}

GATE_1X1_TOK_S = 45.0
GATE_1Q_P50_MS = 70.0
TARGET_16Q_TOTAL_MS = 220.0
GATE_16Q_LEGACY_MS = 135.0
GATE_MAX_BLEED = 0.0


def _default_output_path() -> Path:
    data_root = os.environ.get("KVHAWK_DATA_ROOT")
    if data_root:
        return Path(data_root) / "v061_l4_polish_eval.json"
    return Path.cwd() / "v061_l4_polish_eval.json"


def run_dry_run_cpu() -> dict[str, Any]:
    """0.00 CU CPU + TRITON_INTERPRET=1 verification of all v0.6.1 kernels and fusion invariants."""
    os.environ["TRITON_INTERPRET"] = "1"
    import torch
    import torch.nn.functional as F
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk.gemma4_26b_engine import (
        Gemma4CudaGraphDecodeRunner,
        Gemma4System1Runner,
        _dequantize_w4a16_sym,
        _quantize_w4a16_sym,
        _triton_sliding_judge_attn,
        _triton_w4a16_matmul,
        _triton_w4a16_moe_proj,
        quantize_gemma4_26b_experts_w4a16,
    )
    from kvhawk.triton_twoptr_attn import PackedKVSlab

    t0 = time.perf_counter()
    torch.manual_seed(2026061)

    max_lin_diff = 0.0
    for (M, N, K, gs) in [
        (1, 32, 128, 32),
        (1, 40, 192, 128),
        (1, 16, 35, 32),
        (5, 32, 192, 64),
        (20, 48, 192, 128),
    ]:
        w = torch.randn(N, K, dtype=torch.float32) * 0.2
        x = torch.randn(M, K, dtype=torch.float32)
        qw, sc = _quantize_w4a16_sym(w, group_size=gs)
        y_ref = F.linear(x, _dequantize_w4a16_sym(qw, sc, K, group_size=gs, dtype=torch.float32))
        for sk in (1, 2, 4):
            y_tri = _triton_w4a16_matmul(x, qw, sc, K, gs, use_bf16_dot=False, split_k=sk)
            max_lin_diff = max(max_lin_diff, float((y_tri - y_ref).abs().max().item()))

    max_moe_diff = 0.0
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
            max_moe_diff = max(max_moe_diff, float((tri_m - ref_m).abs().max().item()))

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
    m_unfused = copy.deepcopy(m_base)
    m_fused = copy.deepcopy(m_base)
    st_u = quantize_gemma4_26b_experts_w4a16(
        m_unfused, group_size=64, quant_attn_shared=True, lm_head_bits=8, fuse_projections=False, fuse_rmsnorm=False
    )
    st_f = quantize_gemma4_26b_experts_w4a16(
        m_fused, group_size=64, quant_attn_shared=True, lm_head_bits=8, fuse_projections=True, fuse_rmsnorm=False
    )

    pool_mgr = SharedCudaGraphPoolManager(
        spec_shapes=DEFAULT_SPEC_GRAPH_SHAPES,
        judge_shapes=DEFAULT_JUDGE_GRAPH_SHAPES,
        enable_cuda_graph=True,
    )
    r_u = Gemma4CudaGraphDecodeRunner(m_unfused, max_seq_len=64)
    r_f = Gemma4CudaGraphDecodeRunner(m_fused, max_seq_len=64, graph_pool_manager=pool_mgr)
    prompt = [5, 11, 23, 42, 77, 19]
    out_u = r_u.decode_1x1(prompt, max_new_tokens=10)
    out_f = r_f.decode_1x1(prompt, max_new_tokens=10)
    drafter = ActiveCartridgeSuffixDrafter(
        min_n=2, max_n=4, max_draft_k=8, kvimage_blocks=[("blk", prompt[-3:] + out_f["generated_ids"])]
    )
    out_spec = r_f.speculative_decode(
        prompt, drafter, max_new_tokens=10, adaptive_policy=AdaptiveMoEDraftPolicy(allowed_ks=(4, 8))
    )

    cd = TQ.TurboQuantCodec(64, k_mse_bits=2, v_mse_bits=2, seed=1003)
    k_p0 = torch.randn((1, 1, 16, 64))
    p0 = PackedKVSlab.from_dense(k_p0, None, cd, k_eq_v=True, read_only=True)
    c_u = TwoPointerModelKVCache(m_unfused, pool0_slabs={3: p0}, codecs={3: cd}, pool1_mode="packed", k_eq_v=True)
    c_f = TwoPointerModelKVCache(m_fused, pool0_slabs={3: p0}, codecs={3: cd}, pool1_mode="packed", k_eq_v=True)
    s_u = Gemma4System1Runner(m_unfused, c_u)
    s_f = Gemma4System1Runner(m_fused, c_f, graph_pool_manager=pool_mgr)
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
    judge_fused_diff = float((j_u["logits"] - j_f["logits"]).abs().max().item())
    judge_bleed = float((j_f["logits"][1] - j_adv["logits"][1]).abs().max().item())

    # Verify fused Triton RMSNorm parity on Gemma4RMSNorm (with_scale=True & False)
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    from kvhawk.gemma4_26b_engine import patch_gemma4_fused_rmsnorm

    max_rms_diff = 0.0
    for (d_rms, ws) in [(256, True), (256, False), (512, True), (2816, True)]:
        rn_ref = Gemma4RMSNorm(d_rms, eps=1e-6, with_scale=ws).to(torch.bfloat16)
        rn_tri = copy.deepcopy(rn_ref)
        assert patch_gemma4_fused_rmsnorm(torch.nn.Sequential(rn_tri)) == 1
        xr = torch.randn((2, 4, d_rms), dtype=torch.bfloat16)
        max_rms_diff = max(max_rms_diff, float((rn_ref(xr).float() - rn_tri(xr).float()).abs().max().item()))

    # Verify zero-cat fused sliding judge FlashAttention parity & 0.0 cross-question bleed
    q_s = torch.randn((1, 4, 22, 32), dtype=torch.float32)
    k1_s = torch.randn((1, 2, 22, 32), dtype=torch.float32)
    v1_s = torch.randn((1, 2, 22, 32), dtype=torch.float32)
    p0k_s = torch.randn((1, 2, 16, 32), dtype=torch.float32)
    p0v_s = torch.randn((1, 2, 16, 32), dtype=torch.float32)
    loc_s = torch.tensor(list(range(12)) + list(range(10)), dtype=torch.int32)
    klo_s = torch.tensor([0] * 12 + [12] * 10, dtype=torch.int32)
    khi_s = torch.arange(1, 23, dtype=torch.int32)
    o_s = _triton_sliding_judge_attn(q_s, p0k_s, p0v_s, k1_s, v1_s, loc_s, klo_s, khi_s, sw=16, scale=1.0, use_bf16_dot=False)
    q_s_adv, k1_s_adv, v1_s_adv = q_s.clone(), k1_s.clone(), v1_s.clone()
    q_s_adv[:, :, :12, :] *= -3.0
    k1_s_adv[:, :, :12, :] *= -3.0
    v1_s_adv[:, :, :12, :] *= -3.0
    o_s_adv = _triton_sliding_judge_attn(
        q_s_adv, p0k_s, p0v_s, k1_s_adv, v1_s_adv, loc_s, klo_s, khi_s, sw=16, scale=1.0, use_bf16_dot=False
    )
    slide_judge_bleed = float((o_s[:, :, 12:, :] - o_s_adv[:, :, 12:, :]).abs().max().item())

    return {
        "schema": EVAL_SCHEMA,
        "mode": "dry_run_cpu",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "splitk_linear_max_abs_diff": round(max_lin_diff, 8),
        "splitk_moe_max_abs_diff": round(max_moe_diff, 8),
        "fused_rmsnorm_max_abs_diff": round(max_rms_diff, 8),
        "fusion_stats": st_f["fused_projections"],
        "zero_extra_vram_exact": bool(st_f["total_model_bytes"] == st_u["total_model_bytes"]),
        "decode_fused_vs_unfused_exact_match": bool(out_u["generated_ids"] == out_f["generated_ids"]),
        "decode_adaptive_k_exact_match": bool(out_spec["generated_ids"] == out_f["generated_ids"]),
        "judge_fused_vs_unfused_max_abs_diff": round(judge_fused_diff, 8),
        "judge_cross_question_bleed": round(judge_bleed, 10),
        "sliding_judge_triton_bleed": round(slide_judge_bleed, 10),
        "all_dry_checks_passed": bool(
            max_lin_diff < 1e-3
            and max_moe_diff < 1e-3
            and max_rms_diff < 1e-3
            and st_f["total_model_bytes"] == st_u["total_model_bytes"]
            and out_u["generated_ids"] == out_f["generated_ids"]
            and out_spec["generated_ids"] == out_f["generated_ids"]
            and judge_fused_diff < 1e-3
            and judge_bleed == 0.0
            and slide_judge_bleed == 0.0
        ),
    }


def _benchmark_w4a16_kernels_live_l4(device: Any) -> dict[str, Any]:
    """Measure isolated W4A16 & sliding judge attention bandwidth on real Gemma-4 26B-A4B shapes (apples-to-apples)."""
    import torch
    import torch.nn.functional as F
    import triton
    from kvhawk.gemma4_26b_engine import (
        _quantize_w4a16_sym,
        _triton_sliding_judge_attn,
        _triton_w4a16_matmul,
        _triton_w4a16_moe_proj,
        _w4a16_moe_grouped_triton_kernel,
        _w4a16_moe_static_grid_gemv_kernel,
        _w4a16_sym_gemv_kernel,
        _w4a16_sym_matmul_kernel,
    )

    def _time_ms(fn, warmup: int = 5, iters: int = 25) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return float(ev0.elapsed_time(ev1)) / float(iters)

    linear_shapes = [
        ("sliding_qkv_fused", 8192, 2816, (4096, 2048, 2048)),
        ("global_qk_fused", 9216, 2816, (8192, 1024)),
        ("sliding_o_proj", 2816, 4096, (2816,)),
        ("global_o_proj", 2816, 8192, (2816,)),
        ("shared_gate_up_fused", 4224, 2816, (2112, 2112)),
        ("shared_down_proj", 2816, 2112, (2816,)),
    ]
    lin_results: dict[str, Any] = {}
    for name, N, K, unfused_splits in linear_shapes:
        w = torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.02
        qw, sc = _quantize_w4a16_sym(w, group_size=128)
        w_bytes = qw.numel() * qw.element_size() + sc.numel() * sc.element_size()
        del w
        qw_parts = qw.split(unfused_splits, dim=0)
        sc_parts = sc.split(unfused_splits, dim=0)

        # M=1 apples-to-apples: v0.6.0 unfused multi-launch FP32->BF16 vs v0.6.1 fused direct-BF16
        x1 = torch.randn((1, K), dtype=torch.bfloat16, device=device)

        def _leg_m1():
            outs = []
            for qwp, scp in zip(qw_parts, sc_parts):
                np = int(qwp.shape[0])
                o = torch.empty((1, np), dtype=torch.float32, device=device)
                _w4a16_sym_gemv_kernel[(triton.cdiv(np, 8),)](
                    x1.view(-1), qwp, scp, o.view(-1),
                    np, K, qwp.stride(0), qwp.stride(1), scp.stride(0), scp.stride(1),
                    GROUP_SIZE=128, BLOCK_N=8, BLOCK_K=128, num_warps=2,
                )
                outs.append(o.to(x1.dtype))
            return outs

        t_leg_m1 = _time_ms(_leg_m1)
        t_v61_m1 = _time_ms(lambda: _triton_w4a16_matmul(x1, qw, sc, K, 128))

        # M=20 (1q) & M=320 (16q) legacy vs v0.6.1 Split-K
        x20 = torch.randn((20, K), dtype=torch.bfloat16, device=device)

        def _leg_m20():
            o = torch.empty((20, N), dtype=torch.float32, device=device)
            grid = (triton.cdiv(20, 16), triton.cdiv(N, 32))
            _w4a16_sym_matmul_kernel[grid](
                x20, qw, sc, o, 20, N, K,
                x20.stride(0), x20.stride(1), qw.stride(0), qw.stride(1),
                sc.stride(0), sc.stride(1), o.stride(0), o.stride(1),
                GROUP_SIZE=128, BLOCK_M=16, BLOCK_N=32, BLOCK_K=64, USE_BF16_DOT=True, num_warps=4,
            )
            return o.to(x20.dtype)

        t_leg_m20 = _time_ms(_leg_m20)
        t_v61_m20 = _time_ms(lambda: _triton_w4a16_matmul(x20, qw, sc, K, 128))

        x320 = torch.randn((320, K), dtype=torch.bfloat16, device=device)

        def _leg_m320():
            o = torch.empty((320, N), dtype=torch.float32, device=device)
            grid = (triton.cdiv(320, 16), triton.cdiv(N, 32))
            _w4a16_sym_matmul_kernel[grid](
                x320, qw, sc, o, 320, N, K,
                x320.stride(0), x320.stride(1), qw.stride(0), qw.stride(1),
                sc.stride(0), sc.stride(1), o.stride(0), o.stride(1),
                GROUP_SIZE=128, BLOCK_M=16, BLOCK_N=32, BLOCK_K=64, USE_BF16_DOT=True, num_warps=4,
            )
            return o.to(x320.dtype)

        t_leg_m320 = _time_ms(_leg_m320)
        t_v61_m320 = _time_ms(lambda: _triton_w4a16_matmul(x320, qw, sc, K, 128))

        lin_results[name] = {
            "weight_mb": round(w_bytes / 1e6, 3),
            "m1_legacy_ms": round(t_leg_m1, 4),
            "m1_v061_ms": round(t_v61_m1, 4),
            "m1_speedup": round(t_leg_m1 / max(t_v61_m1, 1e-6), 2),
            "m1_legacy_gb_s": round((w_bytes / 1e9) / (t_leg_m1 / 1e3), 1),
            "m1_v061_gb_s": round((w_bytes / 1e9) / (t_v61_m1 / 1e3), 1),
            "m20_legacy_ms": round(t_leg_m20, 4),
            "m20_v061_ms": round(t_v61_m20, 4),
            "m20_speedup": round(t_leg_m20 / max(t_v61_m20, 1e-6), 2),
            "m320_legacy_ms": round(t_leg_m320, 4),
            "m320_v061_ms": round(t_v61_m320, 4),
            "m320_speedup": round(t_leg_m320 / max(t_v61_m320, 1e-6), 2),
        }
        del qw, sc, qw_parts, sc_parts, x1, x20, x320

    # MoE shapes (128 experts, top_k=8): gu (1408, 2816) and dn (2816, 704)
    moe_results: dict[str, Any] = {}
    for name, N_m, K_m in [("moe_gu_128e", 1408, 2816), ("moe_dn_128e", 2816, 704)]:
        qw_m = torch.randint(0, 255, (128, N_m, K_m // 2), dtype=torch.uint8, device=device)
        sc_m = torch.ones((128, N_m, (K_m + 127) // 128), dtype=torch.bfloat16, device=device) * 0.01
        per_exp_bytes = (qw_m[0].numel() * qw_m.element_size()) + (sc_m[0].numel() * sc_m.element_size())

        # M=1 (8 active experts) — apples-to-apples allocation + FP32->BF16 cast on legacy
        x1 = torch.randn((1, K_m), dtype=torch.bfloat16, device=device)
        idx1 = torch.arange(8, dtype=torch.long, device=device).unsqueeze(0)

        def _leg_moe_m1():
            o = torch.empty((1, 8, N_m), dtype=torch.float32, device=device)
            grid = (8, triton.cdiv(N_m, 16))
            _w4a16_moe_static_grid_gemv_kernel[grid](
                x1, idx1, qw_m, sc_m, o, N_m, K_m, 8,
                x1.stride(0), 0, x1.stride(1), idx1.stride(0), idx1.stride(1),
                qw_m.stride(0), qw_m.stride(1), qw_m.stride(2),
                sc_m.stride(0), sc_m.stride(1), sc_m.stride(2),
                o.stride(0), o.stride(1), o.stride(2),
                GROUP_SIZE=128, BLOCK_N=16, BLOCK_K=128, num_warps=2,
            )
            return o.to(x1.dtype)

        t_leg_m1 = _time_ms(_leg_moe_m1)
        t_v61_m1 = _time_ms(lambda: _triton_w4a16_moe_proj(x1, idx1, qw_m, sc_m, K_m, 128))

        # M=20 (1q) & M=320 (16q) grouped MoE
        row_res: dict[str, Any] = {
            "active_8e_mb": round((8 * per_exp_bytes) / 1e6, 3),
            "all_128e_mb": round((128 * per_exp_bytes) / 1e6, 3),
            "m1_legacy_ms": round(t_leg_m1, 4),
            "m1_v061_ms": round(t_v61_m1, 4),
            "m1_speedup": round(t_leg_m1 / max(t_v61_m1, 1e-6), 2),
            "m1_legacy_gb_s": round(((8 * per_exp_bytes) / 1e9) / (t_leg_m1 / 1e3), 1),
            "m1_v061_gb_s": round(((8 * per_exp_bytes) / 1e9) / (t_v61_m1 / 1e3), 1),
        }
        for tag, c_tok in [("m20", 20), ("m320", 320)]:
            x_c = torch.randn((c_tok, K_m), dtype=torch.bfloat16, device=device)
            idx_c = torch.randint(0, 128, (c_tok, 8), dtype=torch.long, device=device)
            flat_idx = idx_c.reshape(-1)
            order = torch.argsort(flat_idx).to(torch.int32)
            counts = torch.zeros((128,), dtype=torch.int32, device=device)
            counts.scatter_add_(0, flat_idx.to(torch.long), torch.ones_like(flat_idx, dtype=torch.int32))
            offsets = (torch.cumsum(counts, dim=0) - counts).to(torch.int32)
            gmeta = (order, counts, offsets)

            def _leg_grp():
                o = torch.empty((c_tok, 8, N_m), dtype=torch.float32, device=device)
                grid = (128, triton.cdiv(N_m, 32))
                _w4a16_moe_grouped_triton_kernel[grid](
                    x_c, order, counts, offsets, qw_m, sc_m, o,
                    N_m, K_m, 8, x_c.stride(0), 0, x_c.stride(1),
                    qw_m.stride(0), qw_m.stride(1), qw_m.stride(2),
                    sc_m.stride(0), sc_m.stride(1), sc_m.stride(2),
                    o.stride(0), o.stride(1), o.stride(2),
                    GROUP_SIZE=128, BLOCK_M=16, BLOCK_N=32, BLOCK_K=64, USE_BF16_DOT=True, num_warps=4,
                )
                return o.to(x_c.dtype)

            t_leg = _time_ms(_leg_grp)
            t_v61 = _time_ms(lambda: _triton_w4a16_moe_proj(x_c, idx_c, qw_m, sc_m, K_m, 128, grouped_meta=gmeta))
            row_res[f"{tag}_legacy_ms"] = round(t_leg, 4)
            row_res[f"{tag}_v061_ms"] = round(t_v61, 4)
            row_res[f"{tag}_speedup"] = round(t_leg / max(t_v61, 1e-6), 2)
            del x_c, idx_c, order, counts, offsets
        moe_results[name] = row_res
        del qw_m, sc_m, x1, idx1

    # Sliding judge FlashAttention microbench (exact Gemma-4 26B sliding layer: H_q=16, H_kv=8, D=256, SW=1024)
    slide_results: dict[str, Any] = {}
    p0k = torch.randn((1, 8, 1024, 256), dtype=torch.bfloat16, device=device)
    p0v = torch.randn((1, 8, 1024, 256), dtype=torch.bfloat16, device=device)
    for tag, nq in [("1q_20", 1), ("16q_320", 16)]:
        t_cur = nq * 20
        q_s = torch.randn((1, 16, t_cur, 256), dtype=torch.bfloat16, device=device)
        k1_s = torch.randn((1, 8, t_cur, 256), dtype=torch.bfloat16, device=device)
        v1_s = torch.randn((1, 8, t_cur, 256), dtype=torch.bfloat16, device=device)
        loc_s = torch.tensor([i % 20 for i in range(t_cur)], dtype=torch.int32, device=device)
        klo_s = torch.tensor([(i // 20) * 20 for i in range(t_cur)], dtype=torch.int32, device=device)
        khi_s = torch.arange(1, t_cur + 1, dtype=torch.int32, device=device)
        bid_s = torch.tensor([i // 20 for i in range(t_cur)], dtype=torch.long, device=device)
        qi = torch.arange(t_cur, device=device)[:, None]
        ki = torch.arange(t_cur, device=device)[None, :]
        p1_m = (ki <= qi) & (bid_s[:, None] == bid_s[None, :])
        p0_m = ((1024 + loc_s.long()[:, None]) - torch.arange(1024, device=device)[None, :]) < 1024
        vmask = torch.cat([p0_m, p1_m], dim=1)[None, None, :, :]

        def _leg_slide():
            ka = torch.cat([p0k, k1_s], dim=2)
            va = torch.cat([p0v, v1_s], dim=2)
            return F.scaled_dot_product_attention(q_s, ka, va, attn_mask=vmask, scale=1.0, enable_gqa=True)

        t_leg_s = _time_ms(_leg_slide)
        t_tri_s = _time_ms(
            lambda: _triton_sliding_judge_attn(q_s, p0k, p0v, k1_s, v1_s, loc_s, klo_s, khi_s, sw=1024, scale=1.0)
        )
        slide_results[tag] = {
            "legacy_cat_sdpa_ms": round(t_leg_s, 4),
            "v061_triton_slide_ms": round(t_tri_s, 4),
            "speedup": round(t_leg_s / max(t_tri_s, 1e-6), 2),
            "x25_layers_saved_ms": round(25.0 * (t_leg_s - t_tri_s), 2),
        }
        del q_s, k1_s, v1_s, loc_s, klo_s, khi_s, bid_s, vmask
    del p0k, p0v

    torch.cuda.empty_cache()
    return {"linear_shapes": lin_results, "moe_shapes": moe_results, "sliding_judge_attn": slide_results}


def run_live_cuda(
    model_id_26b: str,
    configs: list[str],
    *,
    max_new_tokens: int = 64,
    pool0_tokens: int = 32768,
    judge_iters: int = 15,
    run_mh32: bool = True,
    run_judge_32k: bool = True,
) -> dict[str, Any]:
    """Live Colab NVIDIA L4 verification of v0.6.1 kernel polish & fixed Gemma4CudaGraphDecodeRunner."""
    import torch
    from transformers import AutoTokenizer
    from kvhawk.gemma4_26b_engine import (
        Gemma4CudaGraphDecodeRunner,
        Gemma4System1Runner,
        assert_gemma4_26b_a4b_geometry,
        load_gemma4_26b_w4a16_streaming,
    )
    from kvhawk.system1_judge import System1JudgeEngine

    # Reuse exact v0.6.0 MH32 + 32K Pool 0 + 1q/16q latency/bleed suites for 100% apples-to-apples comparison
    v060_dir = Path(__file__).resolve().parents[1] / "v060"
    if str(v060_dir) not in sys.path:
        sys.path.insert(0, str(v060_dir))
    from eval_system1_judge_l4 import (
        _build_pinned_pool0_cache,
        _run_live_latency_and_isolation_suite,
    )
    from eval_w4a16_26b_l4 import (
        _CODE_DIFF_CARTRIDGE_BLOCK,
        _eval_mh32_suite_on_model,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("--live-cuda requires a CUDA GPU")

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    total_vram_gib = round(torch.cuda.get_device_properties(device).total_memory / float(1024 ** 3), 3)

    print(f"[v061] GPU={gpu_name} ({total_vram_gib} GiB) | Running W4A16 kernel bandwidth microbenchmark...", flush=True)
    kernel_bench = _benchmark_w4a16_kernels_live_l4(device)
    print(f"[v061] Kernel microbench summary: {json.dumps(kernel_bench, indent=2)}", flush=True)

    tok_26b = AutoTokenizer.from_pretrained(model_id_26b)
    eos_ids_26b = {int(tok_26b.eos_token_id)} if getattr(tok_26b, "eos_token_id", None) is not None else set()
    for special_tok in ("<end_of_turn>", "<turn|>"):
        tid = tok_26b.convert_tokens_to_ids(special_tok) if hasattr(tok_26b, "convert_tokens_to_ids") else None
        if isinstance(tid, int) and tid >= 0:
            eos_ids_26b.add(tid)

    sample_user = (
        "Repeat the following C function verbatim without any explanation:\n\n"
        f"{_CODE_DIFF_CARTRIDGE_BLOCK}\n"
        "Start verbatim from `static void check_preempt_wakeup_fair(`:"
    )
    if hasattr(tok_26b, "apply_chat_template"):
        sample_prompt = tok_26b.apply_chat_template(
            [{"role": "user", "content": sample_user}],
            tokenize=False,
            add_generation_prompt=True,
        ) + "static void check_preempt_wakeup_fair("
        sample_ids = tok_26b.encode(sample_prompt, return_tensors="pt", add_special_tokens=False).to(device)
    else:
        sample_ids = tok_26b.encode(sample_user, return_tensors="pt").to(device)
    cartridge_block_toks = tok_26b.encode(_CODE_DIFF_CARTRIDGE_BLOCK, add_special_tokens=False)
    mh32_suite_path = Path(__file__).resolve().parents[1] / "dynamometer" / "suites" / "phase1_multihop_code_32_suite.json"

    config_reports: dict[str, Any] = {}
    judge_32k_report: dict[str, Any] = {}

    for cname in configs:
        preset = CONFIG_PRESETS[cname]
        print(f"\n[v061] === Evaluating config {cname} ({preset}) ===", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        pool_mgr = SharedCudaGraphPoolManager(
            spec_shapes=DEFAULT_SPEC_GRAPH_SHAPES,
            judge_shapes=DEFAULT_JUDGE_GRAPH_SHAPES,
            enable_cuda_graph=True,
        )

        model, load_stats = load_gemma4_26b_w4a16_streaming(
            model_id_26b,
            group_size=128,
            quant_attn_shared=preset["quant_attn_shared"],
            lm_head_bits=preset["lm_head_bits"],
            tied_lm_head=preset["tied_lm_head"],
            dtype=torch.bfloat16,
            device=device,
            fuse_projections=True,
        )
        assert_gemma4_26b_a4b_geometry(model)
        print(
            f"[v061] {cname}: loaded in {load_stats['load_s']}s | weights={load_stats['total_model_gib']} GiB | "
            f"alloc={load_stats['allocated_vram_gib']} GiB | peak={load_stats['peak_vram_gib']} GiB | "
            f"fused={load_stats.get('fused_projections')}",
            flush=True,
        )

        # 1. Fixed Gemma4CudaGraphDecodeRunner (real global v_cache + Gate A3 near-tie C=1 guard)
        decode_runner = Gemma4CudaGraphDecodeRunner(model, max_seq_len=1024, graph_pool_manager=pool_mgr)
        # Warmup 1x1 graph replay once, then measure 3 consecutive 1x1 decode runs and report median & best
        _ = decode_runner.decode_1x1(sample_ids[0].tolist(), max_new_tokens=max(64, max_new_tokens), eos_ids=eos_ids_26b)
        cg_1x1_runs = [
            decode_runner.decode_1x1(sample_ids[0].tolist(), max_new_tokens=max(64, max_new_tokens), eos_ids=eos_ids_26b)
            for _ in range(3)
        ]
        cg_1x1_out = cg_1x1_runs[0]
        tok_s_samples = [float(r["tok_per_s"]) for r in cg_1x1_runs]
        cg_1x1_p50_tok_s = round(statistics.median(tok_s_samples), 2)

        drafter_cg = ActiveCartridgeSuffixDrafter(
            min_n=3,
            max_n=6,
            max_draft_k=32,
            kvimage_blocks=[("sched_blk", cartridge_block_toks)],
        )
        policy_cg = AdaptiveMoEDraftPolicy(allowed_ks=(4, 8, 16, 32))
        cg_spec_out = decode_runner.speculative_decode(
            sample_ids[0].tolist(),
            drafter_cg,
            max_new_tokens=max(64, max_new_tokens),
            adaptive_policy=policy_cg,
            eos_ids=eos_ids_26b,
        )
        exact_match = bool(cg_spec_out["generated_ids"] == cg_1x1_out["generated_ids"])
        token_drift = int(sum(a != b for a, b in zip(cg_spec_out["generated_ids"], cg_1x1_out["generated_ids"])))
        if len(cg_spec_out["generated_ids"]) != len(cg_1x1_out["generated_ids"]):
            token_drift += abs(len(cg_spec_out["generated_ids"]) - len(cg_1x1_out["generated_ids"]))

        mh32_report: dict[str, Any] = {}
        if run_mh32 and mh32_suite_path.is_file():
            mh32_report = _eval_mh32_suite_on_model(model, tok_26b, decode_runner, mh32_suite_path)

        # 2. On cfg_C_untied: run pinned 32K Pool 0 /v1/judge (1q & 16q + 0.0 bleed) in SAME shared pool_mgr!
        if run_judge_32k and cname == "cfg_C_untied":
            print(f"[v061] {cname}: building pinned {pool0_tokens}-token Pool 0 for /v1/judge 1q/16q...", flush=True)
            # Free dense decode KV cache before building 32K Pool 0 to keep generous VRAM margin on L4
            del decode_runner
            gc.collect()
            torch.cuda.empty_cache()

            tp_cache = _build_pinned_pool0_cache(model, tok_26b, pool0_tokens=pool0_tokens, device=device)
            runner = Gemma4System1Runner(model, tp_cache, graph_pool_manager=pool_mgr)
            live_engine = System1JudgeEngine(
                forward_backend=runner,
                tokenizer=tok_26b,
                quant_mode="w4a16_all",
                lm_head_mode="w8a16_untied",
                use_cuda_graph=True,
                graph_pool=pool_mgr.pool_handle,
                extract_layer_offset=-8,
            )
            lat_iso = _run_live_latency_and_isolation_suite(
                live_engine,
                runner,
                tok_26b,
                pool0_tokens=pool0_tokens,
                quant_mode="w4a16_all",
                lm_head_mode="w8a16_untied",
                n_iters=judge_iters,
            )
            peak_judge_gib = round(torch.cuda.max_memory_allocated(device) / float(1024 ** 3), 3)
            judge_32k_report = {
                "config": cname,
                "pool0_tokens": int(pool0_tokens),
                "peak_vram_gib": peak_judge_gib,
                "graph_pool_stats": pool_mgr.stats(),
                "latency_and_isolation": lat_iso,
                "1q_gate_le_70ms_pass": bool(lat_iso["1q_sliced_p50_ms"] <= GATE_1Q_P50_MS),
                "16q_target_lt_220ms_pass": bool(lat_iso["16q_total_p50_ms"] < TARGET_16Q_TOTAL_MS),
                "16q_legacy_le_135ms_pass": bool(lat_iso["16q_total_p50_ms"] <= GATE_16Q_LEGACY_MS),
                "16q_zero_bleed_pass": bool(
                    lat_iso["16q_max_cross_question_bleed"] == 0.0
                    and lat_iso["16q_adversarial_slot0_logit_bleed"] == 0.0
                ),
            }
            print(
                f"[v061] /v1/judge @ 32K Pool 0: 1q={lat_iso['1q_sliced_p50_ms']}ms "
                f"(eager_full={lat_iso['1q_eager_full_lm_head_p50_ms']}ms, {lat_iso['1q_sliced_speedup_vs_full']}x) | "
                f"16q={lat_iso['16q_total_p50_ms']}ms ({lat_iso['16q_per_q_p50_ms']}ms/q) | "
                f"bleed={lat_iso['16q_max_cross_question_bleed']} / logit={lat_iso['16q_adversarial_slot0_logit_bleed']} | "
                f"solo_vs_batch={lat_iso['16q_solo_vs_batch_bf16_prob_diff']}",
                flush=True,
            )
            del live_engine, runner, tp_cache
        else:
            del decode_runner

        pool_stats = pool_mgr.stats()
        print(
            f"[v061] {cname} SUMMARY: cg_1x1_p50={cg_1x1_p50_tok_s} tok/s (samples={tok_s_samples}) | "
            f"cg_spec={cg_spec_out['tok_per_s']} tok/s | exact_match={exact_match} (drift={token_drift}, "
            f"rechecked_near_ties={cg_spec_out['rechecked_near_ties']}, acc={cg_spec_out['acceptance_rate']}) | "
            f"mh32={mh32_report.get('exact_hits', 'n/a')}/{mh32_report.get('n_queries', 0)}",
            flush=True,
        )

        config_reports[cname] = {
            "load_stats": load_stats,
            "cuda_graph_1x1_tok_s": cg_1x1_p50_tok_s,
            "cuda_graph_1x1_samples_tok_s": tok_s_samples,
            "cuda_graph_1x1_used_graph": bool(cg_1x1_out["used_cuda_graph"]),
            "cuda_graph_1x1_gate_ge_45_pass": bool(cg_1x1_p50_tok_s >= GATE_1X1_TOK_S),
            "cuda_graph_adaptive_k_tok_s": cg_spec_out["tok_per_s"],
            "cuda_graph_adaptive_k_speedup": round(cg_spec_out["tok_per_s"] / max(cg_1x1_p50_tok_s, 1e-6), 3),
            "cuda_graph_adaptive_k_acceptance": cg_spec_out["acceptance_rate"],
            "cuda_graph_adaptive_k_exact_match": exact_match,
            "cuda_graph_adaptive_k_token_drift": token_drift,
            "cuda_graph_adaptive_k_rechecked_near_ties": int(cg_spec_out["rechecked_near_ties"]),
            "mh32_eval": mh32_report,
            "single_pool_stats": pool_stats,
        }

        pool_mgr.reset()
        del model, pool_mgr
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "schema": EVAL_SCHEMA,
        "mode": "live_cuda",
        "gpu_name": gpu_name,
        "total_vram_gib": total_vram_gib,
        "model_id_26b": model_id_26b,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "kernel_bandwidth_bench": kernel_bench,
        "configs": config_reports,
        "judge_32k_pool0": judge_32k_report,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="KVHawk v0.6.1 L4 Kernel Polish & Fixed CUDA-Graph Verification")
    ap.add_argument("--dry-run-cpu", action="store_true", help="Run 0.00 CU CPU + TRITON_INTERPRET=1 validation")
    ap.add_argument("--live-cuda", action="store_true", help="Run live Colab L4 CUDA benchmark")
    ap.add_argument("--model-id-26b", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--configs", default="cfg_C_untied,cfg_C_tied,cfg_B,cfg_A")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--pool0-tokens", type=int, default=32768)
    ap.add_argument("--judge-iters", type=int, default=15)
    ap.add_argument("--skip-mh32", action="store_true")
    ap.add_argument("--skip-judge-32k", action="store_true")
    ap.add_argument("--out", type=Path, default=_default_output_path())
    args = ap.parse_args(argv)

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in CONFIG_PRESETS:
            raise ValueError(f"Unknown config {c!r}; valid: {sorted(CONFIG_PRESETS)}")

    if args.live_cuda and not args.dry_run_cpu:
        report = run_live_cuda(
            args.model_id_26b,
            configs,
            max_new_tokens=args.max_new_tokens,
            pool0_tokens=args.pool0_tokens,
            judge_iters=args.judge_iters,
            run_mh32=not args.skip_mh32,
            run_judge_32k=not args.skip_judge_32k,
        )
    else:
        report = run_dry_run_cpu()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
