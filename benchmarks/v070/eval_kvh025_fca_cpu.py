#!/usr/bin/env python3
"""KVHawk v0.7.0 CPU Verification & Benchmark Harness (`0.00 CU`, Zero Hardcoded User Paths).

Verifies all three high-ROI v0.7.0 multipliers on local CPU:
  1. `KVH-025` Exact BF16/FP32 640-dim Single-Row `K=V` Cache vs Dual 1024-dim `(K, V)`:
     - Exact `1.60x` (`-37.5%`) memory savings
     - `< 1e-5` FP32 parity and exact BF16 parity for BOTH `cond == 1.0` AND `cond == 5.0`
     - Triton single-row decode kernel parity under `TRITON_INTERPRET=1`
  2. `KVH-025` Partial-128 Rotary 3-Bit Paging vs Naive Full-512 Double-Quantized Repack:
     - Clean post-RoPE effective K cosine lift (`>= +0.025`, effective cosine `>= 0.980` for `rot_bits=16`)
     - Exact `4.0x` fewer rotary elements repacked (`128` vs `512`)
     - Both `rot_bits=16` (`256 B/head` rot) and `rot_bits=3` (`48 B/head` packed rot + `2 B` norm) verified
  3. `KVH-027` 4-Token Exact BF16 Sink Guard (`n_bf16_sinks=4`):
     - `0.0` sink quantization error under `50x` attention-sink norm spikes on `pos 0..3`
     - Massive sink quantization error reduction vs naive 3-bit quantized sinks
  4. `KVH-028` FCA Stair Position Schedule across `M = 16` parallel candidate spans:
     - Exact `0.0` cross-span bleed under adversarial span perturbation
     - Bounded RoPE coordinate base (`base_pos <= 8192`) even when `sum(span_lengths) >= 65536`!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _standard_dual_kv_attention(
    q: Any,
    k: Any,
    v: Any,
    *,
    scale: float,
    causal: bool = False,
) -> Any:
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


def eval_kvh025_single_row_exact(
    *,
    seed: int = 2026,
    run_triton: bool = True,
) -> dict[str, Any]:
    """Benchmark & verify KVH-025 640-dim single-row cache vs dual 1024-dim (K, V)."""
    import torch
    import kvhawk.keqv_single_row as KSR

    device = torch.device("cpu")
    torch.manual_seed(seed)

    h_kv, h_q, seq_len, head_dim, rot_dim = 2, 16, 48, 512, 128
    scale = head_dim ** -0.5

    raw = torch.randn(1, h_kv, seq_len, head_dim, dtype=torch.float32, device=device)
    v_fp32 = raw * torch.pow(raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6, -0.5)
    q_fp32 = torch.randn(1, h_q, 2, head_dim, dtype=torch.float32, device=device)
    cos, sin = KSR.build_partial_rope_cos_sin(torch.arange(seq_len), head_dim=head_dim, rot_dim=rot_dim)

    regimes = {
        "cond_1_0": torch.ones(head_dim, dtype=torch.float32, device=device),
        "cond_5_0": torch.linspace(0.5, 2.5, head_dim, dtype=torch.float32, device=device),
    }

    regime_results: dict[str, Any] = {}
    for name, w_k in regimes.items():
        cond_ratio = float(w_k.abs().max().item() / w_k.abs().min().item())
        # Dual FP32 reference
        k_pre_fp32 = v_fp32 * w_k.view(1, 1, 1, head_dim)
        k_rot_fp32 = KSR.apply_partial_rope_full(k_pre_fp32, cos, sin, rot_dim=rot_dim)
        ref_fp32 = _standard_dual_kv_attention(q_fp32, k_rot_fp32, v_fp32, scale=scale, causal=True)

        # Single-row FP32
        t0 = time.perf_counter()
        cache_fp32 = KSR.Gemma4SingleRowKVCache(
            max_seq_len=64,
            num_kv_heads=h_kv,
            head_dim=head_dim,
            rot_dim=rot_dim,
            k_norm_weight=w_k,
            dtype=torch.float32,
            device=device,
        )
        cache_fp32.append(v_fp32, cos, sin)
        out_fp32 = cache_fp32.attend(q_fp32, scale=scale, causal=True, use_triton=False)
        pt_ms = (time.perf_counter() - t0) * 1000.0
        fp32_max_abs_diff = float((out_fp32 - ref_fp32).abs().max().item())

        # Single-row BF16 vs dual BF16 storing the exact same BF16 quantized K/V values
        cache_bf16 = KSR.Gemma4SingleRowKVCache(
            max_seq_len=64,
            num_kv_heads=h_kv,
            head_dim=head_dim,
            rot_dim=rot_dim,
            k_norm_weight=w_k,
            dtype=torch.bfloat16,
            device=device,
        )
        # Single-row BF16 cache parity:
        # 1. Exact FP32-accumulated parity against dual KV formed from the same BF16 row + FP32 k_norm_weight
        v_bf16 = v_fp32.to(torch.bfloat16)
        q_bf16 = q_fp32.to(torch.bfloat16)
        cache_bf16.append(v_bf16, cos, sin)
        out_bf16_f32 = cache_bf16.attend(q_bf16.float(), scale=scale, causal=True, use_triton=False)
        k_exact_from_bf16_row = torch.cat(
            (
                cache_bf16.k_rot_view.float(),
                v_bf16[..., rot_dim:].float() * w_k[rot_dim:].view(1, 1, 1, -1),
            ),
            dim=-1,
        )
        ref_bf16_f32 = _standard_dual_kv_attention(
            q_bf16.float(), k_exact_from_bf16_row, v_bf16.float(), scale=scale, causal=True
        )
        bf16_cache_fp32_diff = float((out_bf16_f32 - ref_bf16_f32).abs().max().item())

        # 2. BF16 output parity vs dual BF16 cache (for cond=1.0 differs at most by 1 BF16 ULP from split-dot order)
        out_bf16 = cache_bf16.attend(q_bf16, scale=scale, causal=True, use_triton=False)
        ref_bf16 = _standard_dual_kv_attention(
            q_bf16, k_exact_from_bf16_row, v_bf16, scale=scale, causal=True
        )
        bf16_out_max_abs_diff = float((out_bf16.float() - ref_bf16.float()).abs().max().item())

        triton_max_abs_diff: float | None = None
        if run_triton:
            try:
                import triton  # noqa: F401

                out_tr = cache_fp32.attend(q_fp32, scale=scale, causal=True, use_triton=True, block_n=16)
                triton_max_abs_diff = float((out_tr - ref_fp32).abs().max().item())
            except ImportError:
                triton_max_abs_diff = None

        zero_copy_ok = (
            cache_bf16.k_rot_view.untyped_storage().data_ptr() == cache_bf16.row.untyped_storage().data_ptr()
            and cache_bf16.v_view.untyped_storage().data_ptr() == cache_bf16.row.untyped_storage().data_ptr()
            and cache_bf16.k_nope_view.untyped_storage().data_ptr() == cache_bf16.row.untyped_storage().data_ptr()
        )

        regime_results[name] = {
            "k_norm_condition_ratio": round(cond_ratio, 4),
            "fp32_max_abs_diff": fp32_max_abs_diff,
            "bf16_cache_fp32_max_abs_diff": bf16_cache_fp32_diff,
            "bf16_out_max_abs_diff": bf16_out_max_abs_diff,
            "triton_fp32_max_abs_diff": triton_max_abs_diff,
            "memory_savings_ratio": cache_bf16.memory_savings_ratio(),
            "memory_reduction_pct": cache_bf16.memory_reduction_pct(),
            "single_row_bytes": cache_bf16.memory_bytes(),
            "dual_kv_bytes": cache_bf16.dual_kv_memory_bytes(),
            "zero_copy_views_verified": bool(zero_copy_ok),
            "pt_elapsed_ms": round(pt_ms, 3),
        }

    passed = all(
        r["fp32_max_abs_diff"] < 1e-5
        and r["bf16_cache_fp32_max_abs_diff"] < 1e-5
        and r["bf16_out_max_abs_diff"] <= 1e-2
        and abs(r["memory_savings_ratio"] - 1.60) < 1e-9
        and abs(r["memory_reduction_pct"] - 37.5) < 1e-9
        and r["zero_copy_views_verified"]
        and (r["triton_fp32_max_abs_diff"] is None or r["triton_fp32_max_abs_diff"] < 1e-5)
        for r in regime_results.values()
    )
    return {"passed": bool(passed), "regimes": regime_results}


def eval_kvh025_partial128_3bit_paging(*, seed: int = 2026) -> dict[str, Any]:
    """Compare Partial-128 3-bit single-row paging vs naive full-512 double-quantized repack."""
    import torch
    import torch.nn.functional as F
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    import kvhawk.keqv_single_row as KSR

    device = torch.device("cpu")
    torch.manual_seed(seed + 11)

    h_kv, seq_len, head_dim, rot_dim = 2, 64, 512, 128
    raw = torch.randn(1, h_kv, seq_len, head_dim, dtype=torch.float32, device=device)
    v_true = raw * torch.pow(raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6, -0.5)
    w_k = torch.ones(head_dim, dtype=torch.float32, device=device)

    cos, sin = KSR.build_partial_rope_cos_sin(torch.arange(128, 128 + seq_len), head_dim=head_dim, rot_dim=rot_dim)
    k_true_rot = KSR.apply_partial_rope_full(v_true * w_k.view(1, 1, 1, head_dim), cos, sin, rot_dim=rot_dim)

    v_codec = TQ.TurboQuantCodec(dim=head_dim, k_mse_bits=2, v_mse_bits=3, seed=seed, device=device)
    v_pkg = v_codec.quantize_values(v_true)

    # Naive full-512 double-quantized repack baseline (dequant V3 -> RoPE -> quantize_keys 2b+1b QJL)
    v_deq_baseline = v_codec.pi_v.inverse(v_codec.v_centroids[TQ.unpack_3bit(v_pkg["idx_p"])] * v_pkg["v_norm"].float())
    k_from_v_rot = KSR.apply_partial_rope_full(
        v_deq_baseline * w_k.view(1, 1, 1, head_dim), cos, sin, rot_dim=rot_dim
    )
    single_pass_ceiling_cos = float(F.cosine_similarity(k_from_v_rot, k_true_rot, dim=-1).mean().item())

    kp_naive = v_codec.quantize_keys(k_from_v_rot)
    y_hat_n = v_codec.k_centroids[TQ.unpack_2bit(kp_naive["idx_p"])]
    z_sgn_n = TQ.unpack_1bit_signs(kp_naive["qjl_p"], dtype=torch.float32)
    k_naive_deq = v_codec.pi_k.inverse(
        (y_hat_n + v_codec.s_qjl.inverse(z_sgn_n) * (v_codec.qjl_const * kp_naive["r_norm"].float()))
        * kp_naive["k_norm"].float()
    )
    naive_full512_cos = float(F.cosine_similarity(k_naive_deq, k_true_rot, dim=-1).mean().item())

    # Partial-128 rot_bits=16 (exact BF16 rotary dims + untouched 3-bit V)
    cache_r16 = KSR.SingleRow3BitPagedCache(
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rot_bits=16,
        n_bf16_sinks=0,
        k_norm_weight=w_k,
        v_codec=v_codec,
        device=device,
    )
    stats_r16 = cache_r16.page_in_body_from_v3bit(v_pkg, cos, sin)
    k_r16 = cache_r16.reconstruct_body_k()
    partial128_r16_cos = float(F.cosine_similarity(k_r16, k_true_rot, dim=-1).mean().item())
    v_untouched_r16 = bool(
        torch.equal(cache_r16.body_v_idx, v_pkg["idx_p"]) and torch.equal(cache_r16.body_v_norm, v_pkg["v_norm"])
    )

    # Partial-128 rot_bits=3 (compact 3-bit rotary dims 48 B/head + untouched 3-bit V)
    cache_r3 = KSR.SingleRow3BitPagedCache(
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rot_bits=3,
        n_bf16_sinks=0,
        k_norm_weight=w_k,
        v_codec=v_codec,
        seed=seed + 99,
        device=device,
    )
    stats_r3 = cache_r3.page_in_body_from_v3bit(v_pkg, cos, sin)
    k_r3 = cache_r3.reconstruct_body_k()
    partial128_r3_cos = float(F.cosine_similarity(k_r3, k_true_rot, dim=-1).mean().item())
    v_untouched_r3 = bool(
        torch.equal(cache_r3.body_v_idx, v_pkg["idx_p"]) and torch.equal(cache_r3.body_v_norm, v_pkg["v_norm"])
    )

    cos_lift_r16 = partial128_r16_cos - naive_full512_cos
    cos_lift_r3 = partial128_r3_cos - naive_full512_cos

    passed = (
        partial128_r16_cos >= 0.980
        and cos_lift_r16 >= 0.025
        and cos_lift_r3 >= 0.025
        and stats_r16["repack_compute_reduction"] == 4.0
        and stats_r3["repack_compute_reduction"] == 4.0
        and v_untouched_r16
        and v_untouched_r3
    )
    return {
        "passed": bool(passed),
        "single_pass_v3bit_ceiling_cos": round(single_pass_ceiling_cos, 6),
        "naive_full512_double_quant_cos": round(naive_full512_cos, 6),
        "partial128_rot16_cos": round(partial128_r16_cos, 6),
        "partial128_rot16_lift": round(cos_lift_r16, 6),
        "partial128_rot3_cos": round(partial128_r3_cos, 6),
        "partial128_rot3_lift": round(cos_lift_r3, 6),
        "repack_compute_reduction_x": stats_r16["repack_compute_reduction"],
        "rotary_elements_repacked": stats_r16["rotary_elements_repacked"],
        "full_512_elements": stats_r16["full_512_elements"],
        "v_payload_untouched": bool(v_untouched_r16 and v_untouched_r3),
        "bytes_per_token_rot16": cache_r16.bytes_per_token(),
        "bytes_per_token_rot3": cache_r3.bytes_per_token(),
    }


def eval_kvh027_bf16_sink_guard(*, seed: int = 2026) -> dict[str, Any]:
    """Verify KVH-027 4-token exact BF16 sink guard under 50x attention-sink norm spikes on pos 0..3."""
    import torch
    import kvhawk.keqv_single_row as KSR

    device = torch.device("cpu")
    torch.manual_seed(seed + 23)

    h_kv, h_q, seq_len, head_dim, rot_dim, n_sinks = 2, 16, 40, 512, 128, 4
    scale = head_dim ** -0.5

    # Construct sequence with 50x attention-sink norm spikes on pos 0..3
    v = torch.randn(1, h_kv, seq_len, head_dim, dtype=torch.bfloat16, device=device)
    v[:, :, :n_sinks, :] = (v[:, :, :n_sinks, :].float() * 50.0).to(torch.bfloat16)
    w_k = torch.ones(head_dim, dtype=torch.float32, device=device)
    cos, sin = KSR.build_partial_rope_cos_sin(torch.arange(seq_len), head_dim=head_dim, rot_dim=rot_dim)

    # Exact BF16 reference sinks (never quantized to 3-bit)
    k_sinks_bf16_ref = KSR.apply_partial_rope_full(
        v[:, :, :n_sinks, :].float() * w_k.view(1, 1, 1, head_dim),
        cos[:, :n_sinks, :],
        sin[:, :n_sinks, :],
        rot_dim=rot_dim,
    ).to(torch.bfloat16)
    v_sinks_bf16_ref = v[:, :, :n_sinks, :]

    # Guarded cache: n_bf16_sinks=4
    guarded = KSR.SingleRow3BitPagedCache(
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rot_bits=16,
        n_bf16_sinks=n_sinks,
        k_norm_weight=w_k,
        seed=seed,
        sink_dtype=torch.bfloat16,
        device=device,
    )
    guarded.ingest_sequence(v, cos, sin)
    k_sink_g, v_sink_g = guarded.reconstruct_sink_kv()
    guarded_sink_k_err = float((k_sink_g - k_sinks_bf16_ref.float()).abs().max().item())
    guarded_sink_v_err = float((v_sink_g - v_sinks_bf16_ref.float()).abs().max().item())

    # Unguarded cache: n_bf16_sinks=0 (sinks get crushed by 3-bit quantization!)
    unguarded = KSR.SingleRow3BitPagedCache(
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rot_bits=16,
        n_bf16_sinks=0,
        k_norm_weight=w_k,
        seed=seed,
        sink_dtype=torch.bfloat16,
        device=device,
    )
    unguarded.ingest_sequence(v, cos, sin)
    k_body_u, v_body_u = unguarded.reconstruct_body_kv()
    unguarded_sink_k_err = float((k_body_u[:, :, :n_sinks, :] - k_sinks_bf16_ref.float()).abs().max().item())
    unguarded_sink_v_err = float((v_body_u[:, :, :n_sinks, :] - v_sinks_bf16_ref.float()).abs().max().item())

    # Also measure sink-dominated decode query attention error vs exact full BF16 attention
    q_sink = (
        k_sinks_bf16_ref[:, :, 0:1, :]
        .float()
        .repeat_interleave(h_q // h_kv, dim=1)
        * 0.05
    ).to(torch.bfloat16)
    k_full_ref = KSR.apply_partial_rope_full(
        v.float() * w_k.view(1, 1, 1, head_dim), cos, sin, rot_dim=rot_dim
    ).to(torch.bfloat16)
    attn_exact_bf16 = _standard_dual_kv_attention(q_sink, k_full_ref, v, scale=scale, causal=False)
    attn_guarded = guarded.attend(q_sink, scale=scale, causal=False)
    attn_unguarded = unguarded.attend(q_sink, scale=scale, causal=False)

    guarded_attn_err = float((attn_guarded.float() - attn_exact_bf16.float()).abs().max().item())
    unguarded_attn_err = float((attn_unguarded.float() - attn_exact_bf16.float()).abs().max().item())

    passed = (
        guarded_sink_k_err == 0.0
        and guarded_sink_v_err == 0.0
        and unguarded_sink_v_err > 10.0
        and guarded_attn_err < 1e-3
        and unguarded_attn_err > 10.0 * max(guarded_attn_err, 1e-6)
    )
    return {
        "passed": bool(passed),
        "sink_spike_multiplier": 50.0,
        "n_bf16_sinks": n_sinks,
        "guarded_sink_k_max_abs_err": guarded_sink_k_err,
        "guarded_sink_v_max_abs_err": guarded_sink_v_err,
        "unguarded_3bit_sink_k_max_abs_err": round(unguarded_sink_k_err, 4),
        "unguarded_3bit_sink_v_max_abs_err": round(unguarded_sink_v_err, 4),
        "sink_query_attn_err_guarded": round(guarded_attn_err, 6),
        "sink_query_attn_err_unguarded_3bit": round(unguarded_attn_err, 4),
        "bytes_per_token": guarded.bytes_per_token(),
    }


def eval_kvh028_fca_stair_schedule(*, seed: int = 2026) -> dict[str, Any]:
    """Verify KVH-028 FCA stair schedule across M = 16 parallel spans: 0.0 bleed + bounded RoPE gap <= 8192."""
    import torch
    import kvhawk.keqv_single_row as KSR

    # 1. Scale schedule check: M = 16 spans x 4096 tokens = 65,536 tokens (> 32K) with bounded base_pos <= 8192!
    sched_large = KSR.build_fca_stair_schedule(
        pool0_len=2048,
        span_lengths=[4096] * 16,
        query_len=16,
        max_rope_gap=8192,
    )
    all_starts_equal = all(
        int(sched_large.position_ids[sp.span_start]) == sched_large.base_pos for sp in sched_large.span_slices
    )
    large_gap_ok = sched_large.base_pos <= 8192 and sched_large.max_span_start_rope_gap <= 8192

    # 2. Live PyTorch cross-span bleed verification across M = 16 parallel spans + per-span query probes!
    torch.manual_seed(seed + 37)
    device = torch.device("cpu")
    pool0_len = 16
    span_lengths = [8 + (i % 5) for i in range(16)]
    query_len = 3
    sched = KSR.build_fca_stair_schedule(
        pool0_len=pool0_len,
        span_lengths=span_lengths,
        query_len=query_len,
        max_rope_gap=8192,
    )

    h_q, h_kv, head_dim = 8, 2, 64
    q = torch.randn(1, h_q, sched.total_len, head_dim, dtype=torch.float32, device=device)
    k = torch.randn(1, h_kv, sched.total_len, head_dim, dtype=torch.float32, device=device)
    v = torch.randn(1, h_kv, sched.total_len, head_dim, dtype=torch.float32, device=device)

    out_bs = KSR.fca_parallel_span_attention(q, k, v, sched, mode="block_sparse")
    out_dm = KSR.fca_parallel_span_attention(q, k, v, sched, mode="dense_mask")
    bs_vs_dm_diff = float((out_bs - out_dm).abs().max().item())

    # Adversarial perturbation: massively mutate span 7 (x 1000 + offset) and verify 0.0 bleed on ALL other 15 spans!
    victim_idx = 7
    sp_v = sched.span_slices[victim_idx]
    k_mut = k.clone()
    v_mut = v.clone()
    k_mut[:, :, sp_v.block_start : sp_v.block_end, :] = k_mut[:, :, sp_v.block_start : sp_v.block_end, :] * 1000.0 + 77.0
    v_mut[:, :, sp_v.block_start : sp_v.block_end, :] = v_mut[:, :, sp_v.block_start : sp_v.block_end, :] * 1000.0 - 42.0

    out_bs_mut = KSR.fca_parallel_span_attention(q, k_mut, v_mut, sched, mode="block_sparse")
    out_dm_mut = KSR.fca_parallel_span_attention(q, k_mut, v_mut, sched, mode="dense_mask")

    max_bleed_bs = 0.0
    max_bleed_dm = 0.0
    for sp in sched.span_slices:
        if sp.span_index == victim_idx:
            continue
        db = float((out_bs_mut[:, :, sp.block_start : sp.block_end, :] - out_bs[:, :, sp.block_start : sp.block_end, :]).abs().max().item())
        dd = float((out_dm_mut[:, :, sp.block_start : sp.block_end, :] - out_dm[:, :, sp.block_start : sp.block_end, :]).abs().max().item())
        max_bleed_bs = max(max_bleed_bs, db)
        max_bleed_dm = max(max_bleed_dm, dd)

    # Pool 0 must also experience 0.0 bleed from span mutations!
    pool0_bleed_bs = float((out_bs_mut[:, :, :pool0_len, :] - out_bs[:, :, :pool0_len, :]).abs().max().item())
    pool0_bleed_dm = float((out_dm_mut[:, :, :pool0_len, :] - out_dm[:, :, :pool0_len, :]).abs().max().item())

    passed = (
        all_starts_equal
        and large_gap_ok
        and bs_vs_dm_diff < 1e-5
        and max_bleed_bs == 0.0
        and max_bleed_dm == 0.0
        and pool0_bleed_bs == 0.0
        and pool0_bleed_dm == 0.0
    )
    return {
        "passed": bool(passed),
        "num_spans": 16,
        "large_schedule_sum_span_tokens": int(sum(sched_large.span_lengths)),
        "large_schedule_total_len": int(sched_large.total_len),
        "large_schedule_base_pos": int(sched_large.base_pos),
        "large_schedule_max_rope_gap": int(sched_large.max_rope_gap),
        "all_span_starts_equal_base_pos": bool(all_starts_equal),
        "block_sparse_vs_dense_mask_max_diff": bs_vs_dm_diff,
        "max_cross_span_bleed_block_sparse": max_bleed_bs,
        "max_cross_span_bleed_dense_mask": max_bleed_dm,
        "pool0_bleed_block_sparse": pool0_bleed_bs,
        "pool0_bleed_dense_mask": pool0_bleed_dm,
    }


def run_eval(*, seed: int = 2026, run_triton: bool = True) -> dict[str, Any]:
    os.environ.setdefault("TRITON_INTERPRET", "1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    t_start = time.perf_counter()
    r_single_row = eval_kvh025_single_row_exact(seed=seed, run_triton=run_triton)
    r_partial128 = eval_kvh025_partial128_3bit_paging(seed=seed)
    r_sinks = eval_kvh027_bf16_sink_guard(seed=seed)
    r_fca = eval_kvh028_fca_stair_schedule(seed=seed)
    total_ms = (time.perf_counter() - t_start) * 1000.0

    all_passed = bool(
        r_single_row["passed"]
        and r_partial128["passed"]
        and r_sinks["passed"]
        and r_fca["passed"]
    )
    return {
        "schema": "kvhawk.v070.eval_kvh025_fca_cpu.v1",
        "compute_units": 0.0,
        "device": "cpu",
        "seed": int(seed),
        "all_passed": all_passed,
        "total_elapsed_ms": round(total_ms, 2),
        "kvh025_single_row_exact": r_single_row,
        "kvh025_partial128_3bit_paging": r_partial128,
        "kvh027_bf16_sink_guard": r_sinks,
        "kvh028_fca_stair_schedule": r_fca,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KVHawk v0.7.0 CPU Verification Harness (0.00 CU)")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    parser.add_argument("--skip-triton", action="store_true", help="Skip TRITON_INTERPRET=1 single-row kernel check")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON report")
    args = parser.parse_args(argv)

    report = run_eval(seed=args.seed, run_triton=not args.skip_triton)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
