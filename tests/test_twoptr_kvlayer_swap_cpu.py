#!/usr/bin/env python3
"""CPU verification tests (`TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES=""`) for Two-Pointer Zero-Copy `.kvlayer` Swap Kernel.

Covers:
  1. Exact parity for `D=256, G=4, K!=V` (Gemma 4 E2B geometry) — packed Pool 1 + dense BF16/FP32 Pool 1:
     - `0.0` bit-identical diff vs single-slab Split-K reference with identical split layout
     - `max_abs_diff <= 1e-6` (FP32) vs dense FP32 ground-truth attention & `TTQ.turboquant_attention_triton`
     - Exact BF16 parity (`0.0` diff vs single-slab Split-K BF16 reference)
  2. Exact parity for `D=512, G=8, K==V` single-buffer (Gemma 4 26B-A4B geometry):
     - Verifies single-buffer `v_idx is None` / `v_norm is None` (zero duplicate V buffer)
     - `0.0` bit-identical diff vs single-slab Split-K reference with identical split layout
     - `max_abs_diff <= 1e-6` (FP32) vs dense FP32 ground-truth attention (packed & dense Pool 1)
  3. Mid-session O(1) `swap_pool0_slab(...)` & rollback verification:
     - Pool 1 `data_ptr()` unchanged before/after swap (zero copy, zero invalidation)
     - Host swap latency `< 0.1 ms`
     - Post-swap output matches exact ground truth for `(Pool0_B, Pool1)` (`<= 1e-6`)
     - Rollback `Pool0_B -> Pool0_A` restores exact bit-identical output (`max_diff == 0.0`)
  4. Edge cases: empty Pool 0 (`N_paged == 0`), empty Pool 1 (`N_active == 0`), both empty,
     non-block-aligned lengths with straddling splits, `num_splits=1`, `num_splits > N_total`,
     read-only Pool 0 guard, and `triton_turboquant_attn` thin re-exports.
"""
from __future__ import annotations

import math
import time

import pytest
import torch

import gemma4_turboquant_paging_pt as TQ
import triton_turboquant_attn as TTQ
from kvhawk.triton_twoptr_attn import (
    DenseKVTail,
    PackedKVSlab,
    TwoPointerKVCacheHandle,
    dense_fp32_reference_attention,
    twoptr_decode_attention_triton,
)


def _rand_kv(h_kv: int, seq_len: int, dim: int, seed: int, dtype: torch.dtype = torch.float32, outlier_scale: float = 4.0):
    """Generate Gemma-4-style RMS-normalized K/V with realistic RoPE channel outliers."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = torch.randn((1, h_kv, seq_len, dim), generator=g, dtype=torch.float32)
    v = torch.randn((1, h_kv, seq_len, dim), generator=g, dtype=torch.float32)
    k[:, :, :, 0] *= outlier_scale
    k[:, :, :, 7] *= outlier_scale * 0.6
    # Gemma 4 applies QK-RMSNorm + V-RMSNorm so per-token RMS is O(1)
    k = k / k.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    v = v / v.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    return k.to(dtype), v.to(dtype)


def _concat_packed_slabs(s0: PackedKVSlab, s1: PackedKVSlab, codec: TQ.TurboQuantCodec) -> PackedKVSlab:
    """Reference-only concatenation used SOLELY inside tests to build the single-slab ground truth."""
    k0 = s0.k_pkg_view()
    k1 = s1.k_pkg_view()
    k_cat = {fk: torch.cat([k0[fk], k1[fk]], dim=2).contiguous() for fk in k0}
    if s0.k_eq_v:
        v_cat = None
    else:
        v0 = s0.v_pkg_view()
        v1 = s1.v_pkg_view()
        assert v0 is not None and v1 is not None
        v_cat = {fv: torch.cat([v0[fv], v1[fv]], dim=2).contiguous() for fv in v0}
    return PackedKVSlab.from_packed_dicts(k_cat, v_cat, codec, k_eq_v=s0.k_eq_v, read_only=True)


@pytest.mark.parametrize(
    "head_dim,h_kv,gqa_g,k_eq_v,k_bits,v_bits",
    [
        (256, 2, 4, False, 2, 3),  # Gemma 4 E2B geometry: D=256, G=4, K!=V
        (512, 1, 8, True, 2, 2),   # Gemma 4 26B-A4B geometry: D=512, G=8, K==V single-buffer
        (512, 1, 8, True, 3, 3),   # D=512, G=8, K==V single-buffer (3-bit MSE + 1-bit QJL)
    ],
)
def test_twoptr_packed_exact_parity_d256_and_d512(
    head_dim: int,
    h_kv: int,
    gqa_g: int,
    k_eq_v: bool,
    k_bits: int,
    v_bits: int,
):
    h_q = h_kv * gqa_g
    scale = 1.0 / math.sqrt(head_dim)
    codec = TQ.TurboQuantCodec(dim=head_dim, k_mse_bits=k_bits, v_mse_bits=v_bits, seed=101 + head_dim)

    # Aligned lengths (128 + 64 = 192, 3 splits of 64) guarantee identical tile layout to single-slab Split-K
    n_paged, n_active = 128, 64
    k0, v0 = _rand_kv(h_kv, n_paged, head_dim, seed=10)
    k1, v1 = _rand_kv(h_kv, n_active, head_dim, seed=20)

    pool0 = PackedKVSlab.from_dense(
        k0, None if k_eq_v else v0, codec, k_eq_v=k_eq_v, capacity=160, slab_id="layer_A", read_only=True
    )
    pool1 = PackedKVSlab.from_dense(
        k1, None if k_eq_v else v1, codec, k_eq_v=k_eq_v, capacity=128, slab_id="active_tail", read_only=False
    )
    if k_eq_v:
        assert pool0.v_idx is None and pool0.v_norm is None
        assert pool1.v_idx is None and pool1.v_norm is None

    single_slab = _concat_packed_slabs(pool0, pool1, codec)
    empty_tail = PackedKVSlab.allocate(h_kv, codec, capacity=1, k_eq_v=k_eq_v, read_only=False)

    g_q = torch.Generator(device="cpu").manual_seed(30)
    q_fp32 = torch.randn((1, h_q, 1, head_dim), generator=g_q, dtype=torch.float32)

    out_twoptr = twoptr_decode_attention_triton(
        q_fp32, pool0, pool1, codec, scale=scale, use_bf16_dot=False, num_splits_override=3, block_n=32
    )
    out_single = twoptr_decode_attention_triton(
        q_fp32, single_slab, empty_tail, codec, scale=scale, use_bf16_dot=False, num_splits_override=3, block_n=32
    )
    out_dense_ref = dense_fp32_reference_attention(q_fp32, pool0, pool1, codec, scale=scale)

    diff_single = float((out_twoptr - out_single).abs().max().item())
    diff_dense = float((out_twoptr - out_dense_ref).abs().max().item())
    assert torch.isfinite(out_twoptr).all()
    assert diff_single == 0.0, f"Expected 0.0 diff vs single-slab Split-K, got {diff_single:.3e}"
    assert diff_dense <= 1e-6, f"Expected <=1e-6 vs dense FP32 ref, got {diff_dense:.3e}"

    # Cross-check K!=V against existing TTQ.turboquant_attention_triton single-slab Split-K
    if not k_eq_v:
        out_ttq = TTQ.turboquant_attention_triton(
            q_fp32,
            single_slab.k_pkg_view(),
            single_slab.v_pkg_view(),
            codec,
            scale=scale,
            causal_from_end=False,
            use_bf16_dot=False,
            num_splits_override=3,
            block_n=32,
        )
        diff_ttq = float((out_twoptr - out_ttq).abs().max().item())
        assert diff_ttq <= 1e-6, f"Expected <=1e-6 vs TTQ Split-K, got {diff_ttq:.3e}"

    # BF16 query parity: exact 0.0 diff vs single-slab Split-K BF16 reference
    q_bf16 = q_fp32.to(torch.bfloat16)
    out_twoptr_bf16 = twoptr_decode_attention_triton(
        q_bf16, pool0, pool1, codec, scale=scale, use_bf16_dot=False, num_splits_override=3, block_n=32
    )
    out_single_bf16 = twoptr_decode_attention_triton(
        q_bf16, single_slab, empty_tail, codec, scale=scale, use_bf16_dot=False, num_splits_override=3, block_n=32
    )
    assert out_twoptr_bf16.dtype == torch.bfloat16
    assert float((out_twoptr_bf16.float() - out_single_bf16.float()).abs().max().item()) == 0.0


@pytest.mark.parametrize(
    "head_dim,h_kv,gqa_g,k_eq_v,tail_dtype",
    [
        (256, 2, 4, False, torch.float32),
        (256, 2, 4, False, torch.bfloat16),
        (512, 1, 8, True, torch.float32),
        (512, 1, 8, True, torch.bfloat16),
    ],
)
def test_twoptr_hybrid_dense_pool1_parity(
    head_dim: int,
    h_kv: int,
    gqa_g: int,
    k_eq_v: bool,
    tail_dtype: torch.dtype,
):
    """Verify Packed 3-bit Pool 0 + Mutable Dense BF16/FP32 Pool 1 unified online-softmax parity."""
    h_q = h_kv * gqa_g
    scale = 1.0 / math.sqrt(head_dim)
    codec = TQ.TurboQuantCodec(dim=head_dim, k_mse_bits=2, v_mse_bits=2 if k_eq_v else 3, seed=202 + head_dim)

    k0, v0 = _rand_kv(h_kv, 83, head_dim, seed=41)
    k1, v1 = _rand_kv(h_kv, 47, head_dim, seed=42, dtype=tail_dtype)

    pool0 = PackedKVSlab.from_dense(k0, None if k_eq_v else v0, codec, k_eq_v=k_eq_v, read_only=True)
    pool1 = DenseKVTail.allocate(h_kv, head_dim, capacity=64, dtype=tail_dtype, k_eq_v=k_eq_v)
    pool1.append(k1, None if k_eq_v else v1)

    g_q = torch.Generator(device="cpu").manual_seed(43)
    q = torch.randn((1, h_q, 1, head_dim), generator=g_q, dtype=tail_dtype)

    out_tri = twoptr_decode_attention_triton(
        q, pool0, pool1, codec, scale=scale, use_bf16_dot=False, num_splits_override=4, block_n=32
    )
    out_ref = dense_fp32_reference_attention(q, pool0, pool1, codec, scale=scale)
    diff = float((out_tri.float() - out_ref.float()).abs().max().item())
    assert torch.isfinite(out_tri).all()
    if tail_dtype == torch.float32:
        assert diff <= 1e-6, f"Hybrid FP32 parity failed D={head_dim} k_eq_v={k_eq_v}: diff={diff:.3e}"
    else:
        # Exact BF16 parity: every element within <= 1 BF16 ULP of the FP64 reference
        bf16_eps = float(torch.finfo(torch.bfloat16).eps)
        ulp_bound = torch.clamp(out_ref.float().abs() * bf16_eps, min=1e-4)
        max_excess = float(((out_tri.float() - out_ref.float()).abs() - ulp_bound).max().item())
        assert max_excess <= 0.0, (
            f"Hybrid BF16 parity exceeded 1 ULP D={head_dim} k_eq_v={k_eq_v}: max_diff={diff:.3e}, max_excess={max_excess:.3e}"
        )


@pytest.mark.parametrize(
    "head_dim,h_kv,gqa_g,k_eq_v,dense_pool1",
    [
        (256, 2, 4, False, False),  # Gemma 4 E2B packed Pool 1
        (256, 2, 4, False, True),   # Gemma 4 E2B dense BF16 Pool 1
        (512, 1, 8, True, False),   # Gemma 4 26B-A4B K==V packed Pool 1
        (512, 1, 8, True, True),    # Gemma 4 26B-A4B K==V dense FP32 Pool 1
    ],
)
def test_mid_session_swap_pool0_slab_zero_copy_and_rollback(
    head_dim: int,
    h_kv: int,
    gqa_g: int,
    k_eq_v: bool,
    dense_pool1: bool,
):
    """Verify O(1) Pool 0 swap: Pool 1 `data_ptr()` untouched, exact post-swap parity, bit-exact rollback."""
    h_q = h_kv * gqa_g
    scale = 1.0 / math.sqrt(head_dim)
    codec = TQ.TurboQuantCodec(dim=head_dim, k_mse_bits=2, v_mse_bits=2 if k_eq_v else 3, seed=303 + head_dim)

    k_a, v_a = _rand_kv(h_kv, 77, head_dim, seed=51)
    k_b, v_b = _rand_kv(h_kv, 91, head_dim, seed=52)
    k_t, v_t = _rand_kv(h_kv, 37, head_dim, seed=53)

    slab_a = PackedKVSlab.from_dense(k_a, None if k_eq_v else v_a, codec, k_eq_v=k_eq_v, slab_id="kvlayer_A")
    slab_b = PackedKVSlab.from_dense(k_b, None if k_eq_v else v_b, codec, k_eq_v=k_eq_v, slab_id="kvlayer_B")

    if dense_pool1:
        pool1: PackedKVSlab | DenseKVTail = DenseKVTail.allocate(
            h_kv, head_dim, capacity=64, dtype=torch.float32, k_eq_v=k_eq_v
        )
        pool1.append(k_t, None if k_eq_v else v_t)
    else:
        pool1 = PackedKVSlab.from_dense(
            k_t, None if k_eq_v else v_t, codec, k_eq_v=k_eq_v, capacity=64, slab_id="tail", read_only=False
        )

    handle = TwoPointerKVCacheHandle(pool0=slab_a, pool1=pool1, codec=codec)
    ptrs_pool1_before = handle.pool1_data_ptrs()

    g_q = torch.Generator(device="cpu").manual_seed(54)
    q = torch.randn((1, h_q, 1, head_dim), generator=g_q, dtype=torch.float32)

    # 1. Decode on (Pool0_A, Pool1)
    out_a = handle.decode_attention(q, scale=scale, use_bf16_dot=False, num_splits_override=3, block_n=32)
    ref_a = dense_fp32_reference_attention(q, slab_a, pool1, codec, scale=scale)
    assert float((out_a - ref_a).abs().max().item()) <= 1e-6

    # 2. O(1) swap Pool0_A -> Pool0_B (verify < 0.1 ms host swap + identical Pool 1 data_ptr)
    t0 = time.perf_counter()
    old_slab = handle.swap_pool0_slab(slab_b)
    swap_ms = (time.perf_counter() - t0) * 1000.0
    assert old_slab is slab_a
    assert swap_ms < 0.1, f"Host pointer swap exceeded 0.1 ms: {swap_ms:.4f} ms"
    assert handle.pool1_data_ptrs() == ptrs_pool1_before, "Pool 1 data_ptr() mutated during Pool 0 swap!"

    # 3. Decode on (Pool0_B, Pool1): immediately matches exact ground truth for B (and differs from A)
    out_b = handle.decode_attention(q, scale=scale, use_bf16_dot=False, num_splits_override=3, block_n=32)
    ref_b = dense_fp32_reference_attention(q, slab_b, pool1, codec, scale=scale)
    assert float((out_b - ref_b).abs().max().item()) <= 1e-6
    assert float((out_a - out_b).abs().max().item()) > 1e-3, "Swapped slab B unexpectedly produced same output as A"

    # 4. O(1) Rollback Pool0_B -> Pool0_A: restores EXACT bit-identical output (max_diff == 0.0)
    prev = handle.swap_pool0_slab(old_slab)
    assert prev is slab_b
    assert handle.pool1_data_ptrs() == ptrs_pool1_before
    out_a_rollback = handle.decode_attention(q, scale=scale, use_bf16_dot=False, num_splits_override=3, block_n=32)
    rollback_diff = float((out_a - out_a_rollback).abs().max().item())
    assert rollback_diff == 0.0, f"Rollback not bit-identical: max_diff={rollback_diff:.3e}"


@pytest.mark.parametrize("k_eq_v", [False, True])
@pytest.mark.parametrize("dense_pool1", [False, True])
def test_edge_cases_empty_pools_non_aligned_and_straddling_splits(k_eq_v: bool, dense_pool1: bool):
    """Test N_paged==0, N_active==0, both==0, non-block-aligned straddling splits, and split edge counts."""
    head_dim = 256 if not k_eq_v else 512
    h_kv = 1
    h_q = 4 if not k_eq_v else 8
    scale = 1.0 / math.sqrt(head_dim)
    codec = TQ.TurboQuantCodec(dim=head_dim, k_mse_bits=2, v_mse_bits=2 if k_eq_v else 3, seed=404)

    g_q = torch.Generator(device="cpu").manual_seed(60)
    q = torch.randn((1, h_q, 1, head_dim), generator=g_q, dtype=torch.float32)

    def _make_p1(n: int, seed: int) -> PackedKVSlab | DenseKVTail:
        if dense_pool1:
            tail = DenseKVTail.allocate(h_kv, head_dim, capacity=max(1, n), dtype=torch.float32, k_eq_v=k_eq_v)
            if n > 0:
                kt, vt = _rand_kv(h_kv, n, head_dim, seed=seed)
                tail.append(kt, None if k_eq_v else vt)
            return tail
        if n == 0:
            return PackedKVSlab.allocate(h_kv, codec, capacity=1, k_eq_v=k_eq_v, read_only=False)
        kt, vt = _rand_kv(h_kv, n, head_dim, seed=seed)
        return PackedKVSlab.from_dense(kt, None if k_eq_v else vt, codec, k_eq_v=k_eq_v, read_only=False)

    # Case 1: Empty Pool 0 (N_paged == 0, N_active == 37)
    p0_empty = PackedKVSlab.allocate(h_kv, codec, capacity=1, k_eq_v=k_eq_v, read_only=True)
    p1_nonempty = _make_p1(37, seed=61)
    out1 = twoptr_decode_attention_triton(q, p0_empty, p1_nonempty, codec, scale=scale, use_bf16_dot=False, num_splits_override=2, block_n=32)
    ref1 = dense_fp32_reference_attention(q, p0_empty, p1_nonempty, codec, scale=scale)
    assert float((out1 - ref1).abs().max().item()) <= 1e-6

    # Case 2: Empty Pool 1 (N_paged == 43, N_active == 0)
    k0, v0 = _rand_kv(h_kv, 43, head_dim, seed=62)
    p0_nonempty = PackedKVSlab.from_dense(k0, None if k_eq_v else v0, codec, k_eq_v=k_eq_v, read_only=True)
    p1_empty = _make_p1(0, seed=63)
    out2 = twoptr_decode_attention_triton(q, p0_nonempty, p1_empty, codec, scale=scale, use_bf16_dot=False, num_splits_override=2, block_n=32)
    ref2 = dense_fp32_reference_attention(q, p0_nonempty, p1_empty, codec, scale=scale)
    assert float((out2 - ref2).abs().max().item()) <= 1e-6

    # Case 3: Both empty (N_paged == 0, N_active == 0) -> exact zeros
    out0 = twoptr_decode_attention_triton(q, p0_empty, p1_empty, codec, scale=scale, use_bf16_dot=False)
    assert torch.isfinite(out0).all() and float(out0.abs().max().item()) == 0.0

    # Case 4: Non-block-aligned lengths with straddling splits (num_splits=1, num_splits=3, num_splits=120 > N_total)
    k0_na, v0_na = _rand_kv(h_kv, 53, head_dim, seed=64)
    p0_na = PackedKVSlab.from_dense(k0_na, None if k_eq_v else v0_na, codec, k_eq_v=k_eq_v, read_only=True)
    p1_na = _make_p1(29, seed=65)
    ref_na = dense_fp32_reference_attention(q, p0_na, p1_na, codec, scale=scale)
    for n_sp in (1, 3, 120):
        out_na = twoptr_decode_attention_triton(
            q, p0_na, p1_na, codec, scale=scale, use_bf16_dot=False, num_splits_override=n_sp, block_n=32
        )
        assert torch.isfinite(out_na).all()
        assert float((out_na - ref_na).abs().max().item()) <= 1e-6


def test_readonly_pool0_guard_and_reexports():
    """Verify read-only Pool 0 cannot be mutated and thin re-exports exist on `triton_turboquant_attn`."""
    codec = TQ.TurboQuantCodec(dim=256, k_mse_bits=2, v_mse_bits=3, seed=505)
    k0, v0 = _rand_kv(1, 16, 256, seed=70)
    slab = PackedKVSlab.from_dense(k0, v0, codec, k_eq_v=False, capacity=32, read_only=True)
    with pytest.raises(RuntimeError, match="read-only"):
        slab.append_dense(k0, v0, codec)

    assert TTQ.TwoPointerKVCacheHandle is TwoPointerKVCacheHandle
    assert TTQ.PackedKVSlab is PackedKVSlab
    assert TTQ.DenseKVTail is DenseKVTail
    assert TTQ.twoptr_decode_attention_triton is twoptr_decode_attention_triton


def test_extreme_unnormalized_outlier_stress_d512_keqv():
    """Stress test unnormalized 12x RoPE outlier channels at D=512, G=8, K==V (0.0 single-slab diff, <=1e-6 rel)."""
    head_dim, h_kv, h_q = 512, 1, 8
    scale = 1.0 / math.sqrt(head_dim)
    codec = TQ.TurboQuantCodec(dim=head_dim, k_mse_bits=2, v_mse_bits=2, seed=606)
    g = torch.Generator(device="cpu").manual_seed(77)
    k0 = torch.randn((1, h_kv, 64, head_dim), generator=g)
    k1 = torch.randn((1, h_kv, 32, head_dim), generator=g)
    k0[:, :, :, 0] *= 12.0
    k1[:, :, :, 0] *= 12.0

    p0 = PackedKVSlab.from_dense(k0, None, codec, k_eq_v=True, read_only=True)
    p1 = PackedKVSlab.from_dense(k1, None, codec, k_eq_v=True, read_only=False)
    single = _concat_packed_slabs(p0, p1, codec)
    empty = PackedKVSlab.allocate(h_kv, codec, capacity=1, k_eq_v=True, read_only=False)
    q = torch.randn((1, h_q, 1, head_dim), generator=torch.Generator(device="cpu").manual_seed(78))

    out = twoptr_decode_attention_triton(q, p0, p1, codec, scale=scale, use_bf16_dot=False, num_splits_override=3, block_n=32)
    out_single = twoptr_decode_attention_triton(q, single, empty, codec, scale=scale, use_bf16_dot=False, num_splits_override=3, block_n=32)
    ref = dense_fp32_reference_attention(q, p0, p1, codec, scale=scale)

    assert float((out - out_single).abs().max().item()) == 0.0
    rel_err = float((out - ref).abs().max().item()) / max(1.0, float(ref.abs().max().item()))
    assert rel_err <= 1e-6, f"Relative error on 12x outlier exceeded 1e-6: {rel_err:.3e}"


def test_validation_guards_capacity0_layer_dict_and_multi_head_group():
    """Verify bit-width/shape guards, capacity=0 slabs, from_layer_dict zero-copy, and n_rep > BLOCK_H."""
    codec_23 = TQ.TurboQuantCodec(dim=256, k_mse_bits=2, v_mse_bits=3, seed=707)
    codec_32 = TQ.TurboQuantCodec(dim=256, k_mse_bits=3, v_mse_bits=2, seed=707)
    k0, v0 = _rand_kv(1, 19, 256, seed=81)
    k1, v1 = _rand_kv(1, 13, 256, seed=82)

    p0 = PackedKVSlab.from_dense(k0, v0, codec_23, k_eq_v=False, read_only=True)
    p1 = PackedKVSlab.from_dense(k1, v1, codec_23, k_eq_v=False, read_only=False)
    q = torch.randn((1, 4, 1, 256), generator=torch.Generator(device="cpu").manual_seed(83))

    # 1. Codec bit-width mismatch must raise ValueError (never silently produce garbage)
    with pytest.raises(ValueError, match="k_mse_bits mismatch"):
        twoptr_decode_attention_triton(q, p0, p1, codec_32, scale=1.0 / 16.0, use_bf16_dot=False)
    with pytest.raises(ValueError, match="k_mse_bits mismatch"):
        TwoPointerKVCacheHandle(pool0=p0, pool1=p1, codec=codec_32)

    # 2. Invalid PackedKVSlab dtype / shape guards
    with pytest.raises(ValueError, match="uint8"):
        PackedKVSlab(p0.k_idx.to(torch.int32), p0.k_qjl, p0.k_norm, p0.r_norm, v_idx=p0.v_idx, v_norm=p0.v_norm)
    with pytest.raises(ValueError, match="k_norm"):
        PackedKVSlab(p0.k_idx, p0.k_qjl, p0.k_norm.squeeze(-1), p0.r_norm, v_idx=p0.v_idx, v_norm=p0.v_norm)

    # 3. Zero-copy from_layer_dict matching fused_rope_paging.py keys
    layer_dict = {
        "k_idx": p0.k_idx,
        "k_qjl": p0.k_qjl,
        "k_norm": p0.k_norm,
        "r_norm": p0.r_norm,
        "v_idx": p0.v_idx,
        "v_norm": p0.v_norm,
    }
    wrapped = PackedKVSlab.from_layer_dict(layer_dict, codec_23, k_eq_v=False, slab_id="kvlayer_dict")
    assert wrapped.data_ptrs() == p0.data_ptrs()

    # 4. capacity=0 empty Pool 0 (packed) and capacity=0 empty Pool 1 (dense)
    p0_cap0 = PackedKVSlab.from_dense(torch.empty((1, 1, 0, 256)), torch.empty((1, 1, 0, 256)), codec_23, k_eq_v=False)
    out_c0 = twoptr_decode_attention_triton(q, p0_cap0, p1, codec_23, scale=1.0 / 16.0, use_bf16_dot=False, num_splits_override=2, block_n=32)
    ref_c0 = dense_fp32_reference_attention(q, p0_cap0, p1, codec_23, scale=1.0 / 16.0)
    assert float((out_c0 - ref_c0).abs().max().item()) <= 1e-6

    p1_d0 = DenseKVTail.allocate(1, 256, capacity=0, dtype=torch.float32, k_eq_v=False)
    out_d0 = twoptr_decode_attention_triton(q, p0, p1_d0, codec_23, scale=1.0 / 16.0, use_bf16_dot=False, num_splits_override=2, block_n=32)
    ref_d0 = dense_fp32_reference_attention(q, p0, p1_d0, codec_23, scale=1.0 / 16.0)
    assert float((out_d0 - ref_d0).abs().max().item()) <= 1e-6

    # 5. Multi-head-group decode (n_rep = 20 > BLOCK_H = 16)
    q20 = torch.randn((1, 20, 1, 256), generator=torch.Generator(device="cpu").manual_seed(84))
    out20 = twoptr_decode_attention_triton(q20, p0, p1, codec_23, scale=1.0 / 16.0, use_bf16_dot=False, num_splits_override=2, block_n=32)
    ref20 = dense_fp32_reference_attention(q20, p0, p1, codec_23, scale=1.0 / 16.0)
    assert float((out20 - ref20).abs().max().item()) <= 1e-6
