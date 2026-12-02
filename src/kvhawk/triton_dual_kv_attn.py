"""Rung 4: Fused Split-K Triton 3-Bit Dual-KV (`K != V`) Decode Kernel with
On-the-Fly SRAM Dequant & Zero-Byte `k_proj.bias` Restore.

Eliminates full-BF16 `DynamicCache` materialization for standard GQA/RoPE
transformers (`Qwen2.5-Coder`, `Llama-3`, `Mistral`, `Qwen3`) by keeping packed
3-bit Lloyd-Max `K_idx/K_norm` and `V_idx/V_norm` resident in GPU VRAM:
  - Exact 5.12x active KV VRAM compression (`50 B/vec` vs `256 B/vec` BF16 at `D=128`;
    `11,200 B/tok` vs `57,344 B/tok` on Qwen2.5-Coder-7B).
  - On-the-fly SRAM register 3-bit unpacking + branchless 8-centroid Lloyd-Max lookup
    directly in rotated FWHT space (zero HBM BF16 K/V materialization).
  - Exact Zero-Byte `k_proj.bias` Restore inside Triton SRAM registers via the
    algebraic RoPE identity:
        q^T R(t) b_K = <A(q), cos(t * w)> + <B(q), sin(t * w)>
    where A(q) = q1*b1 + q2*b2 and B(q) = q2*b1 - q1*b2 are precomputed once per
    decode step, and cos/sin are synthesized on the fly in registers (0 KV bytes!).
  - Exact Zero-Byte `v_proj.bias` Restore via `sum_t p_t (V_nobias + b_V) = O_nobias + b_V`,
    added once after inverse FWHT (0 inner-loop ops, 0 KV bytes!).
  - Two-pool online-softmax merge (`merge_two_pool_lse`) combining the packed 3-bit
    prefix pool with a small exact BF16 live tail pool (header sinks + tail + decode).

Zero-PyTorch default:
    Importing `kvhawk.triton_dual_kv_attn` imports ZERO `torch`, `triton`, or
    `transformers` at module level. All GPU/Triton code is imported and compiled
    lazily on first GPU/interpreter call.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from .dual_kv_paging import (
    DEFAULT_BASE_SEED,
    DualKV3BitCodec,
    DualKVGeometry,
)


# ---------------------------------------------------------------------------
# 1. Pure-Python Active VRAM Byte Accounting (Zero-PyTorch)
# ---------------------------------------------------------------------------
def compute_dual_kv_active_bytes(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    paged_3bit_tokens: int,
    bf16_live_tokens: int = 0,
) -> dict[str, Any]:
    """Exact active KV VRAM byte accounting for 3-bit Dual-KV + BF16 live tail."""
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0 or head_dim < 8:
        raise ValueError(f"head_dim must be power of 2 >= 8, got {head_dim}")
    packed_cols = (head_dim // 8) * 3
    bytes_per_vec_3bit = packed_cols + 2  # packed 3-bit uint8 + fp16 L2 norm
    bytes_per_tok_3bit = 2 * num_layers * num_kv_heads * bytes_per_vec_3bit
    bytes_per_tok_bf16 = 2 * num_layers * num_kv_heads * head_dim * 2

    paged_bytes = int(paged_3bit_tokens) * bytes_per_tok_3bit
    live_bytes = int(bf16_live_tokens) * bytes_per_tok_bf16
    total_active_bytes = paged_bytes + live_bytes
    total_tokens = int(paged_3bit_tokens) + int(bf16_live_tokens)
    equiv_bf16_bytes = total_tokens * bytes_per_tok_bf16

    paged_bf16_equiv = int(paged_3bit_tokens) * bytes_per_tok_bf16
    paged_ratio = (paged_bf16_equiv / float(paged_bytes)) if paged_bytes > 0 else 0.0
    total_ratio = (equiv_bf16_bytes / float(total_active_bytes)) if total_active_bytes > 0 else 0.0

    return {
        "num_layers": int(num_layers),
        "num_kv_heads": int(num_kv_heads),
        "head_dim": int(head_dim),
        "bytes_per_token_3bit": int(bytes_per_tok_3bit),
        "bytes_per_token_bf16": int(bytes_per_tok_bf16),
        "paged_3bit_tokens": int(paged_3bit_tokens),
        "bf16_live_tokens": int(bf16_live_tokens),
        "total_tokens": int(total_tokens),
        "paged_3bit_bytes": int(paged_bytes),
        "bf16_live_bytes": int(live_bytes),
        "total_active_bytes": int(total_active_bytes),
        "equivalent_bf16_bytes": int(equiv_bf16_bytes),
        "paged_3bit_mib": round(paged_bytes / (2**20), 4),
        "bf16_live_mib": round(live_bytes / (2**20), 4),
        "total_active_mib": round(total_active_bytes / (2**20), 4),
        "equivalent_bf16_mib": round(equiv_bf16_bytes / (2**20), 4),
        "paged_compression_ratio": round(paged_ratio, 6),
        "total_compression_ratio": round(total_ratio, 6),
    }


# ---------------------------------------------------------------------------
# 2. Lazy Triton Kernel Registry (Zero-PyTorch at module import time)
# ---------------------------------------------------------------------------
_TRITON_KERNELS: dict[str, Any] = {}
_SPLITK_SCRATCH: dict[tuple[int, int, int, int, str], tuple[Any, Any, Any]] = {}
_SPLITK_U32_SCRATCH: dict[tuple[int, int, int, int, int, str], tuple[Any, ...]] = {}
_SPLITK_BROADCAST_SCRATCH: dict[tuple[int, int, int, int, int, str], tuple[Any, ...]] = {}


def _get_triton_kernels() -> dict[str, Any]:
    """Lazily import `triton` and compile the Split-K Dual-KV 3-bit decode kernel."""
    if _TRITON_KERNELS:
        return _TRITON_KERNELS

    import triton
    import triton.language as tl

    g = globals()
    g["tl"] = tl

    @triton.jit
    def _dual_kv_lut3(idx, c0, c1, c2, c3, c4, c5, c6, c7):
        v01 = tl.where(idx == 0, c0, c1)
        v23 = tl.where(idx == 2, c2, c3)
        v45 = tl.where(idx == 4, c4, c5)
        v67 = tl.where(idx == 6, c6, c7)
        v03 = tl.where(idx < 2, v01, v23)
        v47 = tl.where(idx < 6, v45, v67)
        return tl.where(idx < 4, v03, v47)

    @triton.jit
    def _dual_kv_dot_acc(a, b, acc, USE_BF16_DOT: tl.constexpr):
        if USE_BF16_DOT:
            return tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        return tl.dot(a, b, acc=acc, input_precision="ieee", out_dtype=tl.float32)

    @triton.jit
    def _dual_kv_v_lane_accum3(
        p_v_mm,
        acc,
        alpha,
        packed_v,
        lane_idx: tl.constexpr,
        vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
        USE_BF16_DOT: tl.constexpr,
    ):
        vals = _dual_kv_lut3((packed_v >> (lane_idx * 3)) & 7, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
        v_mm = vals.to(tl.bfloat16) if USE_BF16_DOT else vals
        return _dual_kv_dot_acc(p_v_mm, v_mm, acc * alpha[:, None], USE_BF16_DOT)

    g["_dual_kv_lut3"] = _dual_kv_lut3
    g["_dual_kv_dot_acc"] = _dual_kv_dot_acc
    g["_dual_kv_v_lane_accum3"] = _dual_kv_v_lane_accum3

    @triton.jit(
        do_not_specialize=(
            "K_len",
            "pos_offset",
            "split_size",
            "num_splits",
            "stride_ki_h",
            "stride_ki_t",
            "stride_kn_h",
            "stride_kn_t",
            "stride_vi_h",
            "stride_vi_t",
            "stride_vn_h",
            "stride_vn_t",
            "stride_pm_hkv",
            "stride_pm_rep",
            "stride_pa_hkv",
            "stride_pa_rep",
            "stride_pa_sp",
            "stride_pa_lane",
        )
    )
    def _dual_kv_decode_splitk_pure3b_kernel(
        qr_planes_ptr,
        qb_cos_ptr,
        qb_sin_ptr,
        inv_freq_ptr,
        k_idx_ptr,
        k_norm_ptr,
        v_idx_ptr,
        v_norm_ptr,
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        K_len,
        pos_offset,
        split_size,
        n_rep,
        num_hg,
        num_splits,
        scale,
        stride_qr_hkv,
        stride_qr_rep,
        stride_qr_lane,
        stride_qb_hkv,
        stride_qb_rep,
        stride_ki_h,
        stride_ki_t,
        stride_kn_h,
        stride_kn_t,
        stride_vi_h,
        stride_vi_t,
        stride_vn_h,
        stride_vn_t,
        stride_pm_hkv,
        stride_pm_rep,
        stride_pa_hkv,
        stride_pa_rep,
        stride_pa_sp,
        stride_pa_lane,
        kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7,
        vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        G_K: tl.constexpr,
        G_K_PAD: tl.constexpr,
        G_V: tl.constexpr,
        G_V_PAD: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        HAS_K_BIAS: tl.constexpr,
    ):
        """Fused Split-K 3-bit Lloyd-Max Dual-KV (`K != V`) decode kernel with
        on-the-fly SRAM dequantization and zero-byte RoPE `k_proj.bias` restore.
        """
        pid_hg = tl.program_id(0)
        split_id = tl.program_id(1)
        h_kv = pid_hg // num_hg
        hg = pid_hg % num_hg

        h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < n_rep

        split_start = split_id * split_size
        split_end = tl.minimum(K_len, split_start + split_size)

        ki_base = h_kv.to(tl.int64) * stride_ki_h
        kn_base = h_kv.to(tl.int64) * stride_kn_h
        vi_base = h_kv.to(tl.int64) * stride_vi_h
        vn_base = h_kv.to(tl.int64) * stride_vn_h
        qr_base = h_kv.to(tl.int64) * stride_qr_hkv + h_offs[:, None].to(tl.int64) * stride_qr_rep

        gk_offs = tl.arange(0, G_K_PAD)
        gk_mask = gk_offs < G_K
        gv_offs = tl.arange(0, G_V_PAD)
        gv_mask = gv_offs < G_V

        # Preload query-bias projections & RoPE inverse frequencies once into SRAM registers
        if HAS_K_BIAS:
            hd_offs = tl.arange(0, HALF_D)
            qb_base = h_kv.to(tl.int64) * stride_qb_hkv + h_offs[:, None].to(tl.int64) * stride_qb_rep
            qb_cos = tl.load(
                qb_cos_ptr + qb_base + hd_offs[None, :].to(tl.int64),
                mask=h_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            qb_sin = tl.load(
                qb_sin_ptr + qb_base + hd_offs[None, :].to(tl.int64),
                mask=h_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            inv_freq = tl.load(inv_freq_ptr + hd_offs.to(tl.int64)).to(tl.float32)

        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
        acc4 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
        acc5 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
        acc6 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
        acc7 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)

        for ks in range(split_start, split_end, BLOCK_N):
            k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
            k_mask = k_offs < split_end

            # 1. Packed 3-bit K load + register-level 8-plane Lloyd-Max dot product
            dot_mse = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)
            base3k = gk_offs.to(tl.int64) * 3
            k_row = k_idx_ptr + ki_base + k_offs[:, None] * stride_ki_t
            kb0 = tl.load(k_row + base3k[None, :], mask=k_mask[:, None] & gk_mask[None, :], other=0).to(tl.int32)
            kb1 = tl.load(k_row + (base3k + 1)[None, :], mask=k_mask[:, None] & gk_mask[None, :], other=0).to(tl.int32)
            kb2 = tl.load(k_row + (base3k + 2)[None, :], mask=k_mask[:, None] & gk_mask[None, :], other=0).to(tl.int32)
            kp24 = kb0 | (kb1 << 8) | (kb2 << 16)

            for s in tl.static_range(8):
                qr_s = tl.load(
                    qr_planes_ptr + qr_base + s * stride_qr_lane + gk_offs[None, :].to(tl.int64),
                    mask=h_mask[:, None] & gk_mask[None, :],
                    other=0.0,
                )
                ys = _dual_kv_lut3((kp24 >> (3 * s)) & 7, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
                ys_mm = ys.to(tl.bfloat16) if USE_BF16_DOT else ys
                dot_mse = _dual_kv_dot_acc(qr_s, tl.trans(ys_mm), dot_mse, USE_BF16_DOT)

            kn = tl.load(k_norm_ptr + kn_base + k_offs * stride_kn_t, mask=k_mask, other=0.0).to(tl.float32)
            vn = tl.load(v_norm_ptr + vn_base + k_offs * stride_vn_t, mask=k_mask, other=0.0).to(tl.float32)

            raw_dot = dot_mse * kn[None, :]

            # 2. Zero-Byte `k_proj.bias` Restore in SRAM registers (TF32 tensor cores on CUDA, IEEE on FP32)
            if HAS_K_BIAS:
                pos_f = (k_offs + pos_offset).to(tl.float32)
                angles = pos_f[:, None] * inv_freq[None, :]
                cos_t = tl.cos(angles)
                sin_t = tl.sin(angles)
                if USE_BF16_DOT:
                    bias_dot = tl.dot(qb_cos, tl.trans(cos_t), input_precision="tf32", out_dtype=tl.float32)
                    bias_dot = tl.dot(qb_sin, tl.trans(sin_t), acc=bias_dot, input_precision="tf32", out_dtype=tl.float32)
                else:
                    bias_dot = tl.dot(qb_cos, tl.trans(cos_t), input_precision="ieee", out_dtype=tl.float32)
                    bias_dot = tl.dot(qb_sin, tl.trans(sin_t), acc=bias_dot, input_precision="ieee", out_dtype=tl.float32)
                raw_dot = raw_dot + bias_dot

            scores = raw_dot * scale
            valid = h_mask[:, None] & k_mask[None, :]
            scores = tl.where(valid, scores, -float("inf"))

            # 3. Online softmax update
            blk_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, blk_max)
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
            p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_v = p * vn[None, :]
            p_v_mm = p_v.to(tl.bfloat16) if USE_BF16_DOT else p_v

            # 4. Packed 3-bit V load + register-level 8-plane accumulation
            base3v = gv_offs.to(tl.int64) * 3
            v_row = v_idx_ptr + vi_base + k_offs[:, None] * stride_vi_t
            vb0 = tl.load(v_row + base3v[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
            vb1 = tl.load(v_row + (base3v + 1)[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
            vb2 = tl.load(v_row + (base3v + 2)[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
            vp = vb0 | (vb1 << 8) | (vb2 << 16)

            acc0 = _dual_kv_v_lane_accum3(p_v_mm, acc0, alpha, vp, 0, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, USE_BF16_DOT)
            acc1 = _dual_kv_v_lane_accum3(p_v_mm, acc1, alpha, vp, 1, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, USE_BF16_DOT)
            acc2 = _dual_kv_v_lane_accum3(p_v_mm, acc2, alpha, vp, 2, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, USE_BF16_DOT)
            acc3 = _dual_kv_v_lane_accum3(p_v_mm, acc3, alpha, vp, 3, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, USE_BF16_DOT)
            acc4 = _dual_kv_v_lane_accum3(p_v_mm, acc4, alpha, vp, 4, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, USE_BF16_DOT)
            acc5 = _dual_kv_v_lane_accum3(p_v_mm, acc5, alpha, vp, 5, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, USE_BF16_DOT)
            acc6 = _dual_kv_v_lane_accum3(p_v_mm, acc6, alpha, vp, 6, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, USE_BF16_DOT)
            acc7 = _dual_kv_v_lane_accum3(p_v_mm, acc7, alpha, vp, 7, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, USE_BF16_DOT)
            m_i = m_new

        pm_ptrs = part_m_ptr + h_kv.to(tl.int64) * stride_pm_hkv + h_offs.to(tl.int64) * stride_pm_rep + split_id
        pl_ptrs = part_l_ptr + h_kv.to(tl.int64) * stride_pm_hkv + h_offs.to(tl.int64) * stride_pm_rep + split_id
        tl.store(pm_ptrs, m_i, mask=h_mask)
        tl.store(pl_ptrs, l_i, mask=h_mask)

        pa_base = (
            part_acc_ptr
            + h_kv.to(tl.int64) * stride_pa_hkv
            + h_offs[:, None].to(tl.int64) * stride_pa_rep
            + split_id.to(tl.int64) * stride_pa_sp
            + gv_offs[None, :].to(tl.int64)
        )
        store_mask = h_mask[:, None] & gv_mask[None, :]
        tl.store(pa_base + 0 * stride_pa_lane, acc0, mask=store_mask)
        tl.store(pa_base + 1 * stride_pa_lane, acc1, mask=store_mask)
        tl.store(pa_base + 2 * stride_pa_lane, acc2, mask=store_mask)
        tl.store(pa_base + 3 * stride_pa_lane, acc3, mask=store_mask)
        tl.store(pa_base + 4 * stride_pa_lane, acc4, mask=store_mask)
        tl.store(pa_base + 5 * stride_pa_lane, acc5, mask=store_mask)
        tl.store(pa_base + 6 * stride_pa_lane, acc6, mask=store_mask)
        tl.store(pa_base + 7 * stride_pa_lane, acc7, mask=store_mask)

    @triton.jit
    def _dual_kv_reduce_splitk_kernel(
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        o_rot_ptr,
        lse_ptr,
        n_rep,
        num_splits,
        stride_pm_hkv,
        stride_pm_rep,
        stride_pa_hkv,
        stride_pa_rep,
        stride_pa_sp,
        stride_pa_lane,
        stride_o_hq,
        G_V: tl.constexpr,
        NUM_SPLITS_PAD: tl.constexpr,
    ):
        """Fused 1-launch Split-K reduction across `num_splits` -> `o_rot [H_q, D]` and `lse [H_q]`."""
        hq = tl.program_id(0)
        h_kv = hq // n_rep
        rep = hq % n_rep

        sp_offs = tl.arange(0, NUM_SPLITS_PAD)
        sp_mask = sp_offs < num_splits
        pm_base = h_kv.to(tl.int64) * stride_pm_hkv + rep.to(tl.int64) * stride_pm_rep
        pm = tl.load(part_m_ptr + pm_base + sp_offs.to(tl.int64), mask=sp_mask, other=-1e38)
        pl = tl.load(part_l_ptr + pm_base + sp_offs.to(tl.int64), mask=sp_mask, other=0.0)

        valid = sp_mask & (pl > 0.0)
        pm_v = tl.where(valid, pm, -1e38)
        m_max = tl.max(pm_v, axis=0)
        m_safe = tl.where(m_max > -1e30, m_max, 0.0)
        w = tl.where(valid, tl.exp(pm - m_safe), 0.0)
        l_sum = tl.sum(pl * w, axis=0)
        l_tot = tl.maximum(l_sum, 1e-12)
        inv_l = 1.0 / l_tot

        lse_val = tl.where(l_sum > 0.0, m_safe + tl.log(l_tot), -float("inf"))
        tl.store(lse_ptr + hq, lse_val)

        pa_base = h_kv.to(tl.int64) * stride_pa_hkv + rep.to(tl.int64) * stride_pa_rep
        gv_offs = tl.arange(0, G_V)
        o_base = o_rot_ptr + hq.to(tl.int64) * stride_o_hq

        for lane in tl.static_range(8):
            pa_ptrs = (
                part_acc_ptr
                + pa_base
                + sp_offs[:, None].to(tl.int64) * stride_pa_sp
                + lane * stride_pa_lane
                + gv_offs[None, :].to(tl.int64)
            )
            acc_sp = tl.load(pa_ptrs, mask=sp_mask[:, None], other=0.0)
            acc_sum = tl.sum(acc_sp * w[:, None], axis=0) * inv_l
            tl.store(o_base + gv_offs.to(tl.int64) * 8 + lane, acc_sum)

    @triton.jit(
        do_not_specialize=(
            "K_len",
            "pos_offset",
            "split_size",
            "B_sz",
            "H_kv",
            "n_rep",
            "num_hg",
            "num_splits",
            "stride_qr_b",
            "stride_qr_hkv",
            "stride_qr_rep",
            "stride_qb_b",
            "stride_qb_hkv",
            "stride_qb_rep",
            "stride_kp_b",
            "stride_kp_h",
            "stride_kp_p",
            "stride_kp_w",
            "stride_kn_b",
            "stride_kn_h",
            "stride_kn_t",
            "stride_vp_b",
            "stride_vp_h",
            "stride_vp_p",
            "stride_vp_w",
            "stride_vn_b",
            "stride_vn_h",
            "stride_vn_t",
            "stride_pm_b",
            "stride_pm_hkv",
            "stride_pm_rep",
            "stride_pa_b",
            "stride_pa_hkv",
            "stride_pa_rep",
            "stride_pa_sp",
        )
    )
    def _dual_kv_decode_splitk_u32_kernel(
        q_rot_ptr,
        qb_cos_ptr,
        qb_sin_ptr,
        inv_freq_ptr,
        k_planes_ptr,
        k_norm_ptr,
        v_planes_ptr,
        v_norm_ptr,
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        K_len,
        pos_offset,
        split_size,
        B_sz,
        H_kv,
        n_rep,
        num_hg,
        num_splits,
        scale,
        stride_qr_b,
        stride_qr_hkv,
        stride_qr_rep,
        stride_qb_b,
        stride_qb_hkv,
        stride_qb_rep,
        stride_kp_b,
        stride_kp_h,
        stride_kp_p,
        stride_kp_w,
        stride_kn_b,
        stride_kn_h,
        stride_kn_t,
        stride_vp_b,
        stride_vp_h,
        stride_vp_p,
        stride_vp_w,
        stride_vn_b,
        stride_vn_h,
        stride_vn_t,
        stride_pm_b,
        stride_pm_hkv,
        stride_pm_rep,
        stride_pa_b,
        stride_pa_hkv,
        stride_pa_rep,
        stride_pa_sp,
        kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7,
        vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        W_WORDS: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        HAS_K_BIAS: tl.constexpr,
    ):
        """v2 Vectorized `uint32` Bit-Plane Split-K 3-Bit Dual-KV Decode Kernel
        with token-major contiguous cache-line loads (`[B, H_kv, 3, W_WORDS, K_len]`)
        and zero-spill 32-dim chunked Tensor Core accumulation.
        """
        pid0 = tl.program_id(0)
        split_id = tl.program_id(1)
        b_stride = H_kv * num_hg
        b_idx = pid0 // b_stride
        rem = pid0 % b_stride
        h_kv = rem // num_hg
        hg = rem % num_hg

        h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < n_rep
        bit_offs = tl.arange(0, 32).to(tl.uint32)
        d32_offs = tl.arange(0, 32)

        split_start = split_id * split_size
        split_end = tl.minimum(K_len, split_start + split_size)

        qr_base = (
            b_idx.to(tl.int64) * stride_qr_b
            + h_kv.to(tl.int64) * stride_qr_hkv
            + h_offs[:, None].to(tl.int64) * stride_qr_rep
        )

        # Hoist query-bias projections + local tile cos/sin matrices ONCE before loop
        if HAS_K_BIAS:
            hd_offs = tl.arange(0, HALF_D)
            qb_base = (
                b_idx.to(tl.int64) * stride_qb_b
                + h_kv.to(tl.int64) * stride_qb_hkv
                + h_offs[:, None].to(tl.int64) * stride_qb_rep
            )
            qb_cos = tl.load(
                qb_cos_ptr + qb_base + hd_offs[None, :].to(tl.int64),
                mask=h_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            qb_sin = tl.load(
                qb_sin_ptr + qb_base + hd_offs[None, :].to(tl.int64),
                mask=h_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            inv_freq = tl.load(inv_freq_ptr + hd_offs.to(tl.int64)).to(tl.float32)
            lo_ang = tl.arange(0, BLOCK_N).to(tl.float32)[:, None] * inv_freq[None, :]
            cos_lo_t = tl.trans(tl.cos(lo_ang))
            sin_lo_t = tl.trans(tl.sin(lo_ang))

        kp_base = b_idx.to(tl.int64) * stride_kp_b + h_kv.to(tl.int64) * stride_kp_h
        kn_base = b_idx.to(tl.int64) * stride_kn_b + h_kv.to(tl.int64) * stride_kn_h
        vp_base = b_idx.to(tl.int64) * stride_vp_b + h_kv.to(tl.int64) * stride_vp_h
        vn_base = b_idx.to(tl.int64) * stride_vn_b + h_kv.to(tl.int64) * stride_vn_h

        # Preload q_rot chunks (4 x [BLOCK_H, 32] for D=128) once into registers
        qr0 = tl.load(q_rot_ptr + qr_base + (0 * 32 + d32_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0)
        qr1 = tl.load(q_rot_ptr + qr_base + (1 * 32 + d32_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0)
        if W_WORDS >= 4:
            qr2 = tl.load(q_rot_ptr + qr_base + (2 * 32 + d32_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0)
            qr3 = tl.load(q_rot_ptr + qr_base + (3 * 32 + d32_offs)[None, :].to(tl.int64), mask=h_mask[:, None], other=0.0)

        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_H, 32), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_H, 32), dtype=tl.float32)
        if W_WORDS >= 4:
            acc2 = tl.zeros((BLOCK_H, 32), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_H, 32), dtype=tl.float32)

        for ks in range(split_start, split_end, BLOCK_N):
            k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
            k_mask = k_offs < split_end

            # 1. Contiguous 128B cache-line uint32 loads per 32-dim chunk -> zero register spill!
            dot_mse = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)

            # Chunk 0 (dims 0..31)
            kp0 = tl.load(k_planes_ptr + kp_base + 0 * stride_kp_p + 0 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            kp1 = tl.load(k_planes_ptr + kp_base + 1 * stride_kp_p + 0 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            kp2 = tl.load(k_planes_ptr + kp_base + 2 * stride_kp_p + 0 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            ki0 = (((kp0[:, None] >> bit_offs[None, :]) & 1) | (((kp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((kp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
            kd0 = _dual_kv_lut3(ki0, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
            dot_mse = _dual_kv_dot_acc(qr0, tl.trans(kd0.to(tl.bfloat16) if USE_BF16_DOT else kd0), dot_mse, USE_BF16_DOT)

            # Chunk 1 (dims 32..63)
            kp0 = tl.load(k_planes_ptr + kp_base + 0 * stride_kp_p + 1 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            kp1 = tl.load(k_planes_ptr + kp_base + 1 * stride_kp_p + 1 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            kp2 = tl.load(k_planes_ptr + kp_base + 2 * stride_kp_p + 1 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            ki1 = (((kp0[:, None] >> bit_offs[None, :]) & 1) | (((kp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((kp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
            kd1 = _dual_kv_lut3(ki1, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
            dot_mse = _dual_kv_dot_acc(qr1, tl.trans(kd1.to(tl.bfloat16) if USE_BF16_DOT else kd1), dot_mse, USE_BF16_DOT)

            if W_WORDS >= 4:
                # Chunk 2 (dims 64..95)
                kp0 = tl.load(k_planes_ptr + kp_base + 0 * stride_kp_p + 2 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                kp1 = tl.load(k_planes_ptr + kp_base + 1 * stride_kp_p + 2 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                kp2 = tl.load(k_planes_ptr + kp_base + 2 * stride_kp_p + 2 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                ki2 = (((kp0[:, None] >> bit_offs[None, :]) & 1) | (((kp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((kp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                kd2 = _dual_kv_lut3(ki2, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
                dot_mse = _dual_kv_dot_acc(qr2, tl.trans(kd2.to(tl.bfloat16) if USE_BF16_DOT else kd2), dot_mse, USE_BF16_DOT)

                # Chunk 3 (dims 96..127)
                kp0 = tl.load(k_planes_ptr + kp_base + 0 * stride_kp_p + 3 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                kp1 = tl.load(k_planes_ptr + kp_base + 1 * stride_kp_p + 3 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                kp2 = tl.load(k_planes_ptr + kp_base + 2 * stride_kp_p + 3 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                ki3 = (((kp0[:, None] >> bit_offs[None, :]) & 1) | (((kp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((kp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                kd3 = _dual_kv_lut3(ki3, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
                dot_mse = _dual_kv_dot_acc(qr3, tl.trans(kd3.to(tl.bfloat16) if USE_BF16_DOT else kd3), dot_mse, USE_BF16_DOT)

            kn = tl.load(k_norm_ptr + kn_base + k_offs * stride_kn_t, mask=k_mask, other=0.0).to(tl.float32)
            vn = tl.load(v_norm_ptr + vn_base + k_offs * stride_vn_t, mask=k_mask, other=0.0).to(tl.float32)
            raw_dot = dot_mse * kn[None, :]

            # 2. Zero-inner-loop-trig RoPE k_proj.bias restore via tile-base angle addition
            if HAS_K_BIAS:
                p0 = (ks + pos_offset).to(tl.float32)
                ang0 = p0 * inv_freq
                c0 = tl.cos(ang0)
                s0 = tl.sin(ang0)
                a_rot = qb_cos * c0[None, :] + qb_sin * s0[None, :]
                b_rot = qb_sin * c0[None, :] - qb_cos * s0[None, :]
                if USE_BF16_DOT:
                    bias_dot = tl.dot(a_rot, cos_lo_t, input_precision="tf32", out_dtype=tl.float32)
                    bias_dot = tl.dot(b_rot, sin_lo_t, acc=bias_dot, input_precision="tf32", out_dtype=tl.float32)
                else:
                    bias_dot = tl.dot(a_rot, cos_lo_t, input_precision="ieee", out_dtype=tl.float32)
                    bias_dot = tl.dot(b_rot, sin_lo_t, acc=bias_dot, input_precision="ieee", out_dtype=tl.float32)
                raw_dot = raw_dot + bias_dot

            scores = raw_dot * scale
            valid = h_mask[:, None] & k_mask[None, :]
            scores = tl.where(valid, scores, -float("inf"))

            # 3. Online softmax update
            blk_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, blk_max)
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
            p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_v = p * vn[None, :]
            p_v_mm = p_v.to(tl.bfloat16) if USE_BF16_DOT else p_v

            # 4. Contiguous 128B cache-line uint32 loads for V -> zero-spill 32-dim accumulation
            vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 0 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 0 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 0 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vi0 = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
            vd0 = _dual_kv_lut3(vi0, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
            acc0 = _dual_kv_dot_acc(p_v_mm, vd0.to(tl.bfloat16) if USE_BF16_DOT else vd0, acc0 * alpha[:, None], USE_BF16_DOT)

            vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 1 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 1 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 1 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vi1 = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
            vd1 = _dual_kv_lut3(vi1, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
            acc1 = _dual_kv_dot_acc(p_v_mm, vd1.to(tl.bfloat16) if USE_BF16_DOT else vd1, acc1 * alpha[:, None], USE_BF16_DOT)

            if W_WORDS >= 4:
                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 2 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 2 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 2 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi2 = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd2 = _dual_kv_lut3(vi2, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc2 = _dual_kv_dot_acc(p_v_mm, vd2.to(tl.bfloat16) if USE_BF16_DOT else vd2, acc2 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 3 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 3 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 3 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi3 = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd3 = _dual_kv_lut3(vi3, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc3 = _dual_kv_dot_acc(p_v_mm, vd3.to(tl.bfloat16) if USE_BF16_DOT else vd3, acc3 * alpha[:, None], USE_BF16_DOT)

            m_i = m_new

        pm_base = (
            b_idx.to(tl.int64) * stride_pm_b
            + h_kv.to(tl.int64) * stride_pm_hkv
            + h_offs.to(tl.int64) * stride_pm_rep
            + split_id
        )
        tl.store(part_m_ptr + pm_base, m_i, mask=h_mask)
        tl.store(part_l_ptr + pm_base, l_i, mask=h_mask)

        pa_base = (
            part_acc_ptr
            + b_idx.to(tl.int64) * stride_pa_b
            + h_kv.to(tl.int64) * stride_pa_hkv
            + h_offs[:, None].to(tl.int64) * stride_pa_rep
            + split_id.to(tl.int64) * stride_pa_sp
        )
        tl.store(pa_base + (0 * 32 + d32_offs)[None, :].to(tl.int64), acc0, mask=h_mask[:, None])
        tl.store(pa_base + (1 * 32 + d32_offs)[None, :].to(tl.int64), acc1, mask=h_mask[:, None])
        if W_WORDS >= 4:
            tl.store(pa_base + (2 * 32 + d32_offs)[None, :].to(tl.int64), acc2, mask=h_mask[:, None])
            tl.store(pa_base + (3 * 32 + d32_offs)[None, :].to(tl.int64), acc3, mask=h_mask[:, None])

    @triton.jit
    def _dual_kv_reduce_splitk_u32_kernel(
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        o_rot_ptr,
        lse_ptr,
        H_q,
        n_rep,
        num_splits,
        stride_pm_b,
        stride_pm_hkv,
        stride_pm_rep,
        stride_pa_b,
        stride_pa_hkv,
        stride_pa_rep,
        stride_pa_sp,
        stride_o_b,
        stride_o_hq,
        stride_lse_b,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS_PAD: tl.constexpr,
    ):
        """Fused 1-launch batched Split-K reduction -> `o_rot [B, H_q, D]` and `lse [B, H_q]`."""
        pid = tl.program_id(0)
        b_idx = pid // H_q
        hq = pid % H_q
        h_kv = hq // n_rep
        rep = hq % n_rep

        sp_offs = tl.arange(0, NUM_SPLITS_PAD)
        sp_mask = sp_offs < num_splits
        pm_base = (
            b_idx.to(tl.int64) * stride_pm_b
            + h_kv.to(tl.int64) * stride_pm_hkv
            + rep.to(tl.int64) * stride_pm_rep
        )
        pm = tl.load(part_m_ptr + pm_base + sp_offs.to(tl.int64), mask=sp_mask, other=-1e38)
        pl = tl.load(part_l_ptr + pm_base + sp_offs.to(tl.int64), mask=sp_mask, other=0.0)

        valid = sp_mask & (pl > 0.0)
        pm_v = tl.where(valid, pm, -1e38)
        m_max = tl.max(pm_v, axis=0)
        m_safe = tl.where(m_max > -1e30, m_max, 0.0)
        w = tl.where(valid, tl.exp(pm - m_safe), 0.0)
        l_sum = tl.sum(pl * w, axis=0)
        l_tot = tl.maximum(l_sum, 1e-12)
        inv_l = 1.0 / l_tot

        lse_val = tl.where(l_sum > 0.0, m_safe + tl.log(l_tot), -float("inf"))
        tl.store(lse_ptr + b_idx.to(tl.int64) * stride_lse_b + hq, lse_val)

        d_offs = tl.arange(0, HEAD_DIM)
        pa_base = (
            part_acc_ptr
            + b_idx.to(tl.int64) * stride_pa_b
            + h_kv.to(tl.int64) * stride_pa_hkv
            + rep.to(tl.int64) * stride_pa_rep
        )
        pa_ptrs = pa_base + sp_offs[:, None].to(tl.int64) * stride_pa_sp + d_offs[None, :].to(tl.int64)
        acc_sp = tl.load(pa_ptrs, mask=sp_mask[:, None], other=0.0)
        acc_sum = tl.sum(acc_sp * w[:, None], axis=0) * inv_l
        o_base = o_rot_ptr + b_idx.to(tl.int64) * stride_o_b + hq.to(tl.int64) * stride_o_hq
        tl.store(o_base + d_offs.to(tl.int64), acc_sum)

    @triton.jit(
        do_not_specialize=(
            "N_total",
            "pos_offset",
            "split_size",
            "M_total",
            "num_m_blocks",
            "num_splits",
            "stride_qr_hkv",
            "stride_qr_m",
            "stride_qb_hkv",
            "stride_qb_m",
            "stride_kp_h",
            "stride_kp_p",
            "stride_kp_w",
            "stride_kn_h",
            "stride_kn_t",
            "stride_vp_h",
            "stride_vp_p",
            "stride_vp_w",
            "stride_vn_h",
            "stride_vn_t",
            "stride_pm_hkv",
            "stride_pm_m",
            "stride_pa_hkv",
            "stride_pa_m",
            "stride_pa_sp",
        )
    )
    def _dual_kv_u32_parallel_broadcast_kernel(
        q_rot_ptr,
        qb_cos_ptr,
        qb_sin_ptr,
        inv_freq_ptr,
        slot_ids_ptr,
        k_planes_ptr,
        k_norm_ptr,
        v_planes_ptr,
        v_norm_ptr,
        page_stream_ids_ptr,
        token_pos_ids_ptr,
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        N_total,
        pos_offset,
        split_size,
        M_total,
        num_m_blocks,
        num_splits,
        scale,
        stride_qr_hkv,
        stride_qr_m,
        stride_qb_hkv,
        stride_qb_m,
        stride_kp_h,
        stride_kp_p,
        stride_kp_w,
        stride_kn_h,
        stride_kn_t,
        stride_vp_h,
        stride_vp_p,
        stride_vp_w,
        stride_vn_h,
        stride_vn_t,
        stride_pm_hkv,
        stride_pm_m,
        stride_pa_hkv,
        stride_pa_m,
        stride_pa_sp,
        kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7,
        vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        W_WORDS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
        HAS_K_BIAS: tl.constexpr,
        HAS_POS_IDS: tl.constexpr,
    ):
        """ParallelPrompting (KVH-204) Single-Read `stream_id` Broadcast 3-Bit Dual-KV Kernel.

        Grid = `(H_kv * num_m_blocks, num_splits)` — for `B=16, G_q=7 (M_total=112)` with
        `BLOCK_M=128`, `num_m_blocks == 1` so grid is `(H_kv, num_splits)` (ZERO multiplication
        by `B`!). Loads each shared 3-bit `.kvimage` tile from HBM into SRAM EXACTLY ONCE per
        decode step across all `B` concurrent Action Cartridges, enforcing strict zero-bleed
        isolation via `visible = (p_sid == 0) | (p_sid == q_slot + 1)`.
        """
        pid0 = tl.program_id(0)
        split_id = tl.program_id(1)
        h_kv = pid0 // num_m_blocks
        mg = pid0 % num_m_blocks

        m_offs = mg * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < M_total
        bit_offs = tl.arange(0, 32).to(tl.uint32)
        d32_offs = tl.arange(0, 32)

        q_slot = tl.load(slot_ids_ptr + m_offs.to(tl.int64), mask=m_mask, other=-1).to(tl.int32)

        split_start = split_id * split_size
        split_end = tl.minimum(N_total, split_start + split_size)

        qr_base = (
            h_kv.to(tl.int64) * stride_qr_hkv
            + m_offs[:, None].to(tl.int64) * stride_qr_m
        )

        if HAS_K_BIAS:
            hd_offs = tl.arange(0, HALF_D)
            qb_base = (
                h_kv.to(tl.int64) * stride_qb_hkv
                + m_offs[:, None].to(tl.int64) * stride_qb_m
            )
            qb_cos = tl.load(
                qb_cos_ptr + qb_base + hd_offs[None, :].to(tl.int64),
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            qb_sin = tl.load(
                qb_sin_ptr + qb_base + hd_offs[None, :].to(tl.int64),
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            inv_freq = tl.load(inv_freq_ptr + hd_offs.to(tl.int64)).to(tl.float32)
            if not HAS_POS_IDS:
                lo_ang = tl.arange(0, BLOCK_N).to(tl.float32)[:, None] * inv_freq[None, :]
                cos_lo_t = tl.trans(tl.cos(lo_ang))
                sin_lo_t = tl.trans(tl.sin(lo_ang))

        kp_base = h_kv.to(tl.int64) * stride_kp_h
        kn_base = h_kv.to(tl.int64) * stride_kn_h
        vp_base = h_kv.to(tl.int64) * stride_vp_h
        vn_base = h_kv.to(tl.int64) * stride_vn_h

        # Preload q_rot chunks ([BLOCK_M, 32] per word) once into SRAM registers
        qr0 = tl.load(q_rot_ptr + qr_base + (0 * 32 + d32_offs)[None, :].to(tl.int64), mask=m_mask[:, None], other=0.0)
        qr1 = tl.load(q_rot_ptr + qr_base + (1 * 32 + d32_offs)[None, :].to(tl.int64), mask=m_mask[:, None], other=0.0)
        if W_WORDS >= 4:
            qr2 = tl.load(q_rot_ptr + qr_base + (2 * 32 + d32_offs)[None, :].to(tl.int64), mask=m_mask[:, None], other=0.0)
            qr3 = tl.load(q_rot_ptr + qr_base + (3 * 32 + d32_offs)[None, :].to(tl.int64), mask=m_mask[:, None], other=0.0)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc0 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        if W_WORDS >= 4:
            acc2 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_M, 32), dtype=tl.float32)

        for ks in range(split_start, split_end, BLOCK_N):
            k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
            k_mask = k_offs < split_end

            # 1. Load K_u32 tile ONCE from HBM across all B Action Cartridges -> TensorCore MMA
            dot_mse = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

            kp0 = tl.load(k_planes_ptr + kp_base + 0 * stride_kp_p + 0 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            kp1 = tl.load(k_planes_ptr + kp_base + 1 * stride_kp_p + 0 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            kp2 = tl.load(k_planes_ptr + kp_base + 2 * stride_kp_p + 0 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            ki0 = (((kp0[:, None] >> bit_offs[None, :]) & 1) | (((kp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((kp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
            kd0 = _dual_kv_lut3(ki0, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
            dot_mse = _dual_kv_dot_acc(qr0, tl.trans(kd0.to(tl.bfloat16) if USE_BF16_DOT else kd0), dot_mse, USE_BF16_DOT)

            kp0 = tl.load(k_planes_ptr + kp_base + 0 * stride_kp_p + 1 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            kp1 = tl.load(k_planes_ptr + kp_base + 1 * stride_kp_p + 1 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            kp2 = tl.load(k_planes_ptr + kp_base + 2 * stride_kp_p + 1 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            ki1 = (((kp0[:, None] >> bit_offs[None, :]) & 1) | (((kp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((kp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
            kd1 = _dual_kv_lut3(ki1, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
            dot_mse = _dual_kv_dot_acc(qr1, tl.trans(kd1.to(tl.bfloat16) if USE_BF16_DOT else kd1), dot_mse, USE_BF16_DOT)

            if W_WORDS >= 4:
                kp0 = tl.load(k_planes_ptr + kp_base + 0 * stride_kp_p + 2 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                kp1 = tl.load(k_planes_ptr + kp_base + 1 * stride_kp_p + 2 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                kp2 = tl.load(k_planes_ptr + kp_base + 2 * stride_kp_p + 2 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                ki2 = (((kp0[:, None] >> bit_offs[None, :]) & 1) | (((kp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((kp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                kd2 = _dual_kv_lut3(ki2, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
                dot_mse = _dual_kv_dot_acc(qr2, tl.trans(kd2.to(tl.bfloat16) if USE_BF16_DOT else kd2), dot_mse, USE_BF16_DOT)

                kp0 = tl.load(k_planes_ptr + kp_base + 0 * stride_kp_p + 3 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                kp1 = tl.load(k_planes_ptr + kp_base + 1 * stride_kp_p + 3 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                kp2 = tl.load(k_planes_ptr + kp_base + 2 * stride_kp_p + 3 * stride_kp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                ki3 = (((kp0[:, None] >> bit_offs[None, :]) & 1) | (((kp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((kp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                kd3 = _dual_kv_lut3(ki3, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
                dot_mse = _dual_kv_dot_acc(qr3, tl.trans(kd3.to(tl.bfloat16) if USE_BF16_DOT else kd3), dot_mse, USE_BF16_DOT)

            kn = tl.load(k_norm_ptr + kn_base + k_offs * stride_kn_t, mask=k_mask, other=0.0).to(tl.float32)
            vn = tl.load(v_norm_ptr + vn_base + k_offs * stride_vn_t, mask=k_mask, other=0.0).to(tl.float32)
            raw_dot = dot_mse * kn[None, :]

            # 2. Zero-Byte `k_proj.bias` algebraic RoPE restore
            if HAS_K_BIAS:
                if HAS_POS_IDS:
                    pos_f = tl.load(token_pos_ids_ptr + k_offs, mask=k_mask, other=0).to(tl.float32)
                    angles = pos_f[:, None] * inv_freq[None, :]
                    cos_t = tl.cos(angles)
                    sin_t = tl.sin(angles)
                    if USE_BF16_DOT:
                        bias_dot = tl.dot(qb_cos, tl.trans(cos_t), input_precision="tf32", out_dtype=tl.float32)
                        bias_dot = tl.dot(qb_sin, tl.trans(sin_t), acc=bias_dot, input_precision="tf32", out_dtype=tl.float32)
                    else:
                        bias_dot = tl.dot(qb_cos, tl.trans(cos_t), input_precision="ieee", out_dtype=tl.float32)
                        bias_dot = tl.dot(qb_sin, tl.trans(sin_t), acc=bias_dot, input_precision="ieee", out_dtype=tl.float32)
                else:
                    p0 = (ks + pos_offset).to(tl.float32)
                    ang0 = p0 * inv_freq
                    c0 = tl.cos(ang0)
                    s0 = tl.sin(ang0)
                    a_rot = qb_cos * c0[None, :] + qb_sin * s0[None, :]
                    b_rot = qb_sin * c0[None, :] - qb_cos * s0[None, :]
                    if USE_BF16_DOT:
                        bias_dot = tl.dot(a_rot, cos_lo_t, input_precision="tf32", out_dtype=tl.float32)
                        bias_dot = tl.dot(b_rot, sin_lo_t, acc=bias_dot, input_precision="tf32", out_dtype=tl.float32)
                    else:
                        bias_dot = tl.dot(a_rot, cos_lo_t, input_precision="ieee", out_dtype=tl.float32)
                        bias_dot = tl.dot(b_rot, sin_lo_t, acc=bias_dot, input_precision="ieee", out_dtype=tl.float32)
                raw_dot = raw_dot + bias_dot

            # 3. Strict zero-bleed `stream_id` visibility predicate:
            #    p_sid == 0 (shared base) OR p_sid == (q_slot + 1) (private cartridge)
            p_sid = tl.load(page_stream_ids_ptr + k_offs, mask=k_mask, other=-1).to(tl.int32)
            visible = (p_sid[None, :] == 0) | (p_sid[None, :] == (q_slot[:, None] + 1))
            valid = m_mask[:, None] & k_mask[None, :] & visible
            scores = tl.where(valid, raw_dot * scale, -float("inf"))

            # 4. Online softmax update (handles all-masked tiles with zero NaN / zero bleed)
            blk_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, blk_max)
            m_safe = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
            p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_v = p * vn[None, :]
            p_v_mm = p_v.to(tl.bfloat16) if USE_BF16_DOT else p_v

            # 5. Load V_u32 tile ONCE from HBM across all B Action Cartridges -> accumulate
            vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 0 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 0 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 0 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vi0 = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
            vd0 = _dual_kv_lut3(vi0, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
            acc0 = _dual_kv_dot_acc(p_v_mm, vd0.to(tl.bfloat16) if USE_BF16_DOT else vd0, acc0 * alpha[:, None], USE_BF16_DOT)

            vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 1 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 1 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 1 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
            vi1 = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
            vd1 = _dual_kv_lut3(vi1, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
            acc1 = _dual_kv_dot_acc(p_v_mm, vd1.to(tl.bfloat16) if USE_BF16_DOT else vd1, acc1 * alpha[:, None], USE_BF16_DOT)

            if W_WORDS >= 4:
                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 2 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 2 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 2 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi2 = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd2 = _dual_kv_lut3(vi2, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc2 = _dual_kv_dot_acc(p_v_mm, vd2.to(tl.bfloat16) if USE_BF16_DOT else vd2, acc2 * alpha[:, None], USE_BF16_DOT)

                vp0 = tl.load(v_planes_ptr + vp_base + 0 * stride_vp_p + 3 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp1 = tl.load(v_planes_ptr + vp_base + 1 * stride_vp_p + 3 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vp2 = tl.load(v_planes_ptr + vp_base + 2 * stride_vp_p + 3 * stride_vp_w + k_offs, mask=k_mask, other=0).to(tl.uint32)
                vi3 = (((vp0[:, None] >> bit_offs[None, :]) & 1) | (((vp1[:, None] >> bit_offs[None, :]) & 1) << 1) | (((vp2[:, None] >> bit_offs[None, :]) & 1) << 2)).to(tl.int32)
                vd3 = _dual_kv_lut3(vi3, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
                acc3 = _dual_kv_dot_acc(p_v_mm, vd3.to(tl.bfloat16) if USE_BF16_DOT else vd3, acc3 * alpha[:, None], USE_BF16_DOT)

            m_i = m_new

        pm_base = (
            h_kv.to(tl.int64) * stride_pm_hkv
            + m_offs.to(tl.int64) * stride_pm_m
            + split_id
        )
        tl.store(part_m_ptr + pm_base, m_i, mask=m_mask)
        tl.store(part_l_ptr + pm_base, l_i, mask=m_mask)

        pa_base = (
            part_acc_ptr
            + h_kv.to(tl.int64) * stride_pa_hkv
            + m_offs[:, None].to(tl.int64) * stride_pa_m
            + split_id.to(tl.int64) * stride_pa_sp
        )
        tl.store(pa_base + (0 * 32 + d32_offs)[None, :].to(tl.int64), acc0, mask=m_mask[:, None])
        tl.store(pa_base + (1 * 32 + d32_offs)[None, :].to(tl.int64), acc1, mask=m_mask[:, None])
        if W_WORDS >= 4:
            tl.store(pa_base + (2 * 32 + d32_offs)[None, :].to(tl.int64), acc2, mask=m_mask[:, None])
            tl.store(pa_base + (3 * 32 + d32_offs)[None, :].to(tl.int64), acc3, mask=m_mask[:, None])

    @triton.jit
    def _dual_kv_reduce_splitk_broadcast_kernel(
        part_m_ptr,
        part_l_ptr,
        part_acc_ptr,
        o_rot_ptr,
        lse_ptr,
        M_total,
        n_rep,
        num_splits,
        stride_pm_hkv,
        stride_pm_m,
        stride_pa_hkv,
        stride_pa_m,
        stride_pa_sp,
        stride_o_b,
        stride_o_hq,
        stride_lse_b,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS_PAD: tl.constexpr,
    ):
        """Fused 1-launch Split-K reduction for ParallelPrompting broadcast -> `o_rot [B, H_q, D]`, `lse [B, H_q]`."""
        pid = tl.program_id(0)
        h_kv = pid // M_total
        m_idx = pid % M_total
        b_idx = m_idx // n_rep
        rep = m_idx % n_rep
        hq = h_kv * n_rep + rep

        sp_offs = tl.arange(0, NUM_SPLITS_PAD)
        sp_mask = sp_offs < num_splits
        pm_base = h_kv.to(tl.int64) * stride_pm_hkv + m_idx.to(tl.int64) * stride_pm_m
        pm = tl.load(part_m_ptr + pm_base + sp_offs.to(tl.int64), mask=sp_mask, other=-1e38)
        pl = tl.load(part_l_ptr + pm_base + sp_offs.to(tl.int64), mask=sp_mask, other=0.0)

        valid = sp_mask & (pl > 0.0)
        pm_v = tl.where(valid, pm, -1e38)
        m_max = tl.max(pm_v, axis=0)
        m_safe = tl.where(m_max > -1e30, m_max, 0.0)
        w = tl.where(valid, tl.exp(pm - m_safe), 0.0)
        l_sum = tl.sum(pl * w, axis=0)
        l_tot = tl.maximum(l_sum, 1e-12)
        inv_l = 1.0 / l_tot

        lse_val = tl.where(l_sum > 0.0, m_safe + tl.log(l_tot), -float("inf"))
        tl.store(lse_ptr + b_idx.to(tl.int64) * stride_lse_b + hq, lse_val)

        d_offs = tl.arange(0, HEAD_DIM)
        pa_base = (
            part_acc_ptr
            + h_kv.to(tl.int64) * stride_pa_hkv
            + m_idx.to(tl.int64) * stride_pa_m
        )
        pa_ptrs = pa_base + sp_offs[:, None].to(tl.int64) * stride_pa_sp + d_offs[None, :].to(tl.int64)
        acc_sp = tl.load(pa_ptrs, mask=sp_mask[:, None], other=0.0)
        acc_sum = tl.sum(acc_sp * w[:, None], axis=0) * inv_l
        o_base = o_rot_ptr + b_idx.to(tl.int64) * stride_o_b + hq.to(tl.int64) * stride_o_hq
        tl.store(o_base + d_offs.to(tl.int64), acc_sum)

    _TRITON_KERNELS["decode_splitk_pure3b"] = _dual_kv_decode_splitk_pure3b_kernel
    _TRITON_KERNELS["reduce_splitk"] = _dual_kv_reduce_splitk_kernel
    _TRITON_KERNELS["decode_splitk_u32"] = _dual_kv_decode_splitk_u32_kernel
    _TRITON_KERNELS["reduce_splitk_u32"] = _dual_kv_reduce_splitk_u32_kernel
    _TRITON_KERNELS["decode_splitk_u32_broadcast"] = _dual_kv_u32_parallel_broadcast_kernel
    _TRITON_KERNELS["reduce_splitk_broadcast"] = _dual_kv_reduce_splitk_broadcast_kernel
    return _TRITON_KERNELS


# ---------------------------------------------------------------------------
# 3. RoPE Helper & Two-Pool Online-Softmax Merge (Lazy Torch)
# ---------------------------------------------------------------------------
def _apply_rope_neox(x: Any, cos: Any, sin: Any) -> Any:
    """Apply NeoX/Qwen2/Llama half-split RoPE to `x` (`[..., D]`)."""
    import torch

    d_half = x.shape[-1] // 2
    x1 = x[..., :d_half]
    x2 = x[..., d_half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rot * sin)


def compute_rope_cos_sin_from_inv_freq(
    pos_ids: Any,
    inv_freq: Any,
    *,
    attention_scaling: float = 1.0,
    dtype: Any = None,
) -> tuple[Any, Any]:
    """Compute `(cos, sin)` of shape `[1, 1, T, D]` from `inv_freq` (`[D//2]`)."""
    import torch

    pos_f = pos_ids.reshape(-1).float()
    freqs = torch.outer(pos_f, inv_freq.float())  # [T, D//2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [T, D]
    cos = (emb.cos() * float(attention_scaling)).view(1, 1, -1, emb.shape[-1])
    sin = (emb.sin() * float(attention_scaling)).view(1, 1, -1, emb.shape[-1])
    if dtype is not None:
        return cos.to(dtype), sin.to(dtype)
    return cos, sin


def merge_two_pool_lse(
    o_a: Any,
    lse_a: Any,
    o_b: Any,
    lse_b: Any,
    out_dtype: Any,
) -> Any:
    """Exact 2-way online-softmax merge of `(o_a, lse_a)` and `(o_b, lse_b)`."""
    import torch

    m = torch.maximum(lse_a, lse_b).unsqueeze(-1)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    w_a = torch.where(
        torch.isfinite(lse_a.unsqueeze(-1)),
        torch.exp(lse_a.unsqueeze(-1) - m_safe),
        torch.zeros_like(m_safe),
    )
    w_b = torch.where(
        torch.isfinite(lse_b.unsqueeze(-1)),
        torch.exp(lse_b.unsqueeze(-1) - m_safe),
        torch.zeros_like(m_safe),
    )
    denom = (w_a + w_b).clamp(min=1e-12)
    return ((o_a.float() * w_a + o_b.float() * w_b) / denom).to(out_dtype)


def _bf16_live_attention_lse(
    q: Any,
    bf16_k: Any,
    bf16_v: Any,
    *,
    scale: float,
    causal_from_end: bool,
) -> tuple[Any, Any]:
    """Exact IEEE FP32 attention over small BF16 live pool returning `(out_fp32, lse_fp32)`."""
    import torch

    _, H_q, C, _ = q.shape
    H_kv = int(bf16_k.shape[1])
    L = int(bf16_k.shape[2])
    n_rep = H_q // H_kv
    kf = bf16_k.repeat_interleave(n_rep, dim=1).float() if n_rep > 1 else bf16_k.float()
    vf = bf16_v.repeat_interleave(n_rep, dim=1).float() if n_rep > 1 else bf16_v.float()

    prev_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
    try:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        scores = torch.matmul(q.float(), kf.transpose(-1, -2)) * float(scale)
        if causal_from_end and C > 1:
            q_pos = torch.arange(C, device=q.device)[:, None] + (L - C)
            k_pos = torch.arange(L, device=q.device)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, -float("inf"))
        m = scores.amax(dim=-1, keepdim=True)
        m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        p = torch.exp(scores - m_safe)
        if causal_from_end and C > 1:
            p = torch.where(torch.isfinite(scores), p, torch.zeros_like(p))
        l = p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        out = torch.matmul(p, vf) / l
        lse = (m_safe + torch.log(l)).squeeze(-1)
        return out, lse
    finally:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _resolve_use_bf16_dot(q: Any, use_bf16_dot: bool | None) -> bool:
    if use_bf16_dot is not None:
        return bool(use_bf16_dot)
    if not q.is_cuda:
        return False
    import torch

    major, _ = torch.cuda.get_device_capability(q.device)
    return major >= 8


def _get_rht_matrices(codec: DualKV3BitCodec, device: Any) -> dict[str, Any]:
    """Precompute and cache exact orthonormal `[D, D]` RHT matrices for `Pi_K` (forward)
    and `Pi_V^{-1}` (inverse) per layer so decode rotation is a single GEMM (~8 us)
    instead of 14 tiny PyTorch FWHT launches (~1 ms).
    """
    import torch

    dev = torch.device(device)
    cache_attr = "_v080_rht_mats"
    cache = getattr(codec, cache_attr, None)
    if cache is None:
        cache = {}
        setattr(codec, cache_attr, cache)
    key = str(dev)
    cached = cache.get(key)
    if cached is not None:
        return cached

    bufs = codec._get_torch_buffers(dev)
    D = int(codec.head_dim)
    eye = torch.eye(D, dtype=torch.float32, device=dev)
    k_fwd_mats: list[Any] = []
    v_inv_mats: list[Any] = []
    for li in range(codec.num_layers):
        # Forward Pi_K(x) = FWHT(FWHT(x * d1) * d2) = x @ Q_K where rows of Q_K are Pi_K(e_i)
        q_k = codec._fwht_torch(codec._fwht_torch(eye * bufs["k_d1"][li]) * bufs["k_d2"][li]).contiguous()
        # Inverse Pi_V^{-1}(y) = FWHT(FWHT(y) * d2) * d1 = y @ Q_V_inv where rows of Q_V_inv are Pi_V^{-1}(e_i)
        q_v_inv = (codec._fwht_torch(codec._fwht_torch(eye) * bufs["v_d2"][li]) * bufs["v_d1"][li]).contiguous()
        k_fwd_mats.append(q_k)
        v_inv_mats.append(q_v_inv)

    c_tuple = tuple(float(x) for x in codec.centroids_np.tolist())
    cached = {
        "k_fwd": k_fwd_mats,
        "v_inv": v_inv_mats,
        "c_tuple": c_tuple,
    }
    cache[key] = cached
    return cached


def _choose_num_splits(k_len: int, num_splits: int | None) -> int:
    if num_splits is not None:
        return max(1, int(num_splits))
    if k_len <= 1024:
        return 8
    if k_len <= 4096:
        return 32
    if k_len <= 16384:
        return 64
    return 128


# ---------------------------------------------------------------------------
# 4. Fused Split-K Triton 3-Bit Dual-KV Decode Entrypoint + PyTorch Reference
# ---------------------------------------------------------------------------
def dual_kv_decode_pure3b_triton(
    q: Any,
    k_idx: Any,
    k_norm: Any,
    v_idx: Any,
    v_norm: Any,
    codec: DualKV3BitCodec,
    *,
    layer_idx: int,
    scale: float | None = None,
    k_bias: Any = None,
    v_bias: Any = None,
    inv_freq: Any = None,
    pos_offset: int = 0,
    attention_scaling: float = 1.0,
    num_splits: int | None = None,
    block_n: int = 32,
    use_bf16_dot: bool | None = None,
    return_lse: bool = False,
) -> Any:
    """Fused Split-K Triton 3-bit Lloyd-Max Dual-KV (`K != V`) decode (`C == 1`).

    Args:
        q: Post-RoPE query tensor `[1, H_q, 1, D]`.
        k_idx: Packed 3-bit uint8 keys `[1, H_kv, K_len, (D//8)*3]` (post-RoPE, bias-subtracted, Pi_K-rotated).
        k_norm: FP16 key L2 norms `[1, H_kv, K_len, 1]` or `[1, H_kv, K_len]`.
        v_idx: Packed 3-bit uint8 values `[1, H_kv, K_len, (D//8)*3]` (bias-subtracted, Pi_V-rotated).
        v_norm: FP16 value L2 norms `[1, H_kv, K_len, 1]` or `[1, H_kv, K_len]`.
        codec: `DualKV3BitCodec` owning the Lloyd-Max centroids and per-layer FWHT signs.
        layer_idx: Transformer layer index.
        scale: Attention scale (`1 / sqrt(D)` if None).
        k_bias: Optional static `k_proj.bias` tensor `[H_kv, D]` or `[H_kv, 1, D]`.
        v_bias: Optional static `v_proj.bias` tensor `[H_kv, D]` or `[H_kv, 1, D]`.
        inv_freq: RoPE inverse frequencies `[D // 2]` (required if `k_bias is not None`).
        pos_offset: Starting RoPE token position of `k_idx[:, :, 0, :]`.
        attention_scaling: RoPE attention_scaling factor (1.0 for default RoPE).
        num_splits: Split-K parallelism (auto-selected from `K_len` if None).
        block_n: Token tile size along `K_len` (default 64).
        use_bf16_dot: Use BF16 tensor cores for `dot_mse` & V accumulation (auto: True on sm>=80 CUDA, False on CPU).
        return_lse: If True, return `(out_fp32, lse_fp32)` for two-pool merge; else `out.to(q.dtype)`.
    """
    import torch
    import torch.nn.functional as F
    import triton

    _, H_q, C, D = q.shape
    if C != 1:
        raise ValueError(f"dual_kv_decode_pure3b_triton requires C == 1, got C={C}")
    if D not in (64, 128, 256):
        raise ValueError(f"Supported head_dim in (64, 128, 256), got D={D}")

    H_kv = int(k_idx.shape[1])
    K_len = int(k_idx.shape[2])
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    n_rep = H_q // H_kv
    device = q.device
    attn_scale = float(scale) if scale is not None else (D ** -0.5)

    if K_len == 0:
        out_zero = torch.zeros((1, H_q, 1, D), dtype=torch.float32, device=device)
        lse_inf = torch.full((1, H_q, 1), -float("inf"), dtype=torch.float32, device=device)
        return (out_zero, lse_inf) if return_lse else out_zero.to(q.dtype)

    if k_norm.ndim == 3:
        k_norm = k_norm.unsqueeze(-1)
    if v_norm.ndim == 3:
        v_norm = v_norm.unsqueeze(-1)

    use_bf16 = _resolve_use_bf16_dot(q, use_bf16_dot)
    mm_dtype = torch.bfloat16 if use_bf16 else torch.float32

    rht = _get_rht_matrices(codec, device)
    q_k_mat = rht["k_fwd"][layer_idx]
    q_v_inv_mat = rht["v_inv"][layer_idx]
    c_tuple = rht["c_tuple"]

    # Rotate q once into Pi_K space via a single [H_q, D] @ [D, D] GEMM (~8 us)
    qf_2d = q[0, :, 0, :].float()
    q_rot_2d = torch.matmul(qf_2d, q_k_mat)

    g_k = D // 8
    g_v = D // 8
    g_k_pad = max(16, g_k)
    g_v_pad = max(16, g_v)

    qr_planes = q_rot_2d.view(H_kv, n_rep, g_k, 8).transpose(-1, -2).to(mm_dtype).contiguous()
    if g_k_pad > g_k:
        qr_planes = F.pad(qr_planes, (0, g_k_pad - g_k)).contiguous()

    # Zero-Byte k_proj.bias precompute: A(q) = q1*b1 + q2*b2, B(q) = q2*b1 - q1*b2
    has_k_bias = k_bias is not None
    half_d = D // 2
    if has_k_bias:
        if inv_freq is None:
            raise ValueError("inv_freq is required when k_bias is provided")
        kb = k_bias.to(device=device, dtype=torch.float32).reshape(H_kv, 1, D)
        q_dec = qf_2d.view(H_kv, n_rep, D)
        q1, q2 = q_dec[..., :half_d], q_dec[..., half_d:]
        b1, b2 = kb[..., :half_d], kb[..., half_d:]
        ascale = float(attention_scaling)
        qb_cos = ((q1 * b1 + q2 * b2) * ascale).contiguous()
        qb_sin = ((q2 * b1 - q1 * b2) * ascale).contiguous()
        inv_freq_t = inv_freq.to(device=device, dtype=torch.float32).contiguous()
    else:
        qb_cos = qr_planes
        qb_sin = qr_planes
        inv_freq_t = qr_planes

    n_splits = _choose_num_splits(K_len, num_splits)
    dec_block_n = max(16, int(block_n))
    split_size = triton.cdiv(K_len, n_splits)
    if split_size > dec_block_n:
        split_size = triton.cdiv(split_size, dec_block_n) * dec_block_n
        n_splits = triton.cdiv(K_len, split_size)

    block_h = 16
    num_hg = triton.cdiv(n_rep, block_h)

    skey = (H_kv, n_rep, int(n_splits), g_v, str(device))
    scratch = _SPLITK_SCRATCH.get(skey)
    if scratch is None:
        part_m = torch.empty((H_kv, n_rep, int(n_splits)), dtype=torch.float32, device=device)
        part_l = torch.empty((H_kv, n_rep, int(n_splits)), dtype=torch.float32, device=device)
        part_acc = torch.empty((H_kv, n_rep, int(n_splits), 8, g_v), dtype=torch.float32, device=device)
        o_rot_buf = torch.empty((H_q, D), dtype=torch.float32, device=device)
        lse_buf = torch.empty((H_q,), dtype=torch.float32, device=device)
        _SPLITK_SCRATCH[skey] = (part_m, part_l, part_acc, o_rot_buf, lse_buf)
    else:
        part_m, part_l, part_acc, o_rot_buf, lse_buf = scratch

    kernels = _get_triton_kernels()
    kernel = kernels["decode_splitk_pure3b"]
    reduce_kernel = kernels["reduce_splitk"]

    grid = (H_kv * num_hg, int(n_splits))
    kernel[grid](
        qr_planes,
        qb_cos,
        qb_sin,
        inv_freq_t,
        k_idx,
        k_norm,
        v_idx,
        v_norm,
        part_m,
        part_l,
        part_acc,
        K_len,
        int(pos_offset),
        split_size,
        n_rep,
        num_hg,
        int(n_splits),
        attn_scale,
        qr_planes.stride(0),
        qr_planes.stride(1),
        qr_planes.stride(2),
        qb_cos.stride(0) if has_k_bias else 0,
        qb_cos.stride(1) if has_k_bias else 0,
        k_idx.stride(1),
        k_idx.stride(2),
        k_norm.stride(1),
        k_norm.stride(2),
        v_idx.stride(1),
        v_idx.stride(2),
        v_norm.stride(1),
        v_norm.stride(2),
        part_m.stride(0),
        part_m.stride(1),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        part_acc.stride(3),
        *c_tuple,
        *c_tuple,
        HEAD_DIM=D,
        HALF_D=half_d,
        BLOCK_H=block_h,
        BLOCK_N=dec_block_n,
        G_K=g_k,
        G_K_PAD=g_k_pad,
        G_V=g_v,
        G_V_PAD=g_v_pad,
        USE_BF16_DOT=use_bf16,
        HAS_K_BIAS=has_k_bias,
        num_warps=4,
        num_stages=1,
    )

    # Fused 1-launch Triton Split-K reduction -> o_rot_buf [H_q, D], lse_buf [H_q]
    n_splits_pad = 1 << (int(n_splits) - 1).bit_length()
    reduce_kernel[(H_q,)](
        part_m,
        part_l,
        part_acc,
        o_rot_buf,
        lse_buf,
        n_rep,
        int(n_splits),
        part_m.stride(0),
        part_m.stride(1),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        part_acc.stride(3),
        o_rot_buf.stride(0),
        G_V=g_v,
        NUM_SPLITS_PAD=max(4, n_splits_pad),
        num_warps=2,
    )

    # Single inverse RHT GEMM per decode step -> unrotated output [1, H_q, 1, D]
    out = torch.matmul(o_rot_buf, q_v_inv_mat).view(1, H_q, 1, D)

    # Exact Zero-Byte v_proj.bias restore: sum_t (p_t / l) * (V_nobias + b_V) = O_nobias + b_V
    if v_bias is not None:
        vb = v_bias.to(device=device, dtype=torch.float32).reshape(1, H_kv, 1, D)
        if n_rep > 1:
            vb = vb.repeat_interleave(n_rep, dim=1)
        out = out + vb

    if return_lse:
        return out, lse_buf.clone().view(1, H_q, 1)
    return out.to(q.dtype)


# ---------------------------------------------------------------------------
# 4b. Vectorized `uint32` Bit-Plane Packing & v2 Split-K Decode Entrypoint
# ---------------------------------------------------------------------------
def pack_3bit_u32_planes_torch(idx: Any) -> Any:
    """Pack 3-bit indices (`[..., K_len, D]` in `{0..7}`, `D % 32 == 0`) into token-major
    contiguous `uint32` bit-planes (`[..., 3, D // 32, K_len]` stored as `torch.int32`).

    Exact `48 B/vec` at `D=128` (12 x 4B `uint32` = `5.12x` with fp16 norm) with
    128-byte L2 cache-line coalesced loads along `K_len` (`32 x 4B = 128B`).
    """
    import torch

    if idx.ndim < 2:
        raise ValueError(f"pack_3bit_u32_planes_torch requires at least 2D [..., K_len, D], got {tuple(idx.shape)}")
    d = int(idx.shape[-1])
    if d <= 0 or (d % 32) != 0:
        raise ValueError(f"pack_3bit_u32_planes_torch requires D % 32 == 0, got D={d}")
    w = d // 32
    v = idx.reshape(*idx.shape[:-1], w, 32).to(torch.int64)
    shifts = torch.arange(32, device=idx.device, dtype=torch.int64)
    p0 = ((v & 1) << shifts).sum(dim=-1).to(torch.int32)
    p1 = (((v >> 1) & 1) << shifts).sum(dim=-1).to(torch.int32)
    p2 = (((v >> 2) & 1) << shifts).sum(dim=-1).to(torch.int32)
    # [..., K_len, 3, W] -> [..., 3, W, K_len] so K_len is innermost contiguous
    planes = torch.stack((p0, p1, p2), dim=-2)
    return planes.movedim(-3, -1).contiguous()


def unpack_3bit_u32_planes_torch(packed_u32: Any) -> Any:
    """Unpack token-major `[..., 3, D // 32, K_len]` `int32` bit-planes back to `[..., K_len, D]` `uint8`."""
    import torch

    if packed_u32.ndim < 3 or int(packed_u32.shape[-3]) != 3:
        raise ValueError(f"Expected [..., 3, W, K_len] bit-planes, got shape {tuple(packed_u32.shape)}")
    w = int(packed_u32.shape[-2])
    # Move K_len back before (3, W): [..., K_len, 3, W]
    u = packed_u32.movedim(-1, -3).to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(32, device=packed_u32.device, dtype=torch.int64)
    b0 = (u[..., 0, :, None] >> shifts) & 1
    b1 = (u[..., 1, :, None] >> shifts) & 1
    b2 = (u[..., 2, :, None] >> shifts) & 1
    return (b0 | (b1 << 1) | (b2 << 2)).to(torch.uint8).reshape(*u.shape[:-2], w * 32)


def repack_u8_to_u32_planes_torch(idx_u8_packed: Any) -> Any:
    """Lossless bijective conversion from v1 `uint8` packed `[..., (D//8)*3]` to v2 `uint32` bit-planes `[..., 3, D//32]`."""
    import torch

    s = idx_u8_packed.shape
    g = idx_u8_packed.reshape(*s[:-1], s[-1] // 3, 3).to(torch.int32)
    p24 = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16)
    shifts = torch.arange(0, 24, 3, device=idx_u8_packed.device, dtype=torch.int32)
    idx = ((p24.unsqueeze(-1) >> shifts) & 7).reshape(*s[:-1], (s[-1] // 3) * 8)
    return pack_3bit_u32_planes_torch(idx)


def encode_dual_kv_u32_planes_torch(
    x: Any,
    codec: DualKV3BitCodec,
    *,
    layer_idx: int,
    kind: str,
) -> tuple[Any, Any]:
    """Rotate `x` via `DualKV3BitCodec`, quantize to 3-bit Lloyd-Max, and pack directly
    into `uint32` bit-planes `[..., 3, D // 32]` + `fp16` norms.
    """
    import torch

    bufs = codec._get_torch_buffers(x.device)
    d1 = bufs[f"{kind}_d1"][layer_idx]
    d2 = bufs[f"{kind}_d2"][layer_idx]
    xf = x.float()
    norms = torch.linalg.vector_norm(xf, dim=-1).clamp(min=1e-8)
    unit = xf / norms.unsqueeze(-1)
    y = codec._fwht_torch(codec._fwht_torch(unit * d1) * d2)
    idx = torch.bucketize(y, bufs["thresholds"])
    return pack_3bit_u32_planes_torch(idx), norms.to(torch.float16)


def decode_dual_kv_u32_planes_torch(
    packed_u32: Any,
    norms: Any,
    codec: DualKV3BitCodec,
    *,
    layer_idx: int,
    kind: str,
) -> Any:
    """Dequantize `uint32` bit-planes `[..., 3, D // 32]` + `fp16` norms back to FP32 `[..., D]`."""
    import torch

    bufs = codec._get_torch_buffers(packed_u32.device)
    d1 = bufs[f"{kind}_d1"][layer_idx]
    d2 = bufs[f"{kind}_d2"][layer_idx]
    idx = unpack_3bit_u32_planes_torch(packed_u32).long()
    y_hat = bufs["centroids"][idx]
    x_unit = codec._fwht_torch(codec._fwht_torch(y_hat) * d2) * d1
    return x_unit * norms.float().unsqueeze(-1)


def dual_kv_decode_u32_triton(
    q: Any,
    k_planes: Any,
    k_norm: Any,
    v_planes: Any,
    v_norm: Any,
    codec: DualKV3BitCodec,
    *,
    layer_idx: int,
    scale: float | None = None,
    k_bias: Any = None,
    v_bias: Any = None,
    inv_freq: Any = None,
    pos_offset: int = 0,
    attention_scaling: float = 1.0,
    num_splits: int | None = None,
    block_n: int | None = None,
    use_bf16_dot: bool | None = None,
    num_warps: int = 4,
    num_stages: int = 2,
    return_lse: bool = False,
) -> Any:
    """v2 Vectorized `uint32` Bit-Plane Split-K 3-Bit Dual-KV (`K != V`) Decode (`B >= 1`, `C == 1`).

    Args:
        q: Post-RoPE query tensor `[B, H_q, 1, D]`.
        k_planes: Packed 3-bit `uint32` bit-planes `[B, H_kv, K_len, 3, D // 32]` (`int32`).
        k_norm: FP16 key L2 norms `[B, H_kv, K_len, 1]` or `[B, H_kv, K_len]`.
        v_planes: Packed 3-bit `uint32` bit-planes `[B, H_kv, K_len, 3, D // 32]` (`int32`).
        v_norm: FP16 value L2 norms `[B, H_kv, K_len, 1]` or `[B, H_kv, K_len]`.
        codec: `DualKV3BitCodec` owning the Lloyd-Max centroids and per-layer FWHT signs.
        layer_idx: Transformer layer index.
        scale: Attention scale (`1 / sqrt(D)` if None).
        k_bias: Optional static `k_proj.bias` tensor `[H_kv, D]` or `[H_kv, 1, D]`.
        v_bias: Optional static `v_proj.bias` tensor `[H_kv, D]` or `[H_kv, 1, D]`.
        inv_freq: RoPE inverse frequencies `[D // 2]` (required if `k_bias is not None`).
        pos_offset: Starting RoPE token position of `k_planes[:, :, 0, :, :]`.
        attention_scaling: RoPE attention_scaling factor (1.0 for default RoPE).
        num_splits: Split-K parallelism (auto-selected from `K_len` and `B` if None).
        block_n: Token tile size along `K_len` (default 64 on CUDA, 32 on CPU).
        use_bf16_dot: Use BF16 tensor cores (auto: True on sm>=80 CUDA, False on CPU).
        num_warps: Triton warps per CTA (default 4).
        num_stages: Triton software pipeline stages (default 2 on CUDA, 1 on CPU).
        return_lse: If True, return `(out_fp32, lse_fp32)`; else `out.to(q.dtype)`.
    """
    import torch
    import triton

    B_sz, H_q, C, D = q.shape
    if C != 1:
        raise ValueError(f"dual_kv_decode_u32_triton requires C == 1, got C={C}")
    if D not in (64, 128, 256):
        raise ValueError(f"Supported head_dim in (64, 128, 256), got D={D}")

    H_kv = int(k_planes.shape[1])
    K_len = int(k_planes.shape[4])
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    n_rep = H_q // H_kv
    device = q.device
    attn_scale = float(scale) if scale is not None else (D ** -0.5)

    if K_len == 0:
        out_zero = torch.zeros((B_sz, H_q, 1, D), dtype=torch.float32, device=device)
        lse_inf = torch.full((B_sz, H_q, 1), -float("inf"), dtype=torch.float32, device=device)
        return (out_zero, lse_inf) if return_lse else out_zero.to(q.dtype)

    if k_norm.ndim == 3:
        k_norm = k_norm.unsqueeze(-1)
    if v_norm.ndim == 3:
        v_norm = v_norm.unsqueeze(-1)

    use_bf16 = _resolve_use_bf16_dot(q, use_bf16_dot)
    mm_dtype = torch.bfloat16 if use_bf16 else torch.float32

    rht = _get_rht_matrices(codec, device)
    q_k_mat = rht["k_fwd"][layer_idx]
    q_v_inv_mat = rht["v_inv"][layer_idx]
    c_tuple = rht["c_tuple"]

    # Rotate q once into Pi_K space: [B, H_q, D] @ [D, D]
    qf_3d = q[:, :, 0, :].float()  # [B, H_q, D]
    q_rot = torch.matmul(qf_3d, q_k_mat).view(B_sz, H_kv, n_rep, D).to(mm_dtype).contiguous()

    has_k_bias = k_bias is not None
    half_d = D // 2
    if has_k_bias:
        if inv_freq is None:
            raise ValueError("inv_freq is required when k_bias is provided")
        kb = k_bias.to(device=device, dtype=torch.float32).reshape(1, H_kv, 1, D)
        q_dec = qf_3d.view(B_sz, H_kv, n_rep, D)
        q1, q2 = q_dec[..., :half_d], q_dec[..., half_d:]
        b1, b2 = kb[..., :half_d], kb[..., half_d:]
        ascale = float(attention_scaling)
        qb_cos = ((q1 * b1 + q2 * b2) * ascale).contiguous()
        qb_sin = ((q2 * b1 - q1 * b2) * ascale).contiguous()
        inv_freq_t = inv_freq.to(device=device, dtype=torch.float32).contiguous()
    else:
        qb_cos = q_rot
        qb_sin = q_rot
        inv_freq_t = q_rot

    if num_splits is None:
        base_splits = _choose_num_splits(K_len, None)
        n_splits = max(4, base_splits // max(1, B_sz // 2)) if B_sz >= 4 else base_splits
    else:
        n_splits = max(1, int(num_splits))

    dec_block_n = int(block_n) if block_n is not None else 32
    dec_block_n = max(16, dec_block_n)
    split_size = triton.cdiv(K_len, n_splits)
    if split_size > dec_block_n:
        split_size = triton.cdiv(split_size, dec_block_n) * dec_block_n
        n_splits = triton.cdiv(K_len, split_size)

    block_h = 16
    num_hg = triton.cdiv(n_rep, block_h)

    skey = (B_sz, H_kv, n_rep, int(n_splits), D, str(device))
    scratch = _SPLITK_U32_SCRATCH.get(skey)
    if scratch is None:
        part_m = torch.empty((B_sz, H_kv, n_rep, int(n_splits)), dtype=torch.float32, device=device)
        part_l = torch.empty((B_sz, H_kv, n_rep, int(n_splits)), dtype=torch.float32, device=device)
        part_acc = torch.empty((B_sz, H_kv, n_rep, int(n_splits), D), dtype=torch.float32, device=device)
        o_rot_buf = torch.empty((B_sz, H_q, D), dtype=torch.float32, device=device)
        lse_buf = torch.empty((B_sz, H_q), dtype=torch.float32, device=device)
        _SPLITK_U32_SCRATCH[skey] = (part_m, part_l, part_acc, o_rot_buf, lse_buf)
    else:
        part_m, part_l, part_acc, o_rot_buf, lse_buf = scratch

    kernels = _get_triton_kernels()
    kernel = kernels["decode_splitk_u32"]
    reduce_kernel = kernels["reduce_splitk_u32"]

    stages = int(num_stages) if q.is_cuda else 1
    grid = (B_sz * H_kv * num_hg, int(n_splits))
    kernel[grid](
        q_rot,
        qb_cos,
        qb_sin,
        inv_freq_t,
        k_planes,
        k_norm,
        v_planes,
        v_norm,
        part_m,
        part_l,
        part_acc,
        K_len,
        int(pos_offset),
        split_size,
        B_sz,
        H_kv,
        n_rep,
        num_hg,
        int(n_splits),
        attn_scale,
        q_rot.stride(0),
        q_rot.stride(1),
        q_rot.stride(2),
        qb_cos.stride(0) if has_k_bias else 0,
        qb_cos.stride(1) if has_k_bias else 0,
        qb_cos.stride(2) if has_k_bias else 0,
        k_planes.stride(0),
        k_planes.stride(1),
        k_planes.stride(2),
        k_planes.stride(3),
        k_norm.stride(0),
        k_norm.stride(1),
        k_norm.stride(2),
        v_planes.stride(0),
        v_planes.stride(1),
        v_planes.stride(2),
        v_planes.stride(3),
        v_norm.stride(0),
        v_norm.stride(1),
        v_norm.stride(2),
        part_m.stride(0),
        part_m.stride(1),
        part_m.stride(2),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        part_acc.stride(3),
        *c_tuple,
        *c_tuple,
        HEAD_DIM=D,
        HALF_D=half_d,
        W_WORDS=D // 32,
        BLOCK_H=block_h,
        BLOCK_N=dec_block_n,
        USE_BF16_DOT=use_bf16,
        HAS_K_BIAS=has_k_bias,
        num_warps=int(num_warps),
        num_stages=stages,
    )

    n_splits_pad = 1 << (int(n_splits) - 1).bit_length()
    reduce_kernel[(B_sz * H_q,)](
        part_m,
        part_l,
        part_acc,
        o_rot_buf,
        lse_buf,
        H_q,
        n_rep,
        int(n_splits),
        part_m.stride(0),
        part_m.stride(1),
        part_m.stride(2),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        part_acc.stride(3),
        o_rot_buf.stride(0),
        o_rot_buf.stride(1),
        lse_buf.stride(0),
        HEAD_DIM=D,
        NUM_SPLITS_PAD=max(4, n_splits_pad),
        num_warps=2,
    )

    out = torch.matmul(o_rot_buf, q_v_inv_mat).view(B_sz, H_q, 1, D)
    if v_bias is not None:
        vb = v_bias.to(device=device, dtype=torch.float32).reshape(1, H_kv, 1, D)
        if n_rep > 1:
            vb = vb.repeat_interleave(n_rep, dim=1)
        out = out + vb

    if return_lse:
        return out, lse_buf.clone().view(B_sz, H_q, 1)
    return out.to(q.dtype)


def _batched_bf16_live_attention_lse(
    q: Any,
    bf16_k: Any,
    bf16_v: Any,
    *,
    scale: float,
    live_mask: Any = None,
) -> tuple[Any, Any]:
    """Batched exact IEEE FP32 attention over per-slot BF16 live decode tails
    (`q: [B, H_q, 1, D]`, `bf16_k/v: [B, H_kv, L_tail, D]`) returning `(out_fp32, lse_fp32)`.
    """
    import torch

    _, H_q, _, _ = q.shape
    H_kv = int(bf16_k.shape[1])
    n_rep = H_q // H_kv
    kf = bf16_k.repeat_interleave(n_rep, dim=1).float() if n_rep > 1 else bf16_k.float()
    vf = bf16_v.repeat_interleave(n_rep, dim=1).float() if n_rep > 1 else bf16_v.float()

    prev_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
    try:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        scores = torch.matmul(q.float(), kf.transpose(-1, -2)) * float(scale)
        if live_mask is not None:
            scores = scores.masked_fill(~live_mask, -float("inf"))
        m = scores.amax(dim=-1, keepdim=True)
        m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        p = torch.exp(scores - m_safe)
        if live_mask is not None:
            p = torch.where(live_mask, p, torch.zeros_like(p))
        l = p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        out = torch.matmul(p, vf) / l
        lse = (m_safe + torch.log(l)).squeeze(-1)
        if live_mask is not None:
            has_any = live_mask.any(dim=-1).expand_as(lse)
            lse = torch.where(has_any, lse, torch.full_like(lse, -float("inf")))
        return out, lse
    finally:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _normalize_shared_u32_pool(
    k_planes: Any,
    k_norm: Any,
    v_planes: Any,
    v_norm: Any,
) -> tuple[Any, Any, Any, Any]:
    """Normalize shared 3-bit pool tensors to `[H_kv, 3, W_WORDS, N_total]` and `[H_kv, N_total]`."""
    if k_planes.ndim == 5:
        if int(k_planes.shape[0]) != 1:
            raise ValueError(f"Shared broadcast pool expects leading dim 1 or 4D, got {tuple(k_planes.shape)}")
        k_planes = k_planes[0]
    if v_planes.ndim == 5:
        if int(v_planes.shape[0]) != 1:
            raise ValueError(f"Shared broadcast pool expects leading dim 1 or 4D, got {tuple(v_planes.shape)}")
        v_planes = v_planes[0]
    if k_norm.ndim == 4:
        k_norm = k_norm[0].squeeze(-1)
    elif k_norm.ndim == 3:
        k_norm = k_norm[0] if int(k_norm.shape[0]) == 1 and int(k_norm.shape[1]) == int(k_planes.shape[0]) else k_norm.squeeze(-1)
    if v_norm.ndim == 4:
        v_norm = v_norm[0].squeeze(-1)
    elif v_norm.ndim == 3:
        v_norm = v_norm[0] if int(v_norm.shape[0]) == 1 and int(v_norm.shape[1]) == int(v_planes.shape[0]) else v_norm.squeeze(-1)
    return k_planes, k_norm, v_planes, v_norm


def dual_kv_3bit_parallel_broadcast_decode(
    q: Any,
    k_planes: Any,
    k_norm: Any,
    v_planes: Any,
    v_norm: Any,
    page_stream_ids: Any,
    codec: DualKV3BitCodec,
    *,
    layer_idx: int,
    slot_ids: Any = None,
    token_pos_ids: Any = None,
    bf16_live_k: Any = None,
    bf16_live_v: Any = None,
    bf16_live_mask: Any = None,
    scale: float | None = None,
    k_bias: Any = None,
    v_bias: Any = None,
    inv_freq: Any = None,
    pos_offset: int = 0,
    attention_scaling: float = 1.0,
    num_splits: int | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    use_bf16_dot: bool | None = None,
    num_warps: int | None = None,
    num_stages: int = 2,
    return_lse: bool = False,
) -> Any:
    """ParallelPrompting (KVH-204) Single-Read `stream_id` Broadcast 3-Bit Dual-KV Decode.

    Reads the shared 3-bit `.kvimage` (`stream_id == 0`) from HBM into SRAM EXACTLY ONCE per
    decode step across all `B` concurrent Action Cartridges (grid `(H_kv, num_splits)` when
    `B * G_q <= 128`, e.g. `B = 16, G_q = 7 -> 112 <= 128`), enforces zero-bleed isolation
    via `visible = (p_sid == 0) | (p_sid == slot + 1)`, and optionally merges each slot's
    private BF16 live decode tail via `merge_two_pool_lse`.
    """
    import torch
    import triton

    B_sz, H_q, C, D = q.shape
    if C != 1:
        raise ValueError(f"dual_kv_3bit_parallel_broadcast_decode requires C == 1, got C={C}")
    if D not in (64, 128, 256):
        raise ValueError(f"Supported head_dim in (64, 128, 256), got D={D}")

    kp, kn, vp, vn = _normalize_shared_u32_pool(k_planes, k_norm, v_planes, v_norm)
    H_kv = int(kp.shape[0])
    N_total = int(kp.shape[3])
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    n_rep = H_q // H_kv
    M_total = B_sz * n_rep
    device = q.device
    attn_scale = float(scale) if scale is not None else (D ** -0.5)

    if N_total == 0:
        out_zero = torch.zeros((B_sz, H_q, 1, D), dtype=torch.float32, device=device)
        lse_inf = torch.full((B_sz, H_q, 1), -float("inf"), dtype=torch.float32, device=device)
        if bf16_live_k is not None and bf16_live_v is not None and int(bf16_live_k.shape[2]) > 0:
            o_live, lse_live = _batched_bf16_live_attention_lse(
                q, bf16_live_k, bf16_live_v, scale=attn_scale, live_mask=bf16_live_mask
            )
            return (o_live, lse_live) if return_lse else o_live.to(q.dtype)
        return (out_zero, lse_inf) if return_lse else out_zero.to(q.dtype)

    use_bf16 = _resolve_use_bf16_dot(q, use_bf16_dot)
    mm_dtype = torch.bfloat16 if use_bf16 else torch.float32

    rht = _get_rht_matrices(codec, device)
    q_k_mat = rht["k_fwd"][layer_idx]
    q_v_inv_mat = rht["v_inv"][layer_idx]
    c_tuple = rht["c_tuple"]

    # Rotate q into Pi_K space and lay out as [H_kv, B * n_rep, D] so each KV head sees all B slots
    qf_3d = q[:, :, 0, :].float()  # [B, H_q, D]
    q_rot = (
        torch.matmul(qf_3d, q_k_mat)
        .view(B_sz, H_kv, n_rep, D)
        .transpose(0, 1)
        .reshape(H_kv, M_total, D)
        .to(mm_dtype)
        .contiguous()
    )

    has_k_bias = k_bias is not None
    has_pos_ids = token_pos_ids is not None
    half_d = D // 2
    if has_k_bias:
        if inv_freq is None:
            raise ValueError("inv_freq is required when k_bias is provided")
        kb = k_bias.to(device=device, dtype=torch.float32).reshape(H_kv, 1, D)
        q_dec = qf_3d.view(B_sz, H_kv, n_rep, D).transpose(0, 1).reshape(H_kv, M_total, D)
        q1, q2 = q_dec[..., :half_d], q_dec[..., half_d:]
        b1, b2 = kb[..., :half_d], kb[..., half_d:]
        ascale = float(attention_scaling)
        qb_cos = ((q1 * b1 + q2 * b2) * ascale).contiguous()
        qb_sin = ((q2 * b1 - q1 * b2) * ascale).contiguous()
        inv_freq_t = inv_freq.to(device=device, dtype=torch.float32).contiguous()
    else:
        qb_cos = q_rot
        qb_sin = q_rot
        inv_freq_t = q_rot

    n_splits = _choose_num_splits(N_total, num_splits)
    dec_block_n = max(16, int(block_n) if block_n is not None else 32)
    split_size = triton.cdiv(N_total, n_splits)
    if split_size > dec_block_n:
        split_size = triton.cdiv(split_size, dec_block_n) * dec_block_n
        n_splits = triton.cdiv(N_total, split_size)

    if block_m is None:
        m_pow2 = 1 << (max(16, M_total) - 1).bit_length()
        dec_block_m = min(128, m_pow2)
    else:
        dec_block_m = max(16, int(block_m))
    num_m_blocks = triton.cdiv(M_total, dec_block_m)

    skey = (B_sz, H_kv, n_rep, int(n_splits), D, str(device))
    scratch = _SPLITK_BROADCAST_SCRATCH.get(skey)
    if scratch is None:
        part_m = torch.empty((H_kv, M_total, int(n_splits)), dtype=torch.float32, device=device)
        part_l = torch.empty((H_kv, M_total, int(n_splits)), dtype=torch.float32, device=device)
        part_acc = torch.empty((H_kv, M_total, int(n_splits), D), dtype=torch.float32, device=device)
        o_rot_buf = torch.empty((B_sz, H_q, D), dtype=torch.float32, device=device)
        lse_buf = torch.empty((B_sz, H_q), dtype=torch.float32, device=device)
        default_slot_ids = (
            torch.arange(B_sz, dtype=torch.int32, device=device)
            .repeat_interleave(n_rep)
            .contiguous()
        )
        _SPLITK_BROADCAST_SCRATCH[skey] = (
            part_m,
            part_l,
            part_acc,
            o_rot_buf,
            lse_buf,
            default_slot_ids,
        )
    else:
        part_m, part_l, part_acc, o_rot_buf, lse_buf, default_slot_ids = scratch

    if slot_ids is None:
        slot_ids_t = default_slot_ids
    else:
        sid_in = slot_ids.to(device=device, dtype=torch.int32).reshape(-1)
        if int(sid_in.numel()) == B_sz:
            slot_ids_t = sid_in.repeat_interleave(n_rep).contiguous()
        elif int(sid_in.numel()) == M_total:
            slot_ids_t = sid_in.contiguous()
        else:
            raise ValueError(
                f"slot_ids must have length B={B_sz} or B*n_rep={M_total}, got {int(sid_in.numel())}"
            )

    p_sid_t = page_stream_ids.to(device=device, dtype=torch.int32).reshape(-1).contiguous()
    pos_ids_t = (
        token_pos_ids.to(device=device, dtype=torch.int32).reshape(-1).contiguous()
        if has_pos_ids
        else p_sid_t
    )

    kernels = _get_triton_kernels()
    kernel = kernels["decode_splitk_u32_broadcast"]
    reduce_kernel = kernels["reduce_splitk_broadcast"]

    warps = int(num_warps) if num_warps is not None else (8 if dec_block_m >= 128 else 4)
    stages = 1 if (not q.is_cuda or dec_block_m >= 128) else int(num_stages)
    grid = (H_kv * num_m_blocks, int(n_splits))

    kernel[grid](
        q_rot,
        qb_cos,
        qb_sin,
        inv_freq_t,
        slot_ids_t,
        kp,
        kn,
        vp,
        vn,
        p_sid_t,
        pos_ids_t,
        part_m,
        part_l,
        part_acc,
        N_total,
        int(pos_offset),
        split_size,
        M_total,
        num_m_blocks,
        int(n_splits),
        attn_scale,
        q_rot.stride(0),
        q_rot.stride(1),
        qb_cos.stride(0) if has_k_bias else 0,
        qb_cos.stride(1) if has_k_bias else 0,
        kp.stride(0),
        kp.stride(1),
        kp.stride(2),
        kn.stride(0),
        kn.stride(1),
        vp.stride(0),
        vp.stride(1),
        vp.stride(2),
        vn.stride(0),
        vn.stride(1),
        part_m.stride(0),
        part_m.stride(1),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        *c_tuple,
        *c_tuple,
        HEAD_DIM=D,
        HALF_D=half_d,
        W_WORDS=D // 32,
        BLOCK_M=dec_block_m,
        BLOCK_N=dec_block_n,
        USE_BF16_DOT=use_bf16,
        HAS_K_BIAS=has_k_bias,
        HAS_POS_IDS=has_pos_ids,
        num_warps=warps,
        num_stages=stages,
    )

    n_splits_pad = 1 << (int(n_splits) - 1).bit_length()
    reduce_kernel[(H_kv * M_total,)](
        part_m,
        part_l,
        part_acc,
        o_rot_buf,
        lse_buf,
        M_total,
        n_rep,
        int(n_splits),
        part_m.stride(0),
        part_m.stride(1),
        part_acc.stride(0),
        part_acc.stride(1),
        part_acc.stride(2),
        o_rot_buf.stride(0),
        o_rot_buf.stride(1),
        lse_buf.stride(0),
        HEAD_DIM=D,
        NUM_SPLITS_PAD=max(4, n_splits_pad),
        num_warps=2,
    )

    out_3b = torch.matmul(o_rot_buf, q_v_inv_mat).view(B_sz, H_q, 1, D)
    if v_bias is not None:
        vb = v_bias.to(device=device, dtype=torch.float32).reshape(1, H_kv, 1, D)
        if n_rep > 1:
            vb = vb.repeat_interleave(n_rep, dim=1)
        out_3b = out_3b + vb
    lse_3b = lse_buf.clone().view(B_sz, H_q, 1)

    if bf16_live_k is not None and bf16_live_v is not None and int(bf16_live_k.shape[2]) > 0:
        o_live, lse_live = _batched_bf16_live_attention_lse(
            q, bf16_live_k, bf16_live_v, scale=attn_scale, live_mask=bf16_live_mask
        )
        merged = merge_two_pool_lse(out_3b, lse_3b, o_live, lse_live, torch.float32 if return_lse else q.dtype)
        if return_lse:
            m_c = torch.maximum(lse_3b, lse_live)
            m_s = torch.where(torch.isfinite(m_c), m_c, torch.zeros_like(m_c))
            lse_m = m_s + torch.log(
                (
                    torch.where(torch.isfinite(lse_3b), torch.exp(lse_3b - m_s), torch.zeros_like(m_s))
                    + torch.where(torch.isfinite(lse_live), torch.exp(lse_live - m_s), torch.zeros_like(m_s))
                ).clamp(min=1e-12)
            )
            return merged, lse_m
        return merged

    if return_lse:
        return out_3b, lse_3b
    return out_3b.to(q.dtype)


def reference_parallel_broadcast_attention(
    q: Any,
    k_planes: Any,
    k_norm: Any,
    v_planes: Any,
    v_norm: Any,
    page_stream_ids: Any,
    codec: DualKV3BitCodec,
    *,
    layer_idx: int,
    slot_ids: Any = None,
    token_pos_ids: Any = None,
    bf16_live_k: Any = None,
    bf16_live_v: Any = None,
    bf16_live_mask: Any = None,
    scale: float | None = None,
    k_bias: Any = None,
    v_bias: Any = None,
    inv_freq: Any = None,
    pos_offset: int = 0,
    attention_scaling: float = 1.0,
    return_lse: bool = False,
) -> Any:
    """Exact IEEE FP32 PyTorch reference verifier for `dual_kv_3bit_parallel_broadcast_decode`.

    Dequantizes the shared 3-bit pool to FP32, applies exact per-token RoPE `k_bias` & `v_bias`
    restore, masks attention per slot via `(page_stream_ids == 0) | (page_stream_ids == slot + 1)`,
    and optionally merges per-slot BF16 live tails via `merge_two_pool_lse`.
    """
    import torch

    B_sz, H_q, C, D = q.shape
    if C != 1:
        raise ValueError(f"reference_parallel_broadcast_attention requires C == 1, got C={C}")
    kp, kn, vp, vn = _normalize_shared_u32_pool(k_planes, k_norm, v_planes, v_norm)
    H_kv = int(kp.shape[0])
    N_total = int(kp.shape[3])
    n_rep = H_q // H_kv
    device = q.device
    attn_scale = float(scale) if scale is not None else (D ** -0.5)

    k_dec = decode_dual_kv_u32_planes_torch(kp.unsqueeze(0), kn.unsqueeze(0), codec, layer_idx=layer_idx, kind="k")
    v_dec = decode_dual_kv_u32_planes_torch(vp.unsqueeze(0), vn.unsqueeze(0), codec, layer_idx=layer_idx, kind="v")

    if k_bias is not None:
        if inv_freq is None:
            raise ValueError("inv_freq is required when k_bias is provided")
        if token_pos_ids is not None:
            pos_ids = token_pos_ids.to(device=device, dtype=torch.long).reshape(-1)
        else:
            pos_ids = torch.arange(pos_offset, pos_offset + N_total, device=device, dtype=torch.long)
        cos, sin = compute_rope_cos_sin_from_inv_freq(
            pos_ids, inv_freq.to(device), attention_scaling=attention_scaling, dtype=torch.float32
        )
        kb = k_bias.to(device=device, dtype=torch.float32).reshape(1, H_kv, 1, D).expand(1, H_kv, N_total, D)
        k_dec = k_dec + _apply_rope_neox(kb, cos, sin)

    if v_bias is not None:
        vb = v_bias.to(device=device, dtype=torch.float32).reshape(1, H_kv, 1, D)
        v_dec = v_dec + vb

    kf = k_dec.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_dec  # [1, H_q, N_total, D]
    vf = v_dec.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_dec  # [1, H_q, N_total, D]

    p_sid = page_stream_ids.to(device=device, dtype=torch.int64).reshape(1, 1, 1, N_total)
    if slot_ids is None:
        s_vec = torch.arange(B_sz, device=device, dtype=torch.int64).view(B_sz, 1, 1, 1)
    else:
        s_in = slot_ids.to(device=device, dtype=torch.int64).reshape(-1)
        if int(s_in.numel()) == B_sz:
            s_vec = s_in.view(B_sz, 1, 1, 1)
        else:
            s_vec = s_in.view(B_sz, n_rep)[:, 0].view(B_sz, 1, 1, 1)
    visible = (p_sid == 0) | (p_sid == (s_vec + 1))  # [B, 1, 1, N_total]

    prev_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
    try:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        scores = torch.matmul(q.float(), kf.transpose(-1, -2)) * attn_scale  # [B, H_q, 1, N_total]
        scores = scores.masked_fill(~visible, -float("inf"))
        m = scores.amax(dim=-1, keepdim=True)
        m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        p = torch.where(visible, torch.exp(scores - m_safe), torch.zeros_like(scores))
        l = p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        out_3b = torch.matmul(p, vf) / l
        lse_3b = (m_safe + torch.log(l)).squeeze(-1)
        has_any = visible.any(dim=-1).expand_as(lse_3b)
        lse_3b = torch.where(has_any, lse_3b, torch.full_like(lse_3b, -float("inf")))
    finally:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    if bf16_live_k is not None and bf16_live_v is not None and int(bf16_live_k.shape[2]) > 0:
        o_live, lse_live = _batched_bf16_live_attention_lse(
            q, bf16_live_k, bf16_live_v, scale=attn_scale, live_mask=bf16_live_mask
        )
        merged = merge_two_pool_lse(out_3b, lse_3b, o_live, lse_live, torch.float32 if return_lse else q.dtype)
        if return_lse:
            m_c = torch.maximum(lse_3b, lse_live)
            m_s = torch.where(torch.isfinite(m_c), m_c, torch.zeros_like(m_c))
            lse_m = m_s + torch.log(
                (
                    torch.where(torch.isfinite(lse_3b), torch.exp(lse_3b - m_s), torch.zeros_like(m_s))
                    + torch.where(torch.isfinite(lse_live), torch.exp(lse_live - m_s), torch.zeros_like(m_s))
                ).clamp(min=1e-12)
            )
            return merged, lse_m
        return merged

    if return_lse:
        return out_3b, lse_3b
    return out_3b.to(q.dtype)


def dual_kv_decode_reference_pytorch(
    q: Any,
    k_idx: Any,
    k_norm: Any,
    v_idx: Any,
    v_norm: Any,
    codec: DualKV3BitCodec,
    *,
    layer_idx: int,
    scale: float | None = None,
    k_bias: Any = None,
    v_bias: Any = None,
    inv_freq: Any = None,
    pos_offset: int = 0,
    attention_scaling: float = 1.0,
    return_lse: bool = False,
) -> Any:
    """Exact IEEE FP32 PyTorch reference for `dual_kv_decode_pure3b_triton` (dequantizes K/V to FP32)."""
    import torch

    _, H_q, C, D = q.shape
    H_kv = int(k_idx.shape[1])
    K_len = int(k_idx.shape[4]) if k_idx.ndim == 5 else int(k_idx.shape[2])
    n_rep = H_q // H_kv
    attn_scale = float(scale) if scale is not None else (D ** -0.5)

    kn = k_norm.squeeze(-1) if k_norm.ndim == 4 else k_norm
    vn = v_norm.squeeze(-1) if v_norm.ndim == 4 else v_norm
    k_dec = codec.decode_torch(k_idx, kn, layer_idx=layer_idx, kind="k")  # [1, H_kv, K_len, D] fp32
    v_dec = codec.decode_torch(v_idx, vn, layer_idx=layer_idx, kind="v")  # [1, H_kv, K_len, D] fp32

    if k_bias is not None:
        if inv_freq is None:
            raise ValueError("inv_freq is required when k_bias is provided")
        pos_ids = torch.arange(pos_offset, pos_offset + K_len, device=q.device, dtype=torch.long)
        cos, sin = compute_rope_cos_sin_from_inv_freq(
            pos_ids, inv_freq.to(q.device), attention_scaling=attention_scaling, dtype=torch.float32
        )
        kb = k_bias.to(device=q.device, dtype=torch.float32).reshape(1, H_kv, 1, D).expand(1, H_kv, K_len, D)
        k_dec = k_dec + _apply_rope_neox(kb, cos, sin)

    if v_bias is not None:
        vb = v_bias.to(device=q.device, dtype=torch.float32).reshape(1, H_kv, 1, D)
        v_dec = v_dec + vb

    kf = k_dec.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_dec
    vf = v_dec.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_dec

    prev_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
    try:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        scores = torch.matmul(q.float(), kf.transpose(-1, -2)) * attn_scale
        m = scores.amax(dim=-1, keepdim=True)
        m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        p = torch.exp(scores - m_safe)
        l = p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        out = torch.matmul(p, vf) / l
        lse = (m_safe + torch.log(l)).squeeze(-1)
    finally:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    if return_lse:
        return out, lse
    return out.to(q.dtype)


def dual_kv_prefill_chunked_3bit_lse(
    q: Any,
    k_idx: Any,
    k_norm: Any,
    v_idx: Any,
    v_norm: Any,
    codec: DualKV3BitCodec,
    *,
    layer_idx: int,
    scale: float,
    k_bias: Any = None,
    v_bias: Any = None,
    inv_freq: Any = None,
    pos_offset: int = 0,
    attention_scaling: float = 1.0,
    k_tile: int = 2048,
) -> tuple[Any, Any]:
    """Memory-bounded (`O(k_tile)` temp workspace) exact attention for `C > 1` queries attending
    to `K_len` packed 3-bit tokens (strictly prior -> non-causal), returning `(out_fp32, lse_fp32)`.
    Never materializes a full-context BF16 K/V tensor in HBM.
    """
    import torch

    _, H_q, C, D = q.shape
    H_kv = int(k_idx.shape[1])
    K_len = int(k_idx.shape[4]) if k_idx.ndim == 5 else int(k_idx.shape[2])
    n_rep = H_q // H_kv
    device = q.device

    if K_len == 0:
        return (
            torch.zeros((1, H_q, C, D), dtype=torch.float32, device=device),
            torch.full((1, H_q, C), -float("inf"), dtype=torch.float32, device=device),
        )

    qf = q.float()
    kn_all = k_norm.squeeze(-1) if k_norm.ndim == 4 else k_norm
    vn_all = v_norm.squeeze(-1) if v_norm.ndim == 4 else v_norm

    kb_view = k_bias.to(device=device, dtype=torch.float32).reshape(1, H_kv, 1, D) if k_bias is not None else None
    inv_f = inv_freq.to(device=device, dtype=torch.float32) if inv_freq is not None else None

    m_acc = torch.full((1, H_q, C, 1), -float("inf"), dtype=torch.float32, device=device)
    l_acc = torch.zeros((1, H_q, C, 1), dtype=torch.float32, device=device)
    o_acc = torch.zeros((1, H_q, C, D), dtype=torch.float32, device=device)

    prev_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
    try:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        for start in range(0, K_len, int(k_tile)):
            end = min(K_len, start + int(k_tile))
            if k_idx.ndim == 5:
                kt = decode_dual_kv_u32_planes_torch(
                    k_idx[:, :, :, :, start:end], kn_all[:, :, start:end], codec, layer_idx=layer_idx, kind="k"
                )
                vt = decode_dual_kv_u32_planes_torch(
                    v_idx[:, :, :, :, start:end], vn_all[:, :, start:end], codec, layer_idx=layer_idx, kind="v"
                )
            else:
                kt = codec.decode_torch(
                    k_idx[:, :, start:end, :], kn_all[:, :, start:end], layer_idx=layer_idx, kind="k"
                )
                vt = codec.decode_torch(
                    v_idx[:, :, start:end, :], vn_all[:, :, start:end], layer_idx=layer_idx, kind="v"
                )
            if kb_view is not None and inv_f is not None:
                pos_ids = torch.arange(pos_offset + start, pos_offset + end, device=device, dtype=torch.long)
                cos, sin = compute_rope_cos_sin_from_inv_freq(
                    pos_ids, inv_f, attention_scaling=attention_scaling, dtype=torch.float32
                )
                kt = kt + _apply_rope_neox(kb_view.expand(1, H_kv, end - start, D), cos, sin)
            kf = kt.repeat_interleave(n_rep, dim=1) if n_rep > 1 else kt
            vf = vt.repeat_interleave(n_rep, dim=1) if n_rep > 1 else vt

            scores = torch.matmul(qf, kf.transpose(-1, -2)) * float(scale)
            blk_m = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_acc, blk_m)
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.where(torch.isfinite(m_acc), torch.exp(m_acc - m_safe), torch.zeros_like(m_acc))
            p = torch.exp(scores - m_safe)
            l_acc = l_acc * alpha + p.sum(dim=-1, keepdim=True)
            o_acc = o_acc * alpha + torch.matmul(p, vf)
            m_acc = m_new
    finally:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    out = o_acc / l_acc.clamp(min=1e-12)
    if v_bias is not None:
        vb = v_bias.to(device=device, dtype=torch.float32).reshape(1, H_kv, 1, D)
        if n_rep > 1:
            vb = vb.repeat_interleave(n_rep, dim=1)
        out = out + vb
    lse = (m_acc + torch.log(l_acc.clamp(min=1e-12))).squeeze(-1)
    return out, lse


# ---------------------------------------------------------------------------
# 5. Pre-Allocated Zero-Copy 3-Bit Dual-KV Cache (`PreallocDualKV3BitCache`)
# ---------------------------------------------------------------------------
@dataclass
class DualKVLiveSnapshot:
    """Zero-copy O(1) snapshot of the BF16 live tail lengths for multi-query branching."""

    bf16_live_len: dict[int, int]
    layer_len: dict[int, int]


class PreallocDualKV3BitCache:
    """Pre-allocated GPU VRAM cache keeping packed 3-bit Lloyd-Max `K` & `V` resident
    for all transformer layers plus a small exact BF16 live tail pool.

    Duck-types HuggingFace `Cache` (`get_seq_length`, `get_usable_length`,
    `get_max_cache_shape`, `get_mask_sizes`) across both `transformers 4.x` and `5.x`.
    """

    def __init__(
        self,
        geometry: DualKVGeometry,
        *,
        device: Any = "cpu",
        model_dtype: Any = None,
        max_3bit_seq_len: int = 0,
        bf16_live_cap: int = 1024,
        base_seed: int = DEFAULT_BASE_SEED,
        codec: DualKV3BitCodec | None = None,
        k_biases: Sequence[Any] | None = None,
        v_biases: Sequence[Any] | None = None,
        inv_freq: Any = None,
        attention_scaling: float = 1.0,
        pos_offset: int = 0,
        packing: str = "uint8",
    ) -> None:
        import torch

        if packing not in ("uint8", "uint32"):
            raise ValueError(f"Unsupported packing={packing!r}; expected 'uint8' or 'uint32'")
        self.packing = str(packing)
        self.geometry = geometry
        self.device = torch.device(device)
        self.model_dtype = model_dtype if model_dtype is not None else torch.bfloat16
        self.num_layers = int(geometry.num_layers)
        self.num_kv_heads = int(geometry.num_kv_heads)
        self.head_dim = int(geometry.head_dim)
        self.packed_cols = int(geometry.packed_dim_bytes)
        self.codec = codec or DualKV3BitCodec(self.head_dim, num_layers=self.num_layers, base_seed=base_seed)

        self.k_biases: list[Any] = [
            (b.detach().to(device=self.device, dtype=torch.float32).reshape(self.num_kv_heads, self.head_dim) if b is not None else None)
            for b in (k_biases if k_biases is not None else [None] * self.num_layers)
        ]
        self.v_biases: list[Any] = [
            (b.detach().to(device=self.device, dtype=torch.float32).reshape(self.num_kv_heads, self.head_dim) if b is not None else None)
            for b in (v_biases if v_biases is not None else [None] * self.num_layers)
        ]
        if inv_freq is not None:
            self.inv_freq = inv_freq.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
        else:
            half_d = self.head_dim // 2
            self.inv_freq = 1.0 / (
                float(geometry.rope_theta) ** (torch.arange(0, half_d, device=self.device, dtype=torch.float32) * 2.0 / self.head_dim)
            )
        self.attention_scaling = float(attention_scaling)
        self.pos_offset = int(pos_offset)

        self.layer_len: dict[int, int] = {li: 0 for li in range(self.num_layers)}
        self.cap: dict[int, int] = {li: 0 for li in range(self.num_layers)}
        self.buf_k: dict[int, dict[str, Any]] = {}
        self.buf_v: dict[int, dict[str, Any]] = {}

        self.bf16_live_len: dict[int, int] = {li: 0 for li in range(self.num_layers)}
        self.bf16_live_cap: dict[int, int] = {li: 0 for li in range(self.num_layers)}
        self.bf16_live_k: dict[int, Any] = {}
        self.bf16_live_v: dict[int, Any] = {}

        # Active ingest mode controlled by FusedDualKVAttentionContext ("bf16_live" or "3bit")
        self.ingest_mode: str = "bf16_live"
        self.use_bf16_dot: bool | None = None
        self.num_splits: int | None = None
        self.block_n: int = 64 if self.packing == "uint32" else 32
        self.cuda_graph_state: dict[str, Any] | None = None

        for li in range(self.num_layers):
            if max_3bit_seq_len > 0:
                self._alloc_3bit_buf(li, int(max_3bit_seq_len))
            if bf16_live_cap > 0:
                self._ensure_bf16_live_cap(li, int(bf16_live_cap))

    @classmethod
    def from_hf_model(
        cls,
        model: Any,
        *,
        max_3bit_seq_len: int = 0,
        bf16_live_cap: int = 1024,
        base_seed: int = DEFAULT_BASE_SEED,
        subtract_proj_bias: bool = True,
        model_id: str | None = None,
        packing: str = "uint8",
    ) -> PreallocDualKV3BitCache:
        """Construct a `PreallocDualKV3BitCache` bound to a HuggingFace Qwen2/Llama/Mistral model."""
        from .dual_kv_paging import _get_kv_biases, _get_rotary_emb

        geom = DualKVGeometry.from_hf_config(model.config, model_id=model_id)
        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        if subtract_proj_bias:
            k_biases, v_biases = _get_kv_biases(model, geom)
        else:
            k_biases = [None] * geom.num_layers
            v_biases = [None] * geom.num_layers
        rotary_emb = _get_rotary_emb(model)
        inv_freq = getattr(rotary_emb, "inv_freq", None)
        attn_scaling = float(getattr(rotary_emb, "attention_scaling", 1.0))
        return cls(
            geom,
            device=dev,
            model_dtype=dtype,
            max_3bit_seq_len=max_3bit_seq_len,
            bf16_live_cap=bf16_live_cap,
            base_seed=base_seed,
            k_biases=k_biases,
            v_biases=v_biases,
            inv_freq=inv_freq,
            attention_scaling=attn_scaling,
            packing=packing,
        )

    def _alloc_3bit_buf(self, li: int, cap: int) -> None:
        import torch

        H = self.num_kv_heads
        dev = self.device
        if self.packing == "uint32":
            w_words = self.head_dim // 32
            self.buf_k[li] = {
                "idx_p": torch.empty((1, H, 3, w_words, cap), dtype=torch.int32, device=dev),
                "k_norm": torch.empty((1, H, cap, 1), dtype=torch.float16, device=dev),
            }
            self.buf_v[li] = {
                "idx_p": torch.empty((1, H, 3, w_words, cap), dtype=torch.int32, device=dev),
                "v_norm": torch.empty((1, H, cap, 1), dtype=torch.float16, device=dev),
            }
        else:
            P = self.packed_cols
            self.buf_k[li] = {
                "idx_p": torch.empty((1, H, cap, P), dtype=torch.uint8, device=dev),
                "k_norm": torch.empty((1, H, cap, 1), dtype=torch.float16, device=dev),
            }
            self.buf_v[li] = {
                "idx_p": torch.empty((1, H, cap, P), dtype=torch.uint8, device=dev),
                "v_norm": torch.empty((1, H, cap, 1), dtype=torch.float16, device=dev),
            }
        self.cap[li] = cap

    def _ensure_3bit_cap(self, li: int, need: int) -> None:
        cur_cap = self.cap[li]
        if need <= cur_cap:
            return
        cur_len = self.layer_len[li]
        new_cap = max(cur_cap * 2 if cur_cap > 0 else 4096, need)
        old_k = self.buf_k.get(li)
        old_v = self.buf_v.get(li)
        self._alloc_3bit_buf(li, new_cap)
        if old_k is not None and cur_len > 0:
            if self.packing == "uint32":
                self.buf_k[li]["idx_p"][:, :, :, :, :cur_len].copy_(old_k["idx_p"][:, :, :, :, :cur_len])
                self.buf_v[li]["idx_p"][:, :, :, :, :cur_len].copy_(old_v["idx_p"][:, :, :, :, :cur_len])
            else:
                self.buf_k[li]["idx_p"][:, :, :cur_len].copy_(old_k["idx_p"][:, :, :cur_len])
                self.buf_v[li]["idx_p"][:, :, :cur_len].copy_(old_v["idx_p"][:, :, :cur_len])
            self.buf_k[li]["k_norm"][:, :, :cur_len, :].copy_(old_k["k_norm"][:, :, :cur_len, :])
            self.buf_v[li]["v_norm"][:, :, :cur_len, :].copy_(old_v["v_norm"][:, :, :cur_len, :])
        del old_k, old_v

    def _ensure_bf16_live_cap(self, li: int, need: int) -> None:
        import torch

        cur_cap = self.bf16_live_cap[li]
        if need <= cur_cap:
            return
        cur_len = self.bf16_live_len[li]
        new_cap = max(cur_cap * 2 if cur_cap > 0 else 512, need)
        old_k = self.bf16_live_k.get(li)
        old_v = self.bf16_live_v.get(li)
        self.bf16_live_k[li] = torch.zeros(
            (1, self.num_kv_heads, new_cap, self.head_dim), dtype=self.model_dtype, device=self.device
        )
        self.bf16_live_v[li] = torch.zeros(
            (1, self.num_kv_heads, new_cap, self.head_dim), dtype=self.model_dtype, device=self.device
        )
        if old_k is not None and cur_len > 0:
            self.bf16_live_k[li][:, :, :cur_len, :].copy_(old_k[:, :, :cur_len, :])
            self.bf16_live_v[li][:, :, :cur_len, :].copy_(old_v[:, :, :cur_len, :])
        self.bf16_live_cap[li] = new_cap
        del old_k, old_v

    def append_3bit_post_rope(
        self,
        layer_idx: int,
        k_roped: Any,
        v_raw: Any,
        *,
        pos_start: int | None = None,
    ) -> None:
        """Subtract `R(pos) k_bias` and `v_bias`, quantize to 3-bit Lloyd-Max, and append to `buf_k/buf_v`."""
        import torch

        li = int(layer_idx)
        pos = self.layer_len[li]
        c = int(k_roped.shape[2])
        self._ensure_3bit_cap(li, pos + c)

        kf = k_roped.float()
        vf = v_raw.float()
        kb = self.k_biases[li]
        vb = self.v_biases[li]
        if kb is not None:
            p0 = (self.pos_offset + pos) if pos_start is None else int(pos_start)
            pos_ids = torch.arange(p0, p0 + c, device=kf.device, dtype=torch.long)
            cos, sin = compute_rope_cos_sin_from_inv_freq(
                pos_ids, self.inv_freq, attention_scaling=self.attention_scaling, dtype=torch.float32
            )
            kb_exp = kb.view(1, self.num_kv_heads, 1, self.head_dim).expand(1, self.num_kv_heads, c, self.head_dim)
            kf = kf - _apply_rope_neox(kb_exp, cos, sin)
        if vb is not None:
            vf = vf - vb.view(1, self.num_kv_heads, 1, self.head_dim)

        if self.packing == "uint32":
            kp, kn = encode_dual_kv_u32_planes_torch(kf, self.codec, layer_idx=li, kind="k")
            vp, vn = encode_dual_kv_u32_planes_torch(vf, self.codec, layer_idx=li, kind="v")
            self.buf_k[li]["idx_p"][:, :, :, :, pos : pos + c].copy_(kp)
            self.buf_k[li]["k_norm"][:, :, pos : pos + c, 0].copy_(kn)
            self.buf_v[li]["idx_p"][:, :, :, :, pos : pos + c].copy_(vp)
            self.buf_v[li]["v_norm"][:, :, pos : pos + c, 0].copy_(vn)
        else:
            kp, kn = self.codec.encode_torch(kf, layer_idx=li, kind="k")
            vp, vn = self.codec.encode_torch(vf, layer_idx=li, kind="v")
            self.buf_k[li]["idx_p"][:, :, pos : pos + c, :].copy_(kp)
            self.buf_k[li]["k_norm"][:, :, pos : pos + c, 0].copy_(kn)
            self.buf_v[li]["idx_p"][:, :, pos : pos + c, :].copy_(vp)
            self.buf_v[li]["v_norm"][:, :, pos : pos + c, 0].copy_(vn)
        self.layer_len[li] = pos + c

    def append_bf16_live(self, layer_idx: int, k_roped: Any, v_raw: Any) -> tuple[Any, Any]:
        li = int(layer_idx)
        pos = self.bf16_live_len[li]
        c = int(k_roped.shape[2])
        self._ensure_bf16_live_cap(li, pos + c)
        self.bf16_live_k[li][:, :, pos : pos + c, :].copy_(k_roped.to(self.model_dtype))
        self.bf16_live_v[li][:, :, pos : pos + c, :].copy_(v_raw.to(self.model_dtype))
        self.bf16_live_len[li] = pos + c
        return self.bf16_live_k[li][:, :, : pos + c, :], self.bf16_live_v[li][:, :, : pos + c, :]

    def get_3bit_views(self, layer_idx: int) -> tuple[Any, Any, Any, Any] | None:
        li = int(layer_idx)
        n = self.layer_len[li]
        if n <= 0 or li not in self.buf_k:
            return None
        if self.packing == "uint32":
            return (
                self.buf_k[li]["idx_p"][:, :, :, :, :n],
                self.buf_k[li]["k_norm"][:, :, :n, :],
                self.buf_v[li]["idx_p"][:, :, :, :, :n],
                self.buf_v[li]["v_norm"][:, :, :n, :],
            )
        return (
            self.buf_k[li]["idx_p"][:, :, :n],
            self.buf_k[li]["k_norm"][:, :, :n, :],
            self.buf_v[li]["idx_p"][:, :, :n],
            self.buf_v[li]["v_norm"][:, :, :n, :],
        )

    def get_bf16_live_views(self, layer_idx: int) -> tuple[Any, Any] | None:
        li = int(layer_idx)
        n = self.bf16_live_len[li]
        if n <= 0 or li not in self.bf16_live_k:
            return None
        return self.bf16_live_k[li][:, :, :n, :], self.bf16_live_v[li][:, :, :n, :]

    def snapshot_live_state(self) -> DualKVLiveSnapshot:
        return DualKVLiveSnapshot(
            bf16_live_len=dict(self.bf16_live_len),
            layer_len=dict(self.layer_len),
        )

    def restore_live_state(self, snap: DualKVLiveSnapshot) -> None:
        self.bf16_live_len = dict(snap.bf16_live_len)
        self.layer_len = dict(snap.layer_len)

    def active_bytes_breakdown(self) -> dict[str, Any]:
        return compute_dual_kv_active_bytes(
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            paged_3bit_tokens=self.layer_len.get(0, 0),
            bf16_live_tokens=self.bf16_live_len.get(0, 0),
        )

    def memory_mib(self) -> float:
        return float(self.active_bytes_breakdown()["total_active_mib"])

    # -- HuggingFace `Cache` duck-typing (transformers 4.x & 5.x) -----------
    def get_seq_length(self, layer_idx: int = 0) -> int:
        li = int(layer_idx)
        return int(self.layer_len.get(li, 0) + self.bf16_live_len.get(li, 0))

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_max_cache_shape(self, layer_idx: int = 0) -> int | None:
        return None

    def get_max_length(self) -> int | None:
        return None

    def get_mask_sizes(self, cache_position: Any, layer_idx: int = 0) -> tuple[int, int]:
        q_len = int(cache_position) if isinstance(cache_position, int) else int(cache_position.shape[0])
        kv_length = q_len + self.get_seq_length(layer_idx)
        return kv_length, 0

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    @property
    def is_initialized(self) -> bool:
        return self.get_seq_length(0) > 0

    @property
    def is_sliding(self) -> list[bool]:
        return [False] * self.num_layers


# ---------------------------------------------------------------------------
# 6. Qwen2 / Llama Attention Hook Context Manager (Fused 3-Bit Decode + Chunked Prefill)
# ---------------------------------------------------------------------------
class FusedDualKVAttentionContext:
    """Context manager hooking every decoder layer's `self_attn.forward` on a HuggingFace
    Qwen2/Llama/Mistral model to run fused Split-K Triton 3-bit Dual-KV decode directly
    against `PreallocDualKV3BitCache` (zero full-BF16 KV materialization).
    """

    def __init__(self, model: Any, cache: PreallocDualKV3BitCache) -> None:
        self.model = model
        self.cache = cache
        self._orig_forwards: list[tuple[Any, Any]] = []

    def __enter__(self) -> FusedDualKVAttentionContext:
        from .dual_kv_paging import _get_decoder_layers

        layers = _get_decoder_layers(self.model)
        cache = self.cache

        for li, layer in enumerate(layers):
            attn = layer.self_attn
            orig_fwd = attn.forward
            self._orig_forwards.append((attn, orig_fwd))

            def _make_patched(mod: Any, layer_idx: int, fallback: Any):
                def _patched_forward(
                    hidden_states: Any,
                    position_embeddings: tuple[Any, Any] | None = None,
                    attention_mask: Any = None,
                    past_key_values: Any = None,
                    past_key_value: Any = None,
                    **kwargs: Any,
                ) -> tuple[Any, Any]:
                    pkv = past_key_values if past_key_values is not None else past_key_value
                    if pkv is not cache:
                        return fallback(
                            hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=attention_mask,
                            past_key_values=past_key_values,
                            **kwargs,
                        )

                    input_shape = hidden_states.shape[:-1]
                    bsz, seq_len = int(input_shape[0]), int(input_shape[1])
                    if bsz != 1:
                        raise ValueError(f"FusedDualKVAttentionContext currently supports batch_size=1, got {bsz}")

                    head_dim = int(mod.head_dim)
                    hidden_shape = (*input_shape, -1, head_dim)
                    q = mod.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    k = mod.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    v = mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    if getattr(mod, "q_norm", None) is not None:
                        q = mod.q_norm(q)
                    if getattr(mod, "k_norm", None) is not None:
                        k = mod.k_norm(k)

                    if position_embeddings is None:
                        raise ValueError("position_embeddings=(cos, sin) required for FusedDualKVAttentionContext")
                    cos, sin = position_embeddings
                    # Ensure cos/sin broadcast cleanly to [1, H, C, D]
                    if cos.ndim == 3:
                        cos = cos.unsqueeze(1)
                        sin = sin.unsqueeze(1)
                    q = _apply_rope_neox(q, cos, sin)
                    k = _apply_rope_neox(k, cos, sin)

                    scale = float(getattr(mod, "scaling", head_dim ** -0.5))

                    if cache.ingest_mode == "3bit":
                        # Chunked 3-bit prefill: attend to (BF16 live header + prior 3-bit + causal current chunk),
                        # then immediately quantize (k, v) to 3-bit and discard BF16 chunk!
                        o_cur, lse_cur = _bf16_live_attention_lse(q, k, v, scale=scale, causal_from_end=True)
                        o_merged, lse_merged = o_cur, lse_cur

                        live_views = cache.get_bf16_live_views(layer_idx)
                        if live_views is not None:
                            lk, lv = live_views
                            o_live, lse_live = _bf16_live_attention_lse(
                                q, lk, lv, scale=scale, causal_from_end=False
                            )
                            o_merged = merge_two_pool_lse(o_merged, lse_merged, o_live, lse_live, q.dtype)
                            # Update combined LSE for potential 3rd pool
                            import torch

                            m_c = torch.maximum(lse_merged, lse_live)
                            m_s = torch.where(torch.isfinite(m_c), m_c, torch.zeros_like(m_c))
                            lse_merged = m_s + torch.log(
                                (
                                    torch.where(torch.isfinite(lse_merged), torch.exp(lse_merged - m_s), torch.zeros_like(m_s))
                                    + torch.where(torch.isfinite(lse_live), torch.exp(lse_live - m_s), torch.zeros_like(m_s))
                                ).clamp(min=1e-12)
                            )

                        views3 = cache.get_3bit_views(layer_idx)
                        if views3 is not None:
                            ki, kn, vi, vn = views3
                            o_3b, lse_3b = dual_kv_prefill_chunked_3bit_lse(
                                q,
                                ki,
                                kn,
                                vi,
                                vn,
                                cache.codec,
                                layer_idx=layer_idx,
                                scale=scale,
                                k_bias=cache.k_biases[layer_idx],
                                v_bias=cache.v_biases[layer_idx],
                                inv_freq=cache.inv_freq,
                                pos_offset=cache.pos_offset,
                                attention_scaling=cache.attention_scaling,
                            )
                            o_merged = merge_two_pool_lse(o_merged, lse_merged, o_3b, lse_3b, q.dtype)
                        else:
                            o_merged = o_merged.to(q.dtype)

                        cur_pos = cache.pos_offset + cache.layer_len[layer_idx]
                        cache.append_3bit_post_rope(layer_idx, k, v, pos_start=cur_pos)
                        attn_out = o_merged
                    else:
                        # Standard live-tail mode: append (k, v) to BF16 live pool and merge with 3-bit pool
                        cg = cache.cuda_graph_state
                        if cg is not None and seq_len == 1:
                            import torch

                            live_cap = int(cg["live_cap"])
                            live_pos = cg["live_pos"]
                            live_mask = cg["live_mask"]
                            lk_buf = cache.bf16_live_k[layer_idx][:, :, :live_cap, :]
                            lv_buf = cache.bf16_live_v[layer_idx][:, :, :live_cap, :]
                            lk_buf.index_copy_(2, live_pos, k.to(cache.model_dtype))
                            lv_buf.index_copy_(2, live_pos, v.to(cache.model_dtype))
                            H_q_l = int(q.shape[1])
                            H_kv_l = int(lk_buf.shape[1])
                            n_rep_l = H_q_l // H_kv_l
                            kf_l = lk_buf.repeat_interleave(n_rep_l, dim=1).float() if n_rep_l > 1 else lk_buf.float()
                            vf_l = lv_buf.repeat_interleave(n_rep_l, dim=1).float() if n_rep_l > 1 else lv_buf.float()
                            scores_l = torch.matmul(q.float(), kf_l.transpose(-1, -2)) * float(scale)
                            scores_l = scores_l.masked_fill(~live_mask, -float("inf"))
                            m_l = scores_l.amax(dim=-1, keepdim=True)
                            m_l_safe = torch.where(torch.isfinite(m_l), m_l, torch.zeros_like(m_l))
                            p_l = torch.exp(scores_l - m_l_safe)
                            p_l = torch.where(live_mask, p_l, torch.zeros_like(p_l))
                            l_l = p_l.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                            o_live = torch.matmul(p_l, vf_l) / l_l
                            lse_live = (m_l_safe + torch.log(l_l)).squeeze(-1)
                        else:
                            lk, lv = cache.append_bf16_live(layer_idx, k, v)
                            o_live, lse_live = _bf16_live_attention_lse(
                                q, lk, lv, scale=scale, causal_from_end=(seq_len > 1)
                            )
                        views3 = cache.get_3bit_views(layer_idx)
                        if views3 is None:
                            attn_out = o_live.to(q.dtype)
                        else:
                            ki, kn, vi, vn = views3
                            if seq_len == 1:
                                if cache.packing == "uint32":
                                    o_3b, lse_3b = dual_kv_decode_u32_triton(
                                        q,
                                        ki,
                                        kn,
                                        vi,
                                        vn,
                                        cache.codec,
                                        layer_idx=layer_idx,
                                        scale=scale,
                                        k_bias=cache.k_biases[layer_idx],
                                        v_bias=cache.v_biases[layer_idx],
                                        inv_freq=cache.inv_freq,
                                        pos_offset=cache.pos_offset,
                                        attention_scaling=cache.attention_scaling,
                                        num_splits=cache.num_splits,
                                        block_n=cache.block_n,
                                        use_bf16_dot=cache.use_bf16_dot,
                                        return_lse=True,
                                    )
                                else:
                                    o_3b, lse_3b = dual_kv_decode_pure3b_triton(
                                        q,
                                        ki,
                                        kn,
                                        vi,
                                        vn,
                                        cache.codec,
                                        layer_idx=layer_idx,
                                        scale=scale,
                                        k_bias=cache.k_biases[layer_idx],
                                        v_bias=cache.v_biases[layer_idx],
                                        inv_freq=cache.inv_freq,
                                        pos_offset=cache.pos_offset,
                                        attention_scaling=cache.attention_scaling,
                                        num_splits=cache.num_splits,
                                        block_n=cache.block_n,
                                        use_bf16_dot=cache.use_bf16_dot,
                                        return_lse=True,
                                    )
                            else:
                                o_3b, lse_3b = dual_kv_prefill_chunked_3bit_lse(
                                    q,
                                    ki,
                                    kn,
                                    vi,
                                    vn,
                                    cache.codec,
                                    layer_idx=layer_idx,
                                    scale=scale,
                                    k_bias=cache.k_biases[layer_idx],
                                    v_bias=cache.v_biases[layer_idx],
                                    inv_freq=cache.inv_freq,
                                    pos_offset=cache.pos_offset,
                                    attention_scaling=cache.attention_scaling,
                                )
                            attn_out = merge_two_pool_lse(o_live, lse_live, o_3b, lse_3b, q.dtype)

                    attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                    attn_out = mod.o_proj(attn_out)
                    return attn_out, None

                return _patched_forward

            attn.forward = _make_patched(attn, li, orig_fwd)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for attn, orig_fwd in self._orig_forwards:
            attn.forward = orig_fwd
        self._orig_forwards.clear()


# ---------------------------------------------------------------------------
# 7. CUDAGraph Decode Wrapper for `PreallocDualKV3BitCache` (Zero Python Overhead)
# ---------------------------------------------------------------------------
class DualKV3BitCUDAGraphDecoder:
    """Captures a full-model single-token decode step over `PreallocDualKV3BitCache`
    into a single `torch.cuda.CUDAGraph` replay, eliminating 28-layer Python dispatch
    overhead while keeping exact active KV VRAM compression (`5.12x` on 3-bit pool).

    Must be used inside an active `FusedDualKVAttentionContext(model, cache)`.
    """

    def __init__(
        self,
        model: Any,
        cache: PreallocDualKV3BitCache,
        *,
        live_cap: int | None = None,
    ) -> None:
        import torch

        self.model = model
        self.cache = cache
        self.device = cache.device
        if self.device.type != "cuda":
            raise ValueError("DualKV3BitCUDAGraphDecoder requires a CUDA device")

        cur_live = max(cache.bf16_live_len.values()) if cache.bf16_live_len else 0
        cap = int(live_cap) if live_cap is not None else max(cur_live + 128, cache.bf16_live_cap.get(0, 1024))
        for li in range(cache.num_layers):
            cache._ensure_bf16_live_cap(li, cap)
            cur_l = cache.bf16_live_len.get(li, 0)
            if cur_l < cap:
                cache.bf16_live_k[li][:, :, cur_l:cap, :].zero_()
                cache.bf16_live_v[li][:, :, cur_l:cap, :].zero_()
        self.live_cap = cap

        self._static_input_ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._static_pos_ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._static_cache_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._static_live_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._arange_live = torch.arange(cap, dtype=torch.long, device=self.device).view(1, 1, 1, cap)
        self._static_live_mask = torch.zeros((1, 1, 1, cap), dtype=torch.bool, device=self.device)
        self._static_logits: Any = None
        self._graph: Any = None
        self.captured: bool = False
        self.capture_error: str | None = None

    def capture(self, sample_token_id: int, sample_pos_id: int, sample_live_pos: int) -> bool:
        """Warm up and capture the full-model decode step into a `torch.cuda.CUDAGraph`."""
        import torch

        self._static_input_ids.fill_(int(sample_token_id))
        self._static_pos_ids.fill_(int(sample_pos_id))
        self._static_cache_pos.fill_(int(sample_pos_id))
        self._static_live_pos.fill_(int(sample_live_pos))

        self.cache.cuda_graph_state = {
            "live_cap": self.live_cap,
            "live_pos": self._static_live_pos,
            "live_mask": self._static_live_mask,
        }

        def _run_step() -> Any:
            self._static_live_mask.copy_(self._arange_live <= self._static_live_pos.view(1, 1, 1, 1))
            out = self.model(
                input_ids=self._static_input_ids,
                position_ids=self._static_pos_ids,
                cache_position=self._static_cache_pos,
                past_key_values=self.cache,
                use_cache=True,
            )
            return out.logits[:, -1, :]

        try:
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s), torch.inference_mode():
                for _ in range(3):
                    _ = _run_step()
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.inference_mode():
                self._static_logits = _run_step()
            torch.cuda.synchronize(self.device)
            self._graph = g
            self.captured = True
            self.capture_error = None
            return True
        except Exception as exc:
            self._graph = None
            self.captured = False
            self.capture_error = f"{type(exc).__name__}: {exc}"
            self.cache.cuda_graph_state = None
            return False

    def step(self, token_id: int, pos_id: int, live_pos: int) -> Any:
        """Execute one captured decode step and return `[1, vocab_size]` logits."""
        import torch

        if not self.captured or self._graph is None:
            raise RuntimeError(f"CUDAGraph not captured ({self.capture_error})")
        self._static_input_ids.fill_(int(token_id))
        self._static_pos_ids.fill_(int(pos_id))
        self._static_cache_pos.fill_(int(pos_id))
        self._static_live_pos.fill_(int(live_pos))
        with torch.inference_mode():
            self._graph.replay()
        return self._static_logits

    def close(self) -> None:
        self.cache.cuda_graph_state = None
        self._graph = None
        self.captured = False


__all__ = [
    "DualKV3BitCUDAGraphDecoder",
    "DualKVLiveSnapshot",
    "FusedDualKVAttentionContext",
    "PreallocDualKV3BitCache",
    "compute_dual_kv_active_bytes",
    "compute_rope_cos_sin_from_inv_freq",
    "decode_dual_kv_u32_planes_torch",
    "dual_kv_3bit_parallel_broadcast_decode",
    "dual_kv_decode_pure3b_triton",
    "dual_kv_decode_reference_pytorch",
    "dual_kv_decode_u32_triton",
    "dual_kv_prefill_chunked_3bit_lse",
    "encode_dual_kv_u32_planes_torch",
    "merge_two_pool_lse",
    "pack_3bit_u32_planes_torch",
    "reference_parallel_broadcast_attention",
    "repack_u8_to_u32_planes_torch",
    "unpack_3bit_u32_planes_torch",
]
