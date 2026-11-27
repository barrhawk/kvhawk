#!/usr/bin/env python3
"""Stage 1: Fused Triton TurboQuant Attention + Pre-Allocated Zero-Copy KV Cache.

Replaces eager PyTorch `unpack_2bit` / `unpack_3bit` / `unpack_1bit_signs` materialization
with register-level fused unpacking inside Triton online-softmax attention kernels:
  1. `PreallocTurboQuantKVCache`: contiguous exponential-growth KV buffers with exact
     `snapshot_state()` / `restore_state()` for zero-copy multi-query branching.
  2. `_tq_decode_splitk_kernel`: Split-K FlashDecoding for `C == 1` (`num_splits` parallel
     over `K_len`, grouped across GQA query heads `BLOCK_H=16`).
  3. `_tq_prefill_kernel`: Tiled causal/non-causal prefill for `C > 1` with causal early-exit,
     hoisted `v_norm` scaling, and branchless register centroid lookup.
"""
from __future__ import annotations

import os
import time
from collections import UserDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

import gemma4_1m_yarn_delta_pt as YD
import gemma4_turboquant_paging_pt as TQ


# ---------------------------------------------------------------------------
# 1. Pre-Allocated Zero-Copy TurboQuant KV Cache (with Snapshot / Restore)
# ---------------------------------------------------------------------------
class PreallocTurboQuantKVCache:
    """Stores sliding layers in O(1) ring/slice window and global layers in pre-allocated
    contiguous TurboQuant buffers (avoiding quadratic `torch.cat` reallocations).
    """

    def __init__(
        self,
        model: nn.Module,
        k_mse_bits: int = 2,
        v_mse_bits: int = 3,
        max_seq_len: int = 0,
    ):
        tm = YD.get_text_model(model)
        tc = tm.config
        self.kv_split = YD.get_kv_split_index(model)
        self.layer_types = list(tc.layer_types)
        self.sliding_window = int(tc.sliding_window)
        self.k_mse_bits = int(k_mse_bits)
        self.v_mse_bits = int(v_mse_bits)
        assert self.k_mse_bits in (2, 3) and self.v_mse_bits in (2, 3)

        self.seq_len = 0
        self.slide_k: dict[int, torch.Tensor] = {}
        self.slide_v: dict[int, torch.Tensor] = {}
        self.codecs: dict[int, TQ.TurboQuantCodec] = {}
        self.h_kv: dict[int, int] = {}
        self.layer_len: dict[int, int] = {}
        self.cap: dict[int, int] = {}
        self.buf_k: dict[int, dict[str, torch.Tensor]] = {}
        self.buf_v: dict[int, dict[str, torch.Tensor]] = {}

        dev = next(tm.parameters()).device
        self.device = dev
        for li in range(self.kv_split):
            if self.layer_types[li] == "full_attention":
                attn = tm.layers[li].self_attn
                hd = int(attn.head_dim)
                h_kv = int(attn.k_proj.out_features) // hd
                self.h_kv[li] = h_kv
                self.codecs[li] = TQ.TurboQuantCodec(
                    hd,
                    k_mse_bits=self.k_mse_bits,
                    v_mse_bits=self.v_mse_bits,
                    seed=1000 + li * 97,
                    device=dev,
                )
                self.layer_len[li] = 0
                self.cap[li] = 0
                if max_seq_len > 0:
                    self._alloc_layer_buf(li, int(max_seq_len))

    def _packed_cols(self, dim: int, bits: int) -> int:
        return (dim // 4) if bits == 2 else ((dim // 8) * 3)

    def _alloc_layer_buf(self, li: int, cap: int):
        hd = int(self.codecs[li].dim)
        h_kv = self.h_kv[li]
        k_cols = self._packed_cols(hd, self.k_mse_bits)
        v_cols = self._packed_cols(hd, self.v_mse_bits)
        qjl_cols = hd // 8
        dev = self.device
        self.buf_k[li] = {
            "idx_p": torch.empty((1, h_kv, cap, k_cols), dtype=torch.uint8, device=dev),
            "qjl_p": torch.empty((1, h_kv, cap, qjl_cols), dtype=torch.uint8, device=dev),
            "k_norm": torch.empty((1, h_kv, cap, 1), dtype=torch.float16, device=dev),
            "r_norm": torch.empty((1, h_kv, cap, 1), dtype=torch.float16, device=dev),
        }
        self.buf_v[li] = {
            "idx_p": torch.empty((1, h_kv, cap, v_cols), dtype=torch.uint8, device=dev),
            "v_norm": torch.empty((1, h_kv, cap, 1), dtype=torch.float16, device=dev),
        }
        self.cap[li] = cap

    def _ensure_cap(self, li: int, need: int):
        cur_cap = self.cap[li]
        if need <= cur_cap:
            return
        cur_len = self.layer_len[li]
        new_cap = max(cur_cap * 2 if cur_cap > 0 else 4096, need)
        old_k = self.buf_k.get(li)
        old_v = self.buf_v.get(li)
        self._alloc_layer_buf(li, new_cap)
        if old_k is not None and cur_len > 0:
            for fk, t in old_k.items():
                self.buf_k[li][fk][:, :, :cur_len, :].copy_(t[:, :, :cur_len, :])
            for fv, t in old_v.items():
                self.buf_v[li][fv][:, :, :cur_len, :].copy_(t[:, :, :cur_len, :])
        del old_k, old_v

    def get_global_views(self, li: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        n = self.layer_len[li]
        k_view = {fk: t[:, :, :n, :] for fk, t in self.buf_k[li].items()}
        v_view = {fv: t[:, :, :n, :] for fv, t in self.buf_v[li].items()}
        return k_view, v_view

    def update(self, li: int, k: torch.Tensor, v: torch.Tensor):
        if self.layer_types[li] == "sliding_attention":
            if li not in self.slide_k:
                ka, va = k, v
            else:
                ka = torch.cat([self.slide_k[li], k], dim=2)
                va = torch.cat([self.slide_v[li], v], dim=2)
            sw = self.sliding_window
            self.slide_k[li] = ka[:, :, -sw:, :].contiguous()
            self.slide_v[li] = va[:, :, -sw:, :].contiguous()
            return ka, va

        codec = self.codecs[li]
        pos = self.layer_len[li]
        c = int(k.shape[2])
        self._ensure_cap(li, pos + c)
        kp = codec.quantize_keys(k)
        vp = codec.quantize_values(v)
        bk = self.buf_k[li]
        bv = self.buf_v[li]
        for fk, val in kp.items():
            bk[fk][:, :, pos : pos + c, :].copy_(val)
        for fv, val in vp.items():
            bv[fv][:, :, pos : pos + c, :].copy_(val)
        self.layer_len[li] = pos + c
        return self.get_global_views(li)

    def memory_mib(self) -> float:
        """Exact active memory footprint in MiB (only active `[:layer_len]` slices + sliding buffers)."""
        tot = 0
        for t in list(self.slide_k.values()) + list(self.slide_v.values()):
            tot += t.numel() * t.element_size()
        for li in self.codecs:
            n = self.layer_len[li]
            if n <= 0:
                continue
            for t in list(self.buf_k[li].values()) + list(self.buf_v[li].values()):
                tot += t[:, :, :n, :].numel() * t.element_size()
        return tot / (1024.0 * 1024.0)

    def allocated_mib(self) -> float:
        """Full backing allocation footprint in MiB."""
        tot = 0
        for t in list(self.slide_k.values()) + list(self.slide_v.values()):
            tot += t.numel() * t.element_size()
        for li in self.buf_k:
            for t in list(self.buf_k[li].values()) + list(self.buf_v[li].values()):
                tot += t.numel() * t.element_size()
        return tot / (1024.0 * 1024.0)

    def snapshot_state(self) -> dict:
        """Lightweight snapshot for branching multiple queries from a single prefilled KV cache."""
        return {
            "seq_len": int(self.seq_len),
            "layer_len": dict(self.layer_len),
            "slide_k": {k: v.clone() for k, v in self.slide_k.items()},
            "slide_v": {k: v.clone() for k, v in self.slide_v.items()},
        }

    def restore_state(self, snap: dict):
        """Restore cache cursors and sliding window state to exact snapshot point."""
        self.seq_len = int(snap["seq_len"])
        self.layer_len = dict(snap["layer_len"])
        self.slide_k = {k: v.clone() for k, v in snap["slide_k"].items()}
        self.slide_v = {k: v.clone() for k, v in snap["slide_v"].items()}


# ---------------------------------------------------------------------------
# 2. Branchless Register Centroid & MMA Helpers (Universal Triton 3.x)
# ---------------------------------------------------------------------------
@triton.jit
def _lut2(idx, c0, c1, c2, c3):
    v01 = tl.where(idx == 0, c0, c1)
    v23 = tl.where(idx == 2, c2, c3)
    return tl.where(idx < 2, v01, v23)


@triton.jit
def _lut3(idx, c0, c1, c2, c3, c4, c5, c6, c7):
    v01 = tl.where(idx == 0, c0, c1)
    v23 = tl.where(idx == 2, c2, c3)
    v45 = tl.where(idx == 4, c4, c5)
    v67 = tl.where(idx == 6, c6, c7)
    v03 = tl.where(idx < 2, v01, v23)
    v47 = tl.where(idx < 6, v45, v67)
    return tl.where(idx < 4, v03, v47)


@triton.jit
def _dot_acc(a, b, acc, USE_BF16_DOT: tl.constexpr):
    if USE_BF16_DOT:
        out = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
    else:
        out = tl.dot(a, b, acc=acc, input_precision="ieee", out_dtype=tl.float32)
    return out


@triton.jit
def _v_lane_accum(
    p_v_mm,
    acc,
    alpha,
    packed_v,
    lane_idx: tl.constexpr,
    vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
    V_BITS: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    if V_BITS == 2:
        vals = _lut2((packed_v >> (lane_idx * 2)) & 3, vc0, vc1, vc2, vc3)
    else:
        vals = _lut3((packed_v >> (lane_idx * 3)) & 7, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7)
    if USE_BF16_DOT:
        v_mm = vals.to(tl.bfloat16)
    else:
        v_mm = vals
    return _dot_acc(p_v_mm, v_mm, acc * alpha[:, None], USE_BF16_DOT)


# ---------------------------------------------------------------------------
# 3. Kernel 1 (v2): Coalesced Split-K FlashDecoding (`C == 1`)
# ---------------------------------------------------------------------------
@triton.jit(
    do_not_specialize=(
        "K_len",
        "split_size",
        "num_splits",
        "stride_ki_h",
        "stride_kq_h",
        "stride_kn_h",
        "stride_rn_h",
        "stride_vi_h",
        "stride_vn_h",
        "stride_pm_hkv",
        "stride_pm_rep",
        "stride_pa_hkv",
        "stride_pa_rep",
    )
)
def _tq_decode_splitk_kernel(
    qr_planes_ptr,
    qj_planes_ptr,
    qj_sum_ptr,
    k_idx_ptr,
    k_qjl_ptr,
    k_norm_ptr,
    r_norm_ptr,
    v_idx_ptr,
    v_norm_ptr,
    part_m_ptr,
    part_l_ptr,
    part_acc_ptr,
    K_len,
    split_size,
    n_rep,
    num_hg,
    num_splits,
    scale,
    qjl_const,
    stride_qr_hkv,
    stride_qr_rep,
    stride_qr_lane,
    stride_qj_hkv,
    stride_qj_rep,
    stride_qj_lane,
    stride_qs_hkv,
    stride_qs_rep,
    stride_ki_h,
    stride_ki_t,
    stride_kq_h,
    stride_kq_t,
    stride_kn_h,
    stride_kn_t,
    stride_rn_h,
    stride_rn_t,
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
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_BITS: tl.constexpr,
    V_BITS: tl.constexpr,
    G_K: tl.constexpr,
    G_K_PAD: tl.constexpr,
    G_Q: tl.constexpr,
    G_Q_PAD: tl.constexpr,
    G_V: tl.constexpr,
    G_V_PAD: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    pid_hg = tl.program_id(0)
    split_id = tl.program_id(1)
    h_kv = pid_hg // num_hg
    hg = pid_hg % num_hg

    h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < n_rep

    split_start = split_id * split_size
    split_end = tl.minimum(K_len, split_start + split_size)

    ki_base = h_kv.to(tl.int64) * stride_ki_h
    kq_base = h_kv.to(tl.int64) * stride_kq_h
    kn_base = h_kv.to(tl.int64) * stride_kn_h
    rn_base = h_kv.to(tl.int64) * stride_rn_h
    vi_base = h_kv.to(tl.int64) * stride_vi_h
    vn_base = h_kv.to(tl.int64) * stride_vn_h

    qr_base = h_kv.to(tl.int64) * stride_qr_hkv + h_offs[:, None].to(tl.int64) * stride_qr_rep
    qj_base = h_kv.to(tl.int64) * stride_qj_hkv + h_offs[:, None].to(tl.int64) * stride_qj_rep
    qjs = tl.load(
        qj_sum_ptr + h_kv.to(tl.int64) * stride_qs_hkv + h_offs.to(tl.int64) * stride_qs_rep,
        mask=h_mask,
        other=0.0,
    ).to(tl.float32)

    gk_offs = tl.arange(0, G_K_PAD)
    gk_mask = gk_offs < G_K
    gq_offs = tl.arange(0, G_Q_PAD)
    gq_mask = gq_offs < G_Q
    gv_offs = tl.arange(0, G_V_PAD)
    gv_mask = gv_offs < G_V

    m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32)
    acc4 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32) if V_BITS == 3 else 0
    acc5 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32) if V_BITS == 3 else 0
    acc6 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32) if V_BITS == 3 else 0
    acc7 = tl.zeros((BLOCK_H, G_V_PAD), dtype=tl.float32) if V_BITS == 3 else 0

    for ks in range(split_start, split_end, BLOCK_N):
        k_offs = tl.arange(0, BLOCK_N).to(tl.int64) + ks
        k_mask = k_offs < split_end

        # 1. K-MSE dot product (coalesced byte read + sub-plane projection)
        dot_mse = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)
        if K_BITS == 2:
            bk = tl.load(
                k_idx_ptr + ki_base + k_offs[:, None] * stride_ki_t + gk_offs[None, :].to(tl.int64),
                mask=k_mask[:, None] & gk_mask[None, :],
                other=0,
            ).to(tl.int32)
            for s in tl.static_range(4):
                qr_s = tl.load(
                    qr_planes_ptr + qr_base + s * stride_qr_lane + gk_offs[None, :].to(tl.int64),
                    mask=h_mask[:, None] & gk_mask[None, :],
                    other=0.0,
                )
                ys = _lut2((bk >> (2 * s)) & 3, kc0, kc1, kc2, kc3)
                if USE_BF16_DOT:
                    ys_mm = ys.to(tl.bfloat16)
                else:
                    ys_mm = ys
                dot_mse = _dot_acc(qr_s, tl.trans(ys_mm), dot_mse, USE_BF16_DOT)
        else:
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
                ys = _lut3((kp24 >> (3 * s)) & 7, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
                if USE_BF16_DOT:
                    ys_mm = ys.to(tl.bfloat16)
                else:
                    ys_mm = ys
                dot_mse = _dot_acc(qr_s, tl.trans(ys_mm), dot_mse, USE_BF16_DOT)

        # 2. K-QJL dot product via algebraic 2 * <q, bits> - sum(q)
        bq = tl.load(
            k_qjl_ptr + kq_base + k_offs[:, None] * stride_kq_t + gq_offs[None, :].to(tl.int64),
            mask=k_mask[:, None] & gq_mask[None, :],
            other=0,
        ).to(tl.int32)
        dot_bits = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)
        for s in tl.static_range(8):
            qj_s = tl.load(
                qj_planes_ptr + qj_base + s * stride_qj_lane + gq_offs[None, :].to(tl.int64),
                mask=h_mask[:, None] & gq_mask[None, :],
                other=0.0,
            )
            bs = (bq >> s) & 1
            if USE_BF16_DOT:
                bs_mm = bs.to(tl.bfloat16)
            else:
                bs_mm = bs.to(tl.float32)
            dot_bits = _dot_acc(qj_s, tl.trans(bs_mm), dot_bits, USE_BF16_DOT)
        dot_qjl = 2.0 * dot_bits - qjs[:, None]

        # 3. Norms & online softmax update
        kn = tl.load(k_norm_ptr + kn_base + k_offs * stride_kn_t, mask=k_mask, other=0.0).to(tl.float32)
        rn = tl.load(r_norm_ptr + rn_base + k_offs * stride_rn_t, mask=k_mask, other=0.0).to(tl.float32)
        vn = tl.load(v_norm_ptr + vn_base + k_offs * stride_vn_t, mask=k_mask, other=0.0).to(tl.float32)

        scores = (dot_mse + dot_qjl * (qjl_const * rn[None, :])) * kn[None, :] * scale
        valid = h_mask[:, None] & k_mask[None, :]
        scores = tl.where(valid, scores, -float("inf"))

        blk_max = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, blk_max)
        m_safe = tl.where(m_new > -1e30, m_new, 0.0)
        alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
        p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_v = p * vn[None, :]
        if USE_BF16_DOT:
            p_v_mm = p_v.to(tl.bfloat16)
        else:
            p_v_mm = p_v

        # 4. V accumulation directly in de-interleaved sub-planes (zero duplicate byte reads)
        if V_BITS == 2:
            vp = tl.load(
                v_idx_ptr + vi_base + k_offs[:, None] * stride_vi_t + gv_offs[None, :].to(tl.int64),
                mask=k_mask[:, None] & gv_mask[None, :],
                other=0,
            ).to(tl.int32)
        else:
            base3v = gv_offs.to(tl.int64) * 3
            v_row = v_idx_ptr + vi_base + k_offs[:, None] * stride_vi_t
            vb0 = tl.load(v_row + base3v[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
            vb1 = tl.load(v_row + (base3v + 1)[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
            vb2 = tl.load(v_row + (base3v + 2)[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
            vp = vb0 | (vb1 << 8) | (vb2 << 16)

        acc0 = _v_lane_accum(p_v_mm, acc0, alpha, vp, 0, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
        acc1 = _v_lane_accum(p_v_mm, acc1, alpha, vp, 1, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
        acc2 = _v_lane_accum(p_v_mm, acc2, alpha, vp, 2, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
        acc3 = _v_lane_accum(p_v_mm, acc3, alpha, vp, 3, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
        if V_BITS == 3:
            acc4 = _v_lane_accum(p_v_mm, acc4, alpha, vp, 4, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
            acc5 = _v_lane_accum(p_v_mm, acc5, alpha, vp, 5, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
            acc6 = _v_lane_accum(p_v_mm, acc6, alpha, vp, 6, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
            acc7 = _v_lane_accum(p_v_mm, acc7, alpha, vp, 7, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, V_BITS, USE_BF16_DOT)
        m_i = m_new

    pm_ptrs = part_m_ptr + h_kv.to(tl.int64) * stride_pm_hkv + h_offs.to(tl.int64) * stride_pm_rep + split_id
    pl_ptrs = part_l_ptr + h_kv.to(tl.int64) * stride_pm_hkv + h_offs.to(tl.int64) * stride_pm_rep + split_id
    tl.store(pm_ptrs, m_i, mask=h_mask)
    tl.store(pl_ptrs, l_i, mask=h_mask)

    pa_base = (
        h_kv.to(tl.int64) * stride_pa_hkv
        + h_offs[:, None].to(tl.int64) * stride_pa_rep
        + split_id.to(tl.int64) * stride_pa_sp
    )
    pa_cols = gv_offs[None, :].to(tl.int64)
    pa_mask = h_mask[:, None] & gv_mask[None, :]
    tl.store(part_acc_ptr + pa_base + 0 * stride_pa_lane + pa_cols, acc0, mask=pa_mask)
    tl.store(part_acc_ptr + pa_base + 1 * stride_pa_lane + pa_cols, acc1, mask=pa_mask)
    tl.store(part_acc_ptr + pa_base + 2 * stride_pa_lane + pa_cols, acc2, mask=pa_mask)
    tl.store(part_acc_ptr + pa_base + 3 * stride_pa_lane + pa_cols, acc3, mask=pa_mask)
    if V_BITS == 3:
        tl.store(part_acc_ptr + pa_base + 4 * stride_pa_lane + pa_cols, acc4, mask=pa_mask)
        tl.store(part_acc_ptr + pa_base + 5 * stride_pa_lane + pa_cols, acc5, mask=pa_mask)
        tl.store(part_acc_ptr + pa_base + 6 * stride_pa_lane + pa_cols, acc6, mask=pa_mask)
        tl.store(part_acc_ptr + pa_base + 7 * stride_pa_lane + pa_cols, acc7, mask=pa_mask)


# ---------------------------------------------------------------------------
# 4. Kernels 2 & 3 (v2): 1-Pass Tile Unpack + Zero-Spill FlashAttention (`C > 1`)
# ---------------------------------------------------------------------------
@triton.jit(
    do_not_specialize=(
        "ks",
        "kb",
        "stride_ki_h",
        "stride_kq_h",
        "stride_kn_h",
        "stride_rn_h",
        "stride_vi_h",
        "stride_vn_h",
        "stride_kmo_h",
        "stride_kqo_h",
        "stride_vo_h",
    )
)
def _tq_unpack_kv_tile_kernel(
    k_idx_ptr,
    k_qjl_ptr,
    k_norm_ptr,
    r_norm_ptr,
    v_idx_ptr,
    v_norm_ptr,
    km_out_ptr,
    kq_out_ptr,
    v_out_ptr,
    ks,
    kb,
    scale,
    qjl_const,
    stride_ki_h,
    stride_ki_t,
    stride_kq_h,
    stride_kq_t,
    stride_kn_h,
    stride_kn_t,
    stride_rn_h,
    stride_rn_t,
    stride_vi_h,
    stride_vi_t,
    stride_vn_h,
    stride_vn_t,
    stride_kmo_h,
    stride_kmo_t,
    stride_kqo_h,
    stride_kqo_t,
    stride_vo_h,
    stride_vo_t,
    kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7,
    vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    K_BITS: tl.constexpr,
    V_BITS: tl.constexpr,
    G4: tl.constexpr,
    G8: tl.constexpr,
    USE_BF16: tl.constexpr,
):
    h_kv = tl.program_id(0)
    pid_t = tl.program_id(1)
    t_loc = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_loc < kb
    t_abs = ks.to(tl.int64) + t_loc.to(tl.int64)

    ki_base = h_kv.to(tl.int64) * stride_ki_h
    kq_base = h_kv.to(tl.int64) * stride_kq_h
    kn_base = h_kv.to(tl.int64) * stride_kn_h
    rn_base = h_kv.to(tl.int64) * stride_rn_h
    vi_base = h_kv.to(tl.int64) * stride_vi_h
    vn_base = h_kv.to(tl.int64) * stride_vn_h

    kn = tl.load(k_norm_ptr + kn_base + t_abs * stride_kn_t, mask=t_mask, other=0.0).to(tl.float32)
    rn = tl.load(r_norm_ptr + rn_base + t_abs * stride_rn_t, mask=t_mask, other=0.0).to(tl.float32)
    vn = tl.load(v_norm_ptr + vn_base + t_abs * stride_vn_t, mask=t_mask, other=0.0).to(tl.float32)
    k_scale = kn * scale
    qjl_scale = qjl_const * rn * k_scale

    # 1. Unpack & pre-scale K-MSE -> km_out
    km_base = h_kv.to(tl.int64) * stride_kmo_h + t_loc[:, None].to(tl.int64) * stride_kmo_t
    if K_BITS == 2:
        g4 = tl.arange(0, G4)
        bk = tl.load(
            k_idx_ptr + ki_base + t_abs[:, None] * stride_ki_t + g4[None, :].to(tl.int64),
            mask=t_mask[:, None],
            other=0,
        ).to(tl.int32)
        for s in tl.static_range(4):
            vals = _lut2((bk >> (2 * s)) & 3, kc0, kc1, kc2, kc3) * k_scale[:, None]
            if USE_BF16:
                v_cast = vals.to(tl.bfloat16)
            else:
                v_cast = vals
            d_out = g4 * 4 + s
            tl.store(km_out_ptr + km_base + d_out[None, :].to(tl.int64), v_cast, mask=t_mask[:, None])
    else:
        g8 = tl.arange(0, G8)
        base3k = g8.to(tl.int64) * 3
        k_row = k_idx_ptr + ki_base + t_abs[:, None] * stride_ki_t
        kb0 = tl.load(k_row + base3k[None, :], mask=t_mask[:, None], other=0).to(tl.int32)
        kb1 = tl.load(k_row + (base3k + 1)[None, :], mask=t_mask[:, None], other=0).to(tl.int32)
        kb2 = tl.load(k_row + (base3k + 2)[None, :], mask=t_mask[:, None], other=0).to(tl.int32)
        kp24 = kb0 | (kb1 << 8) | (kb2 << 16)
        for s in tl.static_range(8):
            vals = _lut3((kp24 >> (3 * s)) & 7, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7) * k_scale[:, None]
            if USE_BF16:
                v_cast = vals.to(tl.bfloat16)
            else:
                v_cast = vals
            d_out = g8 * 8 + s
            tl.store(km_out_ptr + km_base + d_out[None, :].to(tl.int64), v_cast, mask=t_mask[:, None])

    # 2. Unpack & pre-scale K-QJL -> kq_out
    kq_base_out = h_kv.to(tl.int64) * stride_kqo_h + t_loc[:, None].to(tl.int64) * stride_kqo_t
    g8q = tl.arange(0, G8)
    bq = tl.load(
        k_qjl_ptr + kq_base + t_abs[:, None] * stride_kq_t + g8q[None, :].to(tl.int64),
        mask=t_mask[:, None],
        other=0,
    ).to(tl.int32)
    for s in tl.static_range(8):
        bit = ((bq >> s) & 1).to(tl.float32) * 2.0 - 1.0
        vals = bit * qjl_scale[:, None]
        if USE_BF16:
            v_cast = vals.to(tl.bfloat16)
        else:
            v_cast = vals
        d_out = g8q * 8 + s
        tl.store(kq_out_ptr + kq_base_out + d_out[None, :].to(tl.int64), v_cast, mask=t_mask[:, None])

    # 3. Unpack & pre-scale V -> v_out
    vo_base = h_kv.to(tl.int64) * stride_vo_h + t_loc[:, None].to(tl.int64) * stride_vo_t
    if V_BITS == 2:
        g4v = tl.arange(0, G4)
        bv = tl.load(
            v_idx_ptr + vi_base + t_abs[:, None] * stride_vi_t + g4v[None, :].to(tl.int64),
            mask=t_mask[:, None],
            other=0,
        ).to(tl.int32)
        for s in tl.static_range(4):
            vals = _lut2((bv >> (2 * s)) & 3, vc0, vc1, vc2, vc3) * vn[:, None]
            if USE_BF16:
                v_cast = vals.to(tl.bfloat16)
            else:
                v_cast = vals
            d_out = g4v * 4 + s
            tl.store(v_out_ptr + vo_base + d_out[None, :].to(tl.int64), v_cast, mask=t_mask[:, None])
    else:
        g8v = tl.arange(0, G8)
        base3v = g8v.to(tl.int64) * 3
        v_row = v_idx_ptr + vi_base + t_abs[:, None] * stride_vi_t
        vb0 = tl.load(v_row + base3v[None, :], mask=t_mask[:, None], other=0).to(tl.int32)
        vb1 = tl.load(v_row + (base3v + 1)[None, :], mask=t_mask[:, None], other=0).to(tl.int32)
        vb2 = tl.load(v_row + (base3v + 2)[None, :], mask=t_mask[:, None], other=0).to(tl.int32)
        vp24 = vb0 | (vb1 << 8) | (vb2 << 16)
        for s in tl.static_range(8):
            vals = _lut3((vp24 >> (3 * s)) & 7, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7) * vn[:, None]
            if USE_BF16:
                v_cast = vals.to(tl.bfloat16)
            else:
                v_cast = vals
            d_out = g8v * 8 + s
            tl.store(v_out_ptr + vo_base + d_out[None, :].to(tl.int64), v_cast, mask=t_mask[:, None])


@triton.jit(
    do_not_specialize=(
        "M_sub",
        "kb",
        "K_len",
        "C",
        "ks",
        "qs",
        "stride_s_h",
        "stride_s_m",
        "stride_m_h",
        "stride_a_h",
    )
)
def _tq_online_softmax_inplace_kernel(
    scores_ptr,   # (H_kv, M_sub, kb) contiguous, overwritten in-place with p
    m_ptr,        # (H_kv, M_sub) float32, updated in-place
    l_ptr,        # (H_kv, M_sub) float32, updated in-place
    alpha_ptr,    # (H_kv, M_sub) float32, output
    M_sub,
    kb,
    K_len,
    C,
    ks,
    qs,
    n_rep,
    stride_s_h,
    stride_s_m,
    stride_m_h,
    stride_a_h,
    IS_FIRST_TILE: tl.constexpr,
    IS_CAUSAL_TILE: tl.constexpr,
    USE_BF16: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_id = tl.program_id(0)
    h_kv = row_id // M_sub
    r = row_id % M_sub

    row_base = h_kv.to(tl.int64) * stride_s_h + r.to(tl.int64) * stride_s_m
    ml_off = h_kv.to(tl.int64) * stride_m_h + r.to(tl.int64)
    a_off = h_kv.to(tl.int64) * stride_a_h + r.to(tl.int64)

    if IS_CAUSAL_TILE:
        q_pos_abs = (K_len - C) + qs + (r // n_rep)
        k_limit = tl.minimum(kb, tl.maximum(0, q_pos_abs - ks + 1))
    else:
        k_limit = kb

    # Pass 1: row max over [0, k_limit)
    row_max = -float("inf")
    for col in range(0, k_limit, BLOCK_N):
        c_offs = col + tl.arange(0, BLOCK_N)
        c_mask = c_offs < k_limit
        s_val = tl.load(
            scores_ptr + row_base + c_offs.to(tl.int64),
            mask=c_mask,
            other=-float("inf"),
        ).to(tl.float32)
        row_max = tl.maximum(row_max, tl.max(s_val, axis=0))

    if IS_FIRST_TILE:
        m_old = -float("inf")
        l_old = 0.0
    else:
        m_old = tl.load(m_ptr + ml_off)
        l_old = tl.load(l_ptr + ml_off)

    m_new = tl.maximum(m_old, row_max)
    m_safe = tl.where(m_new > -1e30, m_new, 0.0)
    alpha = tl.where(m_old > -1e30, tl.exp(m_old - m_safe), 0.0)

    # Pass 2: exp, sum, and in-place write p over [0, kb) (zero-fills masked tail >= k_limit)
    l_add = 0.0
    for col in range(0, kb, BLOCK_N):
        c_offs = col + tl.arange(0, BLOCK_N)
        in_kb = c_offs < kb
        valid = c_offs < k_limit
        s_val = tl.load(
            scores_ptr + row_base + c_offs.to(tl.int64),
            mask=valid,
            other=-float("inf"),
        ).to(tl.float32)
        p_val = tl.where(valid, tl.exp(s_val - m_safe), 0.0)
        l_add += tl.sum(p_val, axis=0)
        if USE_BF16:
            p_out = p_val.to(tl.bfloat16)
        else:
            p_out = p_val
        tl.store(scores_ptr + row_base + c_offs.to(tl.int64), p_out, mask=in_kb)

    tl.store(m_ptr + ml_off, m_new)
    tl.store(l_ptr + ml_off, l_old * alpha + l_add)
    tl.store(alpha_ptr + a_off, alpha)


# ---------------------------------------------------------------------------
# 5. Host Dispatchers (`C == 1` Split-K Decode & `C > 1` 2-Stage Prefill)
# ---------------------------------------------------------------------------
def _centroid_tuple8(t: torch.Tensor) -> tuple[float, ...]:
    vals = [float(x) for x in t.detach().cpu().tolist()]
    while len(vals) < 8:
        vals.append(0.0)
    return tuple(vals[:8])


def _resolve_use_bf16_dot(q: torch.Tensor, use_bf16_dot: bool | None) -> bool:
    if use_bf16_dot is not None:
        return bool(use_bf16_dot)
    # Triton's CPU interpreter (`TRITON_INTERPRET=1`) corrupts `tl.dot` on `tl.bfloat16`;
    # use FP32 `tl.dot` under interpreter and BF16 TensorCore `tl.dot` on CUDA BF16/FP16.
    if os.environ.get("TRITON_INTERPRET", "0") == "1" or not q.is_cuda:
        return False
    return q.dtype in (torch.bfloat16, torch.float16)


def turboquant_attention_triton(
    q: torch.Tensor,          # (1, H_q, C, D)
    k_pkg: dict[str, torch.Tensor],
    v_pkg: dict[str, torch.Tensor],
    codec: TQ.TurboQuantCodec,
    scale: float,
    causal_from_end: bool,
    use_bf16_dot: bool | None = None,
    num_splits_override: int | None = None,
    block_m: int | None = None,
    block_n: int = 64,
    kv_block: int = 8192,
    q_block: int = 512,
) -> torch.Tensor:
    """Fused Triton v2.1 attention directly over packed TurboQuant K/V tensors."""
    k_idx = k_pkg["idx_p"]
    k_qjl = k_pkg["qjl_p"]
    k_norm = k_pkg["k_norm"]
    r_norm = k_pkg["r_norm"]
    v_idx = v_pkg["idx_p"]
    v_norm = v_pkg["v_norm"]

    K_len = int(k_idx.shape[2])
    H_kv = int(k_idx.shape[1])
    _, H_q, C, D = q.shape
    assert D in (64, 128, 256, 512), f"Unsupported HEAD_DIM={D}"
    if causal_from_end:
        assert K_len >= C, f"causal_from_end requires K_len >= C, got {K_len} < {C}"
    n_rep = H_q // H_kv
    device = q.device
    orig_dtype = q.dtype

    use_bf16 = _resolve_use_bf16_dot(q, use_bf16_dot)
    mm_dtype = torch.bfloat16 if use_bf16 else torch.float32
    q_rot = codec.pi_k.forward(q)       # (1, H_q, C, D) float32
    q_jl = codec.s_qjl.forward(q_rot)   # (1, H_q, C, D) float32

    kc = _centroid_tuple8(codec.k_centroids)
    vc = _centroid_tuple8(codec.v_centroids)
    qjl_const = float(codec.qjl_const)

    # Ensure last dim is stride-1 contiguous (zero-copy for PreallocTurboQuantKVCache slices)
    assert k_idx.stride(-1) == 1 and k_qjl.stride(-1) == 1 and v_idx.stride(-1) == 1

    if C == 1:
        k_bits = int(codec.k_mse_bits)
        v_bits = int(codec.v_mse_bits)
        k_lanes = 4 if k_bits == 2 else 8
        v_lanes = 4 if v_bits == 2 else 8
        g_k = D // k_lanes
        g_q = D // 8
        g_v = D // v_lanes
        g_k_pad = max(16, g_k)
        g_q_pad = max(16, g_q)
        g_v_pad = max(16, g_v)

        qr_dec = q_rot[0, :, 0, :].view(H_kv, n_rep, D)
        qj_dec = q_jl[0, :, 0, :].view(H_kv, n_rep, D)
        qj_sum = qj_dec.sum(dim=-1).contiguous()  # (H_kv, n_rep) float32

        qr_planes = qr_dec.view(H_kv, n_rep, g_k, k_lanes).transpose(-1, -2).to(mm_dtype).contiguous()
        if g_k_pad > g_k:
            qr_planes = F.pad(qr_planes, (0, g_k_pad - g_k)).contiguous()
        qj_planes = qj_dec.view(H_kv, n_rep, g_q, 8).transpose(-1, -2).to(mm_dtype).contiguous()
        if g_q_pad > g_q:
            qj_planes = F.pad(qj_planes, (0, g_q_pad - g_q)).contiguous()

        block_h = 16
        num_hg = triton.cdiv(n_rep, block_h)
        if num_splits_override is not None:
            num_splits = max(1, int(num_splits_override))
        elif K_len <= 1024:
            num_splits = max(1, triton.cdiv(K_len, 256))
        else:
            num_splits = min(256, max(1, triton.cdiv(K_len, 512)))
        split_size = triton.cdiv(K_len, num_splits)

        part_m = torch.empty((H_kv, n_rep, num_splits), dtype=torch.float32, device=device)
        part_l = torch.empty((H_kv, n_rep, num_splits), dtype=torch.float32, device=device)
        part_acc = torch.empty((H_kv, n_rep, num_splits, v_lanes, g_v), dtype=torch.float32, device=device)

        dec_block_n = min(32, max(16, int(block_n))) if (not use_bf16 and D >= 512) else max(16, int(block_n))
        dec_stages = 1 if (not use_bf16 and D >= 512) else 2
        grid = (H_kv * num_hg, num_splits)
        _tq_decode_splitk_kernel[grid](
            qr_planes, qj_planes, qj_sum,
            k_idx, k_qjl, k_norm, r_norm,
            v_idx, v_norm,
            part_m, part_l, part_acc,
            K_len, split_size, n_rep, num_hg, num_splits,
            float(scale), qjl_const,
            qr_planes.stride(0), qr_planes.stride(1), qr_planes.stride(2),
            qj_planes.stride(0), qj_planes.stride(1), qj_planes.stride(2),
            qj_sum.stride(0), qj_sum.stride(1),
            k_idx.stride(1), k_idx.stride(2),
            k_qjl.stride(1), k_qjl.stride(2),
            k_norm.stride(1), k_norm.stride(2),
            r_norm.stride(1), r_norm.stride(2),
            v_idx.stride(1), v_idx.stride(2),
            v_norm.stride(1), v_norm.stride(2),
            part_m.stride(0), part_m.stride(1),
            part_acc.stride(0), part_acc.stride(1), part_acc.stride(2), part_acc.stride(3),
            *kc, *vc,
            HEAD_DIM=D, BLOCK_H=block_h, BLOCK_N=dec_block_n,
            K_BITS=k_bits, V_BITS=v_bits,
            G_K=g_k, G_K_PAD=g_k_pad,
            G_Q=g_q, G_Q_PAD=g_q_pad,
            G_V=g_v, G_V_PAD=g_v_pad,
            USE_BF16_DOT=use_bf16,
            num_warps=4, num_stages=dec_stages,
        )

        valid_sp = part_l > 0.0
        m_masked = torch.where(valid_sp, part_m, torch.full_like(part_m, -1e38))
        m_max = m_masked.max(dim=-1, keepdim=True).values
        m_safe = torch.where(m_max > -1e30, m_max, torch.zeros_like(m_max))
        w = torch.where(valid_sp, torch.exp(part_m - m_safe), torch.zeros_like(part_l))
        l_tot = (part_l * w).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        acc_tot = (part_acc * w.unsqueeze(-1).unsqueeze(-1)).sum(dim=2)  # (H_kv, n_rep, v_lanes, g_v)
        o_rot = (acc_tot / l_tot.unsqueeze(-1)).transpose(-1, -2).reshape(H_q, D)
        return codec.pi_v.inverse(o_rot).to(orig_dtype).view(1, H_q, 1, D)

    # Prefill path (`C > 1`): 1-pass per-KV-head unpack + cuBLAS TensorCore GEMM + fused in-place online softmax
    qr_c = q_rot[0].view(H_kv, n_rep, C, D).transpose(1, 2)
    qj_c = q_jl[0].view(H_kv, n_rep, C, D).transpose(1, 2)
    q_cat = torch.cat([qr_c, qj_c], dim=-1).to(mm_dtype).contiguous()  # (H_kv, C, n_rep, 2*D)

    kv_blk = min(int(kv_block), K_len)
    q_blk = min(int(q_block), C)
    max_m_sub = q_blk * n_rep

    k_cat_buf = torch.empty((H_kv, kv_blk, 2 * D), dtype=mm_dtype, device=device)
    v_buf = torch.empty((H_kv, kv_blk, D), dtype=mm_dtype, device=device)
    scores_buf = torch.empty((H_kv * max_m_sub * kv_blk,), dtype=mm_dtype, device=device)
    pv_buf = torch.empty((H_kv * max_m_sub * D,), dtype=mm_dtype, device=device)
    alpha_buf = torch.empty((H_kv * max_m_sub,), dtype=torch.float32, device=device)

    m_buf = torch.empty((H_kv, C, n_rep), dtype=torch.float32, device=device)
    l_buf = torch.empty((H_kv, C, n_rep), dtype=torch.float32, device=device)
    acc_buf = torch.empty((H_kv, C, n_rep, D), dtype=torch.float32, device=device)

    km_view = k_cat_buf[:, :, :D]
    kq_view = k_cat_buf[:, :, D:]
    g4 = D // 4
    g8 = D // 8

    for ks in range(0, K_len, kv_blk):
        ke = min(K_len, ks + kv_blk)
        kb = ke - ks
        unpack_grid = (H_kv, triton.cdiv(kb, 32))
        _tq_unpack_kv_tile_kernel[unpack_grid](
            k_idx, k_qjl, k_norm, r_norm, v_idx, v_norm,
            km_view, kq_view, v_buf,
            ks, kb, float(scale), qjl_const,
            k_idx.stride(1), k_idx.stride(2),
            k_qjl.stride(1), k_qjl.stride(2),
            k_norm.stride(1), k_norm.stride(2),
            r_norm.stride(1), r_norm.stride(2),
            v_idx.stride(1), v_idx.stride(2),
            v_norm.stride(1), v_norm.stride(2),
            km_view.stride(0), km_view.stride(1),
            kq_view.stride(0), kq_view.stride(1),
            v_buf.stride(0), v_buf.stride(1),
            *kc, *vc,
            HEAD_DIM=D, BLOCK_T=32,
            K_BITS=codec.k_mse_bits, V_BITS=codec.v_mse_bits,
            G4=g4, G8=g8, USE_BF16=use_bf16,
            num_warps=4, num_stages=2,
        )

        k_cat_t = k_cat_buf[:, :kb, :].transpose(1, 2)  # (H_kv, 2*D, kb)
        v_tile = v_buf[:, :kb, :]                        # (H_kv, kb, D)
        is_first = (ks == 0)
        is_causal_tile = bool(causal_from_end and (ke > (K_len - C)))
        # Fixed BLOCK_N=1024 (kernel masks col < kb / col < k_limit) eliminates 5x power-of-2 JIT recompiles!
        smax_bn = 1024

        for qs in range(0, C, q_blk):
            qe = min(C, qs + q_blk)
            qb = qe - qs
            if causal_from_end and ks > (K_len - C) + qe - 1:
                continue

            m_sub = qb * n_rep
            q_sub = q_cat[:, qs:qe, :, :].view(H_kv, m_sub, 2 * D)
            scores_sub = scores_buf[: H_kv * m_sub * kb].view(H_kv, m_sub, kb)
            torch.bmm(q_sub, k_cat_t, out=scores_sub)

            m_sub_v = m_buf[:, qs:qe, :].view(H_kv, m_sub)
            l_sub_v = l_buf[:, qs:qe, :].view(H_kv, m_sub)
            alpha_sub = alpha_buf[: H_kv * m_sub].view(H_kv, m_sub)

            _tq_online_softmax_inplace_kernel[(H_kv * m_sub,)](
                scores_sub,
                m_sub_v,
                l_sub_v,
                alpha_sub,
                m_sub,
                kb,
                K_len,
                C,
                ks,
                qs,
                n_rep,
                scores_sub.stride(0),
                scores_sub.stride(1),
                m_sub_v.stride(0),
                alpha_sub.stride(0),
                IS_FIRST_TILE=is_first,
                IS_CAUSAL_TILE=is_causal_tile,
                USE_BF16=use_bf16,
                BLOCK_N=smax_bn,
                num_warps=4,
            )

            pv_sub = pv_buf[: H_kv * m_sub * D].view(H_kv, m_sub, D)
            torch.bmm(scores_sub, v_tile, out=pv_sub)

            acc_sub = acc_buf[:, qs:qe, :, :].view(H_kv, m_sub, D)
            if is_first:
                acc_sub.copy_(pv_sub)
            else:
                acc_sub.mul_(alpha_sub.unsqueeze(-1)).add_(pv_sub)

    o_rot = (acc_buf / l_buf.clamp(min=1e-12).unsqueeze(-1)).transpose(1, 2).reshape(H_q * C, D)
    return codec.pi_v.inverse(o_rot).to(orig_dtype).view(1, H_q, C, D)


def _run_layer_ffn_and_moe(layer: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """Exact Gemma-4 FFN block supporting both dense (`E2B`/`E4B`) and MoE (`26B-A4B`) layers.

    For `enable_moe_block=True`, matches `transformers 5.19` `Gemma4TextDecoderLayer.forward`:
      `h_out = residual + post_feedforward_layernorm(h1_mlp_normed + h2_moe_normed [+ plugin_expert(x_e)])`
    where `plugin_expert` is an optional Phase-C plug-in context expert (`E_129`) attached to `layer`.
    Uses a zero-CPU-sync batched gather fast path when `x_e.shape[0] == 1` (single-token decode)
    for 5-10x faster MoE decode with identical math and zero weight modification.
    """
    residual = h
    ff = layer.mlp(layer.pre_feedforward_layernorm(h))
    if getattr(layer, "enable_moe_block", False):
        h1 = layer.post_feedforward_layernorm_1(ff)
        h_flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = layer.router(h_flat)
        x_e = layer.pre_feedforward_layernorm_2(h_flat)
        experts = layer.experts
        if (
            x_e.shape[0] == 1
            and hasattr(experts, "gate_up_proj")
            and hasattr(experts, "down_proj")
            and hasattr(experts, "act_fn")
            and not torch.is_grad_enabled()
        ):
            idx = top_k_index[0]
            w = top_k_weights[0]
            gu = experts.gate_up_proj[idx]
            dn = experts.down_proj[idx]
            proj = torch.matmul(gu, x_e[0].unsqueeze(-1)).squeeze(-1)
            gate, up = proj.chunk(2, dim=-1)
            act = experts.act_fn(gate) * up
            out_k = torch.bmm(dn, act.unsqueeze(-1)).squeeze(-1)
            h2_flat = (out_k * w.unsqueeze(-1)).to(x_e.dtype).sum(dim=0, keepdim=True)
            h2 = h2_flat.reshape(residual.shape)
        else:
            h2 = experts(x_e, top_k_index, top_k_weights).reshape(residual.shape)
        h2 = layer.post_feedforward_layernorm_2(h2)
        combined = h1 + h2
        plugin = getattr(layer, "_kvhawk_plugin_expert", None)
        if plugin is not None:
            combined = combined + plugin(x_e).reshape(residual.shape)
        ff = combined
    return residual + layer.post_feedforward_layernorm(ff)


# ---------------------------------------------------------------------------
# 6. End-to-End Gemma-4 Prefill & Decode Using Fused Triton TurboQuant
# ---------------------------------------------------------------------------
def _run_chunk_lower_triton(
    tm: nn.Module,
    tc,
    kv_split: int,
    cache: PreallocTurboQuantKVCache,
    chunk_ids: torch.LongTensor,
    start_pos: int,
    need_shared_kv: bool = True,
    use_bf16_dot: bool | None = None,
):
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    C = int(chunk_ids.shape[1])
    device = chunk_ids.device
    pos_ids = torch.arange(start_pos, start_pos + C, dtype=torch.long, device=device).unsqueeze(0)
    h = tm.embed_tokens(chunk_ids)
    pli_all = None
    if getattr(tm, "hidden_size_per_layer_input", 0):
        pli_raw = tm.get_per_layer_inputs(chunk_ids, h)
        pli_all = tm.project_per_layer_inputs(h, pli_raw)
    pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}
    shared_kv = UserDict()

    for li in range(kv_split):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pos_embs[ltype]
        residual = h
        h_norm = layer.input_layernorm(h)

        q = attn.q_proj(h_norm).view(1, C, -1, attn.head_dim)
        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)

        k = attn.k_proj(h_norm).view(1, C, -1, attn.head_dim)
        v = attn.v_proj(h_norm).view(1, C, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else k
        k = apply_rotary_pos_emb(attn.k_norm(k), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        v = attn.v_norm(v).transpose(1, 2)

        if ltype == "sliding_attention":
            ka, va = cache.update(li, k, v)
            sw = int(tc.sliding_window)
            if need_shared_kv and attn.store_full_length_kv:
                win_len = sw if C == 1 else (sw + C - 1)
                shared_kv[ltype] = (ka[:, :, -win_len:, :], va[:, :, -win_len:, :])
            ku, vu = (ka[:, :, -sw:, :], va[:, :, -sw:, :]) if C == 1 else (ka, va)
            attn_out = YD._tiled_online_attention(
                q, ku, vu, scale=float(attn.scaling), causal_from_end=(C > 1), sliding_window=(sw if C > 1 else None)
            )
        else:
            k_pkg, v_pkg = cache.update(li, k, v)
            codec = cache.codecs[li]
            if need_shared_kv and attn.store_full_length_kv:
                shared_kv[ltype] = (k_pkg, v_pkg, codec)
            attn_out = turboquant_attention_triton(
                q, k_pkg, v_pkg, codec, scale=float(attn.scaling),
                causal_from_end=(C > 1), use_bf16_dot=use_bf16_dot,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(1, C, -1)
        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
        h = _run_layer_ffn_and_moe(layer, h)
        if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar

    cache.seq_len = start_pos + C
    return h, shared_kv, pli_all, pos_embs


def _run_upper_single_triton(
    tm: nn.Module,
    tc,
    kv_split: int,
    n_layers: int,
    h_last: torch.Tensor,
    shared_kv,
    pli_last,
    pe_last,
    use_bf16_dot: bool | None = None,
) -> torch.Tensor:
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    h = h_last
    for li in range(kv_split, n_layers):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pe_last[ltype]
        residual = h
        q = attn.q_proj(layer.input_layernorm(h)).view(1, 1, -1, attn.head_dim)
        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        if ltype == "sliding_attention":
            ka, va = shared_kv[ltype]
            sw = int(tc.sliding_window)
            if ka.shape[2] > sw:
                ka, va = ka[:, :, -sw:, :], va[:, :, -sw:, :]
            attn_out = YD._tiled_online_attention(q, ka, va, scale=float(attn.scaling), causal_from_end=False)
        else:
            k_pkg, v_pkg, codec = shared_kv[ltype]
            attn_out = turboquant_attention_triton(
                q, k_pkg, v_pkg, codec, scale=float(attn.scaling),
                causal_from_end=False, use_bf16_dot=use_bf16_dot,
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, -1)
        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
        h = _run_layer_ffn_and_moe(layer, h)
        if pli_last is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_last[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar
    return tm.norm(h)


@torch.no_grad()
def prefill_into_cache_triton(
    model: nn.Module,
    input_ids: torch.LongTensor,
    cache: PreallocTurboQuantKVCache,
    chunk_size: int = 4096,
    need_final_logits_state: bool = False,
    use_bf16_dot: bool | None = None,
    progress_cb=None,
) -> dict:
    """Prefill `input_ids` into an existing `PreallocTurboQuantKVCache` starting at `cache.seq_len`."""
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    B, T_add = input_ids.shape
    assert B == 1

    start_base = int(cache.seq_len)
    t0 = time.perf_counter()
    h_c = shared_kv = pli_c = pe_c = None
    for s in range(0, T_add, chunk_size):
        e = min(T_add, s + chunk_size)
        is_last = (e >= T_add) and need_final_logits_state
        h_c, shared_kv, pli_c, pe_c = _run_chunk_lower_triton(
            tm, tc, kv_split, cache,
            input_ids[:, s:e],
            start_pos=start_base + s,
            need_shared_kv=is_last,
            use_bf16_dot=use_bf16_dot,
        )
        if progress_cb is not None and (e % (chunk_size * 16) == 0 or e == T_add):
            progress_cb(e, T_add, time.perf_counter() - t0, cache.memory_mib())
    if input_ids.is_cuda:
        torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    return {
        "prefill_s": round(prefill_s, 3),
        "tokens_added": int(T_add),
        "total_tokens_seen": int(cache.seq_len),
        "kv_cache_mib": round(cache.memory_mib(), 2),
        "h_last": h_c[:, -1:, :] if need_final_logits_state and h_c is not None else None,
        "shared_kv": shared_kv if need_final_logits_state else None,
        "pli_last": (pli_c[:, -1:, :, :] if (need_final_logits_state and pli_c is not None) else None),
        "pe_last": ({lt: (c[:, -1:, :], sn[:, -1:, :]) for lt, (c, sn) in pe_c.items()} if need_final_logits_state and pe_c is not None else None),
    }


@torch.no_grad()
def _decode_from_last_state(
    model: nn.Module,
    tm: nn.Module,
    tc,
    kv_split: int,
    n_layers: int,
    cache: PreallocTurboQuantKVCache,
    last_state: dict,
    max_new_tokens: int,
    eos_ids: set[int] | None,
    use_bf16_dot: bool | None,
    logits_processor=None,
) -> dict:
    eos_set = eos_ids or set()
    is_cuda = cache.device.type == "cuda"
    if is_cuda:
        torch.cuda.synchronize()
    t_first = time.perf_counter()
    h_top = _run_upper_single_triton(
        tm, tc, kv_split, n_layers,
        last_state["h_last"], last_state["shared_kv"], last_state["pli_last"], last_state["pe_last"],
        use_bf16_dot=use_bf16_dot,
    )
    first_logits = model.lm_head(h_top[:, -1, :])
    if logits_processor is not None:
        first_logits = logits_processor([], first_logits)
    next_tok = first_logits.argmax(dim=-1, keepdim=True)
    generated = [int(next_tok.item())]
    if is_cuda:
        torch.cuda.synchronize()
    first_tok_upper_ms = (time.perf_counter() - t_first) * 1000.0

    t_dec = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if generated[-1] in eos_set:
            break
        h_d, skv_d, pli_d, pe_d = _run_chunk_lower_triton(
            tm, tc, kv_split, cache, next_tok,
            start_pos=cache.seq_len, need_shared_kv=True, use_bf16_dot=use_bf16_dot,
        )
        h_top = _run_upper_single_triton(
            tm, tc, kv_split, n_layers,
            h_d, skv_d, pli_d, pe_d, use_bf16_dot=use_bf16_dot,
        )
        step_logits = model.lm_head(h_top[:, -1, :])
        if logits_processor is not None:
            step_logits = logits_processor(generated, step_logits)
        next_tok = step_logits.argmax(dim=-1, keepdim=True)
        generated.append(int(next_tok.item()))
    if is_cuda:
        torch.cuda.synchronize()
    dec_s = time.perf_counter() - t_dec
    n_dec_steps = max(0, len(generated) - 1)
    dec_tok_s = (n_dec_steps / dec_s) if (n_dec_steps > 0 and dec_s > 0) else 0.0
    return {
        "generated_ids": generated,
        "kv_cache_mib": round(cache.memory_mib(), 2),
        "total_tokens_seen": int(cache.seq_len),
        "first_tok_upper_ms": round(first_tok_upper_ms, 2),
        "decode_steps": n_dec_steps,
        "decode_s": round(dec_s, 4),
        "decode_tok_s": round(dec_tok_s, 2),
    }


@torch.no_grad()
def generate_from_cache_triton(
    model: nn.Module,
    cache: PreallocTurboQuantKVCache,
    query_ids: torch.LongTensor,
    max_new_tokens: int = 16,
    eos_ids: set[int] | None = None,
    chunk_size: int = 4096,
    use_bf16_dot: bool | None = None,
    logits_processor=None,
) -> dict:
    """Append `query_ids` onto `cache` (prefilled haystack), run Last-Token Upper Prefill, and greedy decode."""
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)

    q_state = prefill_into_cache_triton(
        model, query_ids, cache, chunk_size=chunk_size,
        need_final_logits_state=True, use_bf16_dot=use_bf16_dot,
    )
    out = _decode_from_last_state(
        model, tm, tc, kv_split, n_layers, cache, q_state,
        max_new_tokens=max_new_tokens, eos_ids=eos_ids, use_bf16_dot=use_bf16_dot,
        logits_processor=logits_processor,
    )
    out["query_prefill_s"] = q_state["prefill_s"]
    return out


@torch.no_grad()
def chunked_prefill_and_generate_triton(
    model: nn.Module,
    input_ids: torch.LongTensor,
    chunk_size: int = 4096,
    max_new_tokens: int = 16,
    eos_ids: set[int] | None = None,
    k_mse_bits: int = 2,
    v_mse_bits: int = 3,
    use_bf16_dot: bool | None = None,
    progress_cb=None,
) -> dict:
    """Drop-in fused Triton replacement for `H1B.chunked_prefill_and_generate_turboquant_fast`."""
    B, T_total = input_ids.shape
    assert B == 1
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)

    cache = PreallocTurboQuantKVCache(
        model, k_mse_bits=k_mse_bits, v_mse_bits=v_mse_bits, max_seq_len=T_total + max_new_tokens + 64,
    )
    body_state = prefill_into_cache_triton(
        model, input_ids, cache, chunk_size=chunk_size,
        need_final_logits_state=True, use_bf16_dot=use_bf16_dot, progress_cb=progress_cb,
    )
    out = _decode_from_last_state(
        model, tm, tc, kv_split, n_layers, cache, body_state,
        max_new_tokens=max_new_tokens, eos_ids=eos_ids, use_bf16_dot=use_bf16_dot,
    )
    out["prefill_s"] = body_state["prefill_s"]
    return out


def _compute_lm_logits(model: nn.Module, h_top: torch.Tensor, softcap: float | None) -> torch.Tensor:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else getattr(base, "lm_head", None)
    if head is not None:
        logits = head(h_top)
    else:
        tm = YD.get_text_model(base)
        logits = F.linear(h_top, tm.embed_tokens.weight)
    logits = logits.float()
    if softcap is not None:
        sc = float(softcap)
        logits = torch.tanh(logits / sc) * sc
    return logits


@torch.no_grad()
def _run_upper_batch_triton(
    tm: nn.Module,
    tc,
    kv_split: int,
    n_layers: int,
    h_batch: torch.Tensor,        # (1, C, D)
    shared_kv,
    pli_batch: torch.Tensor | None,
    pe_batch: dict,
    use_bf16_dot: bool | None = None,
) -> torch.Tensor:
    """Track 1A: Batched upper-layer (`L15..L34`) Triton verifier (`C = 1..K+1`) over shared donated KV."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    C = int(h_batch.shape[1])
    sw = int(tc.sliding_window)
    h = h_batch
    for li in range(kv_split, n_layers):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pe_batch[ltype]
        residual = h
        q = attn.q_proj(layer.input_layernorm(h)).view(1, C, -1, attn.head_dim)
        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        if ltype == "sliding_attention":
            ka, va = shared_kv[ltype]
            win_len = sw if C == 1 else (sw + C - 1)
            if ka.shape[2] > win_len:
                ka, va = ka[:, :, -win_len:, :], va[:, :, -win_len:, :]
            attn_out = YD._tiled_online_attention(
                q, ka, va, scale=float(attn.scaling), causal_from_end=(C > 1), sliding_window=(sw if C > 1 else None)
            )
        else:
            k_pkg, v_pkg, codec = shared_kv[ltype]
            attn_out = turboquant_attention_triton(
                q, k_pkg, v_pkg, codec, scale=float(attn.scaling),
                causal_from_end=(C > 1), use_bf16_dot=use_bf16_dot,
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, C, -1)
        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
        h = _run_layer_ffn_and_moe(layer, h)
        if pli_batch is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_batch[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar
    return tm.norm(h)


@torch.no_grad()
def triton_speculative_grammar_decode(
    model: nn.Module,
    cache: PreallocTurboQuantKVCache,
    prompt_ids: list[int] | torch.LongTensor,
    grammar,
    max_new_tokens: int = 48,
    max_draft_k: int = 8,
    chunk_size: int = 2048,
    use_bf16_dot: bool | None = False,
) -> dict:
    """Track 1A + 1B lossless grammar-constrained speculative batch-verify decode (`C = K+1`) over 3-bit KV.

    Defaults `use_bf16_dot=False` for small-batch (`C <= 16`) verification so `C > 1` cuBLAS GEMMs keep FP32
    attention logits matching `C == 1` Split-K decode with zero extra bandwidth cost.
    """
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)
    softcap = getattr(tc, "final_logit_softcapping", None)
    device = cache.device
    is_cuda = device.type == "cuda"

    if isinstance(prompt_ids, torch.Tensor):
        p_list = [int(x) for x in prompt_ids.reshape(-1).tolist()]
    else:
        p_list = [int(x) for x in prompt_ids]
    assert len(p_list) >= 1, "prompt_ids must contain at least 1 token"

    t_pref0 = time.perf_counter()
    if len(p_list) > 1:
        p_t = torch.tensor([p_list[:-1]], dtype=torch.long, device=device)
        prefill_into_cache_triton(
            model, p_t, cache, chunk_size=chunk_size, need_final_logits_state=False, use_bf16_dot=use_bf16_dot,
        )
    pending_tok = int(p_list[-1])
    if is_cuda:
        torch.cuda.synchronize()
    q_pref_s = time.perf_counter() - t_pref0
    t_dec0 = time.perf_counter()

    eos_ids = set(getattr(grammar.vidx, "eos_ids", ()))
    gen: list[int] = []
    passes = 0
    drafted_tot = 0
    accepted_tot = 0
    first_tok_upper_ms = 0.0

    while len(gen) < max_new_tokens:
        rem = max_new_tokens - len(gen)
        try:
            draft = grammar.draft_speculative_tokens(
                max_k=min(max_draft_k, max(0, rem - 1)),
                speculate_close=True,
                rem_tokens=rem,
            )
        except TypeError:
            draft = grammar.draft_speculative_tokens(max_k=min(max_draft_k, max(0, rem - 1)), speculate_close=True)
        if draft and draft[-1] in eos_ids:
            draft = draft[:-1]
        drafted_tot += len(draft)

        snap = cache.snapshot_state()
        chunk = [pending_tok] + list(draft)
        inp = torch.tensor([chunk], dtype=torch.long, device=device)
        h_c, shared_kv, pli_c, pe_c = _run_chunk_lower_triton(
            tm, tc, kv_split, cache, inp, start_pos=cache.seq_len, need_shared_kv=True, use_bf16_dot=use_bf16_dot,
        )
        t_u0 = time.perf_counter()
        h_top = _run_upper_batch_triton(
            tm, tc, kv_split, n_layers, h_c, shared_kv, pli_c, pe_c, use_bf16_dot=use_bf16_dot,
        )
        lg_batch = _compute_lm_logits(model, h_top, softcap)[0]  # (K+1, V)
        if passes == 0:
            if is_cuda:
                torch.cuda.synchronize()
            first_tok_upper_ms = (time.perf_counter() - t_u0) * 1000.0
        passes += 1

        all_ok = True
        n_matched = 0
        for j, d_tok in enumerate(draft):
            rem_j = max_new_tokens - len(gen)
            try:
                masked_j = grammar.mask_logits_torch(lg_batch[j], rem_tokens=rem_j)
            except TypeError:
                masked_j = grammar.mask_logits_torch(lg_batch[j])
            pred = int(torch.argmax(masked_j).item())
            gen.append(pred)
            grammar.advance_token(pred)
            if pred == d_tok:
                n_matched += 1
                accepted_tot += 1
                if pred in eos_ids or grammar.is_done() or len(gen) >= max_new_tokens:
                    all_ok = False
                    break
            else:
                all_ok = False
                break

        if all_ok and len(gen) < max_new_tokens and not grammar.is_done():
            rem_b = max_new_tokens - len(gen)
            try:
                masked_b = grammar.mask_logits_torch(lg_batch[len(draft)], rem_tokens=rem_b)
            except TypeError:
                masked_b = grammar.mask_logits_torch(lg_batch[len(draft)])
            bonus = int(torch.argmax(masked_b).item())
            gen.append(bonus)
            grammar.advance_token(bonus)

        if not gen or gen[-1] in eos_ids or grammar.is_done() or len(gen) >= max_new_tokens:
            break

        n_reject = len(draft) - n_matched
        if n_reject > 0:
            cache.restore_state(snap)
            keep_chunk = torch.tensor([chunk[: 1 + n_matched]], dtype=torch.long, device=device)
            _run_chunk_lower_triton(
                tm, tc, kv_split, cache, keep_chunk, start_pos=cache.seq_len, need_shared_kv=False, use_bf16_dot=use_bf16_dot,
            )

        pending_tok = gen[-1]

    if is_cuda:
        torch.cuda.synchronize()
    dec_s = time.perf_counter() - t_dec0
    return {
        "generated_ids": gen,
        "text": getattr(grammar, "emitted_text", ""),
        "query_prefill_s": round(q_pref_s, 4),
        "first_tok_upper_ms": round(first_tok_upper_ms, 2),
        "decode_s": round(dec_s, 4),
        "decode_ms": round(dec_s * 1000.0, 2),
        "forward_passes": passes,
        "accepted_draft_tokens": accepted_tot,
        "drafted_tokens": drafted_tot,
    }


def validate_l15_34_selector_adapter(adapter_path: str | Path, kv_split: int = 15) -> dict:
    """Strictly verify a BF16 PEFT LoRA safetensors adapter touches ONLY `L(kv_split)..` text layers."""
    import json
    import re
    from pathlib import Path

    ap = Path(adapter_path)
    sf_path = ap / "adapter_model.safetensors" if ap.is_dir() else ap
    cfg_path = (ap / "adapter_config.json") if ap.is_dir() else (ap.parent / "adapter_config.json")
    if not sf_path.is_file():
        raise FileNotFoundError(f"Selector adapter safetensors not found: {sf_path}")

    from safetensors import safe_open

    with safe_open(str(sf_path), framework="pt") as fh:
        keys = list(fh.keys())
    if not keys:
        raise ValueError(f"Empty selector adapter safetensors: {sf_path}")

    mm_leaked = [k for k in keys if "vision_tower" in k or "audio_tower" in k or "multi_modal_projector" in k]
    if mm_leaked:
        raise ValueError(f"Selector adapter contains non-text multimodal keys: {mm_leaked[:5]}")

    layer_rx = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    leaked_frozen: list[str] = []
    non_layer: list[str] = []
    for k in keys:
        m = layer_rx.search(k)
        if m is None:
            non_layer.append(k)
        elif int(m.group(1)) < int(kv_split):
            leaked_frozen.append(k)
    if leaked_frozen:
        raise ValueError(f"Selector adapter violates frozen L0..L{kv_split - 1} boundary: {leaked_frozen[:5]}")
    if non_layer:
        raise ValueError(f"Selector adapter contains disallowed non-layer keys outside L{kv_split}+: {non_layer[:5]}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    return {
        "safetensors_path": str(sf_path),
        "config": cfg,
        "n_tensors": len(keys),
        "n_l0_14_keys": 0,
    }


@torch.no_grad()
def load_and_merge_l15_34_selector_adapter(model: nn.Module, adapter_path: str | Path) -> dict:
    """Validate and merge a strictly `L15..L34` BF16 LoRA safetensors adapter into `model` with zero runtime overhead."""
    kv_split = int(YD.get_kv_split_index(model))
    info = validate_l15_34_selector_adapter(adapter_path, kv_split=kv_split)
    cfg = info["config"]
    r = int(cfg.get("r", 16))
    alpha = float(cfg.get("lora_alpha", 32.0))
    scale = alpha / max(1, r)

    from safetensors.torch import load_file

    state = load_file(info["safetensors_path"], device="cpu")
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, t in state.items():
        if ".lora_A." in k:
            stem = k.split(".lora_A.", 1)[0]
            pairs.setdefault(stem, {})["A"] = t
        elif ".lora_B." in k:
            stem = k.split(".lora_B.", 1)[0]
            pairs.setdefault(stem, {})["B"] = t

    tm = YD.get_text_model(model)
    merged_modules = 0
    for stem, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        # Extract `layers.<li_str>.<subpath>` cleanly regardless of `base_model.model.` wrapper prefix
        marker = ".layers."
        pos = stem.find(marker)
        if pos < 0:
            raise ValueError(f"Unexpected selector adapter key without `.layers.`: {stem}")
        rel = stem[pos + 1 :]  # e.g. layers.15.self_attn.q_proj[.linear]
        parts = rel.split(".")
        li = int(parts[1])
        if li < kv_split:
            raise ValueError(f"Refusing to merge adapter weight into frozen layer L{li} (< {kv_split})")
        mod: nn.Module = tm.layers[li]
        for attr in parts[2:]:
            if hasattr(mod, attr):
                mod = getattr(mod, attr)
            elif attr == "linear" and hasattr(mod, "weight"):
                break
            else:
                raise AttributeError(f"Target module attribute {attr!r} missing on layer {li} for key {stem}")
        if hasattr(mod, "linear") and not hasattr(mod, "weight"):
            mod = mod.linear
        w = mod.weight
        delta = (ab["B"].to(device=w.device, dtype=torch.float32) @ ab["A"].to(device=w.device, dtype=torch.float32)) * scale
        w.data.add_(delta.to(dtype=w.dtype))
        merged_modules += 1

    return {
        **info,
        "merged_modules": merged_modules,
        "lora_r": r,
        "lora_alpha": alpha,
        "kv_split": kv_split,
    }
