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
VALID_K_CODEC_MODES: tuple[str, str] = ("2b_qjl", "pure3b_lloyd_max")
_PURE3B_CODEBOOK_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_3bit_lloyd_max_codebook(
    codec: TQ.TurboQuantCodec,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(centroids_8, thresholds_7)` for pure 3-bit 8-centroid Lloyd-Max (`LowRAM`)."""
    if int(codec.k_mse_bits) == 3 and int(codec.k_centroids.numel()) == 8:
        return codec.k_centroids.to(device=device), codec.k_thresh.to(device=device)
    if int(codec.v_mse_bits) == 3 and int(codec.v_centroids.numel()) == 8:
        return codec.v_centroids.to(device=device), codec.v_thresh.to(device=device)
    key = (int(codec.dim), str(device))
    cached = _PURE3B_CODEBOOK_CACHE.get(key)
    if cached is None:
        c3, t3 = TQ.solve_beta_lloyd_max(int(codec.dim), 3)
        cached = (c3.to(device=device), t3.to(device=device))
        _PURE3B_CODEBOOK_CACHE[key] = cached
    return cached


def quantize_keys_pure3b_lloyd_max(
    k: torch.Tensor,
    codec: TQ.TurboQuantCodec,
) -> dict[str, torch.Tensor]:
    """LowRAM (`arXiv:2611.07025`) pure 3-bit 8-centroid Lloyd-Max key quantization (drops 1-bit QJL).

    Allocates all 3.0 bits/coord (`192 B` for `D=512`, identical packed bit budget to `2b + 1b QJL`)
    to an 8-centroid Lloyd-Max quantizer in `pi_k`-rotated space, omitting `qjl_p` and `r_norm`.
    """
    kf = k.float()
    k_norm = kf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u = kf / k_norm
    y = codec.pi_k.forward(u)
    _, thresh_3b = _get_3bit_lloyd_max_codebook(codec, k.device)
    idx = torch.bucketize(y, thresh_3b)
    return {
        "idx_p": TQ.pack_3bit(idx),
        "k_norm": k_norm.to(torch.float16),
    }


def dequantize_keys_pure3b_lloyd_max(
    k_pkg: dict[str, torch.Tensor],
    codec: TQ.TurboQuantCodec,
) -> torch.Tensor:
    """Dequantize pure 3-bit Lloyd-Max keys back to unrotated FP32 vectors."""
    c3, _ = _get_3bit_lloyd_max_codebook(codec, k_pkg["idx_p"].device)
    idx = TQ.unpack_3bit(k_pkg["idx_p"])
    return codec.pi_k.inverse(c3[idx] * k_pkg["k_norm"].float())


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
        k_codec_mode: str = "2b_qjl",
        keep_bf16_live: bool = False,
        bf16_live_cap: int = 2048,
    ):
        if k_codec_mode not in VALID_K_CODEC_MODES:
            raise ValueError(f"Unsupported k_codec_mode={k_codec_mode!r}; expected one of {VALID_K_CODEC_MODES}")
        tm = YD.get_text_model(model)
        tc = tm.config
        self.kv_split = YD.get_kv_split_index(model)
        self.layer_types = list(tc.layer_types)
        self.sliding_window = int(tc.sliding_window)
        self.k_codec_mode = str(k_codec_mode)
        self.k_mse_bits = 3 if self.k_codec_mode == "pure3b_lloyd_max" else int(k_mse_bits)
        self.v_mse_bits = int(v_mse_bits)
        self.keep_bf16_live = bool(keep_bf16_live)
        assert self.k_mse_bits in (2, 3) and self.v_mse_bits in (2, 3)

        self.seq_len = 0
        self.slide_k: dict[int, torch.Tensor] = {}
        self.slide_v: dict[int, torch.Tensor] = {}
        self._verify_staging: bool = False
        self._verify_staging_extra: int = 0
        self.codecs: dict[int, TQ.TurboQuantCodec] = {}
        self.h_kv: dict[int, int] = {}
        self.layer_len: dict[int, int] = {}
        self.cap: dict[int, int] = {}
        self.buf_k: dict[int, dict[str, torch.Tensor]] = {}
        self.buf_v: dict[int, dict[str, torch.Tensor]] = {}
        self.bf16_live_k: dict[int, torch.Tensor] = {}
        self.bf16_live_v: dict[int, torch.Tensor] = {}
        self.bf16_live_len: dict[int, int] = {}
        self.bf16_live_cap: dict[int, int] = {}
        # Optional ReasoningPIC (KVH-116 Step 3) zero-copy per-chunk bias state per global layer
        self.chunk_bias: dict[int, dict[str, torch.Tensor]] = {}

        dev = next(tm.parameters()).device
        self.device = dev
        self.model_dtype = next(tm.parameters()).dtype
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
                if self.keep_bf16_live:
                    self.bf16_live_len[li] = 0
                    self.bf16_live_cap[li] = 0
                    self._ensure_bf16_live_cap(li, max(256, int(bf16_live_cap)))

    def _packed_cols(self, dim: int, bits: int) -> int:
        return (dim // 4) if bits == 2 else ((dim // 8) * 3)

    def _alloc_layer_buf(self, li: int, cap: int):
        hd = int(self.codecs[li].dim)
        h_kv = self.h_kv[li]
        k_cols = self._packed_cols(hd, self.k_mse_bits)
        v_cols = self._packed_cols(hd, self.v_mse_bits)
        dev = self.device
        if self.k_codec_mode == "pure3b_lloyd_max":
            self.buf_k[li] = {
                "idx_p": torch.empty((1, h_kv, cap, k_cols), dtype=torch.uint8, device=dev),
                "k_norm": torch.empty((1, h_kv, cap, 1), dtype=torch.float16, device=dev),
            }
        else:
            qjl_cols = hd // 8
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

    def _ensure_bf16_live_cap(self, li: int, need: int):
        cur_cap = self.bf16_live_cap.get(li, 0)
        if need <= cur_cap:
            return
        cur_len = self.bf16_live_len.get(li, 0)
        new_cap = max(cur_cap * 2 if cur_cap > 0 else 2048, need)
        hd = int(self.codecs[li].dim)
        h_kv = self.h_kv[li]
        old_k = self.bf16_live_k.get(li)
        old_v = self.bf16_live_v.get(li)
        dt = old_k.dtype if old_k is not None else self.model_dtype
        self.bf16_live_k[li] = torch.empty((1, h_kv, new_cap, hd), dtype=dt, device=self.device)
        self.bf16_live_v[li] = torch.empty((1, h_kv, new_cap, hd), dtype=dt, device=self.device)
        if old_k is not None and cur_len > 0:
            self.bf16_live_k[li][:, :, :cur_len, :].copy_(old_k[:, :, :cur_len, :])
            self.bf16_live_v[li][:, :, :cur_len, :].copy_(old_v[:, :, :cur_len, :])
        self.bf16_live_cap[li] = new_cap
        del old_k, old_v

    def append_bf16_live(self, li: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.bf16_live_len.get(li, 0)
        c = int(k.shape[2])
        self._ensure_bf16_live_cap(li, pos + c)
        self.bf16_live_k[li][:, :, pos : pos + c, :].copy_(k.to(self.bf16_live_k[li].dtype))
        self.bf16_live_v[li][:, :, pos : pos + c, :].copy_(v.to(self.bf16_live_v[li].dtype))
        self.bf16_live_len[li] = pos + c
        return self.bf16_live_k[li][:, :, : pos + c, :], self.bf16_live_v[li][:, :, : pos + c, :]

    def get_bf16_live_views(self, li: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.keep_bf16_live:
            return None, None
        n = self.bf16_live_len.get(li, 0)
        if n <= 0:
            return None, None
        return self.bf16_live_k[li][:, :, :n, :], self.bf16_live_v[li][:, :, :n, :]

    def set_layer_chunk_bias(
        self,
        li: int,
        *,
        chunk_k_bias: torch.Tensor,
        chunk_v_bias: torch.Tensor,
        token_chunk_ids: torch.Tensor,
        untouched_mask: torch.Tensor,
    ) -> None:
        """Attach zero-copy ReasoningPIC per-chunk bias tensors (`0.5x ΔK`, `1.0x ΔV`) to global layer `li`."""
        self.chunk_bias[int(li)] = {
            "chunk_k_bias": chunk_k_bias.to(device=self.device, dtype=torch.float32),
            "chunk_v_bias": chunk_v_bias.to(device=self.device, dtype=torch.float32),
            "token_chunk_ids": token_chunk_ids.to(device=self.device, dtype=torch.long),
            "untouched_mask": untouched_mask.to(device=self.device, dtype=torch.bool),
        }

    def clear_chunk_bias(self) -> None:
        """Clear all ReasoningPIC zero-copy chunk bias tensors."""
        self.chunk_bias.clear()

    def get_global_views(self, li: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        n = self.layer_len[li]
        if li not in self.buf_k:
            assert n == 0, f"Layer {li} has layer_len={n} without allocated buf_k"
            hd = int(self.codecs[li].dim)
            h_kv = self.h_kv[li]
            k_cols = self._packed_cols(hd, self.k_mse_bits)
            v_cols = self._packed_cols(hd, self.v_mse_bits)
            dev = self.device
            if self.k_codec_mode == "pure3b_lloyd_max":
                k_view = {
                    "idx_p": torch.empty((1, h_kv, 0, k_cols), dtype=torch.uint8, device=dev),
                    "k_norm": torch.empty((1, h_kv, 0, 1), dtype=torch.float16, device=dev),
                }
            else:
                k_view = {
                    "idx_p": torch.empty((1, h_kv, 0, k_cols), dtype=torch.uint8, device=dev),
                    "qjl_p": torch.empty((1, h_kv, 0, hd // 8), dtype=torch.uint8, device=dev),
                    "k_norm": torch.empty((1, h_kv, 0, 1), dtype=torch.float16, device=dev),
                    "r_norm": torch.empty((1, h_kv, 0, 1), dtype=torch.float16, device=dev),
                }
            v_view = {
                "idx_p": torch.empty((1, h_kv, 0, v_cols), dtype=torch.uint8, device=dev),
                "v_norm": torch.empty((1, h_kv, 0, 1), dtype=torch.float16, device=dev),
            }
            return k_view, v_view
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
            keep = (sw + self._verify_staging_extra) if self._verify_staging else sw
            self.slide_k[li] = ka[:, :, -keep:, :].contiguous()
            self.slide_v[li] = va[:, :, -keep:, :].contiguous()
            return ka, va

        if self.keep_bf16_live:
            self.append_bf16_live(li, k, v)
            return self.get_global_views(li)

        codec = self.codecs[li]
        pos = self.layer_len[li]
        c = int(k.shape[2])
        self._ensure_cap(li, pos + c)
        if self.k_codec_mode == "pure3b_lloyd_max":
            kp = quantize_keys_pure3b_lloyd_max(k, codec)
        else:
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
        """Exact active memory footprint in MiB (active `[:layer_len]` slices + BF16 live slices + sliding buffers)."""
        tot = 0
        for t in list(self.slide_k.values()) + list(self.slide_v.values()):
            tot += t.numel() * t.element_size()
        for li in self.codecs:
            n = self.layer_len[li]
            if n > 0 and li in self.buf_k:
                for t in list(self.buf_k[li].values()) + list(self.buf_v[li].values()):
                    tot += t[:, :, :n, :].numel() * t.element_size()
            if self.keep_bf16_live:
                n_live = self.bf16_live_len.get(li, 0)
                if n_live > 0 and li in self.bf16_live_k:
                    tot += self.bf16_live_k[li][:, :, :n_live, :].numel() * self.bf16_live_k[li].element_size()
                    tot += self.bf16_live_v[li][:, :, :n_live, :].numel() * self.bf16_live_v[li].element_size()
        return tot / (1024.0 * 1024.0)

    def allocated_mib(self) -> float:
        """Full backing allocation footprint in MiB."""
        tot = 0
        for t in list(self.slide_k.values()) + list(self.slide_v.values()):
            tot += t.numel() * t.element_size()
        for li in self.buf_k:
            for t in list(self.buf_k[li].values()) + list(self.buf_v[li].values()):
                tot += t.numel() * t.element_size()
        if self.keep_bf16_live:
            for li in self.bf16_live_k:
                tot += self.bf16_live_k[li].numel() * self.bf16_live_k[li].element_size()
                tot += self.bf16_live_v[li].numel() * self.bf16_live_v[li].element_size()
        return tot / (1024.0 * 1024.0)

    def snapshot_state(self, *, include_bf16_live: bool = False) -> dict:
        """Lightweight snapshot for branching multiple queries from a single prefilled KV cache.

        When `include_bf16_live=True`, also snapshots the active `[:bf16_live_len[li]]` slices of
        global BF16 live K/V buffers (e.g. header sink + cached 523-token live tail) so a subsequent
        `restore_state()` restores both the 25 sliding-layer KVs and the 5 global live tail KVs
        in `< 2 ms` without re-prefilling the tail.
        """
        snap: dict = {
            "seq_len": int(self.seq_len),
            "layer_len": dict(self.layer_len),
            "bf16_live_len": dict(self.bf16_live_len),
            "slide_k": {k: v.clone() for k, v in self.slide_k.items()},
            "slide_v": {k: v.clone() for k, v in self.slide_v.items()},
        }
        if include_bf16_live and self.keep_bf16_live:
            live_k: dict[int, torch.Tensor] = {}
            live_v: dict[int, torch.Tensor] = {}
            for li, n_live in self.bf16_live_len.items():
                n = int(n_live)
                if n > 0 and li in self.bf16_live_k and li in self.bf16_live_v:
                    live_k[li] = self.bf16_live_k[li][:, :, :n, :].clone()
                    live_v[li] = self.bf16_live_v[li][:, :, :n, :].clone()
            snap["bf16_live_k"] = live_k
            snap["bf16_live_v"] = live_v
        return snap

    @staticmethod
    def snapshot_memory_mib(snap: dict) -> float:
        """Exact GPU memory footprint (MiB) of tensors stored inside a `snapshot_state()` dict."""
        tot = 0
        for key in ("slide_k", "slide_v", "bf16_live_k", "bf16_live_v"):
            sub = snap.get(key)
            if isinstance(sub, dict):
                for t in sub.values():
                    tot += t.numel() * t.element_size()
        return tot / (1024.0 * 1024.0)

    def restore_state(self, snap: dict):
        """Restore cache cursors, sliding window state, and optional BF16 live tail to exact snapshot point."""
        self.seq_len = int(snap["seq_len"])
        self.layer_len = dict(snap["layer_len"])
        if "bf16_live_len" in snap:
            self.bf16_live_len = dict(snap["bf16_live_len"])
        self.slide_k = {k: v.clone() for k, v in snap["slide_k"].items()}
        self.slide_v = {k: v.clone() for k, v in snap["slide_v"].items()}
        if self.keep_bf16_live and "bf16_live_k" in snap and "bf16_live_v" in snap:
            for li, tk in snap["bf16_live_k"].items():
                tv = snap["bf16_live_v"][li]
                n = int(tk.shape[2])
                self._ensure_bf16_live_cap(li, n)
                self.bf16_live_k[li][:, :, :n, :].copy_(tk)
                self.bf16_live_v[li][:, :, :n, :].copy_(tv)
        self._verify_staging = False
        self._verify_staging_extra = 0

    def begin_verify_staging(self, max_draft_k: int) -> int:
        """Retain `(sw + K + 1)` sliding-window staging buffers during a speculative verify pass."""
        self._verify_staging = True
        self._verify_staging_extra = max(0, int(max_draft_k)) + 1
        return int(self.seq_len)

    def truncate_after_verify_o1(self, snap_len: int, n_keep: int, chunk_len: int) -> dict[str, int]:
        """True O(1) zero-FLOP partial-accept rollback after a causal verify pass (`recomputed_lower_tokens == 0`).

        Truncates `seq_len` and global `layer_len[li]` cursors to `snap_len + n_keep` and slices
        staged `(sw + K + 1)` sliding-window buffers back to the exact last `sw` tokens ending at
        `snap_len + n_keep` without re-executing any lower layer.
        """
        snap = int(snap_len)
        keep = int(n_keep)
        c_len = int(chunk_len)
        if not (0 <= keep <= c_len):
            raise ValueError(f"Invalid rollback keep={keep} for chunk_len={c_len}")
        if int(self.seq_len) != snap + c_len:
            raise ValueError(f"Expected cache.seq_len={snap + c_len} after verify, got {self.seq_len}")

        n_reject = c_len - keep
        target_len = snap + keep
        sw = self.sliding_window

        self.seq_len = target_len
        if self.keep_bf16_live:
            for li in self.bf16_live_len:
                new_live = int(self.bf16_live_len[li]) - n_reject
                if new_live < 0:
                    raise ValueError(
                        f"BF16 live buffer underflow on layer {li}: live={self.bf16_live_len[li]}, n_reject={n_reject}"
                    )
                self.bf16_live_len[li] = new_live
        else:
            for li in self.layer_len:
                self.layer_len[li] = target_len
        for li in list(self.slide_k.keys()):
            ka = self.slide_k[li]
            va = self.slide_v[li]
            end_idx = int(ka.shape[2]) - n_reject
            if end_idx < 0:
                raise ValueError(f"Sliding staging buffer underflow on layer {li}: staged={ka.shape[2]}, n_reject={n_reject}")
            start_idx = max(0, end_idx - sw)
            self.slide_k[li] = ka[:, :, start_idx:end_idx, :].contiguous()
            self.slide_v[li] = va[:, :, start_idx:end_idx, :].contiguous()

        self._verify_staging = False
        self._verify_staging_extra = 0
        return {
            "seq_len": target_len,
            "n_keep": keep,
            "n_reject": n_reject,
            "recomputed_lower_tokens": 0,
        }

    def end_verify_staging(self) -> None:
        """Disable verify staging mode and clamp sliding windows to `sw`."""
        self._verify_staging = False
        self._verify_staging_extra = 0
        sw = self.sliding_window
        for li in list(self.slide_k.keys()):
            if int(self.slide_k[li].shape[2]) > sw:
                self.slide_k[li] = self.slide_k[li][:, :, -sw:, :].contiguous()
                self.slide_v[li] = self.slide_v[li][:, :, -sw:, :].contiguous()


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
    USE_QJL: tl.constexpr = True,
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
    if USE_QJL:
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

        # 2. K-QJL dot product via algebraic 2 * <q, bits> - sum(q) (skipped for LowRAM pure3b_lloyd_max)
        kn = tl.load(k_norm_ptr + kn_base + k_offs * stride_kn_t, mask=k_mask, other=0.0).to(tl.float32)
        vn = tl.load(v_norm_ptr + vn_base + k_offs * stride_vn_t, mask=k_mask, other=0.0).to(tl.float32)
        if USE_QJL:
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
            rn = tl.load(r_norm_ptr + rn_base + k_offs * stride_rn_t, mask=k_mask, other=0.0).to(tl.float32)
            scores = (dot_mse + dot_qjl * (qjl_const * rn[None, :])) * kn[None, :] * scale
        else:
            scores = dot_mse * kn[None, :] * scale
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
    USE_QJL: tl.constexpr = True,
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
    vn = tl.load(v_norm_ptr + vn_base + t_abs * stride_vn_t, mask=t_mask, other=0.0).to(tl.float32)
    k_scale = kn * scale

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

    # 2. Unpack & pre-scale K-QJL -> kq_out (skipped in LowRAM pure3b_lloyd_max mode)
    if USE_QJL:
        rn = tl.load(r_norm_ptr + rn_base + t_abs * stride_rn_t, mask=t_mask, other=0.0).to(tl.float32)
        qjl_scale = qjl_const * rn * k_scale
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


def _get_cached_centroid_tuple8(owner: Any, attr_name: str, tensor: torch.Tensor) -> tuple[float, ...]:
    cache_attr = f"_kvhawk_t8_{attr_name}"
    cached = getattr(owner, cache_attr, None)
    if cached is not None:
        return cached
    out = _centroid_tuple8(tensor)
    try:
        setattr(owner, cache_attr, out)
    except Exception:
        pass
    return out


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
    v_pkg: dict[str, torch.Tensor] | None,
    codec: TQ.TurboQuantCodec,
    scale: float,
    causal_from_end: bool,
    use_bf16_dot: bool | None = None,
    num_splits_override: int | None = None,
    block_m: int | None = None,
    block_n: int = 64,
    kv_block: int = 8192,
    q_block: int = 512,
    k_codec_mode: str | None = None,
    return_lse: bool = False,
    k_eq_v: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton v2.1 attention directly over packed TurboQuant K/V tensors.

    Supports both default `k_codec_mode="2b_qjl"` (2-bit Lloyd-Max + 1-bit QJL) and opt-in
    LowRAM `k_codec_mode="pure3b_lloyd_max"` (pure 3-bit 8-centroid Lloyd-Max, zero QJL),
    single-buffer `k_eq_v=True` (shared K/V buffer), and `return_lse=True` for exact
    two-pool online-softmax merging.
    """
    k_idx = k_pkg["idx_p"]
    k_qjl = k_pkg.get("qjl_p")
    k_norm = k_pkg["k_norm"]
    r_norm = k_pkg.get("r_norm")
    if k_eq_v or v_pkg is None:
        v_idx = k_idx
        v_norm = k_norm
    else:
        v_idx = v_pkg["idx_p"]
        v_norm = v_pkg["v_norm"]

    if k_codec_mode is None:
        resolved_mode = "pure3b_lloyd_max" if (k_qjl is None or r_norm is None) else "2b_qjl"
    else:
        resolved_mode = str(k_codec_mode)
    if resolved_mode not in VALID_K_CODEC_MODES:
        raise ValueError(f"Unsupported k_codec_mode={resolved_mode!r}; expected one of {VALID_K_CODEC_MODES}")
    use_qjl = resolved_mode == "2b_qjl"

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
    q_jl = codec.s_qjl.forward(q_rot) if use_qjl else None

    if use_qjl:
        assert k_qjl is not None and r_norm is not None, "k_codec_mode='2b_qjl' requires qjl_p and r_norm"
        k_bits = int(codec.k_mse_bits)
        kc = _get_cached_centroid_tuple8(codec, "k_centroids", codec.k_centroids)
        qjl_const = float(codec.qjl_const)
    else:
        k_bits = 3
        c3, _ = _get_3bit_lloyd_max_codebook(codec, device)
        kc = _get_cached_centroid_tuple8(codec, "c3_centroids", c3)
        qjl_const = 0.0
    if k_eq_v or v_pkg is None:
        v_bits_eff = k_bits
        vc = kc
        v_inv_pi = codec.pi_k
    else:
        v_bits_eff = int(codec.v_mse_bits)
        vc = _get_cached_centroid_tuple8(codec, "v_centroids", codec.v_centroids)
        v_inv_pi = codec.pi_v

    # Ensure last dim is stride-1 contiguous (zero-copy for PreallocTurboQuantKVCache slices)
    assert k_idx.stride(-1) == 1 and v_idx.stride(-1) == 1
    if use_qjl:
        assert k_qjl is not None and k_qjl.stride(-1) == 1

    if C == 1:
        v_bits = v_bits_eff
        k_lanes = 4 if k_bits == 2 else 8
        v_lanes = 4 if v_bits == 2 else 8
        g_k = D // k_lanes
        g_q = D // 8
        g_v = D // v_lanes
        g_k_pad = max(16, g_k)
        g_q_pad = max(16, g_q)
        g_v_pad = max(16, g_v)

        qr_dec = q_rot[0, :, 0, :].view(H_kv, n_rep, D)
        qr_planes = qr_dec.view(H_kv, n_rep, g_k, k_lanes).transpose(-1, -2).to(mm_dtype).contiguous()
        if g_k_pad > g_k:
            qr_planes = F.pad(qr_planes, (0, g_k_pad - g_k)).contiguous()

        if use_qjl:
            assert q_jl is not None and k_qjl is not None and r_norm is not None
            qj_dec = q_jl[0, :, 0, :].view(H_kv, n_rep, D)
            qj_sum = qj_dec.sum(dim=-1).contiguous()  # (H_kv, n_rep) float32
            qj_planes = qj_dec.view(H_kv, n_rep, g_q, 8).transpose(-1, -2).to(mm_dtype).contiguous()
            if g_q_pad > g_q:
                qj_planes = F.pad(qj_planes, (0, g_q_pad - g_q)).contiguous()
            k_qjl_arg = k_qjl
            r_norm_arg = r_norm
        else:
            # Valid dummy pointers (compile-time pruned by Triton when USE_QJL=False)
            qj_planes = qr_planes
            qj_sum = torch.empty((H_kv, n_rep), dtype=torch.float32, device=device)
            k_qjl_arg = k_idx
            r_norm_arg = k_norm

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
            k_idx, k_qjl_arg, k_norm, r_norm_arg,
            v_idx, v_norm,
            part_m, part_l, part_acc,
            K_len, split_size, n_rep, num_hg, num_splits,
            float(scale), qjl_const,
            qr_planes.stride(0), qr_planes.stride(1), qr_planes.stride(2),
            qj_planes.stride(0), qj_planes.stride(1), qj_planes.stride(2),
            qj_sum.stride(0), qj_sum.stride(1),
            k_idx.stride(1), k_idx.stride(2),
            k_qjl_arg.stride(1), k_qjl_arg.stride(2),
            k_norm.stride(1), k_norm.stride(2),
            r_norm_arg.stride(1), r_norm_arg.stride(2),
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
            USE_QJL=use_qjl,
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
        out = v_inv_pi.inverse(o_rot).to(orig_dtype).view(1, H_q, 1, D)
        if return_lse:
            lse = (m_safe[:, :, 0] + torch.log(l_tot[:, :, 0])).reshape(1, H_q, 1)
            return out, lse
        return out

    # Prefill path (`C > 1`): 1-pass per-KV-head unpack + cuBLAS TensorCore GEMM + fused in-place online softmax
    qr_c = q_rot[0].view(H_kv, n_rep, C, D).transpose(1, 2)
    if use_qjl:
        assert q_jl is not None and k_qjl is not None and r_norm is not None
        qj_c = q_jl[0].view(H_kv, n_rep, C, D).transpose(1, 2)
        q_cat = torch.cat([qr_c, qj_c], dim=-1).to(mm_dtype).contiguous()  # (H_kv, C, n_rep, 2*D)
        k_dim_cat = 2 * D
    else:
        q_cat = qr_c.to(mm_dtype).contiguous()  # (H_kv, C, n_rep, D) — 2x leaner GEMM!
        k_dim_cat = D

    kv_blk = min(int(kv_block), K_len)
    q_blk = min(int(q_block), C)
    max_m_sub = q_blk * n_rep

    k_cat_buf = torch.empty((H_kv, kv_blk, k_dim_cat), dtype=mm_dtype, device=device)
    v_buf = torch.empty((H_kv, kv_blk, D), dtype=mm_dtype, device=device)
    scores_buf = torch.empty((H_kv * max_m_sub * kv_blk,), dtype=mm_dtype, device=device)
    pv_buf = torch.empty((H_kv * max_m_sub * D,), dtype=mm_dtype, device=device)
    alpha_buf = torch.empty((H_kv * max_m_sub,), dtype=torch.float32, device=device)

    m_buf = torch.empty((H_kv, C, n_rep), dtype=torch.float32, device=device)
    l_buf = torch.empty((H_kv, C, n_rep), dtype=torch.float32, device=device)
    acc_buf = torch.empty((H_kv, C, n_rep, D), dtype=torch.float32, device=device)

    km_view = k_cat_buf[:, :, :D]
    kq_view = k_cat_buf[:, :, D:] if use_qjl else km_view
    k_qjl_arg = k_qjl if use_qjl else k_idx
    r_norm_arg = r_norm if use_qjl else k_norm
    assert k_qjl_arg is not None and r_norm_arg is not None
    g4 = D // 4
    g8 = D // 8

    for ks in range(0, K_len, kv_blk):
        ke = min(K_len, ks + kv_blk)
        kb = ke - ks
        unpack_grid = (H_kv, triton.cdiv(kb, 32))
        _tq_unpack_kv_tile_kernel[unpack_grid](
            k_idx, k_qjl_arg, k_norm, r_norm_arg, v_idx, v_norm,
            km_view, kq_view, v_buf,
            ks, kb, float(scale), qjl_const,
            k_idx.stride(1), k_idx.stride(2),
            k_qjl_arg.stride(1), k_qjl_arg.stride(2),
            k_norm.stride(1), k_norm.stride(2),
            r_norm_arg.stride(1), r_norm_arg.stride(2),
            v_idx.stride(1), v_idx.stride(2),
            v_norm.stride(1), v_norm.stride(2),
            km_view.stride(0), km_view.stride(1),
            kq_view.stride(0), kq_view.stride(1),
            v_buf.stride(0), v_buf.stride(1),
            *kc, *vc,
            HEAD_DIM=D, BLOCK_T=32,
            K_BITS=k_bits, V_BITS=v_bits_eff,
            G4=g4, G8=g8, USE_BF16=use_bf16,
            USE_QJL=use_qjl,
            num_warps=4, num_stages=2,
        )

        k_cat_t = k_cat_buf[:, :kb, :].transpose(1, 2)  # (H_kv, k_dim_cat, kb)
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
            q_sub = q_cat[:, qs:qe, :, :].view(H_kv, m_sub, k_dim_cat)
            scores_sub = scores_buf[: H_kv * m_sub * kb].view(H_kv, m_sub, kb)
            prev_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
            if (not use_bf16) and q.is_cuda and prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = False
            try:
                torch.bmm(q_sub, k_cat_t, out=scores_sub)
            finally:
                if (not use_bf16) and q.is_cuda and prev_tf32:
                    torch.backends.cuda.matmul.allow_tf32 = True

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
            if (not use_bf16) and q.is_cuda and prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = False
            try:
                torch.bmm(scores_sub, v_tile, out=pv_sub)
            finally:
                if (not use_bf16) and q.is_cuda and prev_tf32:
                    torch.backends.cuda.matmul.allow_tf32 = True

            acc_sub = acc_buf[:, qs:qe, :, :].view(H_kv, m_sub, D)
            if is_first:
                acc_sub.copy_(pv_sub)
            else:
                acc_sub.mul_(alpha_sub.unsqueeze(-1)).add_(pv_sub)

    o_rot = (acc_buf / l_buf.clamp(min=1e-12).unsqueeze(-1)).transpose(1, 2).reshape(H_q * C, D)
    out = v_inv_pi.inverse(o_rot).to(orig_dtype).view(1, H_q, C, D)
    if return_lse:
        lse = (m_buf + torch.log(l_buf.clamp(min=1e-12))).transpose(1, 2).reshape(1, H_q, C)
        return out, lse
    return out


# ---------------------------------------------------------------------------
# 5B. Exact BF16 Header-Sink + Live-Tail Merge & CUDA-Graph-Safe Split-K Ptr Kernel
# ---------------------------------------------------------------------------
def _bf16_live_attention_lse(
    q: torch.Tensor,          # (1, H_q, C, D)
    bf16_k: torch.Tensor,     # (1, H_kv, L, D)
    bf16_v: torch.Tensor,     # (1, H_kv, L, D)
    *,
    scale: float,
    causal_from_end: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact IEEE FP32 attention over BF16 header sinks + live query/decode tail returning `(out_fp32, lse_fp32)`."""
    _, H_q, C, D = q.shape
    H_kv = int(bf16_k.shape[1])
    L = int(bf16_k.shape[2])
    n_rep = H_q // H_kv
    kf = bf16_k.repeat_interleave(n_rep, dim=1).float() if n_rep > 1 else bf16_k.float()
    vf = bf16_v.repeat_interleave(n_rep, dim=1).float() if n_rep > 1 else bf16_v.float()
    prev_tf32 = bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
    try:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        scores = torch.matmul(q.float(), kf.transpose(-1, -2)) * float(scale)  # (1, H_q, C, L)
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
        out = torch.matmul(p, vf) / l  # (1, H_q, C, D) fp32
        lse = (m_safe + torch.log(l)).squeeze(-1)  # (1, H_q, C) fp32
        return out, lse
    finally:
        if q.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def merge_two_pool_lse(
    o_a: torch.Tensor,
    lse_a: torch.Tensor,
    o_b: torch.Tensor,
    lse_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Exact 2-way online-softmax merge of `(o_a, lse_a)` and `(o_b, lse_b)`."""
    m = torch.maximum(lse_a, lse_b).unsqueeze(-1)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    w_a = torch.where(torch.isfinite(lse_a.unsqueeze(-1)), torch.exp(lse_a.unsqueeze(-1) - m_safe), torch.zeros_like(m_safe))
    w_b = torch.where(torch.isfinite(lse_b.unsqueeze(-1)), torch.exp(lse_b.unsqueeze(-1) - m_safe), torch.zeros_like(m_safe))
    denom = (w_a + w_b).clamp(min=1e-12)
    return ((o_a.float() * w_a + o_b.float() * w_b) / denom).to(out_dtype)


@torch.no_grad()
def turboquant_chunk_biased_attention_lse(
    q: torch.Tensor,                      # (1, H_q, C, D)
    k_pkg: dict[str, torch.Tensor],
    v_pkg: dict[str, torch.Tensor] | None,
    codec: TQ.TurboQuantCodec,
    *,
    scale: float,
    chunk_k_bias: torch.Tensor,           # (M, H_kv, D) = 0.5 * delta_K_mean
    chunk_v_bias: torch.Tensor,           # (M, H_kv, D) = 1.0 * delta_V_mean
    token_chunk_ids: torch.Tensor,        # (N_paged,) int64
    untouched_mask: torch.Tensor,         # (N_paged,) bool
    k_codec_mode: str | None = None,
    kv_block: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy ReasoningPIC attention over 3-bit `k_pkg/v_pkg` returning `(out, lse)`.

    Never mutates `k_pkg` or `v_pkg` in HBM and cleanly decouples `0.5x ΔK` vs `1.0x ΔV`
    on Gemma-4 single-buffer `K == V` (`v_pkg is None`) global layers.
    """
    _, H_q, C, D = q.shape
    H_kv = int(k_pkg["idx_p"].shape[1])
    N = int(k_pkg["idx_p"].shape[2])
    n_rep = H_q // H_kv
    device = q.device
    if N == 0:
        return (
            torch.zeros((1, H_q, C, D), dtype=torch.float32, device=device),
            torch.full((1, H_q, C), -float("inf"), dtype=torch.float32, device=device),
        )

    k_eq_v = v_pkg is None
    pure3b = (k_codec_mode == "pure3b_lloyd_max") or (int(k_pkg["idx_p"].shape[-1]) == (D // 8) * 3 and "qjl_p" not in k_pkg)
    pi_out = codec.pi_k if k_eq_v else codec.pi_v

    kb_f32 = chunk_k_bias.to(device=device, dtype=torch.float32)  # (M, H_kv, D)
    vb_f32 = chunk_v_bias.to(device=device, dtype=torch.float32)  # (M, H_kv, D)
    m_chunks = int(kb_f32.shape[0])
    cids = token_chunk_ids[:N].to(device=device, dtype=torch.long)
    umask = untouched_mask[:N].to(device=device, dtype=torch.bool)
    valid_bias = umask & (cids >= 0) & (cids < m_chunks)

    # Precompute scalar logit offset once per (query_pos, chunk): (H_kv, n_rep * C, M)
    qf = q[0].to(torch.float32).view(H_kv, n_rep, C, D).reshape(H_kv, n_rep * C, D)
    delta_l = torch.bmm(qf, kb_f32.permute(1, 2, 0)) * float(scale)  # (H_kv, n_rep * C, M)

    # Rotated query for 3-bit packed TurboQuant dot product
    q_rot = codec.pi_k.forward(qf.reshape(H_q * C, D)).view(H_kv, n_rep * C, D)
    if not pure3b:
        q_qjl = codec.s_qjl.forward(q_rot.reshape(H_q * C, D)).view(H_kv, n_rep * C, D)
        q_cat = torch.cat([q_rot, q_qjl], dim=-1)
    else:
        q_cat = None

    m_buf = torch.full((H_kv, n_rep * C), -float("inf"), dtype=torch.float32, device=device)
    l_buf = torch.zeros((H_kv, n_rep * C), dtype=torch.float32, device=device)
    acc_rot = torch.zeros((H_kv, n_rep * C, D), dtype=torch.float32, device=device)
    chunk_mass = torch.zeros((H_kv, n_rep * C, m_chunks), dtype=torch.float32, device=device)

    cb3 = _get_3bit_lloyd_max_codebook(D, device=device, dtype=torch.float32) if pure3b else None
    k_c = codec.k_centroids.to(device=device, dtype=torch.float32)
    v_c = k_c if k_eq_v else codec.v_centroids.to(device=device, dtype=torch.float32)
    qjl_const = float(codec.qjl_const)
    k_idx_all = k_pkg["idx_p"][0]  # (H_kv, N, cols)
    k_norm_all = k_pkg["k_norm"][0].to(torch.float32)  # (H_kv, N, 1)

    for ks in range(0, N, int(kv_block)):
        ke = min(N, ks + int(kv_block))
        if pure3b:
            assert cb3 is not None
            idx_u = TQ.unpack_3bit(k_idx_all[:, ks:ke, :])  # (H_kv, kb, D)
            k_rot_tile = cb3[idx_u] * k_norm_all[:, ks:ke, :]  # (H_kv, kb, D)
            v_rot_tile = k_rot_tile if k_eq_v else (
                v_c[TQ.unpack_3bit(v_pkg["idx_p"][0, :, ks:ke, :])] * v_pkg["v_norm"][0, :, ks:ke, :].to(torch.float32)  # type: ignore[index]
            )
            scores = torch.bmm(q_rot, k_rot_tile.transpose(1, 2)) * float(scale)
        else:
            assert q_cat is not None
            idx_u = TQ.unpack_2bit(k_idx_all[:, ks:ke, :]) if int(codec.k_mse_bits) == 2 else TQ.unpack_3bit(k_idx_all[:, ks:ke, :])
            y_hat = k_c[idx_u] * k_norm_all[:, ks:ke, :]
            z_sgn = TQ.unpack_1bit_signs(k_pkg["qjl_p"][0, :, ks:ke, :], dtype=torch.float32)
            rn = k_pkg["r_norm"][0, :, ks:ke, :].to(torch.float32)
            k_qjl_tile = z_sgn * (qjl_const * rn * k_norm_all[:, ks:ke, :])
            k_cat_tile = torch.cat([y_hat, k_qjl_tile], dim=-1)
            scores = torch.bmm(q_cat, k_cat_tile.transpose(1, 2)) * float(scale)
            if k_eq_v:
                v_rot_tile = y_hat
            else:
                assert v_pkg is not None
                v_idx_u = TQ.unpack_2bit(v_pkg["idx_p"][0, :, ks:ke, :]) if int(codec.v_mse_bits) == 2 else TQ.unpack_3bit(v_pkg["idx_p"][0, :, ks:ke, :])
                v_rot_tile = v_c[v_idx_u] * v_pkg["v_norm"][0, :, ks:ke, :].to(torch.float32)

        tile_valid = valid_bias[ks:ke]
        if bool(tile_valid.any()):
            tile_cids = torch.where(tile_valid, cids[ks:ke], torch.zeros_like(cids[ks:ke]))
            gathered = delta_l[:, :, tile_cids]  # (H_kv, n_rep * C, kb)
            scores = scores + torch.where(tile_valid[None, None, :], gathered, torch.zeros_like(gathered))

        tile_m = scores.max(dim=-1).values
        m_new = torch.maximum(m_buf, tile_m)
        m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
        alpha = torch.where(torch.isfinite(m_buf), torch.exp(m_buf - m_safe), torch.zeros_like(m_buf))
        p_tile = torch.exp(scores - m_safe.unsqueeze(-1))

        l_buf = l_buf * alpha + p_tile.sum(dim=-1)
        acc_rot = acc_rot * alpha.unsqueeze(-1) + torch.bmm(p_tile, v_rot_tile)
        chunk_mass = chunk_mass * alpha.unsqueeze(-1)
        if bool(tile_valid.any()):
            tile_cids_raw = cids[ks:ke]
            for m_idx in range(m_chunks):
                cmask = tile_valid & (tile_cids_raw == m_idx)
                if bool(cmask.any()):
                    chunk_mass[:, :, m_idx] += p_tile[:, :, cmask].sum(dim=-1)
        m_buf = m_new

    inv_l = 1.0 / l_buf.clamp(min=1e-12)
    o_rot = (acc_rot * inv_l.unsqueeze(-1)).reshape(H_q * C, D)
    out = pi_out.inverse(o_rot).view(H_kv, n_rep * C, D)
    # Epilogue untouched softmax mass * chunk_v_bias
    norm_mass = chunk_mass * inv_l.unsqueeze(-1)  # (H_kv, n_rep * C, M)
    out = out + torch.bmm(norm_mass, vb_f32.permute(1, 0, 2))
    lse = (m_buf + torch.log(l_buf.clamp(min=1e-12))).view(1, H_q, C)
    return out.view(1, H_q, C, D), lse


def turboquant_attention_with_bf16_live(
    q: torch.Tensor,
    k_pkg: dict[str, torch.Tensor],
    v_pkg: dict[str, torch.Tensor] | None,
    codec: TQ.TurboQuantCodec,
    bf16_k: torch.Tensor | None,
    bf16_v: torch.Tensor | None,
    *,
    scale: float,
    causal_from_end: bool,
    use_bf16_dot: bool | None = None,
    k_codec_mode: str | None = None,
    chunk_bias: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Merge 3-bit TurboQuant paged prefix (`k_pkg, v_pkg`, strictly prior) with exact BF16 header+live tail."""
    n_paged = int(k_pkg["idx_p"].shape[2])
    n_live = int(bf16_k.shape[2]) if bf16_k is not None else 0
    if n_live == 0:
        if chunk_bias is not None and n_paged > 0:
            o_tq, _ = turboquant_chunk_biased_attention_lse(
                q, k_pkg, v_pkg, codec, scale=scale,
                chunk_k_bias=chunk_bias["chunk_k_bias"],
                chunk_v_bias=chunk_bias["chunk_v_bias"],
                token_chunk_ids=chunk_bias["token_chunk_ids"],
                untouched_mask=chunk_bias["untouched_mask"],
                k_codec_mode=k_codec_mode,
            )
            return o_tq.to(q.dtype)
        out = turboquant_attention_triton(
            q, k_pkg, v_pkg, codec, scale=scale,
            causal_from_end=causal_from_end, use_bf16_dot=use_bf16_dot, k_codec_mode=k_codec_mode,
        )
        assert isinstance(out, torch.Tensor)
        return out
    assert bf16_k is not None and bf16_v is not None
    o_bf16, lse_bf16 = _bf16_live_attention_lse(
        q, bf16_k, bf16_v, scale=scale, causal_from_end=causal_from_end
    )
    if n_paged == 0:
        return o_bf16.to(q.dtype)
    # All `n_paged` tokens precede the current query/decode chunk -> `causal_from_end=False` on 3-bit pool!
    if chunk_bias is not None:
        o_tq, lse_tq = turboquant_chunk_biased_attention_lse(
            q, k_pkg, v_pkg, codec, scale=scale,
            chunk_k_bias=chunk_bias["chunk_k_bias"],
            chunk_v_bias=chunk_bias["chunk_v_bias"],
            token_chunk_ids=chunk_bias["token_chunk_ids"],
            untouched_mask=chunk_bias["untouched_mask"],
            k_codec_mode=k_codec_mode,
        )
    else:
        o_tq, lse_tq = turboquant_attention_triton(
            q, k_pkg, v_pkg, codec, scale=scale,
            causal_from_end=False, use_bf16_dot=use_bf16_dot, k_codec_mode=k_codec_mode, return_lse=True,
        )
    return merge_two_pool_lse(o_bf16, lse_bf16, o_tq, lse_tq, q.dtype)


@triton.jit
def _tq_decode_splitk_ptr_pure3b_kernel(
    qr_planes_ptr,
    k_idx_ptr,
    k_norm_ptr,
    v_idx_ptr,
    v_norm_ptr,
    part_m_ptr,
    part_l_ptr,
    part_acc_ptr,
    k_len_ptr,
    n_rep,
    num_hg,
    num_splits,
    scale,
    stride_qr_hkv,
    stride_qr_rep,
    stride_qr_lane,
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
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    G_K: tl.constexpr,
    G_K_PAD: tl.constexpr,
    G_V: tl.constexpr,
    G_V_PAD: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """CUDA-Graph-safe pure 3-bit Lloyd-Max Split-K decode kernel reading `K_len` from device int32 pointer."""
    pid_hg = tl.program_id(0)
    split_id = tl.program_id(1)
    h_kv = pid_hg // num_hg
    hg = pid_hg % num_hg

    h_offs = hg * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < n_rep

    k_len_val = tl.load(k_len_ptr).to(tl.int32)
    split_size = tl.cdiv(tl.maximum(k_len_val, 1), num_splits)
    split_start = split_id * split_size
    split_end = tl.minimum(k_len_val, split_start + split_size)

    ki_base = h_kv.to(tl.int64) * stride_ki_h
    kn_base = h_kv.to(tl.int64) * stride_kn_h
    vi_base = h_kv.to(tl.int64) * stride_vi_h
    vn_base = h_kv.to(tl.int64) * stride_vn_h
    qr_base = h_kv.to(tl.int64) * stride_qr_hkv + h_offs[:, None].to(tl.int64) * stride_qr_rep

    gk_offs = tl.arange(0, G_K_PAD)
    gk_mask = gk_offs < G_K
    gv_offs = tl.arange(0, G_V_PAD)
    gv_mask = gv_offs < G_V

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
            ys = _lut3((kp24 >> (3 * s)) & 7, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7)
            ys_mm = ys.to(tl.bfloat16) if USE_BF16_DOT else ys
            dot_mse = _dot_acc(qr_s, tl.trans(ys_mm), dot_mse, USE_BF16_DOT)

        kn = tl.load(k_norm_ptr + kn_base + k_offs * stride_kn_t, mask=k_mask, other=0.0).to(tl.float32)
        vn = tl.load(v_norm_ptr + vn_base + k_offs * stride_vn_t, mask=k_mask, other=0.0).to(tl.float32)
        scores = dot_mse * kn[None, :] * scale
        valid = h_mask[:, None] & k_mask[None, :]
        scores = tl.where(valid, scores, -float("inf"))

        blk_max = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, blk_max)
        m_safe = tl.where(m_new > -1e30, m_new, 0.0)
        alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_safe), 0.0)
        p = tl.where(valid, tl.exp(scores - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_v = p * vn[None, :]
        p_v_mm = p_v.to(tl.bfloat16) if USE_BF16_DOT else p_v

        base3v = gv_offs.to(tl.int64) * 3
        v_row = v_idx_ptr + vi_base + k_offs[:, None] * stride_vi_t
        vb0 = tl.load(v_row + base3v[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
        vb1 = tl.load(v_row + (base3v + 1)[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
        vb2 = tl.load(v_row + (base3v + 2)[None, :], mask=k_mask[:, None] & gv_mask[None, :], other=0).to(tl.int32)
        vp = vb0 | (vb1 << 8) | (vb2 << 16)

        acc0 = _v_lane_accum(p_v_mm, acc0, alpha, vp, 0, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, 3, USE_BF16_DOT)
        acc1 = _v_lane_accum(p_v_mm, acc1, alpha, vp, 1, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, 3, USE_BF16_DOT)
        acc2 = _v_lane_accum(p_v_mm, acc2, alpha, vp, 2, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, 3, USE_BF16_DOT)
        acc3 = _v_lane_accum(p_v_mm, acc3, alpha, vp, 3, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, 3, USE_BF16_DOT)
        acc4 = _v_lane_accum(p_v_mm, acc4, alpha, vp, 4, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, 3, USE_BF16_DOT)
        acc5 = _v_lane_accum(p_v_mm, acc5, alpha, vp, 5, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, 3, USE_BF16_DOT)
        acc6 = _v_lane_accum(p_v_mm, acc6, alpha, vp, 6, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, 3, USE_BF16_DOT)
        acc7 = _v_lane_accum(p_v_mm, acc7, alpha, vp, 7, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7, 3, USE_BF16_DOT)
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


_TQ_PTR_SCRATCH: dict[tuple[int, int, int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def turboquant_decode_ptr_lse_pure3b_triton(
    q: torch.Tensor,
    k_idx_full: torch.Tensor,
    k_norm_full: torch.Tensor,
    v_idx_full: torch.Tensor,
    v_norm_full: torch.Tensor,
    k_len_t: torch.Tensor,
    codec: TQ.TurboQuantCodec,
    *,
    scale: float,
    num_splits: int = 16,
    block_n: int = 32,
    use_bf16_dot: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-Graph-safe C==1 decode over pre-allocated pure 3-bit Lloyd-Max KV buffers returning `(out_fp32, lse_fp32)`."""
    _, H_q, C, D = q.shape
    assert C == 1 and D in (64, 128, 256, 512)
    H_kv = int(k_idx_full.shape[1])
    n_rep = H_q // H_kv
    device = q.device
    mm_dtype = torch.bfloat16 if use_bf16_dot else torch.float32
    q_rot = codec.pi_k.forward(q)

    c3, _ = _get_3bit_lloyd_max_codebook(codec, device)
    kc = _get_cached_centroid_tuple8(codec, "c3_centroids", c3)
    vc = _get_cached_centroid_tuple8(codec, "v_centroids", codec.v_centroids)

    g_k = D // 8
    g_v = D // 8
    g_k_pad = max(16, g_k)
    g_v_pad = max(16, g_v)
    qr_dec = q_rot[0, :, 0, :].view(H_kv, n_rep, D)
    qr_planes = qr_dec.view(H_kv, n_rep, g_k, 8).transpose(-1, -2).to(mm_dtype).contiguous()
    if g_k_pad > g_k:
        qr_planes = F.pad(qr_planes, (0, g_k_pad - g_k)).contiguous()

    block_h = 16
    num_hg = triton.cdiv(n_rep, block_h)
    skey = (H_kv, n_rep, int(num_splits), g_v, str(device))
    bufs = _TQ_PTR_SCRATCH.get(skey)
    if bufs is None:
        part_m = torch.empty((H_kv, n_rep, int(num_splits)), dtype=torch.float32, device=device)
        part_l = torch.empty((H_kv, n_rep, int(num_splits)), dtype=torch.float32, device=device)
        part_acc = torch.empty((H_kv, n_rep, int(num_splits), 8, g_v), dtype=torch.float32, device=device)
        _TQ_PTR_SCRATCH[skey] = (part_m, part_l, part_acc)
    else:
        part_m, part_l, part_acc = bufs

    dec_block_n = min(32, max(16, int(block_n))) if (not use_bf16_dot and D >= 512) else max(16, int(block_n))
    dec_stages = 1 if (not use_bf16_dot and D >= 512) else 2
    grid = (H_kv * num_hg, int(num_splits))
    _tq_decode_splitk_ptr_pure3b_kernel[grid](
        qr_planes,
        k_idx_full, k_norm_full,
        v_idx_full, v_norm_full,
        part_m, part_l, part_acc,
        k_len_t, n_rep, num_hg, int(num_splits),
        float(scale),
        qr_planes.stride(0), qr_planes.stride(1), qr_planes.stride(2),
        k_idx_full.stride(1), k_idx_full.stride(2),
        k_norm_full.stride(1), k_norm_full.stride(2),
        v_idx_full.stride(1), v_idx_full.stride(2),
        v_norm_full.stride(1), v_norm_full.stride(2),
        part_m.stride(0), part_m.stride(1),
        part_acc.stride(0), part_acc.stride(1), part_acc.stride(2), part_acc.stride(3),
        *kc, *vc,
        HEAD_DIM=D, BLOCK_H=block_h, BLOCK_N=dec_block_n,
        G_K=g_k, G_K_PAD=g_k_pad,
        G_V=g_v, G_V_PAD=g_v_pad,
        USE_BF16_DOT=use_bf16_dot,
        num_warps=4, num_stages=dec_stages,
    )

    valid_sp = part_l > 0.0
    m_masked = torch.where(valid_sp, part_m, torch.full_like(part_m, -1e38))
    m_max = m_masked.max(dim=-1, keepdim=True).values
    m_safe = torch.where(m_max > -1e30, m_max, torch.zeros_like(m_max))
    w = torch.where(valid_sp, torch.exp(part_m - m_safe), torch.zeros_like(part_l))
    l_sum = (part_l * w).sum(dim=-1, keepdim=True)
    l_tot = l_sum.clamp(min=1e-12)
    acc_tot = (part_acc * w.unsqueeze(-1).unsqueeze(-1)).sum(dim=2)
    o_rot = (acc_tot / l_tot.unsqueeze(-1)).transpose(-1, -2).reshape(H_q, D)
    out = codec.pi_v.inverse(o_rot).view(1, H_q, 1, D)
    lse_raw = (m_safe[:, :, 0] + torch.log(l_tot[:, :, 0])).reshape(1, H_q, 1)
    lse = torch.where(l_sum[:, :, 0].reshape(1, H_q, 1) > 0.0, lse_raw, torch.full_like(lse_raw, -float("inf")))
    return out, lse


def _run_layer_ffn_and_moe(
    layer: nn.Module,
    h: torch.Tensor,
    router_min_gap: torch.Tensor | None = None,
) -> torch.Tensor:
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
        router_probs, top_k_weights, top_k_index = layer.router(h_flat)
        if router_min_gap is not None and int(router_probs.shape[-1]) > int(top_k_index.shape[-1]):
            k_exp = int(top_k_index.shape[-1])
            top_kp1 = torch.topk(router_probs, k=k_exp + 1, dim=-1).values
            gap_l = (top_kp1[:, k_exp - 1] - top_kp1[:, k_exp]).to(router_min_gap.dtype)
            torch.minimum(router_min_gap, gap_l, out=router_min_gap)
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
            if C == 1 and use_bf16_dot is False:
                o_sl, _ = _bf16_live_attention_lse(
                    q, ku, vu, scale=float(attn.scaling), causal_from_end=False
                )
                attn_out = o_sl.to(q.dtype)
            else:
                attn_out = YD._tiled_online_attention(
                    q, ku, vu, scale=float(attn.scaling), causal_from_end=(C > 1), sliding_window=(sw if C > 1 else None)
                )
        else:
            k_pkg, v_pkg = cache.update(li, k, v)
            codec = cache.codecs[li]
            k_mode = getattr(cache, "k_codec_mode", "2b_qjl")
            bf16_k, bf16_v = cache.get_bf16_live_views(li) if getattr(cache, "keep_bf16_live", False) else (None, None)
            layer_cb = getattr(cache, "chunk_bias", {}).get(li)
            if need_shared_kv and attn.store_full_length_kv:
                shared_kv[ltype] = (k_pkg, v_pkg, codec, k_mode, bf16_k, bf16_v, layer_cb)
            if getattr(cache, "keep_bf16_live", False) or layer_cb is not None:
                attn_out = turboquant_attention_with_bf16_live(
                    q, k_pkg, v_pkg, codec, bf16_k, bf16_v,
                    scale=float(attn.scaling),
                    causal_from_end=(C > 1),
                    use_bf16_dot=use_bf16_dot,
                    k_codec_mode=k_mode,
                    chunk_bias=layer_cb,
                )
            else:
                attn_out = turboquant_attention_triton(
                    q, k_pkg, v_pkg, codec, scale=float(attn.scaling),
                    causal_from_end=(C > 1), use_bf16_dot=use_bf16_dot, k_codec_mode=k_mode,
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
            entry = shared_kv[ltype]
            if len(entry) >= 7:
                k_pkg, v_pkg, codec, k_mode, bf16_k, bf16_v, layer_cb = entry[:7]
            elif len(entry) >= 6:
                k_pkg, v_pkg, codec, k_mode, bf16_k, bf16_v = entry[:6]
                layer_cb = None
            else:
                k_pkg, v_pkg, codec = entry[:3]
                k_mode, bf16_k, bf16_v, layer_cb = None, None, None, None
            if bf16_k is not None or layer_cb is not None:
                attn_out = turboquant_attention_with_bf16_live(
                    q, k_pkg, v_pkg, codec, bf16_k, bf16_v,
                    scale=float(attn.scaling),
                    causal_from_end=False,
                    use_bf16_dot=use_bf16_dot,
                    k_codec_mode=k_mode,
                    chunk_bias=layer_cb,
                )
            else:
                attn_out = turboquant_attention_triton(
                    q, k_pkg, v_pkg, codec, scale=float(attn.scaling),
                    causal_from_end=False, use_bf16_dot=use_bf16_dot, k_codec_mode=k_mode,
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
    softcap = getattr(tc, "final_logit_softcapping", None)
    first_logits = _compute_lm_logits(model, h_top[:, -1, :], softcap)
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
        step_logits = _compute_lm_logits(model, h_top[:, -1, :], softcap)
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
    k_codec_mode: str = "2b_qjl",
) -> dict:
    """Drop-in fused Triton replacement for `H1B.chunked_prefill_and_generate_turboquant_fast`."""
    B, T_total = input_ids.shape
    assert B == 1
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)

    cache = PreallocTurboQuantKVCache(
        model,
        k_mse_bits=k_mse_bits,
        v_mse_bits=v_mse_bits,
        max_seq_len=T_total + max_new_tokens + 64,
        k_codec_mode=k_codec_mode,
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
            entry = shared_kv[ltype]
            if len(entry) >= 6:
                k_pkg, v_pkg, codec, k_mode, bf16_k, bf16_v = entry[:6]
            else:
                k_pkg, v_pkg, codec = entry[:3]
                k_mode, bf16_k, bf16_v = None, None, None
            if bf16_k is not None:
                attn_out = turboquant_attention_with_bf16_live(
                    q, k_pkg, v_pkg, codec, bf16_k, bf16_v,
                    scale=float(attn.scaling),
                    causal_from_end=(C > 1),
                    use_bf16_dot=use_bf16_dot,
                    k_codec_mode=k_mode,
                )
            else:
                attn_out = turboquant_attention_triton(
                    q, k_pkg, v_pkg, codec, scale=float(attn.scaling),
                    causal_from_end=(C > 1), use_bf16_dot=use_bf16_dot, k_codec_mode=k_mode,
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


# ---------------------------------------------------------------------------
# 7. Two-Pointer Zero-Copy .kvlayer Swap Decode Re-Exports (Merge-Clean)
# ---------------------------------------------------------------------------
try:
    from kvhawk.triton_twoptr_attn import (  # noqa: E402, F401
        DenseKVTail,
        PackedKVSlab,
        TwoPointerKVCacheHandle,
        dense_fp32_reference_attention,
        twoptr_decode_attention_triton,
    )
except ImportError:
    from triton_twoptr_attn import (  # noqa: E402, F401
        DenseKVTail,
        PackedKVSlab,
        TwoPointerKVCacheHandle,
        dense_fp32_reference_attention,
        twoptr_decode_attention_triton,
    )
