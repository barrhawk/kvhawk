#!/usr/bin/env python3
"""KVHawk v0.7.0: Single-Row K=V Cache (KVH-025), BF16 Sink Guard (KVH-027), and FCA Stair Schedule (KVH-028).

Implements three composable memory/quality/throughput multipliers for Gemma-4 global attention layers
(`head_dim=512`, `attention_k_eq_v=True`, `partial_rotary_factor=0.25` -> `rot_dim=128`, `nope_dim=384`):

  - Part A (`KVH-025` Exact 640-Dim Single-Row KV Cache):
      Stores ONE `(1, H_kv, cap, 640)` tensor per global layer (`row[..., :128] = K_rot[:128]`,
      `row[..., 128:640] = V[:512]` where `row[..., 256:640]` is zero-copy `K_nope[128:512]`).
      Folds `k_norm.weight` exactly into `Q` on the NoPE dims (and into `K_rot` on the rotary dims),
      making split-dot attention 100% mathematically exact for ANY `k_norm.weight` vector (`cond == 1.0`
      and `cond > 1.0`) while cutting global KV memory and decode HBM traffic by `1.60x` (`-37.5%`).
      Includes a fused Triton decode kernel (`single_row_keqv_decode_triton`) that reads each 640-dim
      row from HBM exactly once per tile.

  - Part B (`KVH-025` Partial-128 3-Bit Paging + `KVH-027` 4-Token Exact BF16 Sink Guard):
      Eliminates double-quantization cosine drift (`~0.983 -> ~0.951`) by keeping the 512-dim 3-bit
      `V` payload (`v_idx`, `v_norm`) 100% untouched from `.kvimage` disk, rotating/storing ONLY the
      128 rotary dims (`rot_bits=16` exact BF16 `256 B/head` or `rot_bits=3` compact `48+2 B/head`),
      and computing NoPE key inner products directly in `pi_v`-rotated space via orthogonality.
      Protects the first `n_bf16_sinks=4` attention-sink tokens in exact unquantized BF16 and merges
      `[BF16 sinks, 3-bit single-row Pool 0, optional dense BF16 Pool 1 tail]` via exact online softmax.

  - Part C (`KVH-028` Factorized Context Attention (FCA) Stair Position Schedule):
      Pure-Python/NumPy schedule builder (`build_fca_stair_schedule`) assigning identical bounded stair
      base positions (`base_pos <= max_rope_gap`, preventing `KVH-029` PACE rotary coordinate drift even
      when `sum(span_lengths)` exceeds 32K-128K) and exact block-sparse causal isolation (`0.0`
      cross-span bleed) across `M` parallel candidate `.kvimage` spans + optional per-span query probes.

Zero-PyTorch Import Purity:
  Importing `kvhawk.keqv_single_row` and calling `build_fca_stair_schedule` NEVER imports `torch`,
  `triton`, or `transformers`. All GPU/PyTorch/Triton imports are strictly lazy inside call sites.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Lazy Imports (Strict Zero-PyTorch Top-Level Purity)
# ---------------------------------------------------------------------------
def _import_torch() -> Any:
    import torch

    return torch


def _import_triton() -> tuple[Any, Any]:
    import triton
    import triton.language as tl

    return triton, tl


def _import_tq() -> Any:
    from kvhawk import gemma4_turboquant_paging_pt as TQ

    return TQ


# ---------------------------------------------------------------------------
# Rotary Helpers (Prefix Partial-RoPE & Gemma-4 Proportional NeoX RoPE)
# ---------------------------------------------------------------------------
def _validate_rotary_layout(rotary_layout: str) -> None:
    if rotary_layout not in ("prefix", "gemma4_neox"):
        raise ValueError(f"Unsupported rotary_layout={rotary_layout!r}; expected 'prefix' or 'gemma4_neox'")


def _rotate_half(x: Any) -> Any:
    torch = _import_torch()
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _extract_rot_slice(x: Any, rot_dim: int, rotary_layout: str) -> Any:
    """Extract the `rot_dim` rotary coordinates in canonical half-split order `[first_half, second_half]`."""
    torch = _import_torch()
    _validate_rotary_layout(rotary_layout)
    if rotary_layout == "prefix":
        return x[..., :rot_dim]
    half_d = x.shape[-1] // 2
    rot_pairs = rot_dim // 2
    return torch.cat((x[..., :rot_pairs], x[..., half_d : half_d + rot_pairs]), dim=-1)


def _extract_nope_mask(head_dim: int, rot_dim: int, rotary_layout: str, device: Any) -> Any:
    """Boolean mask of shape `(head_dim,)` with True on the `head_dim - rot_dim` NoPE coordinates."""
    torch = _import_torch()
    _validate_rotary_layout(rotary_layout)
    mask = torch.ones(head_dim, dtype=torch.bool, device=device)
    if rotary_layout == "prefix":
        mask[:rot_dim] = False
    else:
        half_d = head_dim // 2
        rot_pairs = rot_dim // 2
        mask[:rot_pairs] = False
        mask[half_d : half_d + rot_pairs] = False
    return mask


def _normalize_k_norm_weight(k_norm_weight: Any | None, head_dim: int, device: Any) -> Any | None:
    """Normalize `k_norm_weight` (`None`, Python scalar, 0D/1-element scalar tensor, or 1D `(head_dim,)`) -> `(head_dim,)` FP32."""
    if k_norm_weight is None:
        return None
    torch = _import_torch()
    if isinstance(k_norm_weight, bool):
        raise ValueError("k_norm_weight cannot be a bool")
    if isinstance(k_norm_weight, (int, float)):
        return torch.full((head_dim,), float(k_norm_weight), dtype=torch.float32, device=device)
    if isinstance(k_norm_weight, torch.Tensor):
        w = k_norm_weight.detach().to(device=device, dtype=torch.float32).reshape(-1)
    else:
        w = torch.as_tensor(k_norm_weight, dtype=torch.float32, device=device).reshape(-1)
    if w.numel() == 1:
        return w.expand(head_dim).contiguous()
    if w.numel() == head_dim:
        return w.contiguous()
    raise ValueError(f"k_norm_weight length {w.numel()} != head_dim {head_dim} (expected scalar or 1D length {head_dim})")


def _normalize_cos_sin_rot(
    cos: Any,
    sin: Any,
    seq_len: int,
    head_dim: int,
    rot_dim: int,
    rotary_layout: str,
    device: Any,
) -> tuple[Any, Any]:
    """Normalize `cos`/`sin` of shape `(N, R)`, `(1, N, R)`, `(1, 1, N, R)` (R=rot_dim or head_dim) -> `(1, 1, N, rot_dim)`."""
    torch = _import_torch()
    c = cos.to(device=device, dtype=torch.float32)
    s = sin.to(device=device, dtype=torch.float32)
    if c.ndim != s.ndim:
        raise ValueError(f"cos/sin ndim mismatch: cos={tuple(c.shape)}, sin={tuple(s.shape)}")
    if c.ndim == 2:
        c = c.unsqueeze(0).unsqueeze(0)
        s = s.unsqueeze(0).unsqueeze(0)
    elif c.ndim == 3:
        c = c.unsqueeze(1)
        s = s.unsqueeze(1)
    elif c.ndim != 4:
        raise ValueError(f"Expected cos/sin with 2..4 dims, got shape {tuple(c.shape)}")

    if c.shape != s.shape:
        raise ValueError(f"cos/sin shape mismatch: cos={tuple(c.shape)}, sin={tuple(s.shape)}")
    if c.shape[-2] != seq_len:
        raise ValueError(
            f"cos/sin seq_len mismatch: expected {seq_len}, got cos={tuple(c.shape)}, sin={tuple(s.shape)}"
        )

    last_dim = c.shape[-1]
    if last_dim == rot_dim:
        return c, s
    if last_dim == head_dim:
        return (
            _extract_rot_slice(c, rot_dim, rotary_layout),
            _extract_rot_slice(s, rot_dim, rotary_layout),
        )
    raise ValueError(f"Expected cos/sin last dim {rot_dim} or {head_dim}, got {last_dim}")


def build_partial_rope_cos_sin(
    positions: Any,
    head_dim: int = 512,
    rot_dim: int = 128,
    rope_theta: float = 1_000_000.0,
    rotary_layout: str = "prefix",
    device: Any | None = None,
    dtype: Any | None = None,
) -> tuple[Any, Any]:
    """Build exact partial-RoPE `(cos, sin)` tables for Gemma-4 global attention layers.

    - `rotary_layout="prefix"`: returns `(1, N, rot_dim)` for dims `[0:rot_dim]` (pairs `(i, i + rot_dim//2)`).
    - `rotary_layout="gemma4_neox"`: returns `(1, N, head_dim)` matching HF Gemma-4 proportional RoPE
      (`inv_freq[:rot_dim//2]` active on dims `0..rot_dim//2-1` and `head_dim//2..head_dim//2+rot_dim//2-1`;
      exact `cos=1, sin=0` on all NoPE dims).
    """
    torch = _import_torch()
    _validate_rotary_layout(rotary_layout)
    if rot_dim <= 0 or rot_dim > head_dim or (rot_dim % 2) != 0:
        raise ValueError(f"Invalid rot_dim={rot_dim} for head_dim={head_dim}")

    dev = torch.device("cpu") if device is None else torch.device(device)
    out_dtype = torch.float32 if dtype is None else dtype

    if isinstance(positions, torch.Tensor):
        pos = positions.to(device=dev, dtype=torch.float32).reshape(-1)
    elif isinstance(positions, np.ndarray) and not positions.flags.writeable:
        pos = torch.tensor(positions, device=dev, dtype=torch.float32).reshape(-1)
    else:
        pos = torch.as_tensor(positions, device=dev, dtype=torch.float32).reshape(-1)

    rot_pairs = rot_dim // 2
    if rotary_layout == "prefix":
        inv_freq = 1.0 / (
            float(rope_theta) ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=dev) / float(rot_dim))
        )
        freqs = torch.outer(pos, inv_freq)  # (N, rot_pairs)
        emb = torch.cat((freqs, freqs), dim=-1)  # (N, rot_dim)
        return emb.cos().unsqueeze(0).to(out_dtype), emb.sin().unsqueeze(0).to(out_dtype)

    inv_freq = torch.zeros(head_dim // 2, dtype=torch.float32, device=dev)
    inv_freq[:rot_pairs] = 1.0 / (
        float(rope_theta) ** (torch.arange(0, rot_pairs * 2, 2, dtype=torch.float32, device=dev) / float(head_dim))
    )
    freqs = torch.outer(pos, inv_freq)  # (N, head_dim // 2)
    emb = torch.cat((freqs, freqs), dim=-1)  # (N, head_dim)
    return emb.cos().unsqueeze(0).to(out_dtype), emb.sin().unsqueeze(0).to(out_dtype)


def apply_partial_rope_rot_only(
    v: Any,
    k_norm_weight: Any | None,
    cos: Any,
    sin: Any,
    rot_dim: int = 128,
    rotary_layout: str = "prefix",
) -> Any:
    """Compute ONLY the `rot_dim` rotated dims of `K = RoPE(V * k_norm_weight)` in FP32.

    Exact for BOTH constant `k_norm_weight` (`cond == 1.0`) AND arbitrary per-dim `k_norm_weight` (`cond > 1.0`).
    """
    torch = _import_torch()
    _validate_rotary_layout(rotary_layout)
    if v.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, H_kv, N, D), got shape {tuple(v.shape)}")
    _, _, seq_len, head_dim = v.shape
    v_rot = _extract_rot_slice(v.float(), rot_dim, rotary_layout)
    w = _normalize_k_norm_weight(k_norm_weight, head_dim, v.device)
    if w is not None:
        w_rot = _extract_rot_slice(w, rot_dim, rotary_layout).view(1, 1, 1, rot_dim)
        v_rot = v_rot * w_rot
    cos_r, sin_r = _normalize_cos_sin_rot(cos, sin, seq_len, head_dim, rot_dim, rotary_layout, v.device)
    return v_rot * cos_r + _rotate_half(v_rot) * sin_r


def apply_partial_rope_full(
    k_pre: Any,
    cos: Any,
    sin: Any,
    rot_dim: int = 128,
    rotary_layout: str = "prefix",
) -> Any:
    """Apply exact partial RoPE to full `(B, H, N, head_dim)` tensor, leaving all NoPE dims untouched."""
    torch = _import_torch()
    _validate_rotary_layout(rotary_layout)
    if k_pre.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, H, N, D), got shape {tuple(k_pre.shape)}")
    _, _, seq_len, head_dim = k_pre.shape
    kf = k_pre.float()
    cos_r, sin_r = _normalize_cos_sin_rot(cos, sin, seq_len, head_dim, rot_dim, rotary_layout, k_pre.device)
    k_rot_in = _extract_rot_slice(kf, rot_dim, rotary_layout)
    k_rot_out = k_rot_in * cos_r + _rotate_half(k_rot_in) * sin_r

    if rotary_layout == "prefix":
        out = torch.cat((k_rot_out, kf[..., rot_dim:]), dim=-1)
    else:
        out = kf.clone()
        half_d = head_dim // 2
        rot_pairs = rot_dim // 2
        out[..., :rot_pairs] = k_rot_out[..., :rot_pairs]
        out[..., half_d : half_d + rot_pairs] = k_rot_out[..., rot_pairs:]
    return out.to(k_pre.dtype)


# ---------------------------------------------------------------------------
# Online Softmax Merge Utility (NaN-Safe with Masked / Empty Segments)
# ---------------------------------------------------------------------------
def _online_softmax_merge(
    m_a: Any,
    l_a: Any,
    acc_a: Any,
    m_b: Any,
    l_b: Any,
    acc_b: Any,
) -> tuple[Any, Any, Any]:
    """Exact FP32 FlashAttention online softmax merge of `(m_a, l_a, acc_a)` and `(m_b, l_b, acc_b)`."""
    torch = _import_torch()
    m_new = torch.maximum(m_a, m_b)
    safe_m = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
    alpha_a = torch.where(torch.isfinite(m_a), torch.exp(m_a - safe_m), torch.zeros_like(m_a))
    alpha_b = torch.where(torch.isfinite(m_b), torch.exp(m_b - safe_m), torch.zeros_like(m_b))
    l_new = l_a * alpha_a + l_b * alpha_b
    acc_new = acc_a * alpha_a.unsqueeze(-1) + acc_b * alpha_b.unsqueeze(-1)
    return m_new, l_new, acc_new


def _segment_softmax_stats(scores: Any, v: Any) -> tuple[Any, Any, Any]:
    """Compute `(m, l, acc)` in FP32 for scores `(B, H_q, Q, K)` and values `v` `(B, H_q, K, D)`.

    Handles all-`-inf` rows cleanly (`m=-inf, l=0, acc=0`, zero NaNs).
    """
    torch = _import_torch()
    sf = scores.float()
    vf = v.float()
    m = sf.max(dim=-1).values  # (B, H_q, Q)
    finite = torch.isfinite(m)
    safe_m = torch.where(finite, m, torch.zeros_like(m))
    p = torch.where(
        finite.unsqueeze(-1) & torch.isfinite(sf),
        torch.exp(sf - safe_m.unsqueeze(-1)),
        torch.zeros_like(sf),
    )
    l = p.sum(dim=-1)  # (B, H_q, Q)
    acc = torch.matmul(p, vf)  # (B, H_q, Q, D)
    return m, l, acc


def _repeat_kv_heads(x: Any, n_rep: int) -> Any:
    """Repeat KV heads `(B, H_kv, N, D)` -> `(B, H_kv * n_rep, N, D)` for GQA."""
    if n_rep == 1:
        return x
    b, h_kv, n, d = x.shape
    return x.unsqueeze(2).expand(b, h_kv, n_rep, n, d).reshape(b, h_kv * n_rep, n, d)


def _fold_knorm_into_q_nope(
    q: Any,
    k_norm_weight: Any | None,
    rot_dim: int,
    rotary_layout: str,
) -> tuple[Any, Any]:
    """Split `q` into `(q_rot, q_nope_eff)` with `k_norm_weight` folded into the NoPE dims."""
    head_dim = q.shape[-1]
    qf = q.float()
    q_rot = _extract_rot_slice(qf, rot_dim, rotary_layout)
    w = _normalize_k_norm_weight(k_norm_weight, head_dim, q.device)
    if rotary_layout == "prefix":
        q_nope = qf[..., rot_dim:]
        if w is not None:
            q_nope = q_nope * w[rot_dim:].view(1, 1, 1, head_dim - rot_dim)
        return q_rot, q_nope

    half_d = head_dim // 2
    rot_pairs = rot_dim // 2
    q_n0 = qf[..., rot_pairs:half_d]
    q_n1 = qf[..., half_d + rot_pairs :]
    if w is not None:
        q_n0 = q_n0 * w[rot_pairs:half_d].view(1, 1, 1, -1)
        q_n1 = q_n1 * w[half_d + rot_pairs :].view(1, 1, 1, -1)
    return q_rot, (q_n0, q_n1)


# ---------------------------------------------------------------------------
# Part A: KVH-025 Exact 640-Dim Single-Row Global KV Cache + Triton Kernel
# ---------------------------------------------------------------------------
class Gemma4SingleRowKVCache:
    """KVH-025 Exact BF16/FP32 Single-Row Global KV Cache (`640 = 128 + 512` dims, `1.60x` savings).

    Stores ONE contiguous `(1, H_kv, max_seq_len, rot_dim + head_dim)` slab per global layer:
      - `row[..., :rot_dim]`                  = `K_rot[:rot_dim]` = `RoPE(V_rot * w_k_rot)`
      - `row[..., rot_dim : rot_dim+head_dim]` = `V[:head_dim]`
      - `row[..., 2*rot_dim : rot_dim+head_dim]` = `K_nope[rot_dim:head_dim]` (zero-copy in `prefix` layout!)

    Folding `k_norm_weight[rot_dim:]` directly into `Q[..., rot_dim:]` yields 100% exact arithmetic
    parity against dual `(K, V)` attention for ANY `k_norm.weight` vector (`cond == 1.0` and `cond > 1.0`).
    """

    def __init__(
        self,
        max_seq_len: int,
        num_kv_heads: int = 2,
        head_dim: int = 512,
        rot_dim: int = 128,
        k_norm_weight: Any | None = None,
        dtype: Any | None = None,
        device: Any | None = None,
        rotary_layout: str = "prefix",
    ) -> None:
        torch = _import_torch()
        _validate_rotary_layout(rotary_layout)
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}")
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be > 0, got {num_kv_heads}")
        if head_dim <= 0 or (head_dim % 2) != 0 or rot_dim <= 0 or rot_dim >= head_dim or (rot_dim % 2) != 0:
            raise ValueError(f"Invalid geometry head_dim={head_dim}, rot_dim={rot_dim}")

        self.max_seq_len = int(max_seq_len)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rot_dim = int(rot_dim)
        self.nope_dim = int(head_dim - rot_dim)
        self.row_dim = int(rot_dim + head_dim)
        self.rotary_layout = str(rotary_layout)
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.dtype = torch.bfloat16 if dtype is None else dtype

        self.k_norm_weight = _normalize_k_norm_weight(k_norm_weight, self.head_dim, self.device)

        self.row = torch.zeros(
            (1, self.num_kv_heads, self.max_seq_len, self.row_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.length = 0

    @property
    def k_rot_view(self) -> Any:
        """Zero-copy strided view `(1, H_kv, length, rot_dim)` of rotated rotary K coordinates."""
        return self.row[:, :, : self.length, : self.rot_dim]

    @property
    def v_view(self) -> Any:
        """Zero-copy strided view `(1, H_kv, length, head_dim)` of full V payload."""
        return self.row[:, :, : self.length, self.rot_dim : self.row_dim]

    @property
    def k_nope_view(self) -> Any:
        """Zero-copy strided view `(1, H_kv, length, nope_dim)` of unscaled NoPE K coordinates (`prefix` layout)."""
        if self.rotary_layout != "prefix":
            raise ValueError(
                "Contiguous k_nope_view requires rotary_layout='prefix'; use k_nope_views() for 'gemma4_neox'"
            )
        return self.row[:, :, : self.length, 2 * self.rot_dim : self.row_dim]

    def k_nope_views(self) -> tuple[Any, ...]:
        """Zero-copy strided view(s) of unscaled NoPE K coordinates for either rotary layout."""
        if self.rotary_layout == "prefix":
            return (self.row[:, :, : self.length, 2 * self.rot_dim : self.row_dim],)
        half_d = self.head_dim // 2
        rot_pairs = self.rot_dim // 2
        v_base = self.rot_dim
        return (
            self.row[:, :, : self.length, v_base + rot_pairs : v_base + half_d],
            self.row[:, :, : self.length, v_base + half_d + rot_pairs : self.row_dim],
        )

    def reset(self) -> None:
        self.length = 0

    def append(
        self,
        v: Any,
        cos: Any,
        sin: Any,
        start_pos: int | None = None,
    ) -> tuple[Any, Any]:
        """Write post-`v_norm` values `v` `(1, H_kv, N, head_dim)` and rotated `K_rot[:rot_dim]` into the single row."""
        if v.ndim != 4:
            raise ValueError(f"Expected 4D v (1, H_kv, N, D), got {tuple(v.shape)}")
        b, h_kv, n, d = v.shape
        if b != 1 or h_kv != self.num_kv_heads or d != self.head_dim:
            raise ValueError(
                f"Expected v shape (1, {self.num_kv_heads}, N, {self.head_dim}), got {tuple(v.shape)}"
            )
        pos = self.length if start_pos is None else int(start_pos)
        if pos < 0 or pos + n > self.max_seq_len:
            raise ValueError(f"Write range [{pos}, {pos + n}) exceeds max_seq_len={self.max_seq_len}")
        if n == 0:
            return self.k_rot_view, self.v_view

        v_dev = v.to(device=self.device)
        k_rot = apply_partial_rope_rot_only(
            v_dev,
            self.k_norm_weight,
            cos,
            sin,
            rot_dim=self.rot_dim,
            rotary_layout=self.rotary_layout,
        )
        self.row[:, :, pos : pos + n, : self.rot_dim].copy_(k_rot.to(self.dtype))
        self.row[:, :, pos : pos + n, self.rot_dim : self.row_dim].copy_(v_dev.to(self.dtype))
        self.length = max(self.length, pos + n)
        return self.k_rot_view, self.v_view

    def reconstruct_full_k(self) -> Any:
        """Reconstruct dense `(1, H_kv, length, head_dim)` rotated K from the single-row slab (diagnostics/testing)."""
        torch = _import_torch()
        if self.length == 0:
            return torch.empty((1, self.num_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.device)
        k_rot = self.k_rot_view.float()
        v_full = self.v_view.float()
        if self.rotary_layout == "prefix":
            k_nope = v_full[..., self.rot_dim :]
            if self.k_norm_weight is not None:
                k_nope = k_nope * self.k_norm_weight[self.rot_dim :].view(1, 1, 1, -1)
            return torch.cat((k_rot, k_nope), dim=-1).to(self.dtype)

        out = v_full.clone()
        if self.k_norm_weight is not None:
            out = out * self.k_norm_weight.view(1, 1, 1, -1)
        half_d = self.head_dim // 2
        rot_pairs = self.rot_dim // 2
        out[..., :rot_pairs] = k_rot[..., :rot_pairs]
        out[..., half_d : half_d + rot_pairs] = k_rot[..., rot_pairs:]
        return out.to(self.dtype)

    def memory_bytes(self) -> int:
        """Total allocated bytes for the single-row KV tensor."""
        return int(self.row.numel() * self.row.element_size())

    def active_memory_bytes(self) -> int:
        """Active bytes occupied by the `self.length` populated tokens."""
        return int(self.length * self.num_kv_heads * self.row_dim * self.row.element_size())

    def dual_kv_memory_bytes(self) -> int:
        """Allocated bytes required by standard dual `(K, V)` cache at identical capacity/dtype."""
        return int(2 * self.max_seq_len * self.num_kv_heads * self.head_dim * self.row.element_size())

    def memory_savings_ratio(self) -> float:
        """Exact memory savings factor (`2 * head_dim / (rot_dim + head_dim) == 1.60` for 512/128)."""
        return float(self.dual_kv_memory_bytes()) / float(self.memory_bytes())

    def memory_reduction_pct(self) -> float:
        """Percentage memory cut vs standard dual `(K, V)` (`37.5%` for 512/128)."""
        return (1.0 - float(self.memory_bytes()) / float(self.dual_kv_memory_bytes())) * 100.0

    def bytes_per_token(self) -> int:
        """Bytes per token for this global layer (`H_kv * row_dim * elem_size`)."""
        return int(self.num_kv_heads * self.row_dim * self.row.element_size())

    def attend(
        self,
        q: Any,
        scale: float | None = None,
        causal: bool = False,
        use_triton: bool = False,
        block_n: int | None = None,
        num_splits: int | None = None,
    ) -> Any:
        """Compute exact split-dot attention against the single-row KV slab."""
        if self.length == 0:
            raise ValueError("Cannot attend over empty Gemma4SingleRowKVCache (length == 0)")
        if use_triton:
            return single_row_keqv_decode_triton(
                q=q,
                row=self.row,
                kv_len=self.length,
                k_norm_weight=self.k_norm_weight,
                rot_dim=self.rot_dim,
                scale=scale,
                causal=causal,
                block_n=block_n,
                rotary_layout=self.rotary_layout,
                num_splits=num_splits,
            )
        return single_row_keqv_attention(
            q=q,
            row=self.row,
            kv_len=self.length,
            k_norm_weight=self.k_norm_weight,
            rot_dim=self.rot_dim,
            scale=scale,
            causal=causal,
            rotary_layout=self.rotary_layout,
        )


def single_row_keqv_attention(
    q: Any,
    row: Any,
    kv_len: int | None = None,
    k_norm_weight: Any | None = None,
    rot_dim: int = 128,
    scale: float | None = None,
    causal: bool = False,
    rotary_layout: str = "prefix",
) -> Any:
    """Exact split-dot PyTorch attention directly over a `(B, H_kv, cap, rot_dim + head_dim)` single-row KV tensor.

    Zero-copy reads:
      - `k_rot = row[..., :rot_dim]`
      - `v = row[..., rot_dim:]`
      - `k_nope = row[..., 2*rot_dim:]` (prefix layout) or split NoPE slices (`gemma4_neox`)
    Folds `k_norm_weight` into `Q` on the NoPE coordinates so `dot(q, K)` is 100% exact for any `w_k`.
    """
    torch = _import_torch()
    _validate_rotary_layout(rotary_layout)
    if q.ndim != 4 or row.ndim != 4:
        raise ValueError(f"Expected 4D q and row tensors, got q={tuple(q.shape)}, row={tuple(row.shape)}")

    b, h_q, q_len, head_dim = q.shape
    rb, h_kv, cap, row_dim = row.shape
    if rb != b:
        raise ValueError(f"Batch size mismatch: q={b}, row={rb}")
    if row_dim != rot_dim + head_dim:
        raise ValueError(f"Expected row_dim={rot_dim + head_dim}, got {row_dim}")
    if h_q % h_kv != 0:
        raise ValueError(f"h_q={h_q} must be divisible by h_kv={h_kv}")

    n_kv = cap if kv_len is None else int(kv_len)
    if n_kv <= 0 or n_kv > cap:
        raise ValueError(f"Invalid kv_len={n_kv} for capacity {cap}")

    attn_scale = (head_dim ** -0.5) if scale is None else float(scale)
    n_rep = h_q // h_kv

    row_active = row[:, :, :n_kv, :]
    k_rot_v = row_active[:, :, :, :rot_dim]
    v_full_v = row_active[:, :, :, rot_dim:row_dim]

    q_rot, q_nope_eff = _fold_knorm_into_q_nope(q, k_norm_weight, rot_dim, rotary_layout)

    k_rot_rep = _repeat_kv_heads(k_rot_v, n_rep).float()
    v_rep = _repeat_kv_heads(v_full_v, n_rep).float()

    scores_rot = torch.matmul(q_rot, k_rot_rep.transpose(-2, -1))
    if rotary_layout == "prefix":
        k_nope_v = row_active[:, :, :, 2 * rot_dim : row_dim]
        k_nope_rep = _repeat_kv_heads(k_nope_v, n_rep).float()
        scores_nope = torch.matmul(q_nope_eff, k_nope_rep.transpose(-2, -1))
    else:
        half_d = head_dim // 2
        rot_pairs = rot_dim // 2
        q_n0, q_n1 = q_nope_eff
        k_n0 = _repeat_kv_heads(row_active[:, :, :, rot_dim + rot_pairs : rot_dim + half_d], n_rep).float()
        k_n1 = _repeat_kv_heads(row_active[:, :, :, rot_dim + half_d + rot_pairs : row_dim], n_rep).float()
        scores_nope = torch.matmul(q_n0, k_n0.transpose(-2, -1)) + torch.matmul(q_n1, k_n1.transpose(-2, -1))

    scores = (scores_rot + scores_nope) * attn_scale
    if causal and q_len > 1:
        if q_len > n_kv:
            raise ValueError(f"causal=True requires q_len ({q_len}) <= kv_len ({n_kv})")
        q_pos = torch.arange(n_kv - q_len, n_kv, device=q.device).unsqueeze(1)
        k_pos = torch.arange(0, n_kv, device=q.device).unsqueeze(0)
        mask = k_pos <= q_pos
        scores = scores.masked_fill(~mask.view(1, 1, q_len, n_kv), float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_rep)
    return out.to(q.dtype)


# Lazy-compiled Triton single-row decode kernel caches
_TRITON_SINGLE_ROW_KERNEL: Any | None = None
_TRITON_SINGLE_ROW_SPLITK_KERNEL: Any | None = None
_TRITON_SINGLE_ROW_SPLITK_REDUCE_KERNEL: Any | None = None


def _get_triton_single_row_splitk_reduce_kernel() -> Any:
    global _TRITON_SINGLE_ROW_SPLITK_REDUCE_KERNEL
    if _TRITON_SINGLE_ROW_SPLITK_REDUCE_KERNEL is not None:
        return _TRITON_SINGLE_ROW_SPLITK_REDUCE_KERNEL

    triton, tl = _import_triton()

    @triton.jit
    def _single_row_splitk_reduce_kernel(
        PART_M_ptr,
        PART_L_ptr,
        PART_O_ptr,
        OUT_ptr,
        h_q,
        num_splits,
        stride_pm_b,
        stride_pm_h,
        stride_pm_s,
        stride_po_b,
        stride_po_h,
        stride_po_s,
        stride_po_d,
        stride_ob,
        stride_oh,
        stride_od,
        CHUNK_DIM: tl.constexpr,
        SPLIT_PAD: tl.constexpr,
    ):
        """Fused Triton Split-K online-softmax reduction (1 launch, writes directly in `q.dtype`)."""
        pid0 = tl.program_id(0)
        bi = pid0 // h_q
        hq = pid0 % h_q

        offs_s = tl.arange(0, SPLIT_PAD)
        valid_s = offs_s < num_splits
        pm_offs = bi * stride_pm_b + hq * stride_pm_h + offs_s * stride_pm_s
        m_s = tl.load(PART_M_ptr + pm_offs, mask=valid_s, other=-float("inf"))
        l_s = tl.load(PART_L_ptr + pm_offs, mask=valid_s, other=0.0)

        is_fin = valid_s & (m_s > -float("inf")) & (m_s < float("inf"))
        m_clean = tl.where(is_fin, m_s, -float("inf"))
        m_max = tl.max(m_clean, axis=0)
        safe_m = tl.where((m_max > -float("inf")) & (m_max < float("inf")), m_max, 0.0)
        w_s = tl.where(is_fin, tl.exp(m_clean - safe_m), 0.0)
        l_tot = tl.sum(l_s * w_s, axis=0)
        inv_l = tl.where(l_tot > 0.0, 1.0 / l_tot, 0.0)

        offs_c = tl.arange(0, CHUNK_DIM)
        po_base = PART_O_ptr + bi * stride_po_b + hq * stride_po_h + offs_s[:, None] * stride_po_s
        out_base = OUT_ptr + bi * stride_ob + hq * stride_oh

        for c_idx in tl.static_range(4):
            o_part = tl.load(
                po_base + (c_idx * CHUNK_DIM + offs_c[None, :]) * stride_po_d,
                mask=valid_s[:, None],
                other=0.0,
            )
            o_c = tl.sum(o_part * w_s[:, None], axis=0) * inv_l
            tl.store(out_base + (c_idx * CHUNK_DIM + offs_c) * stride_od, o_c)

    _TRITON_SINGLE_ROW_SPLITK_REDUCE_KERNEL = _single_row_splitk_reduce_kernel
    return _TRITON_SINGLE_ROW_SPLITK_REDUCE_KERNEL


def _get_triton_single_row_splitk_kernel() -> Any:
    global _TRITON_SINGLE_ROW_SPLITK_KERNEL
    if _TRITON_SINGLE_ROW_SPLITK_KERNEL is not None:
        return _TRITON_SINGLE_ROW_SPLITK_KERNEL

    triton, tl = _import_triton()

    @triton.jit
    def _single_row_keqv_decode_splitk_kernel(
        Q_ptr,
        W_ptr,
        ROW_ptr,
        PART_M_ptr,
        PART_L_ptr,
        PART_O_ptr,
        scale,
        kv_len,
        h_q,
        n_rep,
        num_splits,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_rb,
        stride_rh,
        stride_rn,
        stride_rd,
        stride_pm_b,
        stride_pm_h,
        stride_pm_s,
        stride_po_b,
        stride_po_h,
        stride_po_s,
        stride_po_d,
        HAS_W: tl.constexpr,
        ROTARY_NEOX: tl.constexpr,
        CHUNK_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Split-K single-pass fused split-dot decode kernel over a `(B, H_kv, cap, 5 * CHUNK_DIM)` slab.

        Fuses `k_norm.weight` folding and rotary/NoPE routing directly into the CTA prologue (zero
        host-side `Q_eff` prep launches), consumes & releases `k_rot` before loading `v0..v3`, keeps
        `v0..v3` in native BF16/slab registers across softmax (2x lower live register footprint on sm_89),
        and defers `v0` load until after softmax in `prefix` layout (only 3 live value tiles during softmax).
        """
        pid0 = tl.program_id(0)
        si = tl.program_id(1)
        bi = pid0 // h_q
        hq = pid0 % h_q
        hkv = hq // n_rep

        offs_c = tl.arange(0, CHUNK_DIM)
        q_base = Q_ptr + bi * stride_qb + hq * stride_qh

        if ROTARY_NEOX:
            HALF_C: tl.constexpr = CHUNK_DIM // 2
            offs_rot = tl.where(offs_c < HALF_C, offs_c, 2 * CHUNK_DIM + (offs_c - HALF_C))
            q_rot = tl.load(q_base + offs_rot * stride_qd).to(tl.float32)
            q0 = tl.load(q_base + (0 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            q1 = tl.load(q_base + (1 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            q2 = tl.load(q_base + (2 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            q3 = tl.load(q_base + (3 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            if HAS_W:
                q0 = q0 * tl.load(W_ptr + (0 * CHUNK_DIM + offs_c)).to(tl.float32)
                q1 = q1 * tl.load(W_ptr + (1 * CHUNK_DIM + offs_c)).to(tl.float32)
                q2 = q2 * tl.load(W_ptr + (2 * CHUNK_DIM + offs_c)).to(tl.float32)
                q3 = q3 * tl.load(W_ptr + (3 * CHUNK_DIM + offs_c)).to(tl.float32)
            nope_half = offs_c >= HALF_C
            qv0 = tl.where(nope_half, q0, 0.0)
            qv1 = q1
            qv2 = tl.where(nope_half, q2, 0.0)
            qv3 = q3
        else:
            q_rot = tl.load(q_base + (0 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            qv1 = tl.load(q_base + (1 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            qv2 = tl.load(q_base + (2 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            qv3 = tl.load(q_base + (3 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            if HAS_W:
                qv1 = qv1 * tl.load(W_ptr + (1 * CHUNK_DIM + offs_c)).to(tl.float32)
                qv2 = qv2 * tl.load(W_ptr + (2 * CHUNK_DIM + offs_c)).to(tl.float32)
                qv3 = qv3 * tl.load(W_ptr + (3 * CHUNK_DIM + offs_c)).to(tl.float32)

        row_head_base = ROW_ptr + bi * stride_rb + hkv * stride_rh
        chunk_tokens = tl.cdiv(kv_len, num_splits)
        split_start = tl.minimum(si * chunk_tokens, kv_len)
        split_end = tl.minimum(split_start + chunk_tokens, kv_len)

        m_i = -float("inf")
        l_i = 0.0
        acc0 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        acc1 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        acc2 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        acc3 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        offs_n_base = tl.arange(0, BLOCK_N)

        for start_n in range(split_start, split_end, BLOCK_N):
            offs_n = start_n + offs_n_base
            valid_n = offs_n < split_end
            row_ptrs = row_head_base + offs_n[:, None] * stride_rn

            # Consume k_rot immediately so its registers are freed before loading v0..v3!
            k_rot = tl.load(
                row_ptrs + (0 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                mask=valid_n[:, None],
                other=0.0,
            ).to(tl.float32)
            dot_acc = tl.sum(k_rot * q_rot[None, :], axis=1)

            # Hold v tiles in native slab dtype (BF16 = half register footprint!) across softmax
            if ROTARY_NEOX:
                v0 = tl.load(
                    row_ptrs + (1 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                    mask=valid_n[:, None],
                    other=0.0,
                )
                dot_acc = dot_acc + tl.sum(v0.to(tl.float32) * qv0[None, :], axis=1)

            v1 = tl.load(
                row_ptrs + (2 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                mask=valid_n[:, None],
                other=0.0,
            )
            dot_acc = dot_acc + tl.sum(v1.to(tl.float32) * qv1[None, :], axis=1)

            v2 = tl.load(
                row_ptrs + (3 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                mask=valid_n[:, None],
                other=0.0,
            )
            dot_acc = dot_acc + tl.sum(v2.to(tl.float32) * qv2[None, :], axis=1)

            v3 = tl.load(
                row_ptrs + (4 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                mask=valid_n[:, None],
                other=0.0,
            )
            dot_acc = dot_acc + tl.sum(v3.to(tl.float32) * qv3[None, :], axis=1)

            s = dot_acc * scale
            s = tl.where(valid_n, s, -float("inf"))

            m_ij = tl.max(s, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid_n, tl.exp(s - m_new), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=0)
            if not ROTARY_NEOX:
                v0 = tl.load(
                    row_ptrs + (1 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                    mask=valid_n[:, None],
                    other=0.0,
                )
            acc0 = acc0 * alpha + tl.sum(p[:, None] * v0.to(tl.float32), axis=0)
            acc1 = acc1 * alpha + tl.sum(p[:, None] * v1.to(tl.float32), axis=0)
            acc2 = acc2 * alpha + tl.sum(p[:, None] * v2.to(tl.float32), axis=0)
            acc3 = acc3 * alpha + tl.sum(p[:, None] * v3.to(tl.float32), axis=0)
            m_i = m_new

        pm_off = bi * stride_pm_b + hq * stride_pm_h + si * stride_pm_s
        tl.store(PART_M_ptr + pm_off, m_i)
        tl.store(PART_L_ptr + pm_off, l_i)
        po_base = PART_O_ptr + bi * stride_po_b + hq * stride_po_h + si * stride_po_s
        tl.store(po_base + (0 * CHUNK_DIM + offs_c) * stride_po_d, acc0)
        tl.store(po_base + (1 * CHUNK_DIM + offs_c) * stride_po_d, acc1)
        tl.store(po_base + (2 * CHUNK_DIM + offs_c) * stride_po_d, acc2)
        tl.store(po_base + (3 * CHUNK_DIM + offs_c) * stride_po_d, acc3)

    _TRITON_SINGLE_ROW_SPLITK_KERNEL = _single_row_keqv_decode_splitk_kernel
    return _TRITON_SINGLE_ROW_SPLITK_KERNEL


def _get_triton_single_row_kernel() -> Any:
    global _TRITON_SINGLE_ROW_KERNEL
    if _TRITON_SINGLE_ROW_KERNEL is not None:
        return _TRITON_SINGLE_ROW_KERNEL

    triton, tl = _import_triton()

    @triton.jit
    def _single_row_keqv_decode_kernel(
        Q_ptr,
        W_ptr,
        ROW_ptr,
        OUT_ptr,
        scale,
        kv_len,
        q_len,
        h_q,
        n_rep,
        stride_qb,
        stride_qh,
        stride_qq,
        stride_qd,
        stride_rb,
        stride_rh,
        stride_rn,
        stride_rd,
        stride_ob,
        stride_oh,
        stride_oq,
        stride_od,
        CAUSAL: tl.constexpr,
        HAS_W: tl.constexpr,
        ROTARY_NEOX: tl.constexpr,
        CHUNK_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Single-pass fused split-dot attention over a `(B, H_kv, cap, 5 * CHUNK_DIM)` single-row KV slab.

        Fuses `k_norm.weight` folding into the CTA prologue, releases `k_rot` before loading `v0..v3`,
        and keeps `v0..v3` in native slab dtype across softmax so each 640-dim row is read from HBM ONCE.
        """
        pid0 = tl.program_id(0)
        qi = tl.program_id(1)
        bi = pid0 // h_q
        hq = pid0 % h_q
        hkv = hq // n_rep

        offs_c = tl.arange(0, CHUNK_DIM)
        q_base = Q_ptr + bi * stride_qb + hq * stride_qh + qi * stride_qq

        if ROTARY_NEOX:
            HALF_C: tl.constexpr = CHUNK_DIM // 2
            offs_rot = tl.where(offs_c < HALF_C, offs_c, 2 * CHUNK_DIM + (offs_c - HALF_C))
            q_rot = tl.load(q_base + offs_rot * stride_qd).to(tl.float32)
            q0 = tl.load(q_base + (0 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            q1 = tl.load(q_base + (1 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            q2 = tl.load(q_base + (2 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            q3 = tl.load(q_base + (3 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            if HAS_W:
                q0 = q0 * tl.load(W_ptr + (0 * CHUNK_DIM + offs_c)).to(tl.float32)
                q1 = q1 * tl.load(W_ptr + (1 * CHUNK_DIM + offs_c)).to(tl.float32)
                q2 = q2 * tl.load(W_ptr + (2 * CHUNK_DIM + offs_c)).to(tl.float32)
                q3 = q3 * tl.load(W_ptr + (3 * CHUNK_DIM + offs_c)).to(tl.float32)
            nope_half = offs_c >= HALF_C
            qv0 = tl.where(nope_half, q0, 0.0)
            qv1 = q1
            qv2 = tl.where(nope_half, q2, 0.0)
            qv3 = q3
        else:
            q_rot = tl.load(q_base + (0 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            qv1 = tl.load(q_base + (1 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            qv2 = tl.load(q_base + (2 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            qv3 = tl.load(q_base + (3 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
            if HAS_W:
                qv1 = qv1 * tl.load(W_ptr + (1 * CHUNK_DIM + offs_c)).to(tl.float32)
                qv2 = qv2 * tl.load(W_ptr + (2 * CHUNK_DIM + offs_c)).to(tl.float32)
                qv3 = qv3 * tl.load(W_ptr + (3 * CHUNK_DIM + offs_c)).to(tl.float32)

        row_head_base = ROW_ptr + bi * stride_rb + hkv * stride_rh

        m_i = -float("inf")
        l_i = 0.0
        acc0 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        acc1 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        acc2 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        acc3 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)

        q_global_pos = kv_len - q_len + qi
        loop_end = (q_global_pos + 1) if CAUSAL else kv_len
        offs_n_base = tl.arange(0, BLOCK_N)

        for start_n in range(0, loop_end, BLOCK_N):
            offs_n = start_n + offs_n_base
            valid_n = offs_n < loop_end

            row_ptrs = row_head_base + offs_n[:, None] * stride_rn

            k_rot = tl.load(
                row_ptrs + (0 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                mask=valid_n[:, None],
                other=0.0,
            ).to(tl.float32)
            dot_acc = tl.sum(k_rot * q_rot[None, :], axis=1)

            if ROTARY_NEOX:
                v0 = tl.load(
                    row_ptrs + (1 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                    mask=valid_n[:, None],
                    other=0.0,
                )
                dot_acc = dot_acc + tl.sum(v0.to(tl.float32) * qv0[None, :], axis=1)

            v1 = tl.load(
                row_ptrs + (2 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                mask=valid_n[:, None],
                other=0.0,
            )
            dot_acc = dot_acc + tl.sum(v1.to(tl.float32) * qv1[None, :], axis=1)

            v2 = tl.load(
                row_ptrs + (3 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                mask=valid_n[:, None],
                other=0.0,
            )
            dot_acc = dot_acc + tl.sum(v2.to(tl.float32) * qv2[None, :], axis=1)

            v3 = tl.load(
                row_ptrs + (4 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                mask=valid_n[:, None],
                other=0.0,
            )
            dot_acc = dot_acc + tl.sum(v3.to(tl.float32) * qv3[None, :], axis=1)

            s = dot_acc * scale
            s = tl.where(valid_n, s, -float("inf"))

            m_ij = tl.max(s, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid_n, tl.exp(s - m_new), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=0)
            if not ROTARY_NEOX:
                v0 = tl.load(
                    row_ptrs + (1 * CHUNK_DIM + offs_c[None, :]) * stride_rd,
                    mask=valid_n[:, None],
                    other=0.0,
                )
            acc0 = acc0 * alpha + tl.sum(p[:, None] * v0.to(tl.float32), axis=0)
            acc1 = acc1 * alpha + tl.sum(p[:, None] * v1.to(tl.float32), axis=0)
            acc2 = acc2 * alpha + tl.sum(p[:, None] * v2.to(tl.float32), axis=0)
            acc3 = acc3 * alpha + tl.sum(p[:, None] * v3.to(tl.float32), axis=0)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out_base = OUT_ptr + bi * stride_ob + hq * stride_oh + qi * stride_oq
        tl.store(out_base + (0 * CHUNK_DIM + offs_c) * stride_od, acc0 * inv_l)
        tl.store(out_base + (1 * CHUNK_DIM + offs_c) * stride_od, acc1 * inv_l)
        tl.store(out_base + (2 * CHUNK_DIM + offs_c) * stride_od, acc2 * inv_l)
        tl.store(out_base + (3 * CHUNK_DIM + offs_c) * stride_od, acc3 * inv_l)

    _TRITON_SINGLE_ROW_KERNEL = _single_row_keqv_decode_kernel
    return _TRITON_SINGLE_ROW_KERNEL


def single_row_keqv_decode_triton(
    q: Any,
    row: Any,
    kv_len: int | None = None,
    k_norm_weight: Any | None = None,
    rot_dim: int = 128,
    scale: float | None = None,
    causal: bool = False,
    block_n: int | None = None,
    rotary_layout: str = "prefix",
    num_splits: int | None = None,
) -> Any:
    """Fused Triton single-row `K=V` decode/prefill kernel (`TRITON_INTERPRET=1` CPU & CUDA compatible).

    Reads each 640-dim KV row from HBM ONCE per tile directly from the strided preallocated cache slab
    with ZERO KV copy and ZERO host-side `Q_eff` prep launches (`k_norm.weight` folding is fused inside
    the Triton CTA prologue, and Split-K reduction runs in a 1-launch fused Triton kernel writing
    directly in `q.dtype`).
    Automatically dispatches to Split-K parallel reduction on CUDA decode (`q_len == 1, kv_len >= 1024`)
    to saturate all GPU SMs with `BLOCK_N=16` and BF16-resident `v0..v3` registers on `sm_89`.
    Supports arbitrary batch size `B >= 1` and BOTH `rotary_layout='prefix'` and `'gemma4_neox'`.
    Requires `head_dim == 4 * rot_dim` with `rot_dim` power of 2 (e.g. Gemma-4 `head_dim=512, rot_dim=128`).
    """
    torch = _import_torch()
    triton, _ = _import_triton()
    _validate_rotary_layout(rotary_layout)
    if q.ndim != 4 or row.ndim != 4:
        raise ValueError(f"Expected 4D q and row tensors, got q={tuple(q.shape)}, row={tuple(row.shape)}")
    b, h_q, q_len, head_dim = q.shape
    rb, h_kv, cap, row_dim = row.shape
    if rb != b:
        raise ValueError(f"Batch size mismatch: q={b}, row={rb}")
    if head_dim != 4 * rot_dim or (rot_dim & (rot_dim - 1)) != 0:
        raise ValueError(
            f"Triton single-row kernel requires head_dim == 4 * rot_dim with power-of-2 rot_dim; "
            f"got head_dim={head_dim}, rot_dim={rot_dim}"
        )
    if row_dim != rot_dim + head_dim:
        raise ValueError(f"Expected row_dim={rot_dim + head_dim}, got {row_dim}")
    if h_q % h_kv != 0:
        raise ValueError(f"h_q={h_q} must be divisible by h_kv={h_kv}")

    n_kv = cap if kv_len is None else int(kv_len)
    if n_kv <= 0 or n_kv > cap:
        raise ValueError(f"Invalid kv_len={n_kv} for capacity {cap}")
    if causal and q_len > n_kv:
        raise ValueError(f"causal=True requires q_len ({q_len}) <= kv_len ({n_kv})")

    # Decide Split-K parallelism for decode (q_len == 1)
    if num_splits is not None:
        if isinstance(num_splits, bool):
            raise ValueError(f"num_splits cannot be a bool, got {num_splits!r}")
        n_splits = int(num_splits)
        if n_splits <= 0:
            raise ValueError(f"num_splits must be > 0, got {n_splits}")
    elif q_len == 1 and q.is_cuda and n_kv >= 1024:
        if n_kv <= 8192:
            n_splits = 8
        elif n_kv <= 32768:
            n_splits = 16
        else:
            n_splits = 32
    else:
        n_splits = 1

    # Never launch idle splits beyond n_kv
    if n_splits > n_kv:
        n_splits = n_kv

    eff_block_n = (16 if (n_splits > 1 or q.is_cuda) else 32) if block_n is None else int(block_n)
    if eff_block_n <= 0 or (eff_block_n & (eff_block_n - 1)) != 0:
        raise ValueError(f"block_n must be a positive power of 2, got {eff_block_n}")

    attn_scale = (head_dim ** -0.5) if scale is None else float(scale)
    n_rep = h_q // h_kv

    # Zero-copy when k_norm_weight is already a contiguous 1D FP32 tensor on q.device
    w = _normalize_k_norm_weight(k_norm_weight, head_dim, q.device)
    has_w = w is not None
    w_ptr_tensor = w if has_w else q

    # Zero-copy strided view directly into the preallocated KV slab (no .contiguous() copy!)
    row_view = row[:, :, :n_kv, :]
    if row_view.device != q.device:
        row_view = row_view.to(device=q.device)

    out_4d = torch.empty((b, h_q, q_len, head_dim), dtype=torch.float32, device=q.device)

    if q_len == 1 and n_splits > 1:
        q_3d = q[:, :, 0, :]
        out_3d = out_4d[:, :, 0, :]
        part_m = torch.empty((b, h_q, n_splits), dtype=torch.float32, device=q.device)
        part_l = torch.empty((b, h_q, n_splits), dtype=torch.float32, device=q.device)
        part_o = torch.empty((b, h_q, n_splits, head_dim), dtype=torch.float32, device=q.device)
        sk_kernel = _get_triton_single_row_splitk_kernel()
        sk_kernel[(b * h_q, n_splits)](
            q_3d,
            w_ptr_tensor,
            row_view,
            part_m,
            part_l,
            part_o,
            attn_scale,
            n_kv,
            h_q,
            n_rep,
            n_splits,
            q_3d.stride(0),
            q_3d.stride(1),
            q_3d.stride(2),
            row_view.stride(0),
            row_view.stride(1),
            row_view.stride(2),
            row_view.stride(3),
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            part_o.stride(0),
            part_o.stride(1),
            part_o.stride(2),
            part_o.stride(3),
            HAS_W=has_w,
            ROTARY_NEOX=(rotary_layout == "gemma4_neox"),
            CHUNK_DIM=rot_dim,
            BLOCK_N=eff_block_n,
            num_warps=4,
        )
        red_kernel = _get_triton_single_row_splitk_reduce_kernel()
        split_pad = int(triton.next_power_of_2(n_splits))
        red_kernel[(b * h_q,)](
            part_m,
            part_l,
            part_o,
            out_3d,
            h_q,
            n_splits,
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            part_o.stride(0),
            part_o.stride(1),
            part_o.stride(2),
            part_o.stride(3),
            out_3d.stride(0),
            out_3d.stride(1),
            out_3d.stride(2),
            CHUNK_DIM=rot_dim,
            SPLIT_PAD=split_pad,
            num_warps=4,
        )
        return out_4d.to(q.dtype)

    kernel = _get_triton_single_row_kernel()
    kernel[(b * h_q, q_len)](
        q,
        w_ptr_tensor,
        row_view,
        out_4d,
        attn_scale,
        n_kv,
        q_len,
        h_q,
        n_rep,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        row_view.stride(0),
        row_view.stride(1),
        row_view.stride(2),
        row_view.stride(3),
        out_4d.stride(0),
        out_4d.stride(1),
        out_4d.stride(2),
        out_4d.stride(3),
        CAUSAL=bool(causal and q_len > 1),
        HAS_W=has_w,
        ROTARY_NEOX=(rotary_layout == "gemma4_neox"),
        CHUNK_DIM=rot_dim,
        BLOCK_N=eff_block_n,
        num_warps=4,
    )
    return out_4d.to(q.dtype)


# ---------------------------------------------------------------------------
# Part B: KVH-025 Partial-128 3-Bit Paging + KVH-027 Exact BF16 Sink Guard
# ---------------------------------------------------------------------------
class SingleRow3BitPagedCache:
    """KVH-025 Partial-128 Rotary 3-Bit Paging + KVH-027 Exact BF16 Sink Guard.

    Architecture:
      1. `KVH-027` Exact BF16 Sink Guard (`n_bf16_sinks=4`):
         First `n_bf16_sinks` tokens (`pos 0..3`) are stored in exact unquantized BF16 (640-dim single-row),
         never touching 3-bit quantization (`0.0` sink quantization error even under 50x attention-sink spikes!).
      2. `KVH-025` Partial-128 3-Bit Single-Row Pool 0 Body:
         - Keeps the 512-dim 3-bit `V` payload (`v_idx`, `v_norm`) 100% UNTOUCHED from `.kvimage` disk
           (0 second quantization pass on the 384 NoPE dims -> 75% of K stays at full ~0.983 cosine).
         - Re-rotates and stores ONLY the 128 rotary dims `K_rot[:128]` (`rot_bits=16` exact BF16 `256 B/head`
           or `rot_bits=3` compact 3-bit MSE `48 B` payload + `2 B` norm = `50 B/head`) -> ~4x fewer rotary
           elements repacked AND lifts post-RoPE effective K cosine cleanly from ~0.951 to >= 0.980+.
         - Computes NoPE key inner products directly in `pi_v`-rotated space via exact orthogonality
           (`<q_nope_padded, pi_v^-1(y_v * ||v||)> == <pi_v(q_nope_padded), y_v> * ||v||`).
      3. Optional Dense BF16 Pool 1 Tail:
         Recent decode tokens stored in exact 640-dim BF16 single-row format and merged with sinks + Pool 0
         via exact FP32 online softmax `(m, l, acc)`.
    """

    def __init__(
        self,
        num_kv_heads: int = 2,
        head_dim: int = 512,
        rot_dim: int = 128,
        rot_bits: int = 16,
        n_bf16_sinks: int = 4,
        k_norm_weight: Any | None = None,
        v_codec: Any | None = None,
        rot_codec: Any | None = None,
        seed: int = 1337,
        sink_dtype: Any | None = None,
        rotary_layout: str = "prefix",
        device: Any | None = None,
    ) -> None:
        torch = _import_torch()
        TQ = _import_tq()
        _validate_rotary_layout(rotary_layout)

        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be > 0, got {num_kv_heads}")
        if rot_bits not in (3, 16):
            raise ValueError(f"rot_bits must be 16 (BF16) or 3 (3-bit MSE), got {rot_bits}")
        if n_bf16_sinks < 0:
            raise ValueError(f"n_bf16_sinks must be >= 0, got {n_bf16_sinks}")
        if (
            head_dim < 8
            or (head_dim & (head_dim - 1)) != 0
            or rot_dim <= 0
            or rot_dim >= head_dim
            or (rot_dim % 2) != 0
        ):
            raise ValueError(
                f"Invalid geometry head_dim={head_dim}, rot_dim={rot_dim} "
                "(head_dim must be power-of-2 >= 8 for FWHT 3-bit V codec)"
            )
        if rot_bits == 3 and (rot_dim < 8 or (rot_dim & (rot_dim - 1)) != 0):
            raise ValueError(
                f"rot_bits=3 requires power-of-2 rot_dim >= 8 for FWHT 3-bit rot codec, got rot_dim={rot_dim}"
            )

        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rot_dim = int(rot_dim)
        self.nope_dim = int(head_dim - rot_dim)
        self.row_dim = int(rot_dim + head_dim)
        self.rot_bits = int(rot_bits)
        self.n_bf16_sinks = int(n_bf16_sinks)
        self.rotary_layout = str(rotary_layout)
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.sink_dtype = torch.bfloat16 if sink_dtype is None else sink_dtype

        self.k_norm_weight = _normalize_k_norm_weight(k_norm_weight, self.head_dim, self.device)

        self.v_codec = (
            v_codec
            if v_codec is not None
            else TQ.TurboQuantCodec(dim=self.head_dim, k_mse_bits=2, v_mse_bits=3, seed=seed, device=self.device)
        )
        if int(self.v_codec.dim) != self.head_dim or int(self.v_codec.v_mse_bits) != 3:
            raise ValueError(
                f"v_codec must have dim={self.head_dim}, v_mse_bits=3; "
                f"got dim={self.v_codec.dim}, v_mse_bits={self.v_codec.v_mse_bits}"
            )

        if self.rot_bits == 3:
            self.rot_codec = (
                rot_codec
                if rot_codec is not None
                else TQ.TurboQuantCodec(
                    dim=self.rot_dim, k_mse_bits=2, v_mse_bits=3, seed=seed + 31337, device=self.device
                )
            )
            if int(self.rot_codec.dim) != self.rot_dim or int(self.rot_codec.v_mse_bits) != 3:
                raise ValueError(
                    f"rot_codec must have dim={self.rot_dim}, v_mse_bits=3; "
                    f"got dim={self.rot_codec.dim}, v_mse_bits={self.rot_codec.v_mse_bits}"
                )
        else:
            self.rot_codec = rot_codec

        # Segment 1: Exact BF16 Sink Guard (KVH-027)
        self.sink_row: Any | None = None
        self.n_sinks: int = 0

        # Segment 2: 3-Bit Single-Row Pool 0 Body (KVH-025)
        self.body_v_idx: Any | None = None      # (1, H_kv, n_body, head_dim*3//8) uint8 — UNTOUCHED!
        self.body_v_norm: Any | None = None     # (1, H_kv, n_body, 1) float16 — UNTOUCHED!
        self.body_k_rot_bf16: Any | None = None # (1, H_kv, n_body, rot_dim) bfloat16 when rot_bits==16
        self.body_k_rot_idx: Any | None = None  # (1, H_kv, n_body, rot_dim*3//8) uint8 when rot_bits==3
        self.body_k_rot_norm: Any | None = None # (1, H_kv, n_body, 1) float16 when rot_bits==3
        self.n_body: int = 0
        self.rotary_elements_repacked: int = 0
        self.full_elements_avoided: int = 0

        # Segment 3: Optional Dense BF16 Pool 1 Tail
        self.pool1_row: Any | None = None
        self.n_pool1: int = 0

    @property
    def total_tokens(self) -> int:
        return int(self.n_sinks + self.n_body + self.n_pool1)

    def reset(self) -> None:
        self.sink_row = None
        self.n_sinks = 0
        self.body_v_idx = None
        self.body_v_norm = None
        self.body_k_rot_bf16 = None
        self.body_k_rot_idx = None
        self.body_k_rot_norm = None
        self.n_body = 0
        self.rotary_elements_repacked = 0
        self.full_elements_avoided = 0
        self.pool1_row = None
        self.n_pool1 = 0

    def _build_dense_single_row(self, v: Any, cos: Any, sin: Any) -> Any:
        torch = _import_torch()
        v_dev = v.to(device=self.device)
        k_rot = apply_partial_rope_rot_only(
            v_dev,
            self.k_norm_weight,
            cos,
            sin,
            rot_dim=self.rot_dim,
            rotary_layout=self.rotary_layout,
        )
        return torch.cat((k_rot.to(self.sink_dtype), v_dev.to(self.sink_dtype)), dim=-1).contiguous()

    def set_sinks(self, v_sinks: Any, cos_sinks: Any, sin_sinks: Any) -> None:
        """Store attention-sink tokens (`pos 0..n_bf16_sinks-1`) in exact unquantized BF16 single-row format."""
        if v_sinks.ndim != 4:
            raise ValueError(f"Expected 4D v_sinks (1, H_kv, S, D), got {tuple(v_sinks.shape)}")
        b, h_kv, n_s, d = v_sinks.shape
        if b != 1 or h_kv != self.num_kv_heads or d != self.head_dim:
            raise ValueError(
                f"Expected v_sinks shape (1, {self.num_kv_heads}, S, {self.head_dim}), got {tuple(v_sinks.shape)}"
            )
        if n_s == 0:
            self.sink_row = None
            self.n_sinks = 0
            return
        self.sink_row = self._build_dense_single_row(v_sinks, cos_sinks, sin_sinks)
        self.n_sinks = int(n_s)

    def page_in_body_from_v3bit(
        self,
        v_pkg: dict[str, Any],
        cos_body: Any,
        sin_body: Any,
    ) -> dict[str, Any]:
        """Page in a 3-bit `V` `.kvimage` payload into Pool 0 WITHOUT touching `v_idx`/`v_norm`.

        Re-rotates and stores ONLY the `rot_dim` (128) rotary coordinates (`~4x` less repack compute than
        full-512 double-quantized repack), leaving all `nope_dim` (384) coordinates at untouched 3-bit V fidelity!
        """
        torch = _import_torch()
        TQ = _import_tq()

        v_idx = v_pkg["idx_p"].to(device=self.device)
        v_norm = v_pkg["v_norm"].to(device=self.device)
        if v_idx.ndim != 4 or v_norm.ndim != 4:
            raise ValueError(f"Expected 4D v_idx/v_norm, got {tuple(v_idx.shape)} / {tuple(v_norm.shape)}")
        b, h_kv, n_body, packed_bytes = v_idx.shape
        expected_v_bytes = (self.head_dim // 8) * 3
        if b != 1 or h_kv != self.num_kv_heads or packed_bytes != expected_v_bytes:
            raise ValueError(
                f"Expected v_idx shape (1, {self.num_kv_heads}, N, {expected_v_bytes}), got {tuple(v_idx.shape)}"
            )
        expected_norm_shape = (1, self.num_kv_heads, n_body, 1)
        if tuple(v_norm.shape) != expected_norm_shape:
            raise ValueError(
                f"Expected v_norm shape {expected_norm_shape}, got {tuple(v_norm.shape)}"
            )

        # Keep 3-bit V payload 100% UNTOUCHED!
        self.body_v_idx = v_idx
        self.body_v_norm = v_norm
        self.n_body = int(n_body)

        if n_body == 0:
            self.body_k_rot_bf16 = None
            self.body_k_rot_idx = None
            self.body_k_rot_norm = None
            self.rotary_elements_repacked = 0
            self.full_elements_avoided = 0
            return {"n_body": 0, "rotary_elements_repacked": 0, "repack_compute_reduction": 1.0}

        # Decode V_3bit once to recover pre-RoPE rotary coords, then rotate ONLY the 128 rotary dims!
        idx_u = TQ.unpack_3bit(v_idx)
        v_deq = self.v_codec.pi_v.inverse(self.v_codec.v_centroids[idx_u] * v_norm.float())
        k_rot = apply_partial_rope_rot_only(
            v_deq,
            self.k_norm_weight,
            cos_body,
            sin_body,
            rot_dim=self.rot_dim,
            rotary_layout=self.rotary_layout,
        )

        if self.rot_bits == 16:
            self.body_k_rot_bf16 = k_rot.to(torch.bfloat16).contiguous()
            self.body_k_rot_idx = None
            self.body_k_rot_norm = None
        else:
            rot_pkg = self.rot_codec.quantize_values(k_rot)
            self.body_k_rot_idx = rot_pkg["idx_p"].contiguous()
            self.body_k_rot_norm = rot_pkg["v_norm"].contiguous()
            self.body_k_rot_bf16 = None

        self.rotary_elements_repacked = int(n_body * h_kv * self.rot_dim)
        self.full_elements_avoided = int(n_body * h_kv * self.nope_dim)
        return {
            "n_body": self.n_body,
            "rotary_elements_repacked": self.rotary_elements_repacked,
            "full_512_elements": int(n_body * h_kv * self.head_dim),
            "repack_compute_reduction": float(self.head_dim) / float(self.rot_dim),
        }

    def ingest_sequence(self, v: Any, cos: Any, sin: Any) -> dict[str, Any]:
        """Split a sequence into `[exact BF16 sinks (0..n_bf16_sinks-1), 3-bit single-row Pool 0 body]`."""
        if v.ndim != 4:
            raise ValueError(f"Expected 4D v (1, H_kv, N, D), got {tuple(v.shape)}")
        _, _, total_n, _ = v.shape
        n_s = min(self.n_bf16_sinks, total_n)

        def _slice_cs(t: Any, start: int, end: int) -> Any:
            if t.ndim == 2:
                return t[start:end, :]
            if t.ndim == 3:
                return t[:, start:end, :]
            if t.ndim == 4:
                return t[:, :, start:end, :]
            raise ValueError(f"Unsupported cos/sin ndim={t.ndim}")

        if n_s > 0:
            self.set_sinks(v[:, :, :n_s, :], _slice_cs(cos, 0, n_s), _slice_cs(sin, 0, n_s))
        else:
            self.sink_row = None
            self.n_sinks = 0

        if total_n > n_s:
            v_body = v[:, :, n_s:, :].to(device=self.device)
            v_pkg = self.v_codec.quantize_values(v_body)
            page_stats = self.page_in_body_from_v3bit(
                v_pkg,
                _slice_cs(cos, n_s, total_n),
                _slice_cs(sin, n_s, total_n),
            )
        else:
            self.body_v_idx = None
            self.body_v_norm = None
            self.body_k_rot_bf16 = None
            self.body_k_rot_idx = None
            self.body_k_rot_norm = None
            self.n_body = 0
            self.rotary_elements_repacked = 0
            self.full_elements_avoided = 0
            page_stats = {"n_body": 0, "rotary_elements_repacked": 0, "repack_compute_reduction": 1.0}

        return {
            "n_sinks": self.n_sinks,
            "n_body": self.n_body,
            "n_pool1": self.n_pool1,
            **page_stats,
        }

    def append_pool1_tail(self, v_tail: Any, cos_tail: Any, sin_tail: Any) -> None:
        """Append live decode / tail tokens to dense BF16 single-row Pool 1."""
        torch = _import_torch()
        if v_tail.ndim != 4:
            raise ValueError(f"Expected 4D v_tail (1, H_kv, T, D), got {tuple(v_tail.shape)}")
        b, h_kv, n_t, d = v_tail.shape
        if b != 1 or h_kv != self.num_kv_heads or d != self.head_dim:
            raise ValueError(
                f"Expected v_tail shape (1, {self.num_kv_heads}, T, {self.head_dim}), got {tuple(v_tail.shape)}"
            )
        if n_t == 0:
            return
        new_row = self._build_dense_single_row(v_tail, cos_tail, sin_tail)
        if self.pool1_row is None:
            self.pool1_row = new_row
        else:
            self.pool1_row = torch.cat((self.pool1_row, new_row), dim=2).contiguous()
        self.n_pool1 = int(self.pool1_row.shape[2])

    def _reconstruct_dense_row_kv(self, row: Any) -> tuple[Any, Any]:
        torch = _import_torch()
        k_rot = row[:, :, :, : self.rot_dim].float()
        v_full = row[:, :, :, self.rot_dim : self.row_dim].float()
        if self.rotary_layout == "prefix":
            k_nope = v_full[..., self.rot_dim :]
            if self.k_norm_weight is not None:
                k_nope = k_nope * self.k_norm_weight[self.rot_dim :].view(1, 1, 1, -1)
            k_full = torch.cat((k_rot, k_nope), dim=-1)
        else:
            k_full = v_full.clone()
            if self.k_norm_weight is not None:
                k_full = k_full * self.k_norm_weight.view(1, 1, 1, -1)
            half_d = self.head_dim // 2
            rot_pairs = self.rot_dim // 2
            k_full[..., :rot_pairs] = k_rot[..., :rot_pairs]
            k_full[..., half_d : half_d + rot_pairs] = k_rot[..., rot_pairs:]
        return k_full, v_full

    def sink_k_rot_view(self) -> Any:
        if self.sink_row is None:
            return None
        return self.sink_row[:, :, :, : self.rot_dim]

    def sink_v_view(self) -> Any:
        if self.sink_row is None:
            return None
        return self.sink_row[:, :, :, self.rot_dim : self.row_dim]

    def reconstruct_sink_kv(self) -> tuple[Any, Any]:
        if self.sink_row is None:
            raise ValueError("No BF16 sinks populated")
        return self._reconstruct_dense_row_kv(self.sink_row)

    def reconstruct_body_kv(self) -> tuple[Any, Any]:
        """Reconstruct effective `(K_body, V_body)` in FP32 for quality/cosine diagnostics."""
        torch = _import_torch()
        TQ = _import_tq()
        if self.n_body == 0 or self.body_v_idx is None or self.body_v_norm is None:
            empty = torch.empty((1, self.num_kv_heads, 0, self.head_dim), dtype=torch.float32, device=self.device)
            return empty, empty

        v_idx_u = TQ.unpack_3bit(self.body_v_idx)
        v_deq = self.v_codec.pi_v.inverse(self.v_codec.v_centroids[v_idx_u] * self.body_v_norm.float())

        if self.rot_bits == 16:
            assert self.body_k_rot_bf16 is not None
            k_rot = self.body_k_rot_bf16.float()
        else:
            assert self.body_k_rot_idx is not None and self.body_k_rot_norm is not None
            r_idx_u = TQ.unpack_3bit(self.body_k_rot_idx)
            k_rot = self.rot_codec.pi_v.inverse(
                self.rot_codec.v_centroids[r_idx_u] * self.body_k_rot_norm.float()
            )

        if self.rotary_layout == "prefix":
            k_nope = v_deq[..., self.rot_dim :]
            if self.k_norm_weight is not None:
                k_nope = k_nope * self.k_norm_weight[self.rot_dim :].view(1, 1, 1, -1)
            k_full = torch.cat((k_rot, k_nope), dim=-1)
        else:
            k_full = v_deq.clone()
            if self.k_norm_weight is not None:
                k_full = k_full * self.k_norm_weight.view(1, 1, 1, -1)
            half_d = self.head_dim // 2
            rot_pairs = self.rot_dim // 2
            k_full[..., :rot_pairs] = k_rot[..., :rot_pairs]
            k_full[..., half_d : half_d + rot_pairs] = k_rot[..., rot_pairs:]
        return k_full, v_deq

    def reconstruct_body_k(self) -> Any:
        return self.reconstruct_body_kv()[0]

    def reconstruct_all_kv(self) -> tuple[Any, Any]:
        """Reconstruct full `(K_all, V_all)` across `[sinks, body, pool1]` for exact parity verification."""
        torch = _import_torch()
        ks: list[Any] = []
        vs: list[Any] = []
        if self.sink_row is not None and self.n_sinks > 0:
            k_s, v_s = self._reconstruct_dense_row_kv(self.sink_row)
            ks.append(k_s)
            vs.append(v_s)
        if self.n_body > 0:
            k_b, v_b = self.reconstruct_body_kv()
            ks.append(k_b)
            vs.append(v_b)
        if self.pool1_row is not None and self.n_pool1 > 0:
            k_p, v_p = self._reconstruct_dense_row_kv(self.pool1_row)
            ks.append(k_p)
            vs.append(v_p)
        if not ks:
            empty = torch.empty((1, self.num_kv_heads, 0, self.head_dim), dtype=torch.float32, device=self.device)
            return empty, empty
        return torch.cat(ks, dim=2), torch.cat(vs, dim=2)

    def bytes_per_token(self) -> dict[str, Any]:
        """Detailed byte accounting for sinks, 3-bit single-row Pool 0 body, and dense Pool 1 tail."""
        torch = _import_torch()
        v_payload_per_head = (self.head_dim // 8) * 3  # 192 B for D=512
        v_norm_per_head = 2  # fp16
        v_bytes_per_head = v_payload_per_head + v_norm_per_head  # 194 B

        if self.rot_bits == 16:
            rot_payload_per_head = self.rot_dim * 2  # 256 B
            rot_norm_per_head = 0
        else:
            rot_payload_per_head = (self.rot_dim // 8) * 3  # 48 B
            rot_norm_per_head = 2  # fp16
        rot_bytes_per_head = rot_payload_per_head + rot_norm_per_head  # 256 B or 50 B

        body_bytes_per_head = v_bytes_per_head + rot_bytes_per_head  # 450 B or 244 B
        body_bytes_per_token = self.num_kv_heads * body_bytes_per_head

        sink_elem_bytes = int(torch.empty((), dtype=self.sink_dtype).element_size())
        dense_row_bytes_per_token = self.num_kv_heads * self.row_dim * sink_elem_bytes

        sink_total_bytes = self.n_sinks * dense_row_bytes_per_token
        body_total_bytes = self.n_body * body_bytes_per_token
        pool1_total_bytes = self.n_pool1 * dense_row_bytes_per_token
        total_bytes = sink_total_bytes + body_total_bytes + pool1_total_bytes
        total_toks = self.total_tokens

        effective_bpt = (
            float(total_bytes) / float(total_toks) if total_toks > 0 else float(body_bytes_per_token)
        )
        dual_bf16_bpt = float(self.num_kv_heads * 2 * self.head_dim * 2)  # 2048 * H_kv

        return {
            "rot_bits": self.rot_bits,
            "n_bf16_sinks": self.n_sinks,
            "n_body": self.n_body,
            "n_pool1": self.n_pool1,
            "total_tokens": total_toks,
            "v_payload_bytes_per_head": v_payload_per_head,
            "v_bytes_per_head": v_bytes_per_head,
            "rot_payload_bytes_per_head": rot_payload_per_head,
            "rot_bytes_per_head": rot_bytes_per_head,
            "body_bytes_per_head": body_bytes_per_head,
            "body_bytes_per_token": body_bytes_per_token,
            "sink_total_bytes": sink_total_bytes,
            "body_total_bytes": body_total_bytes,
            "pool1_total_bytes": pool1_total_bytes,
            "total_bytes": total_bytes,
            "effective_bytes_per_token": round(effective_bpt, 4),
            "dual_bf16_bytes_per_token": int(dual_bf16_bpt),
            "compression_vs_dual_bf16": round(dual_bf16_bpt / max(effective_bpt, 1e-9), 4),
        }

    def _dense_row_segment_stats(
        self,
        q_rot: Any,
        q_nope_eff: Any,
        row: Any,
        n_rep: int,
        attn_scale: float,
        causal: bool,
        seg_start: int,
        total_kv_len: int,
        q_len: int,
    ) -> tuple[Any, Any, Any]:
        torch = _import_torch()
        seg_len = int(row.shape[2])
        k_rot_rep = _repeat_kv_heads(row[:, :, :, : self.rot_dim], n_rep).float()
        v_rep = _repeat_kv_heads(row[:, :, :, self.rot_dim : self.row_dim], n_rep).float()
        scores_rot = torch.matmul(q_rot, k_rot_rep.transpose(-2, -1))
        if self.rotary_layout == "prefix":
            k_nope_rep = _repeat_kv_heads(row[:, :, :, 2 * self.rot_dim : self.row_dim], n_rep).float()
            scores_nope = torch.matmul(q_nope_eff, k_nope_rep.transpose(-2, -1))
        else:
            half_d = self.head_dim // 2
            rot_pairs = self.rot_dim // 2
            q_n0, q_n1 = q_nope_eff
            k_n0 = _repeat_kv_heads(row[:, :, :, self.rot_dim + rot_pairs : self.rot_dim + half_d], n_rep).float()
            k_n1 = _repeat_kv_heads(
                row[:, :, :, self.rot_dim + half_d + rot_pairs : self.row_dim], n_rep
            ).float()
            scores_nope = torch.matmul(q_n0, k_n0.transpose(-2, -1)) + torch.matmul(
                q_n1, k_n1.transpose(-2, -1)
            )
        scores = (scores_rot + scores_nope) * attn_scale
        if causal and q_len > 1:
            q_pos = torch.arange(total_kv_len - q_len, total_kv_len, device=row.device).unsqueeze(1)
            k_pos = torch.arange(seg_start, seg_start + seg_len, device=row.device).unsqueeze(0)
            scores = scores.masked_fill(~(k_pos <= q_pos).view(1, 1, q_len, seg_len), float("-inf"))
        return _segment_softmax_stats(scores, v_rep)

    def _body_3bit_segment_stats(
        self,
        q: Any,
        q_rot: Any,
        n_rep: int,
        attn_scale: float,
        causal: bool,
        seg_start: int,
        total_kv_len: int,
        q_len: int,
    ) -> tuple[Any, Any, Any]:
        """Compute `(m, l, acc)` for the 3-bit single-row Pool 0 body directly in orthogonal rotated space!"""
        torch = _import_torch()
        TQ = _import_tq()
        assert self.body_v_idx is not None and self.body_v_norm is not None

        # 1. Rotary score over ONLY the 128 rotary dims (BF16 exact or 3-bit orthogonal rotated space)
        if self.rot_bits == 16:
            assert self.body_k_rot_bf16 is not None
            k_rot_rep = _repeat_kv_heads(self.body_k_rot_bf16, n_rep).float()
            scores_rot = torch.matmul(q_rot, k_rot_rep.transpose(-2, -1))
        else:
            assert self.body_k_rot_idx is not None and self.body_k_rot_norm is not None
            r_idx_u = TQ.unpack_3bit(self.body_k_rot_idx)
            y_rot = self.rot_codec.v_centroids[r_idx_u] * self.body_k_rot_norm.float()
            y_rot_rep = _repeat_kv_heads(y_rot, n_rep)
            q_rot_pi = self.rot_codec.pi_v.forward(q_rot)
            scores_rot = torch.matmul(q_rot_pi, y_rot_rep.transpose(-2, -1))

        # 2. NoPE score directly in pi_v-rotated space: <q_nope_padded, V_deq> == <pi_v(q_nope_padded), y_v * ||v||>!
        qf = q.float()
        nope_mask = _extract_nope_mask(self.head_dim, self.rot_dim, self.rotary_layout, q.device)
        q_nope_padded = torch.where(nope_mask.view(1, 1, 1, self.head_dim), qf, torch.zeros_like(qf))
        if self.k_norm_weight is not None:
            q_nope_padded = q_nope_padded * self.k_norm_weight.view(1, 1, 1, self.head_dim)
        q_nope_pi = self.v_codec.pi_v.forward(q_nope_padded)

        v_idx_u = TQ.unpack_3bit(self.body_v_idx)
        y_v = self.v_codec.v_centroids[v_idx_u] * self.body_v_norm.float()  # (1, H_kv, n_body, D)
        y_v_rep = _repeat_kv_heads(y_v, n_rep)
        scores_nope = torch.matmul(q_nope_pi, y_v_rep.transpose(-2, -1))

        scores = (scores_rot + scores_nope) * attn_scale
        if causal and q_len > 1:
            q_pos = torch.arange(total_kv_len - q_len, total_kv_len, device=q.device).unsqueeze(1)
            k_pos = torch.arange(seg_start, seg_start + self.n_body, device=q.device).unsqueeze(0)
            scores = scores.masked_fill(~(k_pos <= q_pos).view(1, 1, q_len, self.n_body), float("-inf"))

        # Weighted sum in rotated V space -> apply pi_v.inverse ONCE on the accumulated output!
        m, l, acc_rot = _segment_softmax_stats(scores, y_v_rep)
        acc = self.v_codec.pi_v.inverse(acc_rot)
        return m, l, acc

    def attend(
        self,
        q: Any,
        scale: float | None = None,
        causal: bool = False,
    ) -> Any:
        """Exact FP32 online softmax merging BF16 sinks + 3-bit single-row Pool 0 + optional dense Pool 1 tail."""
        torch = _import_torch()
        if self.total_tokens == 0:
            raise ValueError("Cannot attend over empty SingleRow3BitPagedCache")
        if q.ndim != 4:
            raise ValueError(f"Expected 4D q (1, H_q, Q, D), got {tuple(q.shape)}")
        b, h_q, q_len, head_dim = q.shape
        if b != 1 or head_dim != self.head_dim:
            raise ValueError(f"Expected q shape (1, H_q, Q, {self.head_dim}), got {tuple(q.shape)}")
        if h_q % self.num_kv_heads != 0:
            raise ValueError(f"h_q={h_q} must be divisible by num_kv_heads={self.num_kv_heads}")

        q_dev = q.to(device=self.device)
        n_rep = h_q // self.num_kv_heads
        attn_scale = (self.head_dim ** -0.5) if scale is None else float(scale)
        total_kv = self.total_tokens
        if causal and q_len > total_kv:
            raise ValueError(f"causal=True requires q_len ({q_len}) <= total_tokens ({total_kv})")

        q_rot, q_nope_eff = _fold_knorm_into_q_nope(q_dev, self.k_norm_weight, self.rot_dim, self.rotary_layout)

        m_tot = torch.full((1, h_q, q_len), float("-inf"), dtype=torch.float32, device=self.device)
        l_tot = torch.zeros((1, h_q, q_len), dtype=torch.float32, device=self.device)
        acc_tot = torch.zeros((1, h_q, q_len, self.head_dim), dtype=torch.float32, device=self.device)

        cursor = 0
        if self.sink_row is not None and self.n_sinks > 0:
            m_s, l_s, acc_s = self._dense_row_segment_stats(
                q_rot, q_nope_eff, self.sink_row, n_rep, attn_scale, causal, cursor, total_kv, q_len
            )
            m_tot, l_tot, acc_tot = _online_softmax_merge(m_tot, l_tot, acc_tot, m_s, l_s, acc_s)
            cursor += self.n_sinks

        if self.n_body > 0:
            m_b, l_b, acc_b = self._body_3bit_segment_stats(
                q_dev, q_rot, n_rep, attn_scale, causal, cursor, total_kv, q_len
            )
            m_tot, l_tot, acc_tot = _online_softmax_merge(m_tot, l_tot, acc_tot, m_b, l_b, acc_b)
            cursor += self.n_body

        if self.pool1_row is not None and self.n_pool1 > 0:
            m_p, l_p, acc_p = self._dense_row_segment_stats(
                q_rot, q_nope_eff, self.pool1_row, n_rep, attn_scale, causal, cursor, total_kv, q_len
            )
            m_tot, l_tot, acc_tot = _online_softmax_merge(m_tot, l_tot, acc_tot, m_p, l_p, acc_p)

        denom = torch.where(l_tot > 0.0, l_tot, torch.ones_like(l_tot)).unsqueeze(-1)
        out = acc_tot / denom
        return out.to(device=q.device, dtype=q.dtype)


# ---------------------------------------------------------------------------
# Part C: KVH-028 Factorized Context Attention (FCA) Stair Position Schedule
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FCASpanSlice:
    """Index slice metadata for one candidate span (+ optional per-span query probe) in a packed FCA pass."""

    span_index: int
    span_start: int
    span_end: int
    query_start: int
    query_end: int
    length: int
    query_len: int
    base_pos: int

    @property
    def block_start(self) -> int:
        return self.span_start

    @property
    def block_end(self) -> int:
        return self.query_end

    @property
    def block_len(self) -> int:
        return self.length + self.query_len


@dataclass
class FCAStairSchedule:
    """KVH-028 Factorized Context Attention (FCA) Stair Position Schedule & Exact Block-Sparse Causal Mask.

    Packed sequence layout:
      `[Pool 0 (pool0_len)] + [Span 0 (L_0), Query 0 (Q)] + ... + [Span M-1 (L_{M-1}), Query M-1 (Q)]`

    Invariants:
      1. Zero Cross-Span Bleed: Span `i` (and Query `i`) attends ONLY to `[Pool 0] + [its own causal prefix]`.
      2. Bounded Stair RoPE Base (`KVH-029` PACE Drift Guard): Every span `m` starts at the identical
         position `base_pos = min(pool0_len, max_rope_gap) <= max_rope_gap`, regardless of `sum(span_lengths)`.
    """

    pool0_len: int
    span_lengths: tuple[int, ...]
    query_len: int
    max_rope_gap: int
    base_pos: int
    total_len: int
    active_len: int
    position_ids: np.ndarray
    active_position_ids: np.ndarray
    block_ids: np.ndarray
    span_slices: tuple[FCASpanSlice, ...]
    _dense_mask: np.ndarray | None = None

    @property
    def num_spans(self) -> int:
        return len(self.span_slices)

    @property
    def max_span_start_rope_gap(self) -> int:
        """Maximum rotary gap from Pool 0 start/boundary to any span's start position (always `<= max_rope_gap`)."""
        return int(self.base_pos)

    @property
    def max_position_id(self) -> int:
        if self.total_len == 0:
            return 0
        return int(self.position_ids.max())

    def can_attend(self, q_idx: int, k_idx: int) -> bool:
        """Exact O(1) attention-visibility predicate valid at any sequence length (even 128K+)."""
        if q_idx < 0 or q_idx >= self.total_len or k_idx < 0 or k_idx >= self.total_len:
            raise IndexError(f"Index out of bounds: q_idx={q_idx}, k_idx={k_idx}, total_len={self.total_len}")
        if k_idx > q_idx:
            return False
        kb = int(self.block_ids[k_idx])
        if kb == -1:
            return True
        return kb == int(self.block_ids[q_idx])

    def materialize_attention_mask(self, active_only: bool = False) -> np.ndarray:
        """Materialize exact boolean causal block-sparse mask (`True` = allowed, `False` = masked)."""
        if active_only:
            q_rows = np.arange(self.pool0_len, self.total_len, dtype=np.int32)
            q_blocks = self.block_ids[self.pool0_len :]
        else:
            if self._dense_mask is not None:
                return self._dense_mask
            q_rows = np.arange(0, self.total_len, dtype=np.int32)
            q_blocks = self.block_ids

        k_cols = np.arange(0, self.total_len, dtype=np.int32)
        causal = k_cols[None, :] <= q_rows[:, None]
        is_pool0_k = self.block_ids[None, :] == -1
        same_span = self.block_ids[None, :] == q_blocks[:, None]
        mask = causal & (is_pool0_k | same_span)
        mask.setflags(write=False)
        return mask

    @property
    def attention_mask(self) -> np.ndarray:
        """Dense `(total_len, total_len)` read-only boolean mask (cached when `total_len <= max_dense_mask_len`)."""
        if self._dense_mask is not None:
            return self._dense_mask
        if self.total_len > 8192:
            raise MemoryError(
                f"Refusing to implicitly materialize {self.total_len}x{self.total_len} dense mask; "
                "use schedule.block_ids, schedule.can_attend(), or fca_parallel_span_attention(mode='block_sparse')"
            )
        self._dense_mask = self.materialize_attention_mask(active_only=False)
        return self._dense_mask

    @property
    def active_attention_mask(self) -> np.ndarray:
        """Dense `(active_len, total_len)` boolean mask for active `[spans + queries]` attending to `[Pool 0 + active]`."""
        if self._dense_mask is not None:
            return self._dense_mask[self.pool0_len :, :]
        if self.active_len * self.total_len > 8192 * 8192:
            raise MemoryError(
                f"Refusing to implicitly materialize {self.active_len}x{self.total_len} active mask; "
                "use schedule.block_ids or fca_parallel_span_attention(mode='block_sparse')"
            )
        return self.materialize_attention_mask(active_only=True)


def build_fca_stair_schedule(
    pool0_len: int,
    span_lengths: Sequence[int],
    query_len: int = 0,
    max_rope_gap: int = 8192,
    *,
    materialize_mask: bool | None = None,
    max_dense_mask_len: int = 4096,
) -> FCAStairSchedule:
    """Build a pure-Python/NumPy `KVH-028` FCA Stair Position Schedule for `M` parallel candidate spans.

    - Every span `m` starts at the exact same bounded stair base position `base_pos = min(pool0_len, max_rope_gap)`
      so `base_pos <= max_rope_gap` even when `sum(span_lengths)` exceeds 32K-128K!
    - Every span `m` (+ optional per-span query probe of length `query_len`) attends strictly to
      `[Pool 0] + [its own causal prefix]` with exact `0.0` cross-span bleed.
    - Pure Python + NumPy: NEVER imports `torch`, `triton`, or `transformers`.
    """
    p0 = int(pool0_len)
    q_len = int(query_len)
    gap = int(max_rope_gap)

    if p0 < 0:
        raise ValueError(f"pool0_len must be >= 0, got {p0}")
    if q_len < 0:
        raise ValueError(f"query_len must be >= 0, got {q_len}")
    if gap <= 0:
        raise ValueError(f"max_rope_gap must be > 0, got {gap}")

    spans = tuple(int(x) for x in span_lengths)
    if len(spans) == 0:
        raise ValueError("span_lengths must be non-empty")
    for idx, sl in enumerate(spans):
        if sl <= 0:
            raise ValueError(f"span_lengths[{idx}] must be > 0, got {sl}")

    base_pos = min(p0, gap)
    active_len = sum(spans) + len(spans) * q_len
    total_len = p0 + active_len

    position_ids = np.empty((total_len,), dtype=np.int64)
    block_ids = np.empty((total_len,), dtype=np.int32)

    if p0 > 0:
        position_ids[:p0] = np.arange(0, p0, dtype=np.int64)
        block_ids[:p0] = -1

    slices: list[FCASpanSlice] = []
    cursor = p0
    for m, sl in enumerate(spans):
        span_start = cursor
        span_end = span_start + sl
        query_start = span_end
        query_end = query_start + q_len
        block_len = sl + q_len

        position_ids[span_start:query_end] = np.arange(base_pos, base_pos + block_len, dtype=np.int64)
        block_ids[span_start:query_end] = m

        slices.append(
            FCASpanSlice(
                span_index=m,
                span_start=span_start,
                span_end=span_end,
                query_start=query_start,
                query_end=query_end,
                length=sl,
                query_len=q_len,
                base_pos=base_pos,
            )
        )
        cursor = query_end

    position_ids.setflags(write=False)
    block_ids.setflags(write=False)
    should_materialize = (total_len <= int(max_dense_mask_len)) if materialize_mask is None else bool(materialize_mask)
    sched = FCAStairSchedule(
        pool0_len=p0,
        span_lengths=spans,
        query_len=q_len,
        max_rope_gap=gap,
        base_pos=base_pos,
        total_len=total_len,
        active_len=active_len,
        position_ids=position_ids,
        active_position_ids=position_ids[p0:],
        block_ids=block_ids,
        span_slices=tuple(slices),
        _dense_mask=None,
    )
    if should_materialize:
        sched._dense_mask = sched.materialize_attention_mask(active_only=False)
    return sched


def fca_parallel_span_attention(
    q: Any,
    k: Any,
    v: Any,
    schedule: FCAStairSchedule,
    *,
    k_pool0: Any | None = None,
    v_pool0: Any | None = None,
    scale: float | None = None,
    mode: str = "block_sparse",
) -> Any:
    """Execute exact `KVH-028` Factorized Context Attention over `M` parallel candidate spans in one pass.

    Supports two input modes:
      1. Full packed sequence (`k_pool0=None, v_pool0=None`):
         `q, k, v` have shape `(B, H_q/H_kv, schedule.total_len, D)`.
      2. Pinned Pool 0 KV cache (`k_pool0, v_pool0` supplied with length `schedule.pool0_len`):
         `q, k, v` have shape `(B, H_q/H_kv, schedule.active_len, D)` (only candidate spans + queries!).

    Execution modes:
      - `mode="block_sparse"` (default): O(pool0 * active + sum(L_m^2)), zero cross-span memory reads,
        guaranteed `0.0` cross-span bleed even at 32K-128K total span length!
      - `mode="dense_mask"`: explicit single-matmul masked reference using `schedule.materialize_attention_mask()`.
    """
    torch = _import_torch()
    if mode not in ("block_sparse", "dense_mask"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'block_sparse' or 'dense_mask'")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D q, k, v tensors; got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")

    b, h_q, q_seq, head_dim = q.shape
    kb, h_kv, k_seq, kd = k.shape
    vb, vh_kv, v_seq, vd = v.shape
    if not (b == kb == vb and h_kv == vh_kv and head_dim == kd == vd and k_seq == v_seq):
        raise ValueError(
            f"Incompatible q/k/v shapes: q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if h_q % h_kv != 0:
        raise ValueError(f"h_q={h_q} must be divisible by h_kv={h_kv}")

    cached_pool0 = k_pool0 is not None or v_pool0 is not None
    if cached_pool0:
        if k_pool0 is None or v_pool0 is None:
            raise ValueError("k_pool0 and v_pool0 must both be provided when using cached Pool 0 mode")
        if k_pool0.ndim != 4 or v_pool0.ndim != 4:
            raise ValueError(
                f"Expected 4D k_pool0/v_pool0 tensors, got {tuple(k_pool0.shape)} vs {tuple(v_pool0.shape)}"
            )
        if k_pool0.shape != v_pool0.shape or k_pool0.shape[:2] != (b, h_kv) or k_pool0.shape[3] != head_dim:
            raise ValueError(f"Incompatible Pool 0 KV shapes: {tuple(k_pool0.shape)} vs {tuple(v_pool0.shape)}")
        if k_pool0.shape[2] != schedule.pool0_len:
            raise ValueError(
                f"k_pool0 length {k_pool0.shape[2]} != schedule.pool0_len {schedule.pool0_len}"
            )
        if q_seq != schedule.active_len or k_seq != schedule.active_len:
            raise ValueError(
                f"Cached Pool 0 mode expects active_len={schedule.active_len}, got q={q_seq}, k={k_seq}"
            )
    else:
        if q_seq != schedule.total_len or k_seq != schedule.total_len:
            raise ValueError(
                f"Full packed mode expects total_len={schedule.total_len}, got q={q_seq}, k={k_seq}"
            )

    n_rep = h_q // h_kv
    attn_scale = (head_dim ** -0.5) if scale is None else float(scale)

    if mode == "dense_mask":
        k_all = torch.cat((k_pool0, k), dim=2) if cached_pool0 else k
        v_all = torch.cat((v_pool0, v), dim=2) if cached_pool0 else v
        k_rep = _repeat_kv_heads(k_all, n_rep).float()
        v_rep = _repeat_kv_heads(v_all, n_rep).float()
        scores = torch.matmul(q.float(), k_rep.transpose(-2, -1)) * attn_scale
        mask_np = schedule.materialize_attention_mask(active_only=cached_pool0)
        mask_t = torch.tensor(mask_np, device=q.device, dtype=torch.bool)
        scores = scores.masked_fill(~mask_t.view(1, 1, q_seq, schedule.total_len), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, v_rep).to(q.dtype)

    # Fast exact block-sparse execution: each span attends ONLY to [Pool 0] + [its own causal tokens]
    out = torch.empty((b, h_q, q_seq, head_dim), dtype=torch.float32, device=q.device)
    p0 = schedule.pool0_len

    if cached_pool0:
        kp0_rep = _repeat_kv_heads(k_pool0, n_rep).float() if p0 > 0 else None
        vp0_rep = _repeat_kv_heads(v_pool0, n_rep).float() if p0 > 0 else None
        offset_shift = p0
    else:
        kp0_rep = _repeat_kv_heads(k[:, :, :p0, :], n_rep).float() if p0 > 0 else None
        vp0_rep = _repeat_kv_heads(v[:, :, :p0, :], n_rep).float() if p0 > 0 else None
        offset_shift = 0
        if p0 > 0:
            q_p0 = q[:, :, :p0, :].float()
            s_p0 = torch.matmul(q_p0, kp0_rep.transpose(-2, -1)) * attn_scale
            tril = torch.tril(torch.ones((p0, p0), dtype=torch.bool, device=q.device))
            s_p0 = s_p0.masked_fill(~tril.view(1, 1, p0, p0), float("-inf"))
            out[:, :, :p0, :] = torch.matmul(torch.softmax(s_p0, dim=-1), vp0_rep)

    for sp in schedule.span_slices:
        s0 = sp.block_start - offset_shift
        s1 = sp.block_end - offset_shift
        blen = sp.block_len

        q_m = q[:, :, s0:s1, :].float()
        k_m = _repeat_kv_heads(k[:, :, s0:s1, :], n_rep).float()
        v_m = _repeat_kv_heads(v[:, :, s0:s1, :], n_rep).float()

        s_self = torch.matmul(q_m, k_m.transpose(-2, -1)) * attn_scale
        tril_m = torch.tril(torch.ones((blen, blen), dtype=torch.bool, device=q.device))
        s_self = s_self.masked_fill(~tril_m.view(1, 1, blen, blen), float("-inf"))

        if kp0_rep is not None and vp0_rep is not None:
            s_p0 = torch.matmul(q_m, kp0_rep.transpose(-2, -1)) * attn_scale
            m_p, l_p, acc_p = _segment_softmax_stats(s_p0, vp0_rep)
            m_s, l_s, acc_s = _segment_softmax_stats(s_self, v_m)
            _, l_tot, acc_tot = _online_softmax_merge(m_p, l_p, acc_p, m_s, l_s, acc_s)
            out[:, :, s0:s1, :] = acc_tot / l_tot.unsqueeze(-1)
        else:
            out[:, :, s0:s1, :] = torch.matmul(torch.softmax(s_self, dim=-1), v_m)

    return out.to(q.dtype)


__all__ = [
    "FCASpanSlice",
    "FCAStairSchedule",
    "Gemma4SingleRowKVCache",
    "SingleRow3BitPagedCache",
    "apply_partial_rope_full",
    "apply_partial_rope_rot_only",
    "build_fca_stair_schedule",
    "build_partial_rope_cos_sin",
    "fca_parallel_span_attention",
    "single_row_keqv_attention",
    "single_row_keqv_decode_triton",
]
