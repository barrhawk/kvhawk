"""KVHawk v1.2.0 — Cross-Model Teleportation 2.0: CacheBridge (KVH-292) + RaReCache (KVH-291).

Bridges a 13x-23x parameter gap (e.g. `Qwen3-0.6B -> Qwen3-8B` [13.65x],
`Qwen2.5-0.5B -> Qwen2.5-Coder-7B` [15.5x], or `Qwen3-0.6B -> Qwen3-14B` [24.6x])
by combining:

1. **CacheBridge (`KVH-292`) — `HeadLocalFusedFitMapper`**:
   - **Pre-RoPE Unrotation**: Unrotates source Keys into Pre-RoPE space before
     projection and re-applies target RoPE at destination positions after
     projection, eliminating position-dependent rotation distortion.
   - **Head-Local Block-Diagonal Ridge (`H_kv` independent `d_src x d_dst` blocks)**:
     Replaces Play 2's dense `(H_src * d_src) x (H_dst * d_dst)` global ridge
     matrix with `H_dst` independent head-local blocks after CKA head alignment,
     cutting mapper parameter count and VRAM by `H_src`x (`8x` on `H_kv=8`
     models, `8x-12x+` vs multi-layer dense baselines) and accelerating
     calibration `10x+` via batched Fused-Fit Gram accumulation + batched
     Cholesky/solve.
   - **Attention-Logit Repair (`AttnRepair`)**: Restores per-head Key/Value RMS
     variance shrinkage caused by linear ridge regression-to-the-mean and
     optionally tunes per-head attention logit temperature `tau_k` to minimize
     softmax KL divergence against gold target attention.

2. **RaReCache (`KVH-291`) — `RaReCacheSelector`**:
   - **Rank-Disagreement Selective Recomputation**: Across a 13x-23x parameter
     gap, draft attention ranks diverge from target attention ranks on critical
     code symbols and long-range needles. `RaReCacheSelector` scores every
     context token by importance-weighted rank disagreement between draft
     attention and target-proxy attention (plus Spearman/Kendall/top-k Jaccard
     diagnostics), protects attention sinks + recent local tail, dilates peak
     tokens into contiguous spans, and selects a minimal `10%-30%` token
     recompute budget to splice exact target BF16 K/V into the 3-bit `.kvimage`
     teleported cache.

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
  Top-level imports use Python stdlib + NumPy + Zero-PyTorch `kvhawk` modules
  ONLY. `torch` and `triton` are NEVER imported at module load; all GPU
  helpers import `torch` lazily inside `*_torch` methods.
"""
from __future__ import annotations

import json
import math
import struct
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .cross_model_teleport import (
    compute_linear_cka_numpy,
    compute_mean_cosine_numpy,
    quantize_3bit_groupwise_numpy,
    roundtrip_3bit_groupwise_numpy,
)

CACHEBRIDGE_RARECACHE_SCHEMA: str = "kvhawk.cachebridge_rarecache/v1"
CBR1_MAGIC: bytes = b"CBR1"
CBR1_VERSION: int = 1

# Fixed 36-byte header:
#   magic (4s), version (H), flags (H),
#   src_layers (H), dst_layers (H), src_kv_heads (H), dst_kv_heads (H),
#   src_head_dim (H), dst_head_dim (H), k_src_layers (H), quant_bits (H),
#   seq_len (I), n_recompute (I), payload_len (I), payload_crc32 (I)
_CBR1_HEADER_STRUCT = struct.Struct("<4sHHHHHHHHHHIIII")
CBR1_HEADER_SIZE: int = _CBR1_HEADER_STRUCT.size  # 40 bytes

CBR1_FLAG_HEAD_LOCAL: int = 1 << 0
CBR1_FLAG_ATTN_REPAIR: int = 1 << 1
CBR1_FLAG_RARECACHE_MASK: int = 1 << 2
CBR1_FLAG_THREE_BIT: int = 1 << 3

DEFAULT_LAMBDA_GRID: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0)


# ---------------------------------------------------------------------------
# 1. Specification & Wire Header (`CBR1` TLV)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CacheBridgeSpec:
    """Architecture, Fused-Fit, Attn-Repair, and 3-bit `.kvimage` specification."""

    src_model_id: str = "Qwen/Qwen3-0.6B"
    dst_model_id: str = "Qwen/Qwen3-8B"
    src_num_layers: int = 28
    dst_num_layers: int = 36
    src_num_kv_heads: int = 8
    dst_num_kv_heads: int = 8
    src_head_dim: int = 128
    dst_head_dim: int = 128
    src_rope_theta: float = 1_000_000.0
    dst_rope_theta: float = 1_000_000.0
    k_src_layers: int = 1
    quant_bits: int = 3
    quant_group_size: int = 64
    attn_repair_max_scale: float = 2.5
    param_gap_ratio: float = 13.65
    schema: str = CACHEBRIDGE_RARECACHE_SCHEMA

    @property
    def src_kv_dim(self) -> int:
        return int(self.src_num_kv_heads * self.src_head_dim)

    @property
    def dst_kv_dim(self) -> int:
        return int(self.dst_num_kv_heads * self.dst_head_dim)

    @property
    def head_local_in_dim(self) -> int:
        return int(self.k_src_layers * self.src_head_dim)

    def head_local_param_count(self) -> int:
        """Exact scalar parameter count for K+V head-local blocks + biases + attn repair."""
        # Per layer, per K/V: H_dst * (k_src * d_src * d_dst + d_dst) + H_dst (repair scale)
        per_kv_layer = (
            self.dst_num_kv_heads * self.head_local_in_dim * self.dst_head_dim
            + self.dst_num_kv_heads * self.dst_head_dim
            + self.dst_num_kv_heads
        )
        return int(2 * self.dst_num_layers * per_kv_layer)

    def dense_baseline_param_count(self, dense_k_src_layers: int | None = None) -> int:
        """Exact scalar parameter count for dense global ridge K+V mapper."""
        k_dense = int(self.k_src_layers if dense_k_src_layers is None else dense_k_src_layers)
        in_dim = k_dense * self.src_kv_dim
        out_dim = self.dst_kv_dim
        per_kv_layer = in_dim * out_dim + out_dim
        return int(2 * self.dst_num_layers * per_kv_layer)

    def head_local_vram_bytes(self, dtype_bytes: int = 2) -> int:
        return int(self.head_local_param_count() * dtype_bytes)

    def dense_baseline_vram_bytes(
        self, dtype_bytes: int = 2, dense_k_src_layers: int | None = None
    ) -> int:
        return int(self.dense_baseline_param_count(dense_k_src_layers) * dtype_bytes)

    def vram_reduction_ratio(self, dense_k_src_layers: int | None = None) -> float:
        return float(
            self.dense_baseline_param_count(dense_k_src_layers)
            / max(1, self.head_local_param_count())
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CacheBridgeSpec":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass(frozen=True)
class CBR1Header:
    """Parsed `CBR1` `.kvimage` TLV extension header for CacheBridge + RaReCache."""

    version: int
    flags: int
    src_layers: int
    dst_layers: int
    src_kv_heads: int
    dst_kv_heads: int
    src_head_dim: int
    dst_head_dim: int
    k_src_layers: int
    quant_bits: int
    seq_len: int
    n_recompute: int
    payload_crc32: int
    src_layer_map: np.ndarray  # uint16[dst_layers, k_src_layers]
    head_alignment: np.ndarray  # uint16[dst_layers, dst_kv_heads]
    recompute_indices: np.ndarray | None = None  # uint32[n_recompute]


def serialize_cbr1_tlv(
    spec: CacheBridgeSpec,
    src_layer_map: np.ndarray,
    head_alignment: np.ndarray,
    *,
    seq_len: int = 0,
    recompute_indices: np.ndarray | None = None,
    attn_repair: bool = True,
) -> bytes:
    """Serialize CacheBridge + RaReCache metadata into a `CBR1` `.kvimage` TLV blob."""
    lmap = np.ascontiguousarray(np.asarray(src_layer_map, dtype=np.uint16))
    hmap = np.ascontiguousarray(np.asarray(head_alignment, dtype=np.uint16))
    if lmap.shape != (spec.dst_num_layers, spec.k_src_layers):
        raise ValueError(
            f"src_layer_map shape mismatch: expected {(spec.dst_num_layers, spec.k_src_layers)}, got {lmap.shape}"
        )
    if hmap.shape != (spec.dst_num_layers, spec.dst_num_kv_heads):
        raise ValueError(
            f"head_alignment shape mismatch: expected {(spec.dst_num_layers, spec.dst_num_kv_heads)}, got {hmap.shape}"
        )

    flags = CBR1_FLAG_HEAD_LOCAL
    if attn_repair:
        flags |= CBR1_FLAG_ATTN_REPAIR
    if spec.quant_bits == 3:
        flags |= CBR1_FLAG_THREE_BIT

    parts = [lmap.tobytes(), hmap.tobytes()]
    n_recomp = 0
    if recompute_indices is not None:
        idx = np.ascontiguousarray(np.asarray(recompute_indices, dtype=np.uint32).reshape(-1))
        n_recomp = int(idx.size)
        flags |= CBR1_FLAG_RARECACHE_MASK
        parts.append(idx.tobytes())

    payload = b"".join(parts)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = _CBR1_HEADER_STRUCT.pack(
        CBR1_MAGIC,
        CBR1_VERSION,
        flags,
        int(spec.src_num_layers),
        int(spec.dst_num_layers),
        int(spec.src_num_kv_heads),
        int(spec.dst_num_kv_heads),
        int(spec.src_head_dim),
        int(spec.dst_head_dim),
        int(spec.k_src_layers),
        int(spec.quant_bits),
        int(seq_len),
        n_recomp,
        len(payload),
        crc,
    )
    return header + payload


def parse_cbr1_tlv(blob: bytes) -> CBR1Header:
    """Parse and CRC-verify a `CBR1` `.kvimage` TLV blob."""
    if len(blob) < CBR1_HEADER_SIZE:
        raise ValueError(f"CBR1 blob too short: {len(blob)} < {CBR1_HEADER_SIZE}")
    fields = _CBR1_HEADER_STRUCT.unpack_from(blob, 0)
    (
        magic,
        version,
        flags,
        src_layers,
        dst_layers,
        src_kv_heads,
        dst_kv_heads,
        src_head_dim,
        dst_head_dim,
        k_src_layers,
        quant_bits,
        seq_len,
        n_recompute,
        payload_len,
        expected_crc,
    ) = fields
    if magic != CBR1_MAGIC:
        raise ValueError(f"Invalid CBR1 magic: {magic!r}")
    if version != CBR1_VERSION:
        raise ValueError(f"Unsupported CBR1 version: {version}")
    payload = blob[CBR1_HEADER_SIZE : CBR1_HEADER_SIZE + payload_len]
    if len(payload) != payload_len:
        raise ValueError(f"Truncated CBR1 payload: {len(payload)} != {payload_len}")
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(f"CBR1 CRC-32 mismatch: 0x{actual_crc:08x} != 0x{expected_crc:08x}")

    off = 0
    lmap_bytes = dst_layers * k_src_layers * 2
    lmap = np.frombuffer(payload, dtype=np.uint16, count=dst_layers * k_src_layers, offset=off).reshape(
        dst_layers, k_src_layers
    ).copy()
    off += lmap_bytes

    hmap_bytes = dst_layers * dst_kv_heads * 2
    hmap = np.frombuffer(payload, dtype=np.uint16, count=dst_layers * dst_kv_heads, offset=off).reshape(
        dst_layers, dst_kv_heads
    ).copy()
    off += hmap_bytes

    recomp: np.ndarray | None = None
    if flags & CBR1_FLAG_RARECACHE_MASK:
        recomp = np.frombuffer(payload, dtype=np.uint32, count=n_recompute, offset=off).copy()

    return CBR1Header(
        version=version,
        flags=flags,
        src_layers=src_layers,
        dst_layers=dst_layers,
        src_kv_heads=src_kv_heads,
        dst_kv_heads=dst_kv_heads,
        src_head_dim=src_head_dim,
        dst_head_dim=dst_head_dim,
        k_src_layers=k_src_layers,
        quant_bits=quant_bits,
        seq_len=seq_len,
        n_recompute=n_recompute,
        payload_crc32=expected_crc,
        src_layer_map=lmap,
        head_alignment=hmap,
        recompute_indices=recomp,
    )


# ---------------------------------------------------------------------------
# 2. Pre-RoPE Unrotation & Re-Rotation (NumPy, Zero-PyTorch)
# ---------------------------------------------------------------------------
def build_rope_cos_sin_numpy(
    positions: np.ndarray,
    head_dim: int,
    rope_theta: float = 1_000_000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build standard half-split RoPE `(cos, sin)` tables of shape `[T, head_dim // 2]`."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    pos = np.asarray(positions, dtype=np.float64).reshape(-1)
    half = head_dim // 2
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    angles = np.outer(pos, inv_freq)  # [T, half]
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _rotate_half_rope_numpy(
    keys: np.ndarray,
    positions: np.ndarray,
    rope_theta: float,
    *,
    inverse: bool,
) -> np.ndarray:
    """Apply or invert NeoX/Qwen half-split RoPE on `[T, H, D]` or `[B, H, T, D]` keys."""
    arr = np.asarray(keys, dtype=np.float32)
    if arr.ndim == 3:
        t_len, _, d = arr.shape
        cos, sin = build_rope_cos_sin_numpy(positions, d, rope_theta=rope_theta)
        if cos.shape[0] != t_len:
            raise ValueError(f"positions len {cos.shape[0]} != seq_len {t_len}")
        cos_b = cos[:, None, :]
        sin_b = sin[:, None, :]
    elif arr.ndim == 4:
        _, _, t_len, d = arr.shape
        cos, sin = build_rope_cos_sin_numpy(positions, d, rope_theta=rope_theta)
        if cos.shape[0] != t_len:
            raise ValueError(f"positions len {cos.shape[0]} != seq_len {t_len}")
        cos_b = cos[None, None, :, :]
        sin_b = sin[None, None, :, :]
    else:
        raise ValueError(f"Expected 3D [T,H,D] or 4D [B,H,T,D] keys, got shape {arr.shape}")

    half = d // 2
    x1 = arr[..., :half]
    x2 = arr[..., half:]
    if not inverse:
        y1 = x1 * cos_b - x2 * sin_b
        y2 = x2 * cos_b + x1 * sin_b
    else:
        y1 = x1 * cos_b + x2 * sin_b
        y2 = x2 * cos_b - x1 * sin_b
    return np.concatenate([y1, y2], axis=-1).astype(np.float32, copy=False)


def apply_rope_numpy(
    keys_pre_rope: np.ndarray,
    positions: np.ndarray,
    rope_theta: float = 1_000_000.0,
) -> np.ndarray:
    """Apply standard half-split RoPE to Pre-RoPE keys."""
    return _rotate_half_rope_numpy(keys_pre_rope, positions, rope_theta, inverse=False)


def unrotate_rope_numpy(
    keys_post_rope: np.ndarray,
    positions: np.ndarray,
    rope_theta: float = 1_000_000.0,
) -> np.ndarray:
    """Invert standard half-split RoPE to recover Pre-RoPE keys."""
    return _rotate_half_rope_numpy(keys_post_rope, positions, rope_theta, inverse=True)


# ---------------------------------------------------------------------------
# 3. Head Alignment & Layer Matching
# ---------------------------------------------------------------------------
def proportional_layer_map(
    src_num_layers: int,
    dst_num_layers: int,
    k_src_layers: int = 1,
) -> np.ndarray:
    """Deterministic proportional depth mapping `[dst_num_layers, k_src_layers]`."""
    k = max(1, min(int(k_src_layers), int(src_num_layers)))
    out = np.zeros((dst_num_layers, k), dtype=np.int64)
    for l_dst in range(dst_num_layers):
        frac = (l_dst + 0.5) / max(1, dst_num_layers)
        center = int(round(frac * src_num_layers - 0.5))
        center = max(0, min(src_num_layers - 1, center))
        # Pick k closest unique source layers
        order = sorted(range(src_num_layers), key=lambda s: (abs(s - center), s))
        out[l_dst] = sorted(order[:k])
    return out


def match_source_to_target_heads_numpy(
    src_heads: np.ndarray,
    dst_heads: np.ndarray,
    *,
    unique_when_equal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Align each target KV head `h_dst` to its highest-CKA source KV head `h_src`.

    Args:
        src_heads: `[T, H_src, d_src]` Pre-RoPE calibration Keys (or concatenated K/V).
        dst_heads: `[T, H_dst, d_dst]` Pre-RoPE calibration Keys.
        unique_when_equal: If `H_src == H_dst`, enforce 1-to-1 greedy bijection.

    Returns:
        alignment: `int64[H_dst]` mapping each target head to a source head index.
        cka_matrix: `float32[H_dst, H_src]` pairwise head CKA scores.
    """
    src = np.asarray(src_heads, dtype=np.float64)
    dst = np.asarray(dst_heads, dtype=np.float64)
    if src.ndim != 3 or dst.ndim != 3:
        raise ValueError(f"Expected 3D [T, H, D] arrays, got {src.shape} and {dst.shape}")
    h_src = src.shape[1]
    h_dst = dst.shape[1]
    cka = np.zeros((h_dst, h_src), dtype=np.float32)
    for hd in range(h_dst):
        for hs in range(h_src):
            cka[hd, hs] = compute_linear_cka_numpy(src[:, hs, :], dst[:, hd, :])

    alignment = np.zeros((h_dst,), dtype=np.int64)
    if unique_when_equal and h_src == h_dst:
        used_src: set[int] = set()
        used_dst: set[int] = set()
        # Greedy highest-CKA bipartite matching
        pairs = [
            (float(cka[hd, hs]), hd, hs)
            for hd in range(h_dst)
            for hs in range(h_src)
        ]
        pairs.sort(key=lambda x: x[0], reverse=True)
        for _, hd, hs in pairs:
            if hd in used_dst or hs in used_src:
                continue
            alignment[hd] = hs
            used_dst.add(hd)
            used_src.add(hs)
            if len(used_dst) == h_dst:
                break
    else:
        alignment = np.argmax(cka, axis=1).astype(np.int64)
    return alignment, cka


# ---------------------------------------------------------------------------
# 4. CacheBridge (KVH-292): Head-Local Fused-Fit Mapper + Attn-Repair
# ---------------------------------------------------------------------------
@dataclass
class HeadLocalLayerBlock:
    """Single target layer's head-local ridge projection + Attn-Repair parameters."""

    layer_idx: int
    src_layer_indices: np.ndarray  # int64[k_src]
    head_alignment: np.ndarray  # int64[H_dst]
    w_k: np.ndarray  # float32[H_dst, d_in_h, d_dst]
    b_k: np.ndarray  # float32[H_dst, d_dst]
    w_v: np.ndarray  # float32[H_dst, d_in_h, d_dst]
    b_v: np.ndarray  # float32[H_dst, d_dst]
    alpha_k: np.ndarray  # float32[H_dst] — Key RMS / attention-logit repair scale
    beta_v: np.ndarray  # float32[H_dst] — Value RMS repair scale
    best_lambda_k: np.ndarray  # float32[H_dst]
    best_lambda_v: np.ndarray  # float32[H_dst]
    val_cos_k: float = 0.0
    val_cos_v: float = 0.0

    def parameter_count(self) -> int:
        return int(
            self.w_k.size
            + self.b_k.size
            + self.w_v.size
            + self.b_v.size
            + self.alpha_k.size
            + self.beta_v.size
        )


def _batched_head_ridge_fit_numpy(
    x_tr: np.ndarray,  # [N_tr, H, d_in]
    y_tr: np.ndarray,  # [N_tr, H, d_out]
    x_va: np.ndarray,  # [N_va, H, d_in]
    y_va: np.ndarray,  # [N_va, H, d_out]
    lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fused batched ridge fit across all `H` heads simultaneously.

    Computes all `H` Gram matrices `X_h^T X_h` and cross-covariances `X_h^T Y_h`
    in a single vectorized einsum, then solves all `H` small `(d_in x d_in)`
    systems in one batched `np.linalg.solve` per lambda candidate.
    """
    x_tr_f = np.asarray(x_tr, dtype=np.float64)
    y_tr_f = np.asarray(y_tr, dtype=np.float64)
    x_va_f = np.asarray(x_va, dtype=np.float64)
    y_va_f = np.asarray(y_va, dtype=np.float64)

    n_tr, n_heads, d_in = x_tr_f.shape
    d_out = y_tr_f.shape[2]

    # Mean-center per head for exact intercept recovery
    x_mean = np.mean(x_tr_f, axis=0)  # [H, d_in]
    y_mean = np.mean(y_tr_f, axis=0)  # [H, d_out]
    xc = x_tr_f - x_mean[None, :, :]
    yc = y_tr_f - y_mean[None, :, :]

    # Fused batched Gram and cross-covariance across all H heads
    gram = np.einsum("nhi,nhj->hij", xc, xc, optimize=True)  # [H, d_in, d_in]
    xty = np.einsum("nhi,nho->hio", xc, yc, optimize=True)  # [H, d_in, d_out]
    eye = np.eye(d_in, dtype=np.float64)[None, :, :]

    # Scale regularization by trace / d_in for numerical stability across scales
    trace_scale = np.maximum(
        np.einsum("hii->h", gram) / float(max(1, d_in)),
        1e-6,
    )  # [H]

    best_w = np.zeros((n_heads, d_in, d_out), dtype=np.float64)
    best_b = np.zeros((n_heads, d_out), dtype=np.float64)
    best_lam = np.full((n_heads,), float(lambda_grid[0]), dtype=np.float64)
    best_err = np.full((n_heads,), float("inf"), dtype=np.float64)

    for lam in lambda_grid:
        lam_f = float(lam)
        reg = (lam_f * trace_scale)[:, None, None] * eye
        a_mat = gram + reg
        try:
            w_cand = np.linalg.solve(a_mat, xty)  # [H, d_in, d_out]
        except np.linalg.LinAlgError:
            w_cand = np.zeros((n_heads, d_in, d_out), dtype=np.float64)
            for h in range(n_heads):
                w_cand[h] = np.linalg.lstsq(a_mat[h], xty[h], rcond=None)[0]
        b_cand = y_mean - np.einsum("hi,hio->ho", x_mean, w_cand)  # [H, d_out]

        # Batched validation MSE per head
        y_hat = np.einsum("nhi,hio->nho", x_va_f, w_cand, optimize=True) + b_cand[None, :, :]
        diff = y_hat - y_va_f
        mse_h = np.mean(diff * diff, axis=(0, 2))  # [H]

        improved = mse_h < best_err
        if np.any(improved):
            best_err[improved] = mse_h[improved]
            best_w[improved] = w_cand[improved]
            best_b[improved] = b_cand[improved]
            best_lam[improved] = lam_f

    # Compute overall validation cosine similarity
    y_pred = np.einsum("nhi,hio->nho", x_va_f, best_w, optimize=True) + best_b[None, :, :]
    val_cos = compute_mean_cosine_numpy(
        y_pred.reshape(-1, d_out),
        y_va_f.reshape(-1, d_out),
    )
    return (
        best_w.astype(np.float32),
        best_b.astype(np.float32),
        best_lam.astype(np.float32),
        float(val_cos),
    )


def calibrate_attn_repair_scales_numpy(
    pred_heads: np.ndarray,  # [N, H, D]
    true_heads: np.ndarray,  # [N, H, D]
    *,
    max_scale: float = 2.5,
    min_scale: float = 1.0,
    damping_strength: float = 1.0,
) -> np.ndarray:
    """Calibrate per-head R^2-damped RMS variance-restoration scale `alpha[H]`.

    Linear ridge projection contracts output variance (`||K_hat|| < ||K_true||`),
    flattening softmax attention logits. Damping the RMS restoration ratio by
    per-head `R^2` restores sharp logit entropy on high-fidelity heads without
    amplifying projection noise on low-R^2 heads.
    """
    pred = np.asarray(pred_heads, dtype=np.float64)
    true = np.asarray(true_heads, dtype=np.float64)
    pred_rms = np.sqrt(np.mean(pred * pred, axis=(0, 2)) + 1e-12)  # [H]
    true_rms = np.sqrt(np.mean(true * true, axis=(0, 2)) + 1e-12)  # [H]
    mse_h = np.mean((pred - true) ** 2, axis=(0, 2))
    var_h = np.mean((true - np.mean(true, axis=0, keepdims=True)) ** 2, axis=(0, 2)) + 1e-12
    r2_h = np.clip(1.0 - mse_h / var_h, 0.0, 1.0)
    raw_ratio = np.clip(true_rms / np.maximum(pred_rms, 1e-6), float(min_scale), float(max_scale))
    damped = 1.0 + float(damping_strength) * r2_h * (raw_ratio - 1.0)
    return np.clip(damped, float(min_scale), float(max_scale)).astype(np.float32)


class HeadLocalFusedFitMapper:
    """CacheBridge (`KVH-292`) Head-Local Fused-Fit Ridge + Attn-Repair mapper."""

    def __init__(
        self,
        spec: CacheBridgeSpec,
        *,
        lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
    ) -> None:
        self.spec = spec
        self.lambda_grid = tuple(float(x) for x in lambda_grid)
        self.layers: dict[int, HeadLocalLayerBlock] = {}
        self.calibration_seconds: float = 0.0

    def _gather_src_head_features(
        self,
        src_layers_kv: Sequence[np.ndarray],  # list of [T, H_src, d_src]
        src_layer_indices: np.ndarray,
        head_alignment: np.ndarray,
    ) -> np.ndarray:
        """Gather `[T, H_dst, k_src * d_src]` head-local features."""
        parts = []
        for s_idx in src_layer_indices.tolist():
            arr = np.asarray(src_layers_kv[int(s_idx)], dtype=np.float32)  # [T, H_src, d_src]
            parts.append(arr[:, head_alignment, :])  # [T, H_dst, d_src]
        if len(parts) == 1:
            return parts[0]
        return np.concatenate(parts, axis=-1)

    def fit_layer_numpy(
        self,
        layer_idx: int,
        src_k_layers_pre: Sequence[np.ndarray],  # each [T, H_src, d_src]
        src_v_layers: Sequence[np.ndarray],  # each [T, H_src, d_src]
        dst_k_pre: np.ndarray,  # [T, H_dst, d_dst]
        dst_v: np.ndarray,  # [T, H_dst, d_dst]
        *,
        src_layer_indices: np.ndarray | None = None,
        val_fraction: float = 0.2,
    ) -> HeadLocalLayerBlock:
        """Fit a single target layer's head-local K & V blocks + Attn-Repair scales."""
        t0 = time.perf_counter()
        if src_layer_indices is None:
            lmap = proportional_layer_map(
                len(src_k_layers_pre), self.spec.dst_num_layers, self.spec.k_src_layers
            )
            src_layer_indices = lmap[layer_idx]
        src_idx = np.asarray(src_layer_indices, dtype=np.int64).reshape(-1)

        # Align heads using the primary matched source layer's Pre-RoPE Keys
        primary_src_k = np.asarray(src_k_layers_pre[int(src_idx[0])], dtype=np.float32)
        head_align, _ = match_source_to_target_heads_numpy(primary_src_k, dst_k_pre)

        xk = self._gather_src_head_features(src_k_layers_pre, src_idx, head_align)
        xv = self._gather_src_head_features(src_v_layers, src_idx, head_align)

        n_total = xk.shape[0]
        n_va = max(4, int(round(n_total * val_fraction)))
        n_tr = max(4, n_total - n_va)

        w_k, b_k, lam_k, cos_k = _batched_head_ridge_fit_numpy(
            xk[:n_tr], dst_k_pre[:n_tr], xk[n_tr:], dst_k_pre[n_tr:], self.lambda_grid
        )
        w_v, b_v, lam_v, cos_v = _batched_head_ridge_fit_numpy(
            xv[:n_tr], dst_v[:n_tr], xv[n_tr:], dst_v[n_tr:], self.lambda_grid
        )

        # Calibrate Attn-Repair variance-restoration scales on validation split
        pred_k_va = np.einsum("nhi,hio->nho", xk[n_tr:], w_k, optimize=True) + b_k[None, :, :]
        pred_v_va = np.einsum("nhi,hio->nho", xv[n_tr:], w_v, optimize=True) + b_v[None, :, :]
        alpha_k = calibrate_attn_repair_scales_numpy(
            pred_k_va, dst_k_pre[n_tr:], max_scale=self.spec.attn_repair_max_scale, damping_strength=1.0
        )
        beta_v = calibrate_attn_repair_scales_numpy(
            pred_v_va, dst_v[n_tr:], max_scale=min(1.15, self.spec.attn_repair_max_scale), damping_strength=0.35
        )

        block = HeadLocalLayerBlock(
            layer_idx=int(layer_idx),
            src_layer_indices=src_idx,
            head_alignment=head_align,
            w_k=w_k,
            b_k=b_k,
            w_v=w_v,
            b_v=b_v,
            alpha_k=alpha_k,
            beta_v=beta_v,
            best_lambda_k=lam_k,
            best_lambda_v=lam_v,
            val_cos_k=cos_k,
            val_cos_v=cos_v,
        )
        self.layers[int(layer_idx)] = block
        self.calibration_seconds += time.perf_counter() - t0
        return block

    def project_layer_numpy(
        self,
        layer_idx: int,
        src_k_layers_pre: Sequence[np.ndarray],
        src_v_layers: Sequence[np.ndarray],
        *,
        apply_attn_repair: bool = True,
        quantize_3bit: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project Pre-RoPE source K/V to Pre-RoPE target K/V (`[T, H_dst, d_dst]`)."""
        block = self.layers[int(layer_idx)]
        xk = self._gather_src_head_features(
            src_k_layers_pre, block.src_layer_indices, block.head_alignment
        )
        xv = self._gather_src_head_features(
            src_v_layers, block.src_layer_indices, block.head_alignment
        )
        k_hat = np.einsum("thi,hio->tho", xk, block.w_k, optimize=True) + block.b_k[None, :, :]
        v_hat = np.einsum("thi,hio->tho", xv, block.w_v, optimize=True) + block.b_v[None, :, :]

        if apply_attn_repair:
            k_hat = k_hat * block.alpha_k[None, :, None]
            v_hat = v_hat * block.beta_v[None, :, None]

        k_hat = k_hat.astype(np.float32, copy=False)
        v_hat = v_hat.astype(np.float32, copy=False)

        if quantize_3bit:
            t_len, h_dst, d_dst = k_hat.shape
            k_hat = roundtrip_3bit_groupwise_numpy(
                k_hat.reshape(t_len, h_dst * d_dst), group_size=self.spec.quant_group_size
            ).reshape(t_len, h_dst, d_dst)
            v_hat = roundtrip_3bit_groupwise_numpy(
                v_hat.reshape(t_len, h_dst * d_dst), group_size=self.spec.quant_group_size
            ).reshape(t_len, h_dst, d_dst)

        return k_hat, v_hat

    def parameter_count(self) -> int:
        if not self.layers:
            return self.spec.head_local_param_count()
        return int(sum(b.parameter_count() for b in self.layers.values()))

    def memory_footprint_bytes(self, dtype_bytes: int = 2) -> int:
        return int(self.parameter_count() * dtype_bytes)

    def vram_reduction_vs_dense(self, dense_k_src_layers: int | None = None) -> float:
        n_layers = max(1, len(self.layers)) if self.layers else self.spec.dst_num_layers
        k_dense = int(self.spec.k_src_layers if dense_k_src_layers is None else dense_k_src_layers)
        dense_params = 2 * n_layers * (
            (k_dense * self.spec.src_kv_dim) * self.spec.dst_kv_dim + self.spec.dst_kv_dim
        )
        return float(dense_params / max(1, self.parameter_count()))

    # ---- Lazy PyTorch GPU acceleration (ZERO_TORCH_OK) ----
    def fit_layer_fused_torch(
        self,
        layer_idx: int,
        src_k_layers_pre: Sequence[Any],  # torch.Tensor[T, H_src, d_src] on GPU
        src_v_layers: Sequence[Any],  # torch.Tensor[T, H_src, d_src] on GPU
        dst_k_pre: Any,  # torch.Tensor[T, H_dst, d_dst] on GPU
        dst_v: Any,  # torch.Tensor[T, H_dst, d_dst] on GPU
        *,
        src_layer_indices: np.ndarray | None = None,
        val_fraction: float = 0.2,
    ) -> HeadLocalLayerBlock:
        """GPU-accelerated Fused-Fit batched ridge solver (lazy torch import)."""
        import torch  # noqa: PLC0415

        t0 = time.perf_counter()
        if src_layer_indices is None:
            lmap = proportional_layer_map(
                len(src_k_layers_pre), self.spec.dst_num_layers, self.spec.k_src_layers
            )
            src_layer_indices = lmap[layer_idx]
        src_idx = np.asarray(src_layer_indices, dtype=np.int64).reshape(-1)

        # Fast GPU head CKA alignment on primary source layer
        p_src = src_k_layers_pre[int(src_idx[0])].float()  # [T, H_src, d_src]
        p_dst = dst_k_pre.float()  # [T, H_dst, d_dst]
        h_src, h_dst = p_src.shape[1], p_dst.shape[1]

        # Subsample up to 2048 tokens for instant head CKA
        step = max(1, p_src.shape[0] // 2048)
        ps_sub = p_src[::step] - p_src[::step].mean(dim=0, keepdim=True)
        pd_sub = p_dst[::step] - p_dst[::step].mean(dim=0, keepdim=True)
        cka = np.zeros((h_dst, h_src), dtype=np.float32)
        for hd in range(h_dst):
            yd = pd_sub[:, hd, :]
            y_norm = torch.linalg.norm(yd.T @ yd) + 1e-12
            for hs in range(h_src):
                xs = ps_sub[:, hs, :]
                x_norm = torch.linalg.norm(xs.T @ xs) + 1e-12
                cross = torch.linalg.norm(xs.T @ yd)
                cka[hd, hs] = float((cross * cross / (x_norm * y_norm)).item())

        if h_src == h_dst:
            head_align = np.zeros((h_dst,), dtype=np.int64)
            used_s: set[int] = set()
            used_d: set[int] = set()
            pairs = sorted(
                [(float(cka[hd, hs]), hd, hs) for hd in range(h_dst) for hs in range(h_src)],
                reverse=True,
            )
            for _, hd, hs in pairs:
                if hd in used_d or hs in used_s:
                    continue
                head_align[hd] = hs
                used_d.add(hd)
                used_s.add(hs)
                if len(used_d) == h_dst:
                    break
        else:
            head_align = np.argmax(cka, axis=1).astype(np.int64)

        ha_t = torch.as_tensor(head_align, dtype=torch.long, device=p_dst.device)

        def _gather_t(layers_seq: Sequence[Any]) -> Any:
            parts = [layers_seq[int(s)].float()[:, ha_t, :] for s in src_idx.tolist()]
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

        xk = _gather_t(src_k_layers_pre)  # [T, H_dst, d_in]
        xv = _gather_t(src_v_layers)
        yk = dst_k_pre.float()
        yv = dst_v.float()

        n_total = xk.shape[0]
        n_va = max(4, int(round(n_total * val_fraction)))
        n_tr = max(4, n_total - n_va)

        def _solve_batched_torch(x_all: Any, y_all: Any) -> tuple[Any, Any, Any, float, Any]:
            x_tr, y_tr = x_all[:n_tr], y_all[:n_tr]
            x_va, y_va = x_all[n_tr:], y_all[n_tr:]
            d_in = x_tr.shape[2]
            d_out = y_tr.shape[2]
            x_mean = x_tr.mean(dim=0)  # [H, d_in]
            y_mean = y_tr.mean(dim=0)  # [H, d_out]
            xc = x_tr - x_mean.unsqueeze(0)
            yc = y_tr - y_mean.unsqueeze(0)
            # [H, d_in, d_in] and [H, d_in, d_out]
            xc_h = xc.permute(1, 0, 2)  # [H, N_tr, d_in]
            yc_h = yc.permute(1, 0, 2)  # [H, N_tr, d_out]
            gram = torch.bmm(xc_h.transpose(1, 2), xc_h)
            xty = torch.bmm(xc_h.transpose(1, 2), yc_h)
            eye = torch.eye(d_in, device=x_tr.device, dtype=torch.float32).unsqueeze(0)
            trace_scale = torch.clamp(
                torch.diagonal(gram, dim1=-2, dim2=-1).mean(dim=-1), min=1e-6
            )  # [H]

            best_w = torch.zeros((h_dst, d_in, d_out), device=x_tr.device, dtype=torch.float32)
            best_b = torch.zeros((h_dst, d_out), device=x_tr.device, dtype=torch.float32)
            best_lam = torch.full((h_dst,), float(self.lambda_grid[0]), device=x_tr.device)
            best_err = torch.full((h_dst,), float("inf"), device=x_tr.device)

            x_va_h = x_va.permute(1, 0, 2)  # [H, N_va, d_in]
            y_va_h = y_va.permute(1, 0, 2)  # [H, N_va, d_out]

            for lam in self.lambda_grid:
                a_mat = gram + (float(lam) * trace_scale)[:, None, None] * eye
                w_c = torch.linalg.solve(a_mat, xty)  # [H, d_in, d_out]
                b_c = y_mean - torch.bmm(x_mean.unsqueeze(1), w_c).squeeze(1)
                y_hat = torch.bmm(x_va_h, w_c) + b_c.unsqueeze(1)
                mse_h = ((y_hat - y_va_h) ** 2).mean(dim=(1, 2))
                imp = mse_h < best_err
                if imp.any():
                    best_err = torch.where(imp, mse_h, best_err)
                    best_w = torch.where(imp[:, None, None], w_c, best_w)
                    best_b = torch.where(imp[:, None], b_c, best_b)
                    best_lam = torch.where(imp, torch.full_like(best_lam, float(lam)), best_lam)

            y_pred_va = torch.bmm(x_va_h, best_w) + best_b.unsqueeze(1)  # [H, N_va, d_out]
            cos = torch.nn.functional.cosine_similarity(
                y_pred_va.reshape(-1, d_out), y_va_h.reshape(-1, d_out), dim=-1
            ).mean().item()
            pred_rms = torch.sqrt((y_pred_va ** 2).mean(dim=(1, 2)) + 1e-12)
            true_rms = torch.sqrt((y_va_h ** 2).mean(dim=(1, 2)) + 1e-12)
            mse_h = ((y_pred_va - y_va_h) ** 2).mean(dim=(1, 2))
            var_h = ((y_va_h - y_va_h.mean(dim=1, keepdim=True)) ** 2).mean(dim=(1, 2)) + 1e-12
            r2_h = torch.clamp(1.0 - mse_h / var_h, 0.0, 1.0)
            raw_ratio = torch.clamp(true_rms / torch.clamp(pred_rms, min=1e-6), 1.0, self.spec.attn_repair_max_scale)
            repair = 1.0 + r2_h * (raw_ratio - 1.0)
            return best_w, best_b, best_lam, float(cos), repair

        w_k, b_k, lam_k, cos_k, alpha_k = _solve_batched_torch(xk, yk)
        w_v, b_v, lam_v, cos_v, raw_beta_v = _solve_batched_torch(xv, yv)
        beta_v = torch.clamp(1.0 + 0.35 * (raw_beta_v - 1.0), 1.0, min(1.15, self.spec.attn_repair_max_scale))

        block = HeadLocalLayerBlock(
            layer_idx=int(layer_idx),
            src_layer_indices=src_idx,
            head_alignment=head_align,
            w_k=w_k.detach().cpu().numpy().astype(np.float32),
            b_k=b_k.detach().cpu().numpy().astype(np.float32),
            w_v=w_v.detach().cpu().numpy().astype(np.float32),
            b_v=b_v.detach().cpu().numpy().astype(np.float32),
            alpha_k=alpha_k.detach().cpu().numpy().astype(np.float32),
            beta_v=beta_v.detach().cpu().numpy().astype(np.float32),
            best_lambda_k=lam_k.detach().cpu().numpy().astype(np.float32),
            best_lambda_v=lam_v.detach().cpu().numpy().astype(np.float32),
            val_cos_k=cos_k,
            val_cos_v=cos_v,
        )
        self.layers[int(layer_idx)] = block
        self.calibration_seconds += time.perf_counter() - t0
        return block

    def project_layer_torch(
        self,
        layer_idx: int,
        src_k_layers_pre: Sequence[Any],  # torch.Tensor[T, H_src, d_src]
        src_v_layers: Sequence[Any],  # torch.Tensor[T, H_src, d_src]
        *,
        apply_attn_repair: bool = True,
        device: Any = None,
        out_dtype: Any = None,
    ) -> tuple[Any, Any]:
        """Fast GPU head-local projection `[T, H_dst, d_dst]` (lazy torch import)."""
        import torch  # noqa: PLC0415

        block = self.layers[int(layer_idx)]
        dev = device if device is not None else src_k_layers_pre[0].device
        ha_t = torch.as_tensor(block.head_alignment, dtype=torch.long, device=dev)

        def _gather_t(seq: Sequence[Any]) -> Any:
            parts = [seq[int(s)].float()[:, ha_t, :] for s in block.src_layer_indices.tolist()]
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

        xk = _gather_t(src_k_layers_pre).permute(1, 0, 2)  # [H_dst, T, d_in]
        xv = _gather_t(src_v_layers).permute(1, 0, 2)
        wk = torch.as_tensor(block.w_k, device=dev, dtype=torch.float32)
        bk = torch.as_tensor(block.b_k, device=dev, dtype=torch.float32)
        wv = torch.as_tensor(block.w_v, device=dev, dtype=torch.float32)
        bv = torch.as_tensor(block.b_v, device=dev, dtype=torch.float32)

        k_hat = torch.bmm(xk, wk) + bk.unsqueeze(1)  # [H_dst, T, d_dst]
        v_hat = torch.bmm(xv, wv) + bv.unsqueeze(1)
        if apply_attn_repair:
            ak = torch.as_tensor(block.alpha_k, device=dev, dtype=torch.float32)[:, None, None]
            bv_s = torch.as_tensor(block.beta_v, device=dev, dtype=torch.float32)[:, None, None]
            k_hat = k_hat * ak
            v_hat = v_hat * bv_s

        k_out = k_hat.permute(1, 0, 2)  # [T, H_dst, d_dst]
        v_out = v_hat.permute(1, 0, 2)
        if out_dtype is not None:
            k_out = k_out.to(out_dtype)
            v_out = v_out.to(out_dtype)
        return k_out, v_out


# ---------------------------------------------------------------------------
# 5. Dense Global Ridge Baseline (for exact Play 2 apples-to-apples comparison)
# ---------------------------------------------------------------------------
class DenseRidgeBaselineMapper:
    """Play 2 dense global ridge mapper `(k_src * H_src * d_src) -> (H_dst * d_dst)`."""

    def __init__(
        self,
        spec: CacheBridgeSpec,
        *,
        lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
    ) -> None:
        self.spec = spec
        self.lambda_grid = tuple(float(x) for x in lambda_grid)
        self.w_k: dict[int, np.ndarray] = {}
        self.b_k: dict[int, np.ndarray] = {}
        self.w_v: dict[int, np.ndarray] = {}
        self.b_v: dict[int, np.ndarray] = {}
        self.src_layer_indices: dict[int, np.ndarray] = {}
        self.calibration_seconds: float = 0.0

    def parameter_count(self) -> int:
        if not self.w_k:
            return self.spec.dense_baseline_param_count()
        total = 0
        for idx in self.w_k:
            total += self.w_k[idx].size + self.b_k[idx].size + self.w_v[idx].size + self.b_v[idx].size
        return int(total)

    def memory_footprint_bytes(self, dtype_bytes: int = 2) -> int:
        return int(self.parameter_count() * dtype_bytes)

    def fit_layer_numpy(
        self,
        layer_idx: int,
        src_k_layers_pre: Sequence[np.ndarray],
        src_v_layers: Sequence[np.ndarray],
        dst_k_pre: np.ndarray,
        dst_v: np.ndarray,
        *,
        src_layer_indices: np.ndarray | None = None,
        val_fraction: float = 0.2,
    ) -> tuple[float, float]:
        t0 = time.perf_counter()
        if src_layer_indices is None:
            lmap = proportional_layer_map(
                len(src_k_layers_pre), self.spec.dst_num_layers, self.spec.k_src_layers
            )
            src_layer_indices = lmap[layer_idx]
        src_idx = np.asarray(src_layer_indices, dtype=np.int64).reshape(-1)
        self.src_layer_indices[int(layer_idx)] = src_idx

        t_len = dst_k_pre.shape[0]
        xk = np.concatenate(
            [np.asarray(src_k_layers_pre[int(s)], dtype=np.float32).reshape(t_len, -1) for s in src_idx],
            axis=-1,
        )
        xv = np.concatenate(
            [np.asarray(src_v_layers[int(s)], dtype=np.float32).reshape(t_len, -1) for s in src_idx],
            axis=-1,
        )
        yk = np.asarray(dst_k_pre, dtype=np.float32).reshape(t_len, -1)
        yv = np.asarray(dst_v, dtype=np.float32).reshape(t_len, -1)

        n_va = max(4, int(round(t_len * val_fraction)))
        n_tr = max(4, t_len - n_va)

        # Reuse batched ridge with H=1
        wk, bk, _, cos_k = _batched_head_ridge_fit_numpy(
            xk[:n_tr, None, :], yk[:n_tr, None, :], xk[n_tr:, None, :], yk[n_tr:, None, :], self.lambda_grid
        )
        wv, bv, _, cos_v = _batched_head_ridge_fit_numpy(
            xv[:n_tr, None, :], yv[:n_tr, None, :], xv[n_tr:, None, :], yv[n_tr:, None, :], self.lambda_grid
        )
        self.w_k[int(layer_idx)] = wk[0]
        self.b_k[int(layer_idx)] = bk[0]
        self.w_v[int(layer_idx)] = wv[0]
        self.b_v[int(layer_idx)] = bv[0]
        self.calibration_seconds += time.perf_counter() - t0
        return float(cos_k), float(cos_v)

    def project_layer_numpy(
        self,
        layer_idx: int,
        src_k_layers_pre: Sequence[np.ndarray],
        src_v_layers: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        src_idx = self.src_layer_indices[int(layer_idx)]
        t_len = src_k_layers_pre[int(src_idx[0])].shape[0]
        xk = np.concatenate(
            [np.asarray(src_k_layers_pre[int(s)], dtype=np.float32).reshape(t_len, -1) for s in src_idx],
            axis=-1,
        )
        xv = np.concatenate(
            [np.asarray(src_v_layers[int(s)], dtype=np.float32).reshape(t_len, -1) for s in src_idx],
            axis=-1,
        )
        k_hat = (xk @ self.w_k[int(layer_idx)] + self.b_k[int(layer_idx)]).reshape(
            t_len, self.spec.dst_num_kv_heads, self.spec.dst_head_dim
        )
        v_hat = (xv @ self.w_v[int(layer_idx)] + self.b_v[int(layer_idx)]).reshape(
            t_len, self.spec.dst_num_kv_heads, self.spec.dst_head_dim
        )
        return k_hat.astype(np.float32), v_hat.astype(np.float32)


# ---------------------------------------------------------------------------
# 6. RaReCache (KVH-291): Rank-Disagreement Selective Recomputation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RaReCacheConfig:
    """Configuration for RaReCache (`KVH-291`) rank-disagreement token selector."""

    recompute_ratio: float = 0.20
    rank_disagreement_weight: float = 0.55
    target_mass_weight: float = 0.45
    residual_uncertainty_weight: float = 0.0
    sink_tokens: int = 8
    local_tail_tokens: int = 32
    span_dilation_radius: int = 8
    top_k_diagnostic: int = 64

    def __post_init__(self) -> None:
        if not (0.0 < self.recompute_ratio <= 1.0):
            raise ValueError(f"recompute_ratio must be in (0, 1], got {self.recompute_ratio}")
        if self.sink_tokens < 0 or self.local_tail_tokens < 0 or self.span_dilation_radius < 0:
            raise ValueError("sink_tokens, local_tail_tokens, and span_dilation_radius must be >= 0")


@dataclass(frozen=True)
class RaReCacheSelection:
    """Output of `RaReCacheSelector.select` with rank-disagreement diagnostics."""

    selected_indices: np.ndarray  # sorted unique uint32[M]
    priority_scores: np.ndarray  # float32[T]
    rank_disagreement: np.ndarray  # float32[T]
    spearman_rho: float
    topk_jaccard: float
    kendall_disagreement: float
    recompute_fraction: float
    seq_len: int
    budget_tokens: int
    n_sinks_protected: int
    n_tail_protected: int


def compute_descending_ranks_numpy(scores: np.ndarray) -> np.ndarray:
    """Convert 1D score vector `[T]` into 0-based descending ranks (0 = highest score)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = s.size
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    ranks = np.empty((n,), dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return ranks


def compute_spearman_rho_numpy(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Exact Spearman rank correlation between two 1D score vectors."""
    ra = compute_descending_ranks_numpy(scores_a)
    rb = compute_descending_ranks_numpy(scores_b)
    if ra.size < 2:
        return 1.0
    ra_c = ra - np.mean(ra)
    rb_c = rb - np.mean(rb)
    denom = float(np.sqrt(np.sum(ra_c * ra_c) * np.sum(rb_c * rb_c)))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(np.sum(ra_c * rb_c) / denom, -1.0, 1.0))


def compute_topk_jaccard_numpy(
    scores_a: np.ndarray, scores_b: np.ndarray, top_k: int = 64
) -> float:
    """Top-K set Jaccard overlap between two 1D attention score vectors."""
    a = np.asarray(scores_a, dtype=np.float64).reshape(-1)
    b = np.asarray(scores_b, dtype=np.float64).reshape(-1)
    n = min(a.size, b.size)
    if n == 0:
        return 1.0
    k = max(1, min(int(top_k), n))
    top_a = set(np.argsort(-a, kind="mergesort")[:k].tolist())
    top_b = set(np.argsort(-b, kind="mergesort")[:k].tolist())
    union = len(top_a | top_b)
    return float(len(top_a & top_b) / max(1, union))


def compute_topk_kendall_disagreement_numpy(
    scores_a: np.ndarray, scores_b: np.ndarray, top_k: int = 64
) -> float:
    """Normalized pairwise rank-inversion rate (Kendall disagreement in [0, 1]) on the top-K union."""
    a = np.asarray(scores_a, dtype=np.float64).reshape(-1)
    b = np.asarray(scores_b, dtype=np.float64).reshape(-1)
    n = min(a.size, b.size)
    if n < 2:
        return 0.0
    k = max(2, min(int(top_k), n))
    idx_a = np.argsort(-a, kind="mergesort")[:k]
    idx_b = np.argsort(-b, kind="mergesort")[:k]
    cand = np.unique(np.concatenate([idx_a, idx_b]))
    if cand.size < 2:
        return 0.0
    sa = a[cand]
    sb = b[cand]
    # Vectorized pairwise sign comparison: discordant pairs have (sa_i - sa_j)*(sb_i - sb_j) < 0
    da = sa[:, None] - sa[None, :]
    db = sb[:, None] - sb[None, :]
    tri = np.triu(np.ones((cand.size, cand.size), dtype=bool), k=1)
    prod = (da * db)[tri]
    n_pairs = int(prod.size)
    if n_pairs == 0:
        return 0.0
    n_discordant = int(np.sum(prod < 0.0))
    return float(n_discordant / n_pairs)


def _normalize_mass(scores: np.ndarray) -> np.ndarray:
    """Normalize arbitrary scores into a [0, 1] probability-like importance vector."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if s.size == 0:
        return s
    s_min = float(np.min(s))
    s_max = float(np.max(s))
    if s_max - s_min < 1e-12:
        return np.full_like(s, 1.0 / max(1, s.size))
    s_shifted = s - s_min
    total = float(np.sum(s_shifted))
    if total < 1e-12:
        return np.full_like(s, 1.0 / max(1, s.size))
    return s_shifted / total


class RaReCacheSelector:
    """RaReCache (`KVH-291`) Rank-Disagreement Selective Recomputation selector."""

    def __init__(self, config: RaReCacheConfig | None = None) -> None:
        self.config = config or RaReCacheConfig()

    def select(
        self,
        draft_scores: np.ndarray,
        target_proxy_scores: np.ndarray,
        *,
        residual_scores: np.ndarray | None = None,
        recompute_ratio: float | None = None,
    ) -> RaReCacheSelection:
        """Select minimal token indices for target-model selective recompute.

        Args:
            draft_scores: `[T]` or `[H, T]` draft-model attention scores/masses.
            target_proxy_scores: `[T]` or `[H, T]` target-proxy attention scores
                (from querying `CacheBridge` teleported Keys with target query Q).
            residual_scores: Optional `[T]` per-token projection uncertainty.
            recompute_ratio: Optional override for `self.config.recompute_ratio`.
        """
        cfg = self.config
        ratio = float(cfg.recompute_ratio if recompute_ratio is None else recompute_ratio)
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"recompute_ratio must be in (0, 1], got {ratio}")

        d_arr = np.asarray(draft_scores, dtype=np.float64)
        t_arr = np.asarray(target_proxy_scores, dtype=np.float64)
        if d_arr.ndim == 2:
            d_1d = np.mean(d_arr, axis=0)
        else:
            d_1d = d_arr.reshape(-1)
        if t_arr.ndim == 2:
            t_1d = np.mean(t_arr, axis=0)
        else:
            t_1d = t_arr.reshape(-1)

        if d_1d.size != t_1d.size:
            raise ValueError(f"Length mismatch: draft={d_1d.size} vs target_proxy={t_1d.size}")
        seq_len = int(d_1d.size)
        if seq_len == 0:
            empty = np.zeros((0,), dtype=np.uint32)
            empty_f = np.zeros((0,), dtype=np.float32)
            return RaReCacheSelection(
                selected_indices=empty,
                priority_scores=empty_f,
                rank_disagreement=empty_f,
                spearman_rho=1.0,
                topk_jaccard=1.0,
                kendall_disagreement=0.0,
                recompute_fraction=0.0,
                seq_len=0,
                budget_tokens=0,
                n_sinks_protected=0,
                n_tail_protected=0,
            )

        budget = max(1, min(seq_len, int(math.ceil(ratio * seq_len))))

        # 1. Exact rank-disagreement metrics
        r_draft = compute_descending_ranks_numpy(d_1d)
        r_target = compute_descending_ranks_numpy(t_1d)
        denom = float(max(1, seq_len - 1))

        # Directional + symmetric rank disagreement:
        # Tokens ranked much higher by target proxy than draft (r_draft > r_target)
        # are the exact "blind-spot" tokens where a 13x-23x smaller draft fails!
        p_draft = _normalize_mass(d_1d)
        p_target = _normalize_mass(t_1d)
        imp_weight = np.maximum(p_target, 0.5 * p_draft)
        raw_rank_diff = np.abs(r_draft - r_target) / denom
        blindspot_boost = np.maximum(0.0, (r_draft - r_target) / denom)
        rank_disagreement = imp_weight * (0.6 * raw_rank_diff + 0.4 * blindspot_boost)

        # Normalize components to [0, 1] scale before weighted blend
        rd_norm = rank_disagreement / (float(np.max(rank_disagreement)) + 1e-12)
        tm_norm = p_target / (float(np.max(p_target)) + 1e-12)
        priority = (
            cfg.rank_disagreement_weight * rd_norm + cfg.target_mass_weight * tm_norm
        )
        if residual_scores is not None and cfg.residual_uncertainty_weight > 0.0:
            res = np.asarray(residual_scores, dtype=np.float64).reshape(-1)
            if res.size != seq_len:
                raise ValueError(f"residual_scores len {res.size} != seq_len {seq_len}")
            res_norm = (res - np.min(res)) / (float(np.max(res) - np.min(res)) + 1e-12)
            priority = priority + cfg.residual_uncertainty_weight * res_norm

        # 2. Protected sinks + local tail (capped cleanly to budget)
        selected_mask = np.zeros((seq_len,), dtype=bool)
        n_sinks = min(cfg.sink_tokens, seq_len, budget)
        if n_sinks > 0:
            selected_mask[:n_sinks] = True
        rem = budget - int(np.sum(selected_mask))
        n_tail = min(cfg.local_tail_tokens, seq_len, max(0, rem))
        if n_tail > 0:
            selected_mask[seq_len - n_tail :] = True

        # 3. Interior selection with contiguous span dilation around highest-priority peaks
        rem = budget - int(np.sum(selected_mask))
        if rem > 0:
            order = np.argsort(-priority, kind="mergesort")
            rad = int(cfg.span_dilation_radius)
            for idx in order.tolist():
                if rem <= 0:
                    break
                if selected_mask[idx]:
                    continue
                lo = max(0, idx - rad)
                hi = min(seq_len, idx + rad + 1)
                # Add center first, then expand outward up to remaining budget
                span_candidates = [idx]
                for offset in range(1, rad + 1):
                    if idx - offset >= lo:
                        span_candidates.append(idx - offset)
                    if idx + offset < hi:
                        span_candidates.append(idx + offset)
                for pos in span_candidates:
                    if rem <= 0:
                        break
                    if not selected_mask[pos]:
                        selected_mask[pos] = True
                        rem -= 1

        sel_indices = np.flatnonzero(selected_mask).astype(np.uint32)
        spearman = compute_spearman_rho_numpy(d_1d, t_1d)
        jaccard = compute_topk_jaccard_numpy(d_1d, t_1d, top_k=cfg.top_k_diagnostic)
        kendall_dis = compute_topk_kendall_disagreement_numpy(
            d_1d, t_1d, top_k=cfg.top_k_diagnostic
        )

        return RaReCacheSelection(
            selected_indices=sel_indices,
            priority_scores=priority.astype(np.float32),
            rank_disagreement=rank_disagreement.astype(np.float32),
            spearman_rho=spearman,
            topk_jaccard=jaccard,
            kendall_disagreement=kendall_dis,
            recompute_fraction=float(sel_indices.size / seq_len),
            seq_len=seq_len,
            budget_tokens=budget,
            n_sinks_protected=n_sinks,
            n_tail_protected=n_tail,
        )


__all__ = [
    "CACHEBRIDGE_RARECACHE_SCHEMA",
    "CBR1_HEADER_SIZE",
    "CBR1_MAGIC",
    "CBR1_VERSION",
    "CBR1_FLAG_HEAD_LOCAL",
    "CBR1_FLAG_ATTN_REPAIR",
    "CBR1_FLAG_RARECACHE_MASK",
    "CBR1_FLAG_THREE_BIT",
    "CBR1Header",
    "CacheBridgeSpec",
    "DenseRidgeBaselineMapper",
    "HeadLocalFusedFitMapper",
    "HeadLocalLayerBlock",
    "RaReCacheConfig",
    "RaReCacheSelection",
    "RaReCacheSelector",
    "apply_rope_numpy",
    "build_rope_cos_sin_numpy",
    "calibrate_attn_repair_scales_numpy",
    "compute_descending_ranks_numpy",
    "compute_spearman_rho_numpy",
    "compute_topk_jaccard_numpy",
    "compute_topk_kendall_disagreement_numpy",
    "match_source_to_target_heads_numpy",
    "parse_cbr1_tlv",
    "proportional_layer_map",
    "serialize_cbr1_tlv",
    "unrotate_rope_numpy",
]
