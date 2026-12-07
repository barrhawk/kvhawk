"""KVHawk v1.2.0 — Play 3: CacheReforge (KVH-261) + StaticNPU-TreeKV (KVH-256).

Bounded Stale-KV Recovery Under Evolving LoRA Adapters + Static-Shape NPU KV Tree Repair.

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
    Top-level imports use Python standard library + NumPy ONLY. `torch` and `triton`
    are NEVER imported at module load; any GPU helpers are imported lazily strictly
    inside factory functions.

Problem Statement:
    When a local model hot-swaps or updates a LoRA adapter (e.g. sleep-time LoRA
    updates or Cotigo Snapdragon 8 Elite `Q/O/MLP LoRAv3` swaps), mounted 3-bit
    `.kvimage` caches become stale and normally force a full context re-prefill.

Components:
    1. `CacheReforgeEngine` (KVH-261):
       - Computes exact per-layer LoRA weight-drift bounds (`||Delta W_K||`,
         `||Delta W_V||`, plus compounded upstream `Q/O/MLP` residual bounds)
         in O(r^2 * (d_in + d_out)) without materializing dense weight matrices.
       - Estimates empirical per-layer Feature Cosine Drift (FCD) and relative L2
         drift on a tiny deterministic probe/boundary slice (sink + strided
         interior + recent tail tokens, typically 2%-6% of context).
       - Classifies each layer into `KEEP`, `AFFINE_REFORGE`, or
         `SELECTIVE_RECOMPUTE`, with a hard bounded fallback (`FALLBACK_REMINT`)
         when adapter drift exceeds safe recovery thresholds.
       - Fits closed-form regularized identity-residual affine / low-rank
         operators `(I + Delta_M, b)` per KV head in Pre-RoPE space, reforges
         3-bit `.kvimage` slabs, splices exact recomputed boundary/probe tokens,
         and re-packs cleanly into 3-bit `.kvimage` format.
    2. `StaticNPUTreeKVBuffer` (KVH-256):
       - Pre-allocated, static-shape, zero-dynamic-allocation KV tree pool +
         `StaticRepairDescriptor` + pre-allocated scratch workspace for
         static-graph NPUs (Snapdragon 8 Elite Hexagon / AWS Trainium).
       - Guarantees strict pointer invariance (`data_ptr` unchanged) and zero
         dynamic tensor reallocations during in-call KV tree repair.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

import numpy as np

CACHE_REFORGE_SCHEMA: str = "kvhawk.cache_reforge/v1"
STATIC_NPU_TREE_KV_SCHEMA: str = "kvhawk.static_npu_tree_kv/v1"

DEFAULT_QUANT_GROUP_SIZE: int = 64
DEFAULT_KEEP_FCD_THRESHOLD: float = 0.002
DEFAULT_AFFINE_FCD_THRESHOLD: float = 0.08
DEFAULT_FALLBACK_REMINT_FCD_THRESHOLD: float = 0.25
DEFAULT_FALLBACK_REMINT_LAYER_FRAC: float = 0.50
DEFAULT_RIDGE_LAMBDA: float = 1e-2
DEFAULT_LOW_RANK_CAP: int = 16


class ReforgeAction(str, Enum):
    """Per-layer or global CacheReforge recovery action."""

    KEEP = "keep"
    AFFINE_REFORGE = "affine_reforge"
    SELECTIVE_RECOMPUTE = "selective_recompute"
    FALLBACK_REMINT = "fallback_remint"


# ---------------------------------------------------------------------------
# 3-Bit Groupwise KVImage Codec (Pure NumPy, bit-compatible with KVHawk)
# ---------------------------------------------------------------------------
def quantize_3bit_groupwise(
    tensor: np.ndarray,
    *,
    group_size: int = DEFAULT_QUANT_GROUP_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asymmetric 3-bit (`0..7`) groupwise quantization along the last dimension."""
    arr = np.asarray(tensor, dtype=np.float32)
    d = arr.shape[-1]
    if d % group_size != 0:
        raise ValueError(f"Last dim {d} must be divisible by group_size={group_size}")
    n_groups = d // group_size
    g_arr = arr.reshape(*arr.shape[:-1], n_groups, group_size)
    g_min = np.min(g_arr, axis=-1, keepdims=True)
    g_max = np.max(g_arr, axis=-1, keepdims=True)
    span = np.maximum(g_max - g_min, 1e-8)
    scale = span / 7.0
    q = np.clip(np.rint((g_arr - g_min) / scale), 0.0, 7.0).astype(np.uint8)
    return (
        q.reshape(arr.shape),
        g_min.squeeze(-1).astype(np.float16),
        scale.squeeze(-1).astype(np.float16),
    )


def dequantize_3bit_groupwise(
    q_u8: np.ndarray,
    mins_f16: np.ndarray,
    scales_f16: np.ndarray,
    *,
    group_size: int = DEFAULT_QUANT_GROUP_SIZE,
) -> np.ndarray:
    """Dequantize 3-bit groupwise quantized array back to FP32."""
    d = q_u8.shape[-1]
    if d % group_size != 0:
        raise ValueError(f"Last dim {d} must be divisible by group_size={group_size}")
    n_groups = d // group_size
    q_g = q_u8.reshape(*q_u8.shape[:-1], n_groups, group_size).astype(np.float32)
    out = mins_f16.astype(np.float32)[..., None] + q_g * scales_f16.astype(np.float32)[..., None]
    return out.reshape(q_u8.shape)


@dataclass
class ThreeBitKVLayerSlab:
    """3-bit `.kvimage` layer slab storing quantized Pre-RoPE K and V."""

    layer_idx: int
    k_q: np.ndarray  # uint8 (H_kv, N, D), values in 0..7
    k_min: np.ndarray  # float16 (H_kv, N, D // group_size)
    k_scale: np.ndarray  # float16 (H_kv, N, D // group_size)
    v_q: np.ndarray  # uint8 (H_kv, N, D), values in 0..7
    v_min: np.ndarray  # float16 (H_kv, N, D // group_size)
    v_scale: np.ndarray  # float16 (H_kv, N, D // group_size)
    group_size: int = DEFAULT_QUANT_GROUP_SIZE
    adapter_epoch: int = 0
    pre_rope: bool = True

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self.k_q.shape[0]), int(self.k_q.shape[1]), int(self.k_q.shape[2]))

    @property
    def packed_3bit_nbytes(self) -> int:
        """Exact wire/disk byte footprint when 3-bit values are bit-packed + FP16 metadata."""
        n_elem = int(self.k_q.size + self.v_q.size)
        packed_q = (n_elem * 3 + 7) // 8
        meta = int(self.k_min.nbytes + self.k_scale.nbytes + self.v_min.nbytes + self.v_scale.nbytes)
        return packed_q + meta

    @classmethod
    def from_fp32(
        cls,
        layer_idx: int,
        k: np.ndarray,
        v: np.ndarray,
        *,
        group_size: int = DEFAULT_QUANT_GROUP_SIZE,
        adapter_epoch: int = 0,
        pre_rope: bool = True,
    ) -> ThreeBitKVLayerSlab:
        ka = np.asarray(k, dtype=np.float32)
        va = np.asarray(v, dtype=np.float32)
        if ka.ndim != 3 or va.ndim != 3 or ka.shape != va.shape:
            raise ValueError(f"Expected matching 3D (H_kv, N, D) arrays, got K={ka.shape}, V={va.shape}")
        kq, kmin, ksc = quantize_3bit_groupwise(ka, group_size=group_size)
        vq, vmin, vsc = quantize_3bit_groupwise(va, group_size=group_size)
        return cls(
            layer_idx=int(layer_idx),
            k_q=kq,
            k_min=kmin,
            k_scale=ksc,
            v_q=vq,
            v_min=vmin,
            v_scale=vsc,
            group_size=int(group_size),
            adapter_epoch=int(adapter_epoch),
            pre_rope=bool(pre_rope),
        )

    def dequantize(self) -> tuple[np.ndarray, np.ndarray]:
        k = dequantize_3bit_groupwise(self.k_q, self.k_min, self.k_scale, group_size=self.group_size)
        v = dequantize_3bit_groupwise(self.v_q, self.v_min, self.v_scale, group_size=self.group_size)
        return k, v

    def sha256_digest(self) -> str:
        h = hashlib.sha256()
        for arr in (self.k_q, self.k_min, self.k_scale, self.v_q, self.v_min, self.v_scale):
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()


# ---------------------------------------------------------------------------
# LoRA Delta Norm Computation (O(r^2 * d) exact Frobenius & spectral bounds)
# ---------------------------------------------------------------------------
def low_rank_frobenius_norm(
    a: np.ndarray,
    b: np.ndarray,
    *,
    scaling: float = 1.0,
) -> float:
    """Exact Frobenius norm ||scaling * (B @ A)||_F in O(r^2 * (d_in + d_out)).

    Args:
        a: Shape `(r, d_in)`
        b: Shape `(d_out, r)`
        scaling: Scalar `alpha / r`.
    """
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.ndim != 2 or bb.ndim != 2 or bb.shape[1] != aa.shape[0]:
        raise ValueError(f"Incompatible low-rank factors B={bb.shape}, A={aa.shape}")
    if aa.size == 0 or bb.size == 0 or scaling == 0.0:
        return 0.0
    gram_b = bb.T @ bb  # (r, r)
    gram_a = aa @ aa.T  # (r, r)
    val = float(np.sum(gram_b * gram_a))
    return abs(float(scaling)) * math.sqrt(max(0.0, val))


def low_rank_spectral_norm(
    a: np.ndarray,
    b: np.ndarray,
    *,
    scaling: float = 1.0,
) -> float:
    """Exact spectral norm ||scaling * (B @ A)||_2 via thin QR in O(r^2 * (d_in + d_out))."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.ndim != 2 or bb.ndim != 2 or bb.shape[1] != aa.shape[0]:
        raise ValueError(f"Incompatible low-rank factors B={bb.shape}, A={aa.shape}")
    if aa.size == 0 or bb.size == 0 or scaling == 0.0:
        return 0.0
    _, r_b = np.linalg.qr(bb, mode="reduced")
    _, r_a = np.linalg.qr(aa.T, mode="reduced")
    core = r_b @ r_a.T  # (r, r)
    smax = float(np.linalg.svd(core, compute_uv=False)[0])
    return abs(float(scaling)) * smax


@dataclass(frozen=True)
class LoRAModuleDelta:
    """Represents a single projection's LoRA delta (either dense or low-rank `(A, B, scaling)`)."""

    frobenius_norm: float
    spectral_norm: float
    base_weight_norm: float = 1.0

    @property
    def relative_frobenius(self) -> float:
        return float(self.frobenius_norm) / max(1e-8, float(self.base_weight_norm))

    @classmethod
    def zero(cls, base_weight_norm: float = 1.0) -> LoRAModuleDelta:
        return cls(frobenius_norm=0.0, spectral_norm=0.0, base_weight_norm=float(base_weight_norm))

    @classmethod
    def from_low_rank(
        cls,
        a: np.ndarray,
        b: np.ndarray,
        *,
        scaling: float = 1.0,
        base_weight_norm: float = 1.0,
    ) -> LoRAModuleDelta:
        return cls(
            frobenius_norm=low_rank_frobenius_norm(a, b, scaling=scaling),
            spectral_norm=low_rank_spectral_norm(a, b, scaling=scaling),
            base_weight_norm=float(base_weight_norm),
        )

    @classmethod
    def from_dense(cls, delta_w: np.ndarray, *, base_weight_norm: float = 1.0) -> LoRAModuleDelta:
        dw = np.asarray(delta_w, dtype=np.float64)
        fro = float(np.linalg.norm(dw, ord="fro"))
        spec = float(np.linalg.norm(dw, ord=2)) if dw.size > 0 else 0.0
        return cls(frobenius_norm=fro, spectral_norm=spec, base_weight_norm=float(base_weight_norm))


@dataclass(frozen=True)
class LayerLoRADeltaSpec:
    """Per-layer LoRA adapter delta specification across Q/K/V/O/MLP projections."""

    layer_idx: int
    q: LoRAModuleDelta = field(default_factory=LoRAModuleDelta.zero)
    k: LoRAModuleDelta = field(default_factory=LoRAModuleDelta.zero)
    v: LoRAModuleDelta = field(default_factory=LoRAModuleDelta.zero)
    o: LoRAModuleDelta = field(default_factory=LoRAModuleDelta.zero)
    mlp: LoRAModuleDelta = field(default_factory=LoRAModuleDelta.zero)


@dataclass(frozen=True)
class LayerDriftBound:
    """Combined theoretical + empirical drift bound for a single Transformer layer."""

    layer_idx: int
    delta_wk_fro: float
    delta_wv_fro: float
    delta_wq_fro: float
    delta_wo_fro: float
    delta_wmlp_fro: float
    delta_wk_rel: float
    delta_wv_rel: float
    upstream_compounded_bound: float
    theoretical_kv_bound: float
    empirical_fcd_k: float | None = None
    empirical_fcd_v: float | None = None
    empirical_rel_l2_k: float | None = None
    empirical_rel_l2_v: float | None = None
    combined_drift_score: float = 0.0
    recommended_action: ReforgeAction = ReforgeAction.KEEP

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "delta_wk_fro": self.delta_wk_fro,
            "delta_wv_fro": self.delta_wv_fro,
            "delta_wq_fro": self.delta_wq_fro,
            "delta_wo_fro": self.delta_wo_fro,
            "delta_wmlp_fro": self.delta_wmlp_fro,
            "delta_wk_rel": self.delta_wk_rel,
            "delta_wv_rel": self.delta_wv_rel,
            "upstream_compounded_bound": self.upstream_compounded_bound,
            "theoretical_kv_bound": self.theoretical_kv_bound,
            "empirical_fcd_k": self.empirical_fcd_k,
            "empirical_fcd_v": self.empirical_fcd_v,
            "empirical_rel_l2_k": self.empirical_rel_l2_k,
            "empirical_rel_l2_v": self.empirical_rel_l2_v,
            "combined_drift_score": self.combined_drift_score,
            "recommended_action": self.recommended_action.value,
        }


@dataclass(frozen=True)
class ReforgeConfig:
    """Configuration for bounded CacheReforge recovery."""

    keep_fcd_threshold: float = DEFAULT_KEEP_FCD_THRESHOLD
    affine_fcd_threshold: float = DEFAULT_AFFINE_FCD_THRESHOLD
    fallback_remint_fcd_threshold: float = DEFAULT_FALLBACK_REMINT_FCD_THRESHOLD
    fallback_remint_layer_frac: float = DEFAULT_FALLBACK_REMINT_LAYER_FRAC
    ridge_lambda: float = DEFAULT_RIDGE_LAMBDA
    low_rank_cap: int | None = DEFAULT_LOW_RANK_CAP
    sink_tokens: int = 16
    tail_tokens: int = 64
    probe_stride_tokens: int = 48
    quant_group_size: int = DEFAULT_QUANT_GROUP_SIZE
    upstream_decay: float = 0.92
    upstream_weight: float = 0.35
    enable_safety_clamp: bool = True

    def __post_init__(self) -> None:
        if self.keep_fcd_threshold < 0.0:
            raise ValueError("keep_fcd_threshold must be >= 0")
        if self.affine_fcd_threshold < self.keep_fcd_threshold:
            raise ValueError("affine_fcd_threshold must be >= keep_fcd_threshold")
        if self.fallback_remint_fcd_threshold < self.affine_fcd_threshold:
            raise ValueError("fallback_remint_fcd_threshold must be >= affine_fcd_threshold")
        if not (0.0 < self.fallback_remint_layer_frac <= 1.0):
            raise ValueError("fallback_remint_layer_frac must be in (0, 1]")
        if self.ridge_lambda < 0.0:
            raise ValueError("ridge_lambda must be >= 0")


@dataclass(frozen=True)
class ReforgePlan:
    """Execution plan emitted by `CacheReforgeEngine.plan_reforge`."""

    schema: str
    num_layers: int
    layer_bounds: tuple[LayerDriftBound, ...]
    keep_layers: tuple[int, ...]
    affine_reforge_layers: tuple[int, ...]
    selective_recompute_layers: tuple[int, ...]
    should_fallback_remint: bool
    fallback_reason: str
    mean_drift_score: float
    max_drift_score: float
    estimated_recompute_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "num_layers": self.num_layers,
            "keep_layers": list(self.keep_layers),
            "affine_reforge_layers": list(self.affine_reforge_layers),
            "selective_recompute_layers": list(self.selective_recompute_layers),
            "should_fallback_remint": self.should_fallback_remint,
            "fallback_reason": self.fallback_reason,
            "mean_drift_score": self.mean_drift_score,
            "max_drift_score": self.max_drift_score,
            "estimated_recompute_fraction": self.estimated_recompute_fraction,
            "layer_bounds": [b.to_dict() for b in self.layer_bounds],
        }


@dataclass(frozen=True)
class AffineReforgeOperator:
    """Closed-form per-head identity-residual affine reforge operator `(I + Delta_M, b)`."""

    layer_idx: int
    delta_m_k: np.ndarray  # float32 (H_kv, D, D)
    bias_k: np.ndarray  # float32 (H_kv, D)
    delta_m_v: np.ndarray  # float32 (H_kv, D, D)
    bias_v: np.ndarray  # float32 (H_kv, D)
    probe_mse_before_k: float
    probe_mse_after_k: float
    probe_mse_before_v: float
    probe_mse_after_v: float
    clamped_k: bool = False
    clamped_v: bool = False
    rank_cap: int | None = None

    def apply(self, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply `K' = K + K @ Delta_M_k + b_k` and `V' = V + V @ Delta_M_v + b_v`.

        Args:
            k, v: Float arrays of shape `(H_kv, N, D)`.
        """
        ka = np.asarray(k, dtype=np.float32)
        va = np.asarray(v, dtype=np.float32)
        k_out = ka + np.einsum("hnd,hdj->hnj", ka, self.delta_m_k) + self.bias_k[:, None, :]
        v_out = va + np.einsum("hnd,hdj->hnj", va, self.delta_m_v) + self.bias_v[:, None, :]
        return k_out.astype(np.float32, copy=False), v_out.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Drift Estimators & Closed-Form Affine / Low-Rank Solver
# ---------------------------------------------------------------------------
def compute_fcd_and_rel_l2(
    old_tensor: np.ndarray,
    new_tensor: np.ndarray,
    *,
    eps: float = 1e-8,
) -> tuple[float, float]:
    """Compute Feature Cosine Drift `1 - mean(cos(old, new))` and relative L2 error.

    Args:
        old_tensor, new_tensor: Arrays of matching shape `(..., D)`.
    """
    a = np.asarray(old_tensor, dtype=np.float64)
    b = np.asarray(new_tensor, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    dot = np.sum(a * b, axis=-1)
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = np.maximum(na * nb, eps)
    cos = np.clip(dot / denom, -1.0, 1.0)
    # Ignore exact-zero pairs
    valid = (na > eps) | (nb > eps)
    fcd = float(1.0 - np.mean(cos[valid])) if np.any(valid) else 0.0
    diff_norm = float(np.linalg.norm(b - a))
    ref_norm = max(float(np.linalg.norm(b)), eps)
    rel_l2 = diff_norm / ref_norm
    return max(0.0, fcd), rel_l2


def _truncate_low_rank(mat: np.ndarray, rank_cap: int | None) -> np.ndarray:
    if rank_cap is None or rank_cap <= 0 or rank_cap >= min(mat.shape):
        return mat
    arr = np.nan_to_num(np.asarray(mat, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if max_abs <= 1e-12:
        return arr
    # Normalize scale before SVD to prevent LAPACK dgesdd nonconvergence on extreme magnitudes
    scaled = arr / max_abs
    r = min(int(rank_cap), min(arr.shape))
    try:
        u, s, vt = np.linalg.svd(scaled, full_matrices=False)
        return ((u[:, :r] * s[:r][None, :]) @ vt[:r, :]) * max_abs
    except np.linalg.LinAlgError:
        # Robust symmetric eigendecomposition fallback (always converges via dsyevd)
        gram = scaled.T @ scaled
        eigvals, eigvecs = np.linalg.eigh(gram)
        top_v = eigvecs[:, -r:]
        return ((scaled @ top_v) @ top_v.T) * max_abs


def _fit_head_residual_affine(
    x_old: np.ndarray,
    x_new: np.ndarray,
    *,
    ridge_lambda: float,
    low_rank_cap: int | None,
    enable_safety_clamp: bool,
) -> tuple[np.ndarray, np.ndarray, float, float, bool]:
    """Fit per-head residual affine map `X_new ≈ X_old + X_old @ Delta_M + b`.

    Uses a fast deterministic 75/25 holdout split over the probe tokens to select
    optimal shrinkage `lambda` and prevent overfitting when `S ~ D`.
    """
    # x_old, x_new: (S, D)
    xo = np.asarray(x_old, dtype=np.float64)
    xn = np.asarray(x_new, dtype=np.float64)
    s_len, d = xo.shape
    mse_before = float(np.mean((xn - xo) ** 2))
    if s_len == 0 or mse_before <= 1e-12:
        return np.zeros((d, d), dtype=np.float32), np.zeros((d,), dtype=np.float32), mse_before, mse_before, False

    def _solve(xo_fit: np.ndarray, xn_fit: np.ndarray, lam: float, *, truncate: bool = True) -> tuple[np.ndarray, np.ndarray]:
        mu_o = np.mean(xo_fit, axis=0, keepdims=True)
        mu_n = np.mean(xn_fit, axis=0, keepdims=True)
        xc = xo_fit - mu_o
        yc = (xn_fit - xo_fit) - (mu_n - mu_o)
        gram = xc.T @ xc
        avg_var = float(np.trace(gram)) / max(1, d)
        eff_lam = max(1e-8, float(lam) * max(avg_var, 1e-4))
        reg_gram = gram + eff_lam * np.eye(d, dtype=np.float64)
        rhs = xc.T @ yc
        try:
            dm = np.linalg.solve(reg_gram, rhs)
        except np.linalg.LinAlgError:
            dm = np.linalg.lstsq(reg_gram, rhs, rcond=None)[0]
        if truncate:
            dm = _truncate_low_rank(dm, low_rank_cap)
        b = (mu_n - mu_o - (mu_o @ dm)).reshape(d)
        return dm, b

    lam_grid = sorted({max(1e-6, float(ridge_lambda)), 0.05, 0.25, 1.0, 4.0, 16.0})
    best_lam = lam_grid[0]
    holdout_improved = True

    if s_len >= 16:
        # Deterministic interleaved 75/25 train/val split across positions
        val_mask = (np.arange(s_len) % 4) == 2
        tr_mask = ~val_mask
        xo_tr, xn_tr = xo[tr_mask], xn[tr_mask]
        xo_va, xn_va = xo[val_mask], xn[val_mask]
        va_base_mse = float(np.mean((xn_va - xo_va) ** 2))
        best_va_mse = float("inf")
        for lam in lam_grid:
            dm_c, b_c = _solve(xo_tr, xn_tr, lam, truncate=False)
            pred_va = xo_va + (xo_va @ dm_c) + b_c[None, :]
            va_mse = float(np.mean((xn_va - pred_va) ** 2))
            if va_mse < best_va_mse:
                best_va_mse = va_mse
                best_lam = lam
        if best_va_mse >= va_base_mse * 0.999:
            holdout_improved = False

    if enable_safety_clamp and not holdout_improved:
        return np.zeros((d, d), dtype=np.float32), np.zeros((d,), dtype=np.float32), mse_before, mse_before, True

    delta_m, bias = _solve(xo, xn, best_lam, truncate=True)
    pred = xo + (xo @ delta_m) + bias[None, :]
    mse_after = float(np.mean((xn - pred) ** 2))

    clamped = False
    if enable_safety_clamp and mse_after > mse_before * 0.999:
        delta_m = np.zeros((d, d), dtype=np.float64)
        bias = np.zeros((d,), dtype=np.float64)
        mse_after = mse_before
        clamped = True

    return delta_m.astype(np.float32), bias.astype(np.float32), mse_before, mse_after, clamped


# ---------------------------------------------------------------------------
# CacheReforgeEngine (KVH-261)
# ---------------------------------------------------------------------------
class CacheReforgeEngine:
    """Bounded Stale-KV Recovery Engine under evolving LoRA adapters."""

    def __init__(self, config: ReforgeConfig | None = None) -> None:
        self.config: ReforgeConfig = config or ReforgeConfig()

    def select_probe_indices(self, seq_len: int) -> np.ndarray:
        """Select deterministic sink + strided interior + recent tail probe token indices."""
        n = int(seq_len)
        if n <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        cfg = self.config
        if n <= cfg.sink_tokens + cfg.tail_tokens:
            return np.arange(n, dtype=np.int32)

        sink = np.arange(0, min(cfg.sink_tokens, n), dtype=np.int32)
        tail_start = max(cfg.sink_tokens, n - cfg.tail_tokens)
        tail = np.arange(tail_start, n, dtype=np.int32)
        interior_span = tail_start - cfg.sink_tokens
        if cfg.probe_stride_tokens > 0 and interior_span > 0:
            count = min(cfg.probe_stride_tokens, interior_span)
            interior = np.linspace(cfg.sink_tokens, tail_start - 1, num=count, dtype=np.int32)
            idx = np.unique(np.concatenate([sink, interior, tail]))
        else:
            idx = np.unique(np.concatenate([sink, tail]))
        return idx.astype(np.int32, copy=False)

    def compute_weight_drift_bounds(
        self,
        layer_deltas: Sequence[LayerLoRADeltaSpec],
        *,
        empirical_probes: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    ) -> list[LayerDriftBound]:
        """Compute per-layer theoretical + optional empirical drift bounds and actions."""
        cfg = self.config
        ordered = sorted(layer_deltas, key=lambda d: int(d.layer_idx))
        upstream_acc = 0.0
        bounds: list[LayerDriftBound] = []

        for spec in ordered:
            # Direct K/V projection relative drift
            dk_rel = spec.k.relative_frobenius
            dv_rel = spec.v.relative_frobenius
            direct_kv = math.sqrt(0.5 * (dk_rel * dk_rel + dv_rel * dv_rel))

            # Theoretical KV drift combines direct K/V delta + upstream compounded hidden drift
            theoretical = direct_kv + cfg.upstream_weight * upstream_acc

            emp_fcd_k: float | None = None
            emp_fcd_v: float | None = None
            emp_l2_k: float | None = None
            emp_l2_v: float | None = None

            if empirical_probes is not None and spec.layer_idx in empirical_probes:
                ko, vo, kn, vn = empirical_probes[spec.layer_idx]
                emp_fcd_k, emp_l2_k = compute_fcd_and_rel_l2(ko, kn)
                emp_fcd_v, emp_l2_v = compute_fcd_and_rel_l2(vo, vn)
                # Combined drift score uses max of empirical FCD(K, V) when probes exist
                combined = max(emp_fcd_k, emp_fcd_v)
            else:
                # Without empirical probes, map theoretical relative weight bound to FCD scale
                combined = min(1.0, 0.5 * theoretical * theoretical + 0.25 * theoretical)

            if combined < cfg.keep_fcd_threshold:
                action = ReforgeAction.KEEP
            elif combined < cfg.affine_fcd_threshold:
                action = ReforgeAction.AFFINE_REFORGE
            else:
                action = ReforgeAction.SELECTIVE_RECOMPUTE

            bounds.append(
                LayerDriftBound(
                    layer_idx=int(spec.layer_idx),
                    delta_wk_fro=spec.k.frobenius_norm,
                    delta_wv_fro=spec.v.frobenius_norm,
                    delta_wq_fro=spec.q.frobenius_norm,
                    delta_wo_fro=spec.o.frobenius_norm,
                    delta_wmlp_fro=spec.mlp.frobenius_norm,
                    delta_wk_rel=dk_rel,
                    delta_wv_rel=dv_rel,
                    upstream_compounded_bound=upstream_acc,
                    theoretical_kv_bound=theoretical,
                    empirical_fcd_k=emp_fcd_k,
                    empirical_fcd_v=emp_fcd_v,
                    empirical_rel_l2_k=emp_l2_k,
                    empirical_rel_l2_v=emp_l2_v,
                    combined_drift_score=combined,
                    recommended_action=action,
                )
            )

            # Propagate this layer's residual stream perturbation into deeper layers
            layer_stream_delta = (
                spec.q.relative_frobenius
                + spec.o.relative_frobenius
                + spec.mlp.relative_frobenius
                + 0.5 * (dk_rel + dv_rel)
            )
            upstream_acc = cfg.upstream_decay * upstream_acc + layer_stream_delta

        return bounds

    def plan_reforge(self, bounds: Sequence[LayerDriftBound]) -> ReforgePlan:
        """Build a bounded execution plan with explicit fallback-to-remint guard."""
        if not bounds:
            raise ValueError("bounds cannot be empty")
        cfg = self.config
        keep_l: list[int] = []
        affine_l: list[int] = []
        recomp_l: list[int] = []
        scores = [float(b.combined_drift_score) for b in bounds]
        for b in bounds:
            if b.recommended_action == ReforgeAction.KEEP:
                keep_l.append(b.layer_idx)
            elif b.recommended_action == ReforgeAction.AFFINE_REFORGE:
                affine_l.append(b.layer_idx)
            else:
                recomp_l.append(b.layer_idx)

        n_layers = len(bounds)
        mean_drift = float(sum(scores) / n_layers)
        max_drift = float(max(scores))
        recomp_frac = float(len(recomp_l) / n_layers)

        should_fallback = False
        fallback_reason = "bounded_recovery_ok"
        if mean_drift >= cfg.fallback_remint_fcd_threshold:
            should_fallback = True
            fallback_reason = (
                f"mean_drift_score={mean_drift:.4f} >= "
                f"fallback_remint_fcd_threshold={cfg.fallback_remint_fcd_threshold:.4f}"
            )
        elif recomp_frac > cfg.fallback_remint_layer_frac:
            should_fallback = True
            fallback_reason = (
                f"selective_recompute_layer_frac={recomp_frac:.3f} > "
                f"fallback_remint_layer_frac={cfg.fallback_remint_layer_frac:.3f}"
            )

        # Estimate compute fraction relative to full prefill:
        # KEEP = 0.0, AFFINE_REFORGE ≈ 0.04 (probe + tiny matmul), SELECTIVE_RECOMPUTE = 1.0
        est_frac = 1.0 if should_fallback else (
            (0.04 * len(affine_l) + 1.0 * len(recomp_l)) / max(1, n_layers)
        )

        return ReforgePlan(
            schema=CACHE_REFORGE_SCHEMA,
            num_layers=n_layers,
            layer_bounds=tuple(bounds),
            keep_layers=tuple(keep_l),
            affine_reforge_layers=tuple(affine_l),
            selective_recompute_layers=tuple(recomp_l),
            should_fallback_remint=should_fallback,
            fallback_reason=fallback_reason,
            mean_drift_score=mean_drift,
            max_drift_score=max_drift,
            estimated_recompute_fraction=est_frac,
        )

    def fit_layer_operator(
        self,
        layer_idx: int,
        k_old_probe: np.ndarray,
        v_old_probe: np.ndarray,
        k_new_probe: np.ndarray,
        v_new_probe: np.ndarray,
    ) -> AffineReforgeOperator:
        """Fit per-KV-head closed-form residual affine operator on probe tokens `(H_kv, S, D)`."""
        ko = np.asarray(k_old_probe, dtype=np.float32)
        vo = np.asarray(v_old_probe, dtype=np.float32)
        kn = np.asarray(k_new_probe, dtype=np.float32)
        vn = np.asarray(v_new_probe, dtype=np.float32)
        if ko.ndim != 3 or ko.shape != vo.shape or ko.shape != kn.shape or ko.shape != vn.shape:
            raise ValueError(
                f"Expected matching 3D (H_kv, S, D) probe arrays, got "
                f"ko={ko.shape}, vo={vo.shape}, kn={kn.shape}, vn={vn.shape}"
            )
        h_kv, _, d = ko.shape
        dm_k = np.zeros((h_kv, d, d), dtype=np.float32)
        bk = np.zeros((h_kv, d), dtype=np.float32)
        dm_v = np.zeros((h_kv, d, d), dtype=np.float32)
        bv = np.zeros((h_kv, d), dtype=np.float32)

        mse_bk_list, mse_ak_list, mse_bv_list, mse_av_list = [], [], [], []
        any_clamp_k = False
        any_clamp_v = False

        for h in range(h_kv):
            dmk_h, bk_h, mbk, mak, ck = _fit_head_residual_affine(
                ko[h],
                kn[h],
                ridge_lambda=self.config.ridge_lambda,
                low_rank_cap=self.config.low_rank_cap,
                enable_safety_clamp=self.config.enable_safety_clamp,
            )
            dmv_h, bv_h, mbv, mav, cv = _fit_head_residual_affine(
                vo[h],
                vn[h],
                ridge_lambda=self.config.ridge_lambda,
                low_rank_cap=self.config.low_rank_cap,
                enable_safety_clamp=self.config.enable_safety_clamp,
            )
            dm_k[h] = dmk_h
            bk[h] = bk_h
            dm_v[h] = dmv_h
            bv[h] = bv_h
            mse_bk_list.append(mbk)
            mse_ak_list.append(mak)
            mse_bv_list.append(mbv)
            mse_av_list.append(mav)
            any_clamp_k = any_clamp_k or ck
            any_clamp_v = any_clamp_v or cv

        return AffineReforgeOperator(
            layer_idx=int(layer_idx),
            delta_m_k=dm_k,
            bias_k=bk,
            delta_m_v=dm_v,
            bias_v=bv,
            probe_mse_before_k=float(np.mean(mse_bk_list)),
            probe_mse_after_k=float(np.mean(mse_ak_list)),
            probe_mse_before_v=float(np.mean(mse_bv_list)),
            probe_mse_after_v=float(np.mean(mse_av_list)),
            clamped_k=any_clamp_k,
            clamped_v=any_clamp_v,
            rank_cap=self.config.low_rank_cap,
        )

    def reforge_3bit_layer(
        self,
        slab: ThreeBitKVLayerSlab,
        operator: AffineReforgeOperator,
        *,
        target_adapter_epoch: int,
        probe_indices: np.ndarray | None = None,
        k_new_probe: np.ndarray | None = None,
        v_new_probe: np.ndarray | None = None,
    ) -> ThreeBitKVLayerSlab:
        """Reforge a 3-bit `.kvimage` layer slab via closed-form operator + exact probe splice."""
        k_fp32, v_fp32 = slab.dequantize()
        k_ref, v_ref = operator.apply(k_fp32, v_fp32)
        if probe_indices is not None and k_new_probe is not None and v_new_probe is not None:
            idx = np.asarray(probe_indices, dtype=np.int32)
            k_ref[:, idx, :] = np.asarray(k_new_probe, dtype=np.float32)
            v_ref[:, idx, :] = np.asarray(v_new_probe, dtype=np.float32)
        return ThreeBitKVLayerSlab.from_fp32(
            slab.layer_idx,
            k_ref,
            v_ref,
            group_size=slab.group_size,
            adapter_epoch=int(target_adapter_epoch),
            pre_rope=slab.pre_rope,
        )

    def reforge_3bit_layer_direct_delta(
        self,
        slab: ThreeBitKVLayerSlab,
        hidden_states: np.ndarray,
        delta_wk_a: np.ndarray | None,
        delta_wk_b: np.ndarray | None,
        delta_wv_a: np.ndarray | None,
        delta_wv_b: np.ndarray | None,
        *,
        scaling_k: float = 1.0,
        scaling_v: float = 1.0,
        target_adapter_epoch: int = 1,
    ) -> ThreeBitKVLayerSlab:
        """Exact closed-form low-rank delta projection `K' = K + (H @ A_K^T) @ B_K^T`."""
        k_fp32, v_fp32 = slab.dequantize()
        h_kv, n, d = k_fp32.shape
        h_arr = np.asarray(hidden_states, dtype=np.float32)
        if h_arr.shape[0] != n:
            raise ValueError(f"hidden_states length {h_arr.shape[0]} != slab seq_len {n}")

        if delta_wk_a is not None and delta_wk_b is not None and scaling_k != 0.0:
            # (N, d_model) @ (d_model, r) -> (N, r) @ (r, H_kv * D) -> (N, H_kv, D)
            mid_k = h_arr @ np.asarray(delta_wk_a, dtype=np.float32).T
            dk = (mid_k @ np.asarray(delta_wk_b, dtype=np.float32).T) * float(scaling_k)
            k_fp32 = k_fp32 + dk.reshape(n, h_kv, d).transpose(1, 0, 2)

        if delta_wv_a is not None and delta_wv_b is not None and scaling_v != 0.0:
            mid_v = h_arr @ np.asarray(delta_wv_a, dtype=np.float32).T
            dv = (mid_v @ np.asarray(delta_wv_b, dtype=np.float32).T) * float(scaling_v)
            v_fp32 = v_fp32 + dv.reshape(n, h_kv, d).transpose(1, 0, 2)

        return ThreeBitKVLayerSlab.from_fp32(
            slab.layer_idx,
            k_fp32,
            v_fp32,
            group_size=slab.group_size,
            adapter_epoch=int(target_adapter_epoch),
            pre_rope=slab.pre_rope,
        )


# ---------------------------------------------------------------------------
# StaticNPUTreeKVBuffer (KVH-256) — Static-Shape, Zero-Dynamic-Allocation NPU Repair
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StaticNPUConfig:
    """Compile-time static geometry for StaticNPU-TreeKV."""

    num_layers: int
    max_pages: int
    page_size: int
    num_kv_heads: int
    head_dim: int
    group_size: int = DEFAULT_QUANT_GROUP_SIZE
    max_repair_pages: int = 64

    def __post_init__(self) -> None:
        if self.head_dim % self.group_size != 0:
            raise ValueError(f"head_dim={self.head_dim} must be divisible by group_size={self.group_size}")
        if self.max_pages <= 0 or self.page_size <= 0 or self.num_layers <= 0:
            raise ValueError("num_layers, max_pages, page_size must be positive")
        if self.max_repair_pages <= 0 or self.max_repair_pages > self.max_pages:
            raise ValueError(f"max_repair_pages={self.max_repair_pages} must be in [1, {self.max_pages}]")

    @property
    def num_groups(self) -> int:
        return self.head_dim // self.group_size


@dataclass
class StaticRepairDescriptor:
    """Fixed-shape static-graph NPU repair descriptor (zero variable-length fields)."""

    layer_actions: np.ndarray  # uint8 (L,) — 0=KEEP, 1=AFFINE_REFORGE, 2=SELECTIVE_RECOMPUTE
    repair_pages: np.ndarray  # int32 (max_repair_pages,) — padded with -1
    valid_repair_count: int
    delta_m_k: np.ndarray  # float32 (L, H_kv, D, D)
    bias_k: np.ndarray  # float32 (L, H_kv, D)
    delta_m_v: np.ndarray  # float32 (L, H_kv, D, D)
    bias_v: np.ndarray  # float32 (L, H_kv, D)
    target_adapter_epoch: int


@dataclass(frozen=True)
class StaticRepairStats:
    """Telemetry from an in-place static NPU KV tree repair call."""

    schema: str
    pages_repaired: int
    layers_repaired: int
    tokens_repaired: int
    elapsed_ms: float
    pointer_invariance_ok: bool
    dynamic_tensor_reallocations: int
    target_adapter_epoch: int


class StaticNPUTreeKVBuffer:
    """Static-shape, zero-dynamic-allocation KV tree buffer for static-graph NPUs.

    All backing pools, radix/CoW tree tables, repair descriptors, and per-page
    scratch workspaces are allocated ONCE at construction time. Every subsequent
    `apply_static_repair_inplace()` call mutates the pre-allocated buffers in-place
    with strict `data_ptr` invariance and zero dynamic tensor reallocations.
    """

    ACTION_KEEP: int = 0
    ACTION_AFFINE_REFORGE: int = 1
    ACTION_SELECTIVE_RECOMPUTE: int = 2

    def __init__(self, config: StaticNPUConfig) -> None:
        self.config: StaticNPUConfig = config
        l, p, ps, h, d = (
            config.num_layers,
            config.max_pages,
            config.page_size,
            config.num_kv_heads,
            config.head_dim,
        )
        g = config.num_groups

        # Static 3-bit KV slabs: (L, max_pages, H_kv, page_size, D)
        self.k_q_pool: np.ndarray = np.zeros((l, p, h, ps, d), dtype=np.uint8)
        self.k_min_pool: np.ndarray = np.zeros((l, p, h, ps, g), dtype=np.float16)
        self.k_scale_pool: np.ndarray = np.zeros((l, p, h, ps, g), dtype=np.float16)
        self.v_q_pool: np.ndarray = np.zeros((l, p, h, ps, d), dtype=np.uint8)
        self.v_min_pool: np.ndarray = np.zeros((l, p, h, ps, g), dtype=np.float16)
        self.v_scale_pool: np.ndarray = np.zeros((l, p, h, ps, g), dtype=np.float16)

        # Static CoW / Prefix Tree metadata tables
        self.parent_page: np.ndarray = np.full((p,), -1, dtype=np.int32)
        self.ref_count: np.ndarray = np.zeros((p,), dtype=np.int32)
        self.page_len: np.ndarray = np.zeros((p,), dtype=np.int32)
        self.adapter_epoch: np.ndarray = np.zeros((p,), dtype=np.int32)
        self.dirty_layer_mask: np.ndarray = np.zeros((p, l), dtype=np.uint8)
        self.allocated_pages: int = 0

        # Pre-allocated scratch workspace for 1 page (H_kv, page_size, D) — zero in-call mallocs!
        self._scratch_in: np.ndarray = np.empty((h, ps, d), dtype=np.float32)
        self._scratch_delta: np.ndarray = np.empty((h, ps, d), dtype=np.float32)
        self._scratch_out: np.ndarray = np.empty((h, ps, d), dtype=np.float32)
        self._scratch_gmin: np.ndarray = np.empty((h, ps, g, 1), dtype=np.float32)
        self._scratch_gmax: np.ndarray = np.empty((h, ps, g, 1), dtype=np.float32)
        self._scratch_scale: np.ndarray = np.empty((h, ps, g, 1), dtype=np.float32)

        # Pre-allocated reusable StaticRepairDescriptor
        self.descriptor: StaticRepairDescriptor = StaticRepairDescriptor(
            layer_actions=np.zeros((l,), dtype=np.uint8),
            repair_pages=np.full((config.max_repair_pages,), -1, dtype=np.int32),
            valid_repair_count=0,
            delta_m_k=np.zeros((l, h, d, d), dtype=np.float32),
            bias_k=np.zeros((l, h, d), dtype=np.float32),
            delta_m_v=np.zeros((l, h, d, d), dtype=np.float32),
            bias_v=np.zeros((l, h, d), dtype=np.float32),
            target_adapter_epoch=0,
        )

        self._initial_ptrs: dict[str, int] = self.buffer_data_pointers()

    def buffer_data_pointers(self) -> dict[str, int]:
        """Return raw memory addresses of every static pool and scratch buffer."""
        return {
            "k_q_pool": int(self.k_q_pool.ctypes.data),
            "k_min_pool": int(self.k_min_pool.ctypes.data),
            "k_scale_pool": int(self.k_scale_pool.ctypes.data),
            "v_q_pool": int(self.v_q_pool.ctypes.data),
            "v_min_pool": int(self.v_min_pool.ctypes.data),
            "v_scale_pool": int(self.v_scale_pool.ctypes.data),
            "parent_page": int(self.parent_page.ctypes.data),
            "ref_count": int(self.ref_count.ctypes.data),
            "page_len": int(self.page_len.ctypes.data),
            "adapter_epoch": int(self.adapter_epoch.ctypes.data),
            "dirty_layer_mask": int(self.dirty_layer_mask.ctypes.data),
            "_scratch_in": int(self._scratch_in.ctypes.data),
            "_scratch_delta": int(self._scratch_delta.ctypes.data),
            "_scratch_out": int(self._scratch_out.ctypes.data),
            "desc_layer_actions": int(self.descriptor.layer_actions.ctypes.data),
            "desc_repair_pages": int(self.descriptor.repair_pages.ctypes.data),
            "desc_delta_m_k": int(self.descriptor.delta_m_k.ctypes.data),
            "desc_delta_m_v": int(self.descriptor.delta_m_v.ctypes.data),
        }

    def verify_pointer_invariance(self) -> bool:
        return self.buffer_data_pointers() == self._initial_ptrs

    def allocate_page(self, *, parent_page: int = -1, num_tokens: int | None = None, adapter_epoch: int = 0) -> int:
        """Allocate a static page slot from the fixed pool."""
        if self.allocated_pages >= self.config.max_pages:
            raise MemoryError(f"StaticNPUTreeKVBuffer exhausted (max_pages={self.config.max_pages})")
        pid = self.allocated_pages
        self.allocated_pages += 1
        self.parent_page[pid] = int(parent_page)
        self.ref_count[pid] = 1
        self.page_len[pid] = int(self.config.page_size if num_tokens is None else num_tokens)
        self.adapter_epoch[pid] = int(adapter_epoch)
        self.dirty_layer_mask[pid, :] = 0
        return pid

    def fork_branch(self, leaf_page: int) -> int:
        """O(1) CoW tree branch fork — increments refcounts along path with zero KV copies."""
        cur = int(leaf_page)
        if cur < 0 or cur >= self.allocated_pages:
            raise IndexError(f"Invalid leaf_page={leaf_page}")
        while cur >= 0:
            self.ref_count[cur] += 1
            cur = int(self.parent_page[cur])
        return int(leaf_page)

    def write_page_from_fp32(
        self,
        page_id: int,
        layer_idx: int,
        k_fp32: np.ndarray,
        v_fp32: np.ndarray,
        *,
        adapter_epoch: int = 0,
    ) -> None:
        """Quantize `(H_kv, page_size, D)` K/V into the static 3-bit page slot in-place."""
        kq, kmin, ksc = quantize_3bit_groupwise(k_fp32, group_size=self.config.group_size)
        vq, vmin, vsc = quantize_3bit_groupwise(v_fp32, group_size=self.config.group_size)
        self.k_q_pool[layer_idx, page_id] = kq
        self.k_min_pool[layer_idx, page_id] = kmin
        self.k_scale_pool[layer_idx, page_id] = ksc
        self.v_q_pool[layer_idx, page_id] = vq
        self.v_min_pool[layer_idx, page_id] = vmin
        self.v_scale_pool[layer_idx, page_id] = vsc
        self.adapter_epoch[page_id] = int(adapter_epoch)
        self.dirty_layer_mask[page_id, layer_idx] = 0

    def read_page_to_fp32(self, page_id: int, layer_idx: int) -> tuple[np.ndarray, np.ndarray]:
        k = dequantize_3bit_groupwise(
            self.k_q_pool[layer_idx, page_id],
            self.k_min_pool[layer_idx, page_id],
            self.k_scale_pool[layer_idx, page_id],
            group_size=self.config.group_size,
        )
        v = dequantize_3bit_groupwise(
            self.v_q_pool[layer_idx, page_id],
            self.v_min_pool[layer_idx, page_id],
            self.v_scale_pool[layer_idx, page_id],
            group_size=self.config.group_size,
        )
        return k, v

    def populate_repair_descriptor(
        self,
        plan: ReforgePlan,
        operators: dict[int, AffineReforgeOperator],
        *,
        target_adapter_epoch: int,
        page_ids: Sequence[int] | None = None,
    ) -> StaticRepairDescriptor:
        """Fill the pre-allocated `StaticRepairDescriptor` in-place (zero new allocations)."""
        desc = self.descriptor
        desc.layer_actions.fill(self.ACTION_KEEP)
        desc.delta_m_k.fill(0.0)
        desc.bias_k.fill(0.0)
        desc.delta_m_v.fill(0.0)
        desc.bias_v.fill(0.0)
        desc.target_adapter_epoch = int(target_adapter_epoch)

        for b in plan.layer_bounds:
            li = int(b.layer_idx)
            if li >= self.config.num_layers:
                continue
            if b.recommended_action == ReforgeAction.AFFINE_REFORGE and li in operators:
                desc.layer_actions[li] = self.ACTION_AFFINE_REFORGE
                op = operators[li]
                np.copyto(desc.delta_m_k[li], op.delta_m_k)
                np.copyto(desc.bias_k[li], op.bias_k)
                np.copyto(desc.delta_m_v[li], op.delta_m_v)
                np.copyto(desc.bias_v[li], op.bias_v)
            elif b.recommended_action == ReforgeAction.SELECTIVE_RECOMPUTE:
                desc.layer_actions[li] = self.ACTION_SELECTIVE_RECOMPUTE

        if page_ids is None:
            candidates = [
                pid for pid in range(self.allocated_pages)
                if int(self.adapter_epoch[pid]) < int(target_adapter_epoch)
            ]
        else:
            candidates = [int(pid) for pid in page_ids]

        count = min(len(candidates), self.config.max_repair_pages)
        desc.repair_pages.fill(-1)
        for i in range(count):
            desc.repair_pages[i] = candidates[i]
        desc.valid_repair_count = count
        return desc

    def _reforge_tensor_slab_inplace(
        self,
        q_view: np.ndarray,
        min_view: np.ndarray,
        scale_view: np.ndarray,
        delta_m: np.ndarray,
        bias: np.ndarray,
    ) -> None:
        """In-place 3-bit dequant -> affine reforge -> 3-bit requant using static scratch."""
        h, ps, d = self.config.num_kv_heads, self.config.page_size, self.config.head_dim
        g = self.config.num_groups
        gs = self.config.group_size

        # 1. Dequantize into _scratch_in (zero allocation)
        in_g = self._scratch_in.reshape(h, ps, g, gs)
        q_g = q_view.reshape(h, ps, g, gs)
        np.copyto(in_g, q_g, casting="unsafe")
        # Multiply by scale and add min in-place
        self._scratch_scale[..., 0] = scale_view
        self._scratch_gmin[..., 0] = min_view
        np.multiply(in_g, self._scratch_scale, out=in_g)
        np.add(in_g, self._scratch_gmin, out=in_g)

        # 2. Apply per-head residual affine: out = in + in @ delta_m + bias
        # Per-head matmul with explicit `out=` writes directly into _scratch_delta
        for hi in range(h):
            np.matmul(self._scratch_in[hi], delta_m[hi], out=self._scratch_delta[hi])
        np.add(self._scratch_in, self._scratch_delta, out=self._scratch_out)
        np.add(self._scratch_out, bias[:, None, :], out=self._scratch_out)

        # 3. Re-quantize _scratch_out to 3-bit directly into q_view, min_view, scale_view
        out_g = self._scratch_out.reshape(h, ps, g, gs)
        np.min(out_g, axis=-1, keepdims=True, out=self._scratch_gmin)
        np.max(out_g, axis=-1, keepdims=True, out=self._scratch_gmax)
        np.subtract(self._scratch_gmax, self._scratch_gmin, out=self._scratch_scale)
        np.maximum(self._scratch_scale, 1e-8, out=self._scratch_scale)
        np.divide(self._scratch_scale, 7.0, out=self._scratch_scale)

        # Normalize into in_g (reuse _scratch_in as quantized float buffer)
        np.subtract(out_g, self._scratch_gmin, out=in_g)
        np.divide(in_g, self._scratch_scale, out=in_g)
        np.rint(in_g, out=in_g)
        np.clip(in_g, 0.0, 7.0, out=in_g)

        np.copyto(q_g, in_g, casting="unsafe")
        min_view[...] = self._scratch_gmin[..., 0]
        scale_view[...] = self._scratch_scale[..., 0]

    def apply_static_repair_inplace(
        self,
        descriptor: StaticRepairDescriptor | None = None,
    ) -> StaticRepairStats:
        """Execute static-shape in-place KV tree repair with zero dynamic tensor reallocations."""
        desc = self.descriptor if descriptor is None else descriptor
        t0 = time.perf_counter()
        layers_repaired = 0
        pages_repaired = 0
        tokens_repaired = 0

        active_layers = [
            li for li in range(self.config.num_layers)
            if int(desc.layer_actions[li]) == self.ACTION_AFFINE_REFORGE
        ]
        layers_repaired = len(active_layers)

        for idx in range(int(desc.valid_repair_count)):
            pid = int(desc.repair_pages[idx])
            if pid < 0 or pid >= self.allocated_pages:
                continue
            for li in active_layers:
                self._reforge_tensor_slab_inplace(
                    self.k_q_pool[li, pid],
                    self.k_min_pool[li, pid],
                    self.k_scale_pool[li, pid],
                    desc.delta_m_k[li],
                    desc.bias_k[li],
                )
                self._reforge_tensor_slab_inplace(
                    self.v_q_pool[li, pid],
                    self.v_min_pool[li, pid],
                    self.v_scale_pool[li, pid],
                    desc.delta_m_v[li],
                    desc.bias_v[li],
                )
                self.dirty_layer_mask[pid, li] = 0
            self.adapter_epoch[pid] = int(desc.target_adapter_epoch)
            pages_repaired += 1
            tokens_repaired += int(self.page_len[pid])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ptr_ok = self.verify_pointer_invariance()
        return StaticRepairStats(
            schema=STATIC_NPU_TREE_KV_SCHEMA,
            pages_repaired=pages_repaired,
            layers_repaired=layers_repaired,
            tokens_repaired=tokens_repaired,
            elapsed_ms=elapsed_ms,
            pointer_invariance_ok=ptr_ok,
            dynamic_tensor_reallocations=0 if ptr_ok else 1,
            target_adapter_epoch=int(desc.target_adapter_epoch),
        )


# ---------------------------------------------------------------------------
# Lazy-PyTorch GPU Twin for StaticNPUTreeKV (strictly ZERO_TORCH_OK at import)
# ---------------------------------------------------------------------------
def build_static_npu_tree_kv_torch(config: StaticNPUConfig, *, device: str = "cuda") -> Any:
    """Factory for a static-shape, zero-dynamic-allocation PyTorch GPU/NPU twin."""
    import torch

    class StaticNPUTreeKVBufferTorch:
        def __init__(self, cfg: StaticNPUConfig, dev: str) -> None:
            self.config = cfg
            self.device = torch.device(dev)
            l, p, ps, h, d = cfg.num_layers, cfg.max_pages, cfg.page_size, cfg.num_kv_heads, cfg.head_dim
            g = cfg.num_groups
            # Pre-allocated scratch buffers laid out as (H_kv, max_repair_pages * page_size, D)
            # so 3D `torch.bmm(..., out=...)` executes with ZERO broadcast/cuBLAS dynamic allocations!
            mp = cfg.max_repair_pages
            total_tok = mp * ps
            self._scratch_in = torch.empty((h, total_tok, d), dtype=torch.float32, device=self.device)
            self._scratch_delta = torch.empty((h, total_tok, d), dtype=torch.float32, device=self.device)
            self._scratch_out = torch.empty((h, total_tok, d), dtype=torch.float32, device=self.device)
            self._scratch_gmin = torch.empty((h, total_tok, g, 1), dtype=torch.float32, device=self.device)
            self._scratch_gmax = torch.empty((h, total_tok, g, 1), dtype=torch.float32, device=self.device)
            self._scratch_scale = torch.empty((h, total_tok, g, 1), dtype=torch.float32, device=self.device)

            # Static pools laid out as (L, H_kv, max_pages * page_size, D) for contiguous zero-copy views
            self.k_q_pool = torch.zeros((l, h, p * ps, d), dtype=torch.uint8, device=self.device)
            self.k_min_pool = torch.zeros((l, h, p * ps, g), dtype=torch.float16, device=self.device)
            self.k_scale_pool = torch.zeros((l, h, p * ps, g), dtype=torch.float16, device=self.device)
            self.v_q_pool = torch.zeros((l, h, p * ps, d), dtype=torch.uint8, device=self.device)
            self.v_min_pool = torch.zeros((l, h, p * ps, g), dtype=torch.float16, device=self.device)
            self.v_scale_pool = torch.zeros((l, h, p * ps, g), dtype=torch.float16, device=self.device)

            # Pre-allocated static operator buffers
            self.delta_m_k = torch.zeros((l, h, d, d), dtype=torch.float32, device=self.device)
            self.bias_k = torch.zeros((l, h, 1, d), dtype=torch.float32, device=self.device)
            self.delta_m_v = torch.zeros((l, h, d, d), dtype=torch.float32, device=self.device)
            self.bias_v = torch.zeros((l, h, 1, d), dtype=torch.float32, device=self.device)
            self._initial_ptrs = self.buffer_data_pointers()

        def buffer_data_pointers(self) -> dict[str, int]:
            return {
                "k_q_pool": int(self.k_q_pool.data_ptr()),
                "k_min_pool": int(self.k_min_pool.data_ptr()),
                "k_scale_pool": int(self.k_scale_pool.data_ptr()),
                "v_q_pool": int(self.v_q_pool.data_ptr()),
                "v_min_pool": int(self.v_min_pool.data_ptr()),
                "v_scale_pool": int(self.v_scale_pool.data_ptr()),
                "_scratch_in": int(self._scratch_in.data_ptr()),
                "_scratch_delta": int(self._scratch_delta.data_ptr()),
                "_scratch_out": int(self._scratch_out.data_ptr()),
                "delta_m_k": int(self.delta_m_k.data_ptr()),
                "delta_m_v": int(self.delta_m_v.data_ptr()),
            }

        def verify_pointer_invariance(self) -> bool:
            return self.buffer_data_pointers() == self._initial_ptrs

        @torch.no_grad()
        def _repair_slab_batch_inplace(
            self,
            q_pool: torch.Tensor,
            min_pool: torch.Tensor,
            scale_pool: torch.Tensor,
            layer_idx: int,
            num_pages: int,
            delta_m: torch.Tensor,
            bias: torch.Tensor,
        ) -> None:
            cfg = self.config
            h, ps, g, gs = cfg.num_kv_heads, cfg.page_size, cfg.num_groups, cfg.group_size
            ntok = num_pages * ps
            s_in = self._scratch_in[:, :ntok, :]
            s_del = self._scratch_delta[:, :ntok, :]
            s_out = self._scratch_out[:, :ntok, :]
            s_min = self._scratch_gmin[:, :ntok, :, :]
            s_max = self._scratch_gmax[:, :ntok, :, :]
            s_sc = self._scratch_scale[:, :ntok, :, :]

            in_g = s_in.view(h, ntok, g, gs)
            q_v = q_pool[layer_idx, :, :ntok, :].view(h, ntok, g, gs)
            in_g.copy_(q_v)
            s_sc.squeeze(-1).copy_(scale_pool[layer_idx, :, :ntok, :])
            s_min.squeeze(-1).copy_(min_pool[layer_idx, :, :ntok, :])
            in_g.mul_(s_sc).add_(s_min)

            # True 3D batched matmul: (H, N, D) @ (H, D, D) -> (H, N, D) with ZERO temporary allocations!
            torch.bmm(s_in, delta_m, out=s_del)
            torch.add(s_in, s_del, out=s_out)
            s_out.add_(bias)

            out_g = s_out.view(h, ntok, g, gs)
            torch.amin(out_g, dim=-1, keepdim=True, out=s_min)
            torch.amax(out_g, dim=-1, keepdim=True, out=s_max)
            torch.sub(s_max, s_min, out=s_sc)
            s_sc.clamp_(min=1e-8).div_(7.0)

            torch.sub(out_g, s_min, out=in_g)
            in_g.div_(s_sc).round_().clamp_(0.0, 7.0)
            q_v.copy_(in_g)
            min_pool[layer_idx, :, :ntok, :].copy_(s_min.squeeze(-1))
            scale_pool[layer_idx, :, :ntok, :].copy_(s_sc.squeeze(-1))

        @torch.no_grad()
        def apply_static_repair_inplace(self, active_layers: Sequence[int], num_pages: int) -> dict[str, Any]:
            if num_pages > self.config.max_repair_pages:
                raise ValueError(f"num_pages={num_pages} exceeds max_repair_pages={self.config.max_repair_pages}")
            use_cuda = self.device.type == "cuda"
            if use_cuda:
                torch.cuda.synchronize(self.device)
                mem_before = int(torch.cuda.memory_allocated(self.device))
                peak_reset_ok = True
                torch.cuda.reset_peak_memory_stats(self.device)
            else:
                mem_before = 0
                peak_reset_ok = False

            t0 = time.perf_counter()
            for li in active_layers:
                self._repair_slab_batch_inplace(
                    self.k_q_pool, self.k_min_pool, self.k_scale_pool,
                    li, num_pages, self.delta_m_k[li], self.bias_k[li],
                )
                self._repair_slab_batch_inplace(
                    self.v_q_pool, self.v_min_pool, self.v_scale_pool,
                    li, num_pages, self.delta_m_v[li], self.bias_v[li],
                )
            if use_cuda:
                torch.cuda.synchronize(self.device)
                mem_after = int(torch.cuda.memory_allocated(self.device))
                peak_after = int(torch.cuda.max_memory_allocated(self.device))
            else:
                mem_after = 0
                peak_after = 0
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ptr_ok = self.verify_pointer_invariance()
            return {
                "elapsed_ms": elapsed_ms,
                "pages_repaired": int(num_pages),
                "layers_repaired": len(active_layers),
                "tokens_repaired": int(num_pages * self.config.page_size),
                "pointer_invariance_ok": ptr_ok,
                "cuda_mem_before_bytes": mem_before,
                "cuda_mem_after_bytes": mem_after,
                "cuda_peak_delta_bytes": max(0, peak_after - mem_before) if peak_reset_ok else 0,
                "dynamic_tensor_reallocations": 0 if (ptr_ok and (not peak_reset_ok or peak_after == mem_before)) else 1,
            }

    return StaticNPUTreeKVBufferTorch(config, device)


__all__ = [
    "CACHE_REFORGE_SCHEMA",
    "STATIC_NPU_TREE_KV_SCHEMA",
    "DEFAULT_QUANT_GROUP_SIZE",
    "DEFAULT_KEEP_FCD_THRESHOLD",
    "DEFAULT_AFFINE_FCD_THRESHOLD",
    "DEFAULT_FALLBACK_REMINT_FCD_THRESHOLD",
    "DEFAULT_FALLBACK_REMINT_LAYER_FRAC",
    "DEFAULT_RIDGE_LAMBDA",
    "DEFAULT_LOW_RANK_CAP",
    "ReforgeAction",
    "ThreeBitKVLayerSlab",
    "LoRAModuleDelta",
    "LayerLoRADeltaSpec",
    "LayerDriftBound",
    "ReforgeConfig",
    "ReforgePlan",
    "AffineReforgeOperator",
    "CacheReforgeEngine",
    "StaticNPUConfig",
    "StaticRepairDescriptor",
    "StaticRepairStats",
    "StaticNPUTreeKVBuffer",
    "quantize_3bit_groupwise",
    "dequantize_3bit_groupwise",
    "low_rank_frobenius_norm",
    "low_rank_spectral_norm",
    "compute_fcd_and_rel_l2",
    "build_static_npu_tree_kv_torch",
]
