"""KVHawk v2.2.0 "Plato's Light" — Lightweight `< 15 MB` FP16 `.kvkey` Spoke Fitter.

Implements Stage B per-model spoke fitting (strictly `ZERO_TORCH_OK`, pure NumPy):
  - Write Head (E_m): Semi-orthogonal Procrustes `R_in = U V^T` from centered,
    RoPE-inverted native KV heads into canonical Global Band `b`.
  - Read Head (D_m): Deterministic Head-Local fan-in `h_c = a(h_t)` (NEVER all-head
    fan-in) + Attn-Repair sensitivity-weighted ridge with Effective Sample Size (ESS)
    floor + Nullspace Mean-Clamping (`P_perp` explicitly clamped to `mu_tgt`).
  - Optional `< 0.2 MB` cross-tokenizer sub-token micro-offset `Delta_{r_i}`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .spec import (
    BandSpokeWeights,
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    KVKeyAdapterPackage,
    RopeMode,
)

MAX_KVKEY_BYTES = 15 * 1024 * 1024  # 15 MB hard ceiling
MAX_SUBTOKEN_OFFSET_BYTES = 200_000  # < 0.2 MB hard ceiling


@dataclass(frozen=True)
class SpokeFitConfig:
    """Hyperparameters for Stage B `.kvkey` spoke fitting."""

    ridge_lambda: float = 1e-2
    ess_floor_fraction: float = 0.25
    nullspace_sv_tol: float = 1e-3
    fit_subtoken_micro_offset: bool = False
    max_subtoken_positions: int = 6
    max_subtoken_offset_bytes: int = MAX_SUBTOKEN_OFFSET_BYTES
    max_package_bytes: int = MAX_KVKEY_BYTES


@dataclass
class ReadHeadFitResult:
    """Float32 diagnostic & active-subspace result from fitting one Head-Local Read Head."""

    weights_f32: np.ndarray  # (H_m, D_c, D_m)
    mu_tgt_f32: np.ndarray  # (H_m, D_m)
    head_assignment: tuple[int, ...]
    ess: float
    ess_fraction: float
    active_ranks: tuple[int, ...]
    nullspace_projectors: list[np.ndarray]  # per-head (D_m, D_m) P_perp


def deterministic_head_assignment(
    native_num_heads: int,
    canonical_num_heads: int = CANONICAL_NUM_HEADS,
) -> tuple[int, ...]:
    """Deterministic Head-Local fan-in mapping `h_c = a(h_t)` (NEVER all-head fan-in).

    Maps each target head `h_t in [0, H_m)` to exactly ONE canonical head `h_c in [0, H_c)`.
    """
    if native_num_heads <= 0 or canonical_num_heads <= 0:
        raise ValueError(
            f"Head counts must be positive, got H_m={native_num_heads}, H_c={canonical_num_heads}"
        )
    return tuple(int((h_t * canonical_num_heads) // native_num_heads) for h_t in range(native_num_heads))


def compute_ess(weights: np.ndarray) -> float:
    """Kish's Effective Sample Size: ESS(w) = (sum w)^2 / sum(w^2)."""
    w = np.asarray(weights, dtype=np.float64)
    denom = float(np.sum(w * w))
    if denom <= 0.0:
        return 0.0
    num = float(np.sum(w))
    return (num * num) / denom


def compute_ess_clamped_weights(
    raw_weights: np.ndarray | None,
    n_samples: int,
    ess_floor_fraction: float = 0.25,
    eps: float = 1e-12,
) -> tuple[np.ndarray, float]:
    """Clamp Attn-Repair sensitivity weights so `ESS >= ess_floor_fraction * N`.

    Prevents attention-sink tokens (with extreme sensitivity spikes) from monopolizing
    the weighted ridge regression while preserving relative rank order via power tempering
    `w_i^alpha` (binary search over `alpha in [0, 1]`).
    """
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if not (0.0 < ess_floor_fraction <= 1.0):
        raise ValueError(f"ess_floor_fraction must be in (0, 1], got {ess_floor_fraction}")

    if raw_weights is None:
        w = np.ones(n_samples, dtype=np.float64)
        return w, float(n_samples)

    w = np.asarray(raw_weights, dtype=np.float64).reshape(-1)
    if w.shape[0] != n_samples:
        raise ValueError(f"raw_weights length ({w.shape[0]}) != n_samples ({n_samples})")
    if np.any(w < 0.0):
        raise ValueError("raw_weights must be nonnegative")

    w_sum = float(np.sum(w))
    if w_sum <= eps:
        ones = np.ones(n_samples, dtype=np.float64)
        return ones, float(n_samples)

    # Normalize so mean weight is 1.0
    w = w * (float(n_samples) / w_sum)
    target_ess = ess_floor_fraction * float(n_samples)
    cur_ess = compute_ess(w)
    if cur_ess >= target_ess:
        return w, cur_ess

    # Add tiny floor so zero-weight entries remain positive under power tempering
    w_pos = np.maximum(w, eps)
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        cand = np.power(w_pos, mid)
        if compute_ess(cand) >= target_ess:
            lo = mid
        else:
            hi = mid

    w_tempered = np.power(w_pos, lo)
    w_tempered *= float(n_samples) / float(np.sum(w_tempered))
    final_ess = compute_ess(w_tempered)
    return w_tempered, final_ess


def fit_semi_orthogonal_procrustes(
    native_centered_normed: np.ndarray,
    canonical_flat: np.ndarray,
) -> np.ndarray:
    """Fit Write Head `R_in = U V^T` via semi-orthogonal Procrustes.

    Minimizes `||native_centered_normed @ R - canonical_flat||_F` subject to:
      - `R^T R = I_{D_c}` when `D_native >= D_c`
      - `R R^T = I_{D_native}` when `D_native < D_c`
    """
    x = np.asarray(native_centered_normed, dtype=np.float64)
    z = np.asarray(canonical_flat, dtype=np.float64)
    if x.ndim != 2 or z.ndim != 2 or x.shape[0] != z.shape[0]:
        raise ValueError(f"Incompatible shapes for Procrustes: x={x.shape}, z={z.shape}")
    cross = x.T @ z  # (D_native, D_c)
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    r_in = u @ vt
    return r_in.astype(np.float32)


def fit_head_local_read_head(
    canonical_z: np.ndarray,
    native_kv: np.ndarray,
    *,
    head_assignment: Sequence[int] | None = None,
    attn_sensitivity: np.ndarray | None = None,
    ridge_lambda: float = 1e-2,
    ess_floor_fraction: float = 0.25,
    nullspace_sv_tol: float = 1e-3,
) -> ReadHeadFitResult:
    """Fit Head-Local Read Head `D_m` with Attn-Repair ESS floor & Nullspace Mean-Clamping.

    For each target head `h_t`:
      1. Reads ONLY from its single assigned canonical head `h_c = a(h_t)`.
      2. Centers target activations `Y_bar = Y_t - mu_tgt`.
      3. Solves ESS-clamped sensitivity-weighted ridge:
            W_t = (X^T diag(w) X + lambda I)^{-1} X^T diag(w) Y_bar
      4. Nullspace Mean-Clamping: SVD-truncates singular components of `W_t` below
         `nullspace_sv_tol * s_max` so that the orthogonal complement `P_perp` has
         EXACTLY zero ridge-noise leakage and reconstructs `P_perp @ mu_tgt` (never `0`).
    """
    z = np.asarray(canonical_z, dtype=np.float64)
    y = np.asarray(native_kv, dtype=np.float64)
    if z.ndim != 3 or y.ndim != 3:
        raise ValueError(f"Expected 3D (N, H, D) tensors, got z={z.shape}, y={y.shape}")
    if z.shape[0] != y.shape[0]:
        raise ValueError(f"Sample count mismatch: z={z.shape[0]} vs y={y.shape[0]}")

    n, h_c, d_c = z.shape
    _, h_m, d_m = y.shape

    if head_assignment is None:
        assign = deterministic_head_assignment(h_m, h_c)
    else:
        assign = tuple(int(i) for i in head_assignment)
        if len(assign) != h_m:
            raise ValueError(f"head_assignment length ({len(assign)}) != H_m ({h_m})")
        if any(hc < 0 or hc >= h_c for hc in assign):
            raise ValueError(f"head_assignment indices out of range [0, {h_c}): {assign}")

    w_ess, ess_val = compute_ess_clamped_weights(
        attn_sensitivity,
        n_samples=n,
        ess_floor_fraction=ess_floor_fraction,
    )
    sqrt_w = np.sqrt(w_ess)[:, None]

    mu_tgt = np.mean(y, axis=0)  # (H_m, D_m)
    y_centered = y - mu_tgt[None, :, :]

    weights_f32 = np.zeros((h_m, d_c, d_m), dtype=np.float32)
    active_ranks: list[int] = []
    nullspace_projectors: list[np.ndarray] = []

    eye_dc = np.eye(d_c, dtype=np.float64) * float(ridge_lambda)
    eye_dm = np.eye(d_m, dtype=np.float64)

    for h_t in range(h_m):
        h_src = assign[h_t]
        x_h = z[:, h_src, :]  # (N, D_c)
        y_h = y_centered[:, h_t, :]  # (N, D_m)

        xw = x_h * sqrt_w
        yw = y_h * sqrt_w

        gram = xw.T @ xw + eye_dc  # (D_c, D_c)
        rhs = xw.T @ yw  # (D_c, D_m)
        w_raw = np.linalg.solve(gram, rhs)  # (D_c, D_m)

        # Nullspace Mean-Clamping: explicitly zero sub-threshold singular directions in W_t
        u_w, s_w, vt_w = np.linalg.svd(w_raw, full_matrices=False)
        if s_w.size > 0 and s_w[0] > 0.0:
            keep_mask = s_w > (float(nullspace_sv_tol) * float(s_w[0]))
            rank = int(np.sum(keep_mask))
        else:
            rank = 0

        if rank > 0:
            v_par = vt_w[:rank, :]  # (rank, D_m) orthonormal rows
            w_clamped = (u_w[:, :rank] * s_w[:rank][None, :]) @ v_par
            p_perp = eye_dm - (v_par.T @ v_par)
        else:
            w_clamped = np.zeros((d_c, d_m), dtype=np.float64)
            p_perp = eye_dm.copy()

        weights_f32[h_t] = w_clamped.astype(np.float32)
        active_ranks.append(rank)
        nullspace_projectors.append(p_perp.astype(np.float32))

    return ReadHeadFitResult(
        weights_f32=weights_f32,
        mu_tgt_f32=mu_tgt.astype(np.float32),
        head_assignment=assign,
        ess=ess_val,
        ess_fraction=ess_val / float(n),
        active_ranks=tuple(active_ranks),
        nullspace_projectors=nullspace_projectors,
    )


def apply_head_local_read_head(
    canonical_z: np.ndarray,
    read_weights: np.ndarray,
    mu_tgt: np.ndarray,
    head_assignment: Sequence[int],
    subtoken_offsets: np.ndarray | None = None,
    subtoken_positions: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct Pre-RoPE native KV `(N, H_m, D_m)` with Nullspace Mean-Clamping.

    Computes `y_hat[:, h_t, :] = mu_tgt[h_t] + canonical_z[:, a(h_t), :] @ W[h_t]`
    (+ optional cross-tokenizer sub-token micro-offset `Delta_{r_i}`).
    """
    z = np.asarray(canonical_z, dtype=np.float32)
    w = np.asarray(read_weights, dtype=np.float32)
    mu = np.asarray(mu_tgt, dtype=np.float32)
    n = z.shape[0]
    h_m, _, d_m = w.shape
    out = np.empty((n, h_m, d_m), dtype=np.float32)
    for h_t, h_src in enumerate(head_assignment):
        out[:, h_t, :] = mu[h_t][None, :] + (z[:, h_src, :] @ w[h_t])

    if subtoken_offsets is not None and subtoken_positions is not None:
        pos = np.clip(
            np.asarray(subtoken_positions, dtype=np.int64),
            0,
            subtoken_offsets.shape[0] - 1,
        )
        out += np.asarray(subtoken_offsets, dtype=np.float32)[pos]
    return out


class SpokeFitter:
    """Stage B `.kvkey` spoke fitter (`< 15 MB` FP16 per model)."""

    def __init__(self, config: SpokeFitConfig | None = None) -> None:
        self.config = config or SpokeFitConfig()

    def _fit_subtoken_offset(
        self,
        residual: np.ndarray,
        subtoken_positions: np.ndarray,
    ) -> np.ndarray:
        """Fit `< 0.2 MB` FP16 per-relative-subtoken micro-offset `Delta_{r_i}`."""
        r_max = int(self.config.max_subtoken_positions)
        _, h_m, d_m = residual.shape
        pos = np.clip(np.asarray(subtoken_positions, dtype=np.int64), 0, r_max - 1)
        table = np.zeros((r_max, h_m, d_m), dtype=np.float32)
        for r in range(r_max):
            mask = pos == r
            if np.any(mask):
                table[r] = np.mean(residual[mask], axis=0)
        table_fp16 = table.astype(np.float16)
        if table_fp16.nbytes >= self.config.max_subtoken_offset_bytes:
            raise ValueError(
                f"Sub-token micro-offset exceeds 0.2 MB cap: {table_fp16.nbytes} B >= "
                f"{self.config.max_subtoken_offset_bytes} B"
            )
        return table_fp16

    def fit_band(
        self,
        *,
        band_idx: int,
        physical_layer_idx: int,
        canonical_k: np.ndarray,
        canonical_v: np.ndarray,
        native_k: np.ndarray,
        native_v: np.ndarray,
        attn_sensitivity: np.ndarray | None = None,
        head_assignment: Sequence[int] | None = None,
        subtoken_positions: np.ndarray | None = None,
    ) -> tuple[BandSpokeWeights, dict[str, object]]:
        """Fit Write Head (Procrustes) and Read Head (Head-Local + Attn-Repair + Nullspace Clamp)."""
        n = native_k.shape[0]
        k_nat = np.asarray(native_k, dtype=np.float64)
        v_nat = np.asarray(native_v, dtype=np.float64)
        k_can = np.asarray(canonical_k, dtype=np.float64)
        v_can = np.asarray(canonical_v, dtype=np.float64)

        # Center + Frobenius normalize native K/V for Write Head E_m
        mu_k = np.mean(k_nat, axis=0)
        mu_v = np.mean(v_nat, axis=0)
        k_bar_flat = (k_nat - mu_k[None, :, :]).reshape(n, -1)
        v_bar_flat = (v_nat - mu_v[None, :, :]).reshape(n, -1)
        sigma_k = max(float(np.linalg.norm(k_bar_flat, ord="fro") / np.sqrt(max(n, 1))), 1e-8)
        sigma_v = max(float(np.linalg.norm(v_bar_flat, ord="fro") / np.sqrt(max(n, 1))), 1e-8)

        r_in_k = fit_semi_orthogonal_procrustes(k_bar_flat / sigma_k, k_can.reshape(n, -1))
        r_in_v = fit_semi_orthogonal_procrustes(v_bar_flat / sigma_v, v_can.reshape(n, -1))

        # Fit Head-Local Read Head D_m (with Attn-Repair ESS floor + Nullspace Mean-Clamping)
        read_k = fit_head_local_read_head(
            k_can,
            k_nat,
            head_assignment=head_assignment,
            attn_sensitivity=attn_sensitivity,
            ridge_lambda=self.config.ridge_lambda,
            ess_floor_fraction=self.config.ess_floor_fraction,
            nullspace_sv_tol=self.config.nullspace_sv_tol,
        )
        read_v = fit_head_local_read_head(
            v_can,
            v_nat,
            head_assignment=read_k.head_assignment,
            attn_sensitivity=attn_sensitivity,
            ridge_lambda=self.config.ridge_lambda,
            ess_floor_fraction=self.config.ess_floor_fraction,
            nullspace_sv_tol=self.config.nullspace_sv_tol,
        )

        sub_k_fp16: np.ndarray | None = None
        sub_v_fp16: np.ndarray | None = None
        if self.config.fit_subtoken_micro_offset and subtoken_positions is not None:
            k_hat = apply_head_local_read_head(k_can, read_k.weights_f32, read_k.mu_tgt_f32, read_k.head_assignment)
            v_hat = apply_head_local_read_head(v_can, read_v.weights_f32, read_v.mu_tgt_f32, read_v.head_assignment)
            sub_k_fp16 = self._fit_subtoken_offset(k_nat - k_hat, subtoken_positions)
            sub_v_fp16 = self._fit_subtoken_offset(v_nat - v_hat, subtoken_positions)

        band_weights = BandSpokeWeights(
            band_idx=int(band_idx),
            physical_layer_idx=int(physical_layer_idx),
            head_assignment=read_k.head_assignment,
            write_R_k_fp16=r_in_k.astype(np.float16),
            write_R_v_fp16=r_in_v.astype(np.float16),
            read_W_k_fp16=read_k.weights_f32.astype(np.float16),
            read_W_v_fp16=read_v.weights_f32.astype(np.float16),
            mu_k_fp16=read_k.mu_tgt_f32.astype(np.float16),
            mu_v_fp16=read_v.mu_tgt_f32.astype(np.float16),
            sigma_k=sigma_k,
            sigma_v=sigma_v,
            ess_k=read_k.ess,
            ess_v=read_v.ess,
            active_rank_k=read_k.active_ranks,
            active_rank_v=read_v.active_ranks,
            subtoken_offset_k_fp16=sub_k_fp16,
            subtoken_offset_v_fp16=sub_v_fp16,
        )
        diagnostics: dict[str, object] = {
            "write_R_k_f32": r_in_k,
            "write_R_v_f32": r_in_v,
            "read_k": read_k,
            "read_v": read_v,
        }
        return band_weights, diagnostics

    def fit_model_package(
        self,
        *,
        model_id: str,
        tokenizer_id: str,
        rope_mode: RopeMode,
        rope_base: float,
        rope_rotary_dim: int | None,
        global_band_indices: Sequence[int],
        canonical_bands_k: Mapping[int, np.ndarray],
        canonical_bands_v: Mapping[int, np.ndarray],
        native_bands_k: Mapping[int, np.ndarray],
        native_bands_v: Mapping[int, np.ndarray],
        attn_sensitivity_by_band: Mapping[int, np.ndarray] | None = None,
        subtoken_positions: np.ndarray | None = None,
        local_seam_tokens: int = DEFAULT_LOCAL_SEAM_TOKENS,
        spine_id: str = "platos-light-v1",
    ) -> KVKeyAdapterPackage:
        """Fit a complete `< 15 MB` FP16 `.kvkey` package across all Global Bands of model `m`."""
        band_indices = tuple(int(i) for i in global_band_indices)
        if not band_indices:
            raise ValueError("global_band_indices must be non-empty")

        first_k = native_bands_k[0]
        native_num_heads = int(first_k.shape[1])
        native_head_dim = int(first_k.shape[2])

        bands: list[BandSpokeWeights] = []
        for b_idx, phys_layer in enumerate(band_indices):
            sens = None if attn_sensitivity_by_band is None else attn_sensitivity_by_band.get(b_idx)
            bw, _ = self.fit_band(
                band_idx=b_idx,
                physical_layer_idx=phys_layer,
                canonical_k=canonical_bands_k[b_idx],
                canonical_v=canonical_bands_v[b_idx],
                native_k=native_bands_k[b_idx],
                native_v=native_bands_v[b_idx],
                attn_sensitivity=sens,
                subtoken_positions=subtoken_positions,
            )
            bands.append(bw)

        pkg = KVKeyAdapterPackage(
            model_id=model_id,
            tokenizer_id=tokenizer_id,
            rope_mode=rope_mode,
            rope_base=float(rope_base),
            rope_rotary_dim=rope_rotary_dim,
            global_band_indices=band_indices,
            native_num_heads=native_num_heads,
            native_head_dim=native_head_dim,
            bands=bands,
            local_seam_tokens=int(local_seam_tokens),
            canonical_num_heads=CANONICAL_NUM_HEADS,
            canonical_head_dim=CANONICAL_HEAD_DIM,
            spine_id=spine_id,
        )
        if pkg.total_bytes() >= self.config.max_package_bytes:
            raise ValueError(
                f".kvkey package size ({pkg.total_megabytes():.2f} MB) exceeds "
                f"{self.config.max_package_bytes / (1024 * 1024):.2f} MB ceiling"
            )
        return pkg

    @staticmethod
    def write_band_to_canonical(
        band: BandSpokeWeights,
        native_k: np.ndarray,
        native_v: np.ndarray,
        canonical_num_heads: int = CANONICAL_NUM_HEADS,
        canonical_head_dim: int = CANONICAL_HEAD_DIM,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project Pre-RoPE native `(N, H_m, D_m)` K/V into canonical `(N, H_c, D_c)`."""
        n = native_k.shape[0]
        k_bar = (np.asarray(native_k, dtype=np.float32) - band.mu_k_fp16.astype(np.float32)[None, :, :])
        v_bar = (np.asarray(native_v, dtype=np.float32) - band.mu_v_fp16.astype(np.float32)[None, :, :])
        k_can = (k_bar.reshape(n, -1) / band.sigma_k) @ band.write_R_k_fp16.astype(np.float32)
        v_can = (v_bar.reshape(n, -1) / band.sigma_v) @ band.write_R_v_fp16.astype(np.float32)
        return (
            k_can.reshape(n, canonical_num_heads, canonical_head_dim),
            v_can.reshape(n, canonical_num_heads, canonical_head_dim),
        )

    @staticmethod
    def read_band_from_canonical(
        band: BandSpokeWeights,
        canonical_k: np.ndarray,
        canonical_v: np.ndarray,
        subtoken_positions: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reconstruct Pre-RoPE native `(N, H_m, D_m)` K/V from canonical `(N, H_c, D_c)`."""
        k_hat = apply_head_local_read_head(
            canonical_k,
            band.read_W_k_fp16.astype(np.float32),
            band.mu_k_fp16.astype(np.float32),
            band.head_assignment,
            subtoken_offsets=band.subtoken_offset_k_fp16,
            subtoken_positions=subtoken_positions,
        )
        v_hat = apply_head_local_read_head(
            canonical_v,
            band.read_W_v_fp16.astype(np.float32),
            band.mu_v_fp16.astype(np.float32),
            band.head_assignment,
            subtoken_offsets=band.subtoken_offset_v_fp16,
            subtoken_positions=subtoken_positions,
        )
        return k_hat, v_hat
