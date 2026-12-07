"""KVHawk v2.2.0 "Plato's Light" — Canonical Spine Builder (Joint SVD / MAXVAR GCCA)
and Transfer-Guided Depth-Window Layer Pairing (1-Hop Logit KL).

Strictly `ZERO_TORCH_OK` (pure NumPy).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Mapping, Sequence

import numpy as np

from .spec import CANONICAL_HEAD_DIM, CANONICAL_NUM_HEADS

SpineMethod = Literal["maxvar_gcca", "joint_svd"]


@dataclass
class AnchorStats:
    """Centering mean and Frobenius scale for an anchor model in a Global Band."""

    model_id: str
    mean: np.ndarray  # (D_m,)
    sigma: float
    native_shape_tail: tuple[int, ...]


@dataclass
class CanonicalSpineBand:
    """Extracted canonical orthogonal latent spine for one Global Band."""

    band_idx: int
    canonical_latents: np.ndarray  # (N, H_c, D_c) with orthonormal flattened columns (G^T G = I_r)
    singular_values: np.ndarray
    explained_variance_ratio: float
    method: SpineMethod
    anchor_stats: dict[str, AnchorStats] = field(default_factory=dict)
    num_heads: int = CANONICAL_NUM_HEADS
    head_dim: int = CANONICAL_HEAD_DIM
    effective_rank: int = 0

    @property
    def canonical_flat(self) -> np.ndarray:
        n = self.canonical_latents.shape[0]
        return self.canonical_latents.reshape(n, self.num_heads * self.head_dim)


class CanonicalSpineBuilder:
    """Builds the canonical `H_c=4 x D_c=128` (512-dim) orthogonal spine per Global Band.

    For each anchor model $m$:
      1. Center: $\\bar{Z}_b^{(m)} = Z_b^{(m)} - \\mu_b^{(m)}$
      2. Frobenius scale normalize: $\\tilde{Z}_b^{(m)} = \\bar{Z}_b^{(m)} / \\sigma_b^{(m)}$,
         where $\\sigma_b^{(m)} = \\|\\bar{Z}_b^{(m)}\\|_F / \\sqrt{N}$
      3. Run joint thin SVD or MAXVAR Generalized CCA across anchors to extract the
         top `canonical_dim = H_c * D_c` (512) orthogonal directions.
    """

    def __init__(
        self,
        num_heads: int = CANONICAL_NUM_HEADS,
        head_dim: int = CANONICAL_HEAD_DIM,
        method: SpineMethod = "maxvar_gcca",
        gcca_reg: float = 1e-4,
    ) -> None:
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.canonical_dim = self.num_heads * self.head_dim
        self.method = method
        self.gcca_reg = float(gcca_reg)

    @staticmethod
    def _center_and_normalize(
        z: np.ndarray,
        eps: float = 1e-8,
    ) -> tuple[np.ndarray, np.ndarray, float, tuple[int, ...]]:
        arr = np.asarray(z, dtype=np.float64)
        if arr.ndim < 2:
            raise ValueError(f"Anchor tensor must have ndim >= 2 (N, ...), got shape {arr.shape}")
        n = arr.shape[0]
        tail = arr.shape[1:]
        flat = arr.reshape(n, -1)
        mean = np.mean(flat, axis=0)
        centered = flat - mean[None, :]
        sigma = float(np.linalg.norm(centered, ord="fro") / np.sqrt(max(n, 1)))
        sigma = max(sigma, eps)
        normed = centered / sigma
        return normed, mean, sigma, tail

    def fit_band(
        self,
        anchor_tensors: Mapping[str, np.ndarray],
        band_idx: int = 0,
    ) -> CanonicalSpineBand:
        """Extract top `H_c * D_c` orthogonal directions across anchor models for one band."""
        if not anchor_tensors:
            raise ValueError("anchor_tensors must contain at least one anchor model")

        n_samples: int | None = None
        anchor_stats: dict[str, AnchorStats] = {}
        blocks: list[np.ndarray] = []

        for model_id, tensor in anchor_tensors.items():
            normed, mean, sigma, tail = self._center_and_normalize(tensor)
            if n_samples is None:
                n_samples = normed.shape[0]
            elif normed.shape[0] != n_samples:
                raise ValueError(
                    f"Anchor {model_id!r} has N={normed.shape[0]} slots, expected {n_samples}"
                )
            anchor_stats[model_id] = AnchorStats(
                model_id=model_id,
                mean=mean.astype(np.float32),
                sigma=sigma,
                native_shape_tail=tail,
            )

            if self.method == "maxvar_gcca":
                # Regularized whitening per anchor: W_m = U_m diag(s / sqrt(s^2 + reg))
                u_m, s_m, _ = np.linalg.svd(normed, full_matrices=False)
                weights = s_m / np.sqrt(s_m * s_m + self.gcca_reg)
                blocks.append(u_m * weights[None, :])
            elif self.method == "joint_svd":
                blocks.append(normed)
            else:
                raise ValueError(f"Unsupported spine method: {self.method!r}")

        assert n_samples is not None
        stacked = np.concatenate(blocks, axis=1)  # (N, sum D_eff)
        u_joint, s_joint, _ = np.linalg.svd(stacked, full_matrices=False)

        target_dim = self.canonical_dim
        eff_rank = min(target_dim, u_joint.shape[1])
        top_u = u_joint[:, :eff_rank]
        top_s = s_joint[:eff_rank]

        total_energy = float(np.sum(s_joint * s_joint)) + 1e-12
        explained_ratio = float(np.sum(top_s * top_s) / total_energy)

        # Scale orthonormal basis by sqrt(N) so per-dimension variance is O(1) while G^T G = N I,
        # OR store strict orthonormal columns G^T G = I (if eff_rank < target_dim, zero-pad).
        # We store unit-variance scaled latents? Wait: keeping strict unit-column G_raw or
        # unit-variance G = sqrt(N) * top_u? Storing G_unit = top_u * sqrt(N) has cov = I_r,
        # which keeps Procrustes and ridge conditioning independent of N.
        # Let's check: top_u^T top_u = I_r; (top_u * sqrt(N))^T (top_u * sqrt(N)) / N = I_r.
        canonical_flat = np.zeros((n_samples, target_dim), dtype=np.float32)
        canonical_flat[:, :eff_rank] = (top_u * np.sqrt(float(n_samples))).astype(np.float32)

        canonical_latents = canonical_flat.reshape(n_samples, self.num_heads, self.head_dim)
        return CanonicalSpineBand(
            band_idx=int(band_idx),
            canonical_latents=canonical_latents,
            singular_values=top_s.astype(np.float32),
            explained_variance_ratio=explained_ratio,
            method=self.method,
            anchor_stats=anchor_stats,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            effective_rank=eff_rank,
        )


# ---------------------------------------------------------------------------
# Transfer-Guided Depth-Window Layer Pairing (Minimal 1-Hop Logit KL)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerPairingResult:
    """Result of transfer-guided depth-window pairing by minimal 1-hop logit KL."""

    band_idx: int
    depth_tau: float
    candidate_window: tuple[int, ...]
    best_layer: int
    best_kl: float
    kl_by_layer: dict[int, float]


def _log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x_max = np.max(x, axis=axis, keepdims=True)
    shifted = x - x_max
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def compute_logit_kl(ref_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    """Mean forward KL divergence $D_{\\mathrm{KL}}(p_{\\mathrm{ref}} \\| p_{\\mathrm{cand}})$."""
    log_p = _log_softmax(ref_logits, axis=-1)
    log_q = _log_softmax(cand_logits, axis=-1)
    p = np.exp(log_p)
    kl_per_pos = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.maximum(np.mean(kl_per_pos), 0.0))


def build_depth_window(
    candidate_layers: Sequence[int],
    num_total_layers: int,
    depth_tau: float,
    window_k: int = 3,
) -> tuple[int, ...]:
    """Select the $k \\in \\{2, 3\\}$ nearest candidate layers around normalized depth $\\tau_b$."""
    if not candidate_layers:
        raise ValueError("candidate_layers must be non-empty")
    if num_total_layers <= 0:
        raise ValueError(f"num_total_layers must be positive, got {num_total_layers}")
    if not (0.0 <= depth_tau <= 1.0):
        raise ValueError(f"depth_tau must be in [0, 1], got {depth_tau}")
    k = max(1, min(int(window_k), len(candidate_layers)))
    denom = max(num_total_layers - 1, 1)
    ranked = sorted(
        candidate_layers,
        key=lambda lyr: (abs((lyr / denom) - depth_tau), lyr),
    )
    return tuple(sorted(ranked[:k]))


def select_transfer_layer_pairing(
    *,
    band_idx: int,
    depth_tau: float,
    candidate_layers: Sequence[int],
    num_total_layers: int,
    ref_logits: np.ndarray,
    candidate_logits: Mapping[int, np.ndarray] | None = None,
    evaluator_fn: Callable[[int], np.ndarray] | None = None,
    window_k: int = 3,
) -> LayerPairingResult:
    """Transfer-guided depth-window pairing ($\\mathcal{S}_b$, $k = 2..3$) by minimal 1-hop logit KL.

    Never uses naive CKA; evaluates exact forward KL $D_{\\mathrm{KL}}(p_{\\mathrm{ref}} \\| p_{\\ell})$
    across the $k$-layer depth window around $\\tau_b$ and picks the argmin.
    """
    if candidate_logits is None and evaluator_fn is None:
        raise ValueError("Provide either candidate_logits or evaluator_fn")

    window = build_depth_window(
        candidate_layers=candidate_layers,
        num_total_layers=num_total_layers,
        depth_tau=depth_tau,
        window_k=window_k,
    )

    kl_by_layer: dict[int, float] = {}
    for lyr in window:
        if candidate_logits is not None and lyr in candidate_logits:
            logits = candidate_logits[lyr]
        elif evaluator_fn is not None:
            logits = evaluator_fn(lyr)
        else:
            raise KeyError(f"Missing logits for candidate layer {lyr}")
        kl_by_layer[lyr] = compute_logit_kl(ref_logits, logits)

    best_layer = min(kl_by_layer, key=lambda lyr: (kl_by_layer[lyr], lyr))
    return LayerPairingResult(
        band_idx=int(band_idx),
        depth_tau=float(depth_tau),
        candidate_window=window,
        best_layer=best_layer,
        best_kl=kl_by_layer[best_layer],
        kl_by_layer=kl_by_layer,
    )
