"""KVHawk v1.2.0: Offline Zero-Runtime-Cost Weight Folding — VFold (KVH-276) & WUSH-KV (KVH-283).

Provides two mathematically invariant, zero-runtime-ALU offline weight-folding transforms
that improve 3-bit KV quantization SNR and reduce KV memory footprint without adding a
single decode-time instruction:

1. `VFoldCompressor` (KVH-276):
   - Cross-layer Canonical Correlation Analysis (CCA) value-space sharing.
   - Fits per-KV-head linear transport `M_h` mapping anchor-layer values `V_a` into
     target-layer values `V_t ~= V_a @ M_h` via ridge-regularized CCA / least-squares.
   - Folds `M_h` offline into target-layer `W_O`:
       `(A_t @ (V_a @ M_h)) @ W_O = (A_t @ V_a) @ (M_h @ W_O)`
     Eliminating target-layer V-cache storage (50% V-cache reduction per folded pair)
     with **0 extra runtime ALU ops**.

2. `WUSHKVConditioner` (KVH-283):
   - Second-order GQA Hessian / whitening channel conditioning + orthogonal Hadamard
     incoherence rotation absorbed **offline** into `(W_Q, W_K, W_V, W_O)` (and biases):
       * Global NoPE layers (`rope_mode="nope"`):
           `T_K = diag(d_K) @ H_D`, `T_Q = diag(1 / d_K) @ H_D` -> `Q_tilde @ K_tilde^T == Q @ K^T`
           `T_V = diag(d_V) @ H_D`, `T_O = H_D^T @ diag(1 / d_V)` -> `(A @ V_tilde) @ W_O_tilde == (A @ V) @ W_O`
       * RoPE layers (`rope_mode="rope"`):
           Pair-coupled Hessian scaling `d_j == d_{j + D/2}` + optional `SO(2)` pair phase
           alignment `R(phi)` commutes exactly with RoPE `R(m * theta)` while flattening
           outlier key channels; Values still receive full `diag(d_V) @ H_D` folding into
           `(W_V, W_O)` because RoPE is never applied to `V`.
   - Flattens outlier channels and Gaussianizes coordinates before 3-bit quantization with
     **0 extra runtime ALU ops**.

STRICT ZERO_TORCH_OK:
    Importing `kvhawk.vfold_wush_offline` imports ZERO `torch`, `triton`, or `transformers`.
    All implementations are pure NumPy + Python stdlib.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

VFOLD_WUSH_SCHEMA = "kvhawk.vfold_wush_offline/v1"


# ---------------------------------------------------------------------------
# Orthogonal Hadamard & Metrics Helpers (Pure NumPy)
# ---------------------------------------------------------------------------


def hadamard_matrix(dim: int, dtype: Any = np.float32) -> np.ndarray:
    """Return the normalized orthogonal Walsh-Hadamard matrix `H_D / sqrt(D)`.

    Args:
        dim: Power-of-two dimension (`D >= 1`).
        dtype: Output NumPy float dtype.

    Returns:
        Orthogonal matrix `R` of shape `(D, D)` satisfying `R @ R.T == I_D`.
    """
    if dim < 1 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a power of 2, got {dim}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    h /= math.sqrt(float(dim))
    return h.astype(dtype, copy=False)


def channel_kurtosis(x: np.ndarray) -> float:
    """Compute mean excess-free kurtosis `E[x^4] / (E[x^2]^2)` across the last axis.

    A standard Gaussian has kurtosis `3.0`; heavy outlier channels push this much higher.
    """
    xf = np.asarray(x, dtype=np.float64)
    flat = xf.reshape(-1, xf.shape[-1])
    centered = flat - flat.mean(axis=0, keepdims=True)
    m2 = np.mean(centered * centered, axis=-1)
    m4 = np.mean((centered * centered) ** 2, axis=-1)
    valid = m2 > 1e-12
    if not np.any(valid):
        return 3.0
    return float(np.mean(m4[valid] / (m2[valid] ** 2)))


def channel_outlier_ratio(x: np.ndarray) -> float:
    """Ratio of max channel RMS to median channel RMS (1.0 = perfectly flat)."""
    xf = np.asarray(x, dtype=np.float64)
    flat = xf.reshape(-1, xf.shape[-1])
    rms = np.sqrt(np.mean(flat * flat, axis=0) + 1e-12)
    med = float(np.median(rms))
    if med <= 1e-12:
        return 1.0
    return float(np.max(rms) / med)


def cosine_and_snr_db(ref: np.ndarray, approx: np.ndarray) -> tuple[float, float]:
    """Return `(cosine_similarity, snr_db)` between `ref` and `approx`."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    a = np.asarray(approx, dtype=np.float64).ravel()
    r_norm = float(np.linalg.norm(r))
    a_norm = float(np.linalg.norm(a))
    cos = float(np.dot(r, a) / max(r_norm * a_norm, 1e-12))
    err_sq = float(np.sum((r - a) ** 2))
    sig_sq = float(np.sum(r * r))
    snr_db = 10.0 * math.log10(max(sig_sq, 1e-12) / max(err_sq, 1e-12))
    return cos, snr_db


def _inv_sqrt_spd(mat: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Return `(mat^{-1/2}, mat^{1/2})` for symmetric positive-definite `mat`."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, eps)
    inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
    pos_sqrt = (eigvecs * np.sqrt(eigvals)[None, :]) @ eigvecs.T
    return inv_sqrt, pos_sqrt


# ---------------------------------------------------------------------------
# 1. VFoldCompressor (KVH-276): Cross-Layer CCA Value Folding into W_O
# ---------------------------------------------------------------------------


@dataclass
class VFoldPairFit:
    """Fitted cross-layer CCA value transport folded offline into `W_O`."""

    anchor_layer: int
    target_layer: int
    num_kv_heads: int
    head_dim: int
    rank: int
    maps: np.ndarray               # [H_kv, D, D] float32: V_t ~= V_a @ M_h
    canonical_corrs: np.ndarray    # [H_kv, D] float32
    mean_cca_corr: float
    recon_cosine: float
    recon_snr_db: float
    v_cache_reduction_ratio: float
    runtime_alu_ops: int = 0

    def summary_dict(self) -> dict[str, Any]:
        return {
            "anchor_layer": int(self.anchor_layer),
            "target_layer": int(self.target_layer),
            "num_kv_heads": int(self.num_kv_heads),
            "head_dim": int(self.head_dim),
            "rank": int(self.rank),
            "mean_cca_corr": round(float(self.mean_cca_corr), 6),
            "recon_cosine": round(float(self.recon_cosine), 6),
            "recon_snr_db": round(float(self.recon_snr_db), 4),
            "v_cache_reduction_ratio": round(float(self.v_cache_reduction_ratio), 4),
            "runtime_alu_ops": int(self.runtime_alu_ops),
        }


class VFoldCompressor:
    """KVH-276: Cross-layer CCA Value-Space Sharing folded offline into `W_O`.

    For an anchor layer `a` and target layer `t`, fits a per-KV-head linear map
    `M_h in R^{D x D}` via ridge-regularized CCA such that `V_{t,h} ~= V_{a,h} @ M_h`.
    Because attention output is linear in `V`:
        `(A_{t,q} @ (V_{a,h} @ M_h)) @ W_{O,q} == (A_{t,q} @ V_{a,h}) @ (M_h @ W_{O,q})`
    `M_h` is absorbed offline into `W_{O,t}`, eliminating `V_t` storage with 0 decode ALU ops.
    """

    def __init__(self, ridge: float = 1e-4, rank: int | None = None):
        if ridge < 0.0:
            raise ValueError(f"ridge must be >= 0, got {ridge}")
        self.ridge = float(ridge)
        self.rank = rank

    @staticmethod
    def _normalize_v_shape(v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float64)
        if arr.ndim == 2:
            # [N, D] -> [N, 1, D]
            return arr[:, None, :]
        if arr.ndim == 3:
            # [N, H_kv, D]
            return arr
        if arr.ndim == 4:
            # [B, H_kv, S, D] -> [B*S, H_kv, D]
            b, h, s, d = arr.shape
            return np.transpose(arr, (0, 2, 1, 3)).reshape(b * s, h, d)
        raise ValueError(f"Unsupported V tensor shape {arr.shape}; expected 2D, 3D [N,H,D], or 4D [B,H,S,D]")

    def fit_pair(
        self,
        v_anchor: np.ndarray,
        v_target: np.ndarray,
        *,
        anchor_layer: int = 0,
        target_layer: int = 1,
        rank: int | None = None,
        ridge: float | None = None,
    ) -> VFoldPairFit:
        """Fit per-KV-head CCA transport `M_h` from `v_anchor` to `v_target`."""
        va = self._normalize_v_shape(v_anchor)
        vt = self._normalize_v_shape(v_target)
        if va.shape != vt.shape:
            raise ValueError(f"Shape mismatch: v_anchor={va.shape} vs v_target={vt.shape}")

        n_tok, h_kv, d = va.shape
        eff_ridge = self.ridge if ridge is None else float(ridge)
        eff_rank = d if (rank is None and self.rank is None) else int(rank if rank is not None else self.rank)
        eff_rank = max(1, min(d, eff_rank))

        maps = np.zeros((h_kv, d, d), dtype=np.float32)
        corrs = np.zeros((h_kv, d), dtype=np.float32)
        recon_all = np.zeros_like(vt)

        eye_d = np.eye(d, dtype=np.float64)
        inv_n = 1.0 / max(n_tok, 1)

        for h in range(h_kv):
            xa = va[:, h, :]
            xt = vt[:, h, :]
            # Scale ridge relative to trace/D so conditioning is scale-invariant
            scale_a = float(np.mean(np.sum(xa * xa, axis=-1)) / max(d, 1))
            scale_t = float(np.mean(np.sum(xt * xt, axis=-1)) / max(d, 1))
            reg_a = max(eff_ridge * max(scale_a, 1e-6), 1e-8)
            reg_t = max(eff_ridge * max(scale_t, 1e-6), 1e-8)

            s_aa = (xa.T @ xa) * inv_n + reg_a * eye_d
            s_tt = (xt.T @ xt) * inv_n + reg_t * eye_d
            s_at = (xa.T @ xt) * inv_n

            inv_sqrt_a, _ = _inv_sqrt_spd(s_aa, eps=1e-10)
            inv_sqrt_t, pos_sqrt_t = _inv_sqrt_spd(s_tt, eps=1e-10)

            cca_mat = inv_sqrt_a @ s_at @ inv_sqrt_t
            u, s_vals, vh = np.linalg.svd(cca_mat, full_matrices=False)
            s_clipped = np.clip(s_vals, 0.0, 1.0)
            corrs[h] = s_clipped.astype(np.float32)

            if eff_rank >= d:
                # Exact ridge-regularized CCA == ridge LS: s_aa^{-1} @ s_at
                m_h = np.linalg.solve(s_aa, s_at)
            else:
                # Rank-r CCA transport: s_aa^{-1/2} U_r diag(rho_r) V_r^T s_tt^{1/2}
                m_h = (inv_sqrt_a @ u[:, :eff_rank]) * s_vals[:eff_rank][None, :] @ (vh[:eff_rank, :] @ pos_sqrt_t)

            maps[h] = m_h.astype(np.float32)
            recon_all[:, h, :] = xa @ m_h

        cos, snr_db = cosine_and_snr_db(vt, recon_all)
        return VFoldPairFit(
            anchor_layer=int(anchor_layer),
            target_layer=int(target_layer),
            num_kv_heads=int(h_kv),
            head_dim=int(d),
            rank=int(eff_rank),
            maps=maps,
            canonical_corrs=corrs,
            mean_cca_corr=float(np.mean(corrs)),
            recon_cosine=float(cos),
            recon_snr_db=float(snr_db),
            v_cache_reduction_ratio=0.5,  # 1 V cache shared across 2 layers
            runtime_alu_ops=0,
        )

    @staticmethod
    def fold_into_wo(
        w_o: np.ndarray,
        maps: np.ndarray,
        *,
        num_q_heads: int,
        w_o_layout: Literal["out_in", "in_out"] = "out_in",
    ) -> np.ndarray:
        """Fold per-KV-head transport `maps [H_kv, D, D]` offline into `W_O`.

        Args:
            w_o: Output projection weight matrix:
                - `w_o_layout="out_in"` (PyTorch `nn.Linear`): shape `[d_model, H_q * D]`, computes `x @ W_O.T`.
                - `w_o_layout="in_out"`: shape `[H_q * D, d_model]`, computes `x @ W_O`.
            maps: Per-KV-head transport `[H_kv, D, D]` where `V_t ~= V_a @ M_h`.
            num_q_heads: Number of query heads `H_q` (must be divisible by `H_kv`).
            w_o_layout: `"out_in"` or `"in_out"`.

        Returns:
            Folded `W_O` with identical shape and dtype (0 runtime ALU overhead).
        """
        w = np.asarray(w_o)
        orig_dtype = w.dtype
        wf = w.astype(np.float64, copy=True)
        m = np.asarray(maps, dtype=np.float64)
        if m.ndim != 3 or m.shape[1] != m.shape[2]:
            raise ValueError(f"maps must have shape [H_kv, D, D], got {m.shape}")
        h_kv, d, _ = m.shape
        if num_q_heads % h_kv != 0:
            raise ValueError(f"num_q_heads={num_q_heads} must be divisible by H_kv={h_kv}")
        n_rep = num_q_heads // h_kv
        expected_inner = num_q_heads * d

        if w_o_layout == "out_in":
            if wf.ndim != 2 or wf.shape[1] != expected_inner:
                raise ValueError(f"Expected W_O shape [d_model, {expected_inner}], got {wf.shape}")
            out = np.empty_like(wf)
            for q in range(num_q_heads):
                h = q // n_rep
                c0, c1 = q * d, (q + 1) * d
                # (A @ V_a @ M_h) @ W_{O,q}^T == (A @ V_a) @ (W_{O,q} @ M_h^T)^T
                out[:, c0:c1] = wf[:, c0:c1] @ m[h].T
            return out.astype(orig_dtype, copy=False)
        elif w_o_layout == "in_out":
            if wf.ndim != 2 or wf.shape[0] != expected_inner:
                raise ValueError(f"Expected W_O shape [{expected_inner}, d_model], got {wf.shape}")
            out = np.empty_like(wf)
            for q in range(num_q_heads):
                h = q // n_rep
                r0, r1 = q * d, (q + 1) * d
                # (A @ V_a @ M_h) @ W_{O,q} == (A @ V_a) @ (M_h @ W_{O,q})
                out[r0:r1, :] = m[h] @ wf[r0:r1, :]
            return out.astype(orig_dtype, copy=False)
        else:
            raise ValueError(f"Unsupported w_o_layout={w_o_layout!r}")

    def select_adjacent_pairs(
        self,
        layer_values: dict[int, np.ndarray],
        *,
        min_cosine: float = 0.75,
        max_pairs: int | None = None,
        skip_first_layer: bool = True,
        skip_last_layer: bool = True,
    ) -> list[VFoldPairFit]:
        """Greedily select highest-cosine non-overlapping adjacent `(anchor, target)` pairs."""
        layers = sorted(layer_values.keys())
        if len(layers) < 2:
            return []
        candidates: list[VFoldPairFit] = []
        min_l = layers[1] if (skip_first_layer and len(layers) > 2) else layers[0]
        max_l = layers[-2] if (skip_last_layer and len(layers) > 2) else layers[-1]

        for i in range(len(layers) - 1):
            la, lt = layers[i], layers[i + 1]
            if la < min_l or lt > max_l:
                continue
            fit = self.fit_pair(layer_values[la], layer_values[lt], anchor_layer=la, target_layer=lt)
            if fit.recon_cosine >= min_cosine:
                candidates.append(fit)

        # Greedy non-overlapping selection by highest reconstruction cosine
        candidates.sort(key=lambda f: f.recon_cosine, reverse=True)
        selected: list[VFoldPairFit] = []
        used_layers: set[int] = set()
        for fit in candidates:
            if fit.anchor_layer in used_layers or fit.target_layer in used_layers:
                continue
            selected.append(fit)
            used_layers.add(fit.anchor_layer)
            used_layers.add(fit.target_layer)
            if max_pairs is not None and len(selected) >= max_pairs:
                break
        selected.sort(key=lambda f: f.anchor_layer)
        return selected


# ---------------------------------------------------------------------------
# 2. WUSHKVConditioner (KVH-283): Second-Order GQA Hessian / Whitening Offline Fold
# ---------------------------------------------------------------------------


@dataclass
class WUSHLayerFit:
    """Offline WUSH-KV conditioning transforms folded into `(W_Q, W_K, W_V, W_O)`."""

    head_dim: int
    num_kv_heads: int
    num_q_heads: int
    rope_mode: Literal["nope", "rope"]
    use_hadamard: bool
    k_scales: np.ndarray         # [H_kv, D] float32
    k_transform: np.ndarray      # [H_kv, D, D] float32: K_tilde = K @ T_K
    q_transform: np.ndarray      # [H_kv, D, D] float32: Q_tilde = Q @ T_Q, T_Q @ T_K^T == I
    v_scales: np.ndarray         # [H_kv, D] float32
    v_transform: np.ndarray      # [H_kv, D, D] float32: V_tilde = V @ T_V
    o_transform: np.ndarray      # [H_kv, D, D] float32: W_O_tilde = T_O @ W_O, T_V @ T_O == I
    k_kurtosis_before: float
    k_kurtosis_after: float
    v_kurtosis_before: float
    v_kurtosis_after: float
    k_outlier_ratio_before: float
    k_outlier_ratio_after: float
    v_outlier_ratio_before: float
    v_outlier_ratio_after: float
    runtime_alu_ops: int = 0

    def summary_dict(self) -> dict[str, Any]:
        return {
            "head_dim": int(self.head_dim),
            "num_kv_heads": int(self.num_kv_heads),
            "num_q_heads": int(self.num_q_heads),
            "rope_mode": self.rope_mode,
            "use_hadamard": bool(self.use_hadamard),
            "k_kurtosis_before": round(float(self.k_kurtosis_before), 4),
            "k_kurtosis_after": round(float(self.k_kurtosis_after), 4),
            "v_kurtosis_before": round(float(self.v_kurtosis_before), 4),
            "v_kurtosis_after": round(float(self.v_kurtosis_after), 4),
            "k_outlier_ratio_before": round(float(self.k_outlier_ratio_before), 4),
            "k_outlier_ratio_after": round(float(self.k_outlier_ratio_after), 4),
            "v_outlier_ratio_before": round(float(self.v_outlier_ratio_before), 4),
            "v_outlier_ratio_after": round(float(self.v_outlier_ratio_after), 4),
            "runtime_alu_ops": int(self.runtime_alu_ops),
        }


class WUSHKVConditioner:
    """KVH-283: Second-order GQA Hessian / Whitening Conditioning folded offline into weights.

    Absorbs channel-outlier flattening (`diag(d)`) and orthogonal Hadamard incoherence
    rotation (`H_D`) directly into `(W_Q, W_K, W_V, W_O)` (and projection biases) offline,
    guaranteeing:
      - Exact attention-logit preservation: `Q_tilde @ K_tilde^T == Q @ K^T`
        (and `RoPE(Q_tilde) @ RoPE(K_tilde)^T == RoPE(Q) @ RoPE(K)^T` in `rope_mode="rope"`).
      - Exact attention-output preservation: `(A @ V_tilde) @ W_O_tilde == (A @ V) @ W_O`.
      - **Zero runtime rotation / conditioning ALU ops**.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.5,
        use_hadamard: bool = True,
        eps: float = 1e-5,
        scale_clip: tuple[float, float] = (0.1, 10.0),
    ):
        self.alpha = float(alpha)
        self.use_hadamard = bool(use_hadamard)
        self.eps = float(eps)
        self.scale_clip = (float(scale_clip[0]), float(scale_clip[1]))

    @staticmethod
    def _to_nhd(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 2:
            return arr[:, None, :]
        if arr.ndim == 3:
            return arr
        if arr.ndim == 4:
            b, h, s, d = arr.shape
            return np.transpose(arr, (0, 2, 1, 3)).reshape(b * s, h, d)
        raise ValueError(f"Unsupported tensor shape {arr.shape}")

    @staticmethod
    def _fit_rope_so2_rotation(k_head: np.ndarray, d_vec: np.ndarray) -> np.ndarray:
        """Fit RoPE-commuting block-2x2 SO(2) rotation equalizing pair `(j, j + D/2)` energies.

        For each pair `(a, b) = (k_j * d_j, k_{j+D/2} * d_j)`, rotating by `phi_j`:
          `a' = cos(phi) a - sin(phi) b`, `b' = sin(phi) a + cos(phi) b`
        equalizes `E[a'^2] == E[b'^2]` when `tan(2 * phi) = (E[b^2] - E[a^2]) / (2 * E[a*b])`
        (or `phi = pi/4` when `E[a*b] ~= 0`). Because 2D rotations commute with RoPE `R(m*theta)`,
        this transform folds offline into `(W_Q, W_K)` with exact RoPE invariance.
        """
        d = k_head.shape[-1]
        half = d // 2
        ks = k_head * d_vec[None, :]
        a = ks[:, :half]
        b = ks[:, half:]
        ea = np.mean(a * a, axis=0)
        eb = np.mean(b * b, axis=0)
        eab = np.mean(a * b, axis=0)
        # Choose phi so E[a'^2] - E[b'^2] = (ea - eb) cos(2phi) - 2 eab sin(2phi) = 0
        # => tan(2phi) = (ea - eb) / (2 eab) -> 2phi = atan2(ea - eb, 2 eab)
        two_phi = np.arctan2(ea - eb, 2.0 * eab + 1e-12)
        phi = 0.5 * two_phi
        c = np.cos(phi)
        s = np.sin(phi)
        rot = np.zeros((d, d), dtype=np.float64)
        for j in range(half):
            rot[j, j] = c[j]
            rot[j, j + half] = s[j]
            rot[j + half, j] = -s[j]
            rot[j + half, j + half] = c[j]
        return rot

    def fit_layer(
        self,
        q_calib: np.ndarray,
        k_calib: np.ndarray,
        v_calib: np.ndarray,
        *,
        rope_mode: Literal["nope", "rope"] = "nope",
        alpha: float | None = None,
        use_hadamard: bool | None = None,
    ) -> WUSHLayerFit:
        """Fit per-KV-head offline conditioning transforms from calibration `(Q, K, V)`."""
        if rope_mode not in ("nope", "rope"):
            raise ValueError(f"rope_mode must be 'nope' or 'rope', got {rope_mode!r}")

        q = self._to_nhd(q_calib)
        k = self._to_nhd(k_calib)
        v = self._to_nhd(v_calib)
        if k.shape != v.shape:
            raise ValueError(f"K and V shapes must match: {k.shape} vs {v.shape}")
        if q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2]:
            raise ValueError(f"Q shape {q.shape} incompatible with K shape {k.shape}")

        _, h_q, d = q.shape
        _, h_kv, _ = k.shape
        if h_q % h_kv != 0:
            raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
        n_rep = h_q // h_kv

        eff_alpha = self.alpha if alpha is None else float(alpha)
        eff_had = self.use_hadamard if use_hadamard is None else bool(use_hadamard)
        lo, hi = self.scale_clip

        h_mat = hadamard_matrix(d, dtype=np.float64) if eff_had else np.eye(d, dtype=np.float64)

        k_scales = np.ones((h_kv, d), dtype=np.float32)
        v_scales = np.ones((h_kv, d), dtype=np.float32)
        k_tf = np.zeros((h_kv, d, d), dtype=np.float32)
        q_tf = np.zeros((h_kv, d, d), dtype=np.float32)
        v_tf = np.zeros((h_kv, d, d), dtype=np.float32)
        o_tf = np.zeros((h_kv, d, d), dtype=np.float32)

        k_after = np.empty_like(k)
        v_after = np.empty_like(v)

        for h in range(h_kv):
            kh = k[:, h, :]  # [N, D]
            vh = v[:, h, :]  # [N, D]
            qh_group = q[:, h * n_rep : (h + 1) * n_rep, :]  # [N, n_rep, D]

            # GQA Hessian diagonal: query energy across all query heads sharing KV head h
            w_q_rms = np.sqrt(np.mean(qh_group * qh_group, axis=(0, 1)) + self.eps)
            s_k_rms = np.sqrt(np.mean(kh * kh, axis=0) + self.eps)
            s_v_rms = np.sqrt(np.mean(vh * vh, axis=0) + self.eps)

            if rope_mode == "nope":
                raw_dk = (w_q_rms / s_k_rms) ** eff_alpha
                # Normalize geometric mean to 1.0 to preserve global attention logit scale
                raw_dk = raw_dk / math.exp(float(np.mean(np.log(np.maximum(raw_dk, 1e-12)))))
                dk = np.clip(raw_dk, lo, hi)
                # T_K = diag(dk) @ H_D, T_Q = diag(1/dk) @ H_D  =>  T_Q @ T_K^T == I
                tk = dk[:, None] * h_mat
                tq = (1.0 / dk)[:, None] * h_mat
            else:
                # Exact RoPE-commuting pair-coupled scaling + SO(2) pair phase alignment
                half = d // 2
                pair_s = np.sqrt(0.5 * (s_k_rms[:half] ** 2 + s_k_rms[half:] ** 2) + self.eps)
                pair_w = np.sqrt(0.5 * (w_q_rms[:half] ** 2 + w_q_rms[half:] ** 2) + self.eps)
                pair_dk = (pair_w / pair_s) ** eff_alpha
                pair_dk = pair_dk / math.exp(float(np.mean(np.log(np.maximum(pair_dk, 1e-12)))))
                pair_dk = np.clip(pair_dk, lo, hi)
                dk = np.concatenate([pair_dk, pair_dk], axis=0)
                rot_so2 = self._fit_rope_so2_rotation(kh, dk)
                # T_K = diag(dk) @ R_phi, T_Q = diag(1/dk) @ R_phi => commutes with RoPE & T_Q @ T_K^T == I
                tk = dk[:, None] * rot_so2
                tq = (1.0 / dk)[:, None] * rot_so2

            # Values NEVER have RoPE -> always apply full whitening + Hadamard folding into (W_V, W_O)
            geo_v = math.exp(float(np.mean(np.log(np.maximum(s_v_rms, 1e-12)))))
            dv = np.clip((geo_v / s_v_rms) ** eff_alpha, lo, hi)
            tv = dv[:, None] * h_mat
            # T_O = H_D^T @ diag(1/dv)  =>  T_V @ T_O == I
            to = h_mat.T * (1.0 / dv)[None, :]

            k_scales[h] = dk.astype(np.float32)
            v_scales[h] = dv.astype(np.float32)
            k_tf[h] = tk.astype(np.float32)
            q_tf[h] = tq.astype(np.float32)
            v_tf[h] = tv.astype(np.float32)
            o_tf[h] = to.astype(np.float32)

            k_after[:, h, :] = kh @ tk
            v_after[:, h, :] = vh @ tv

        return WUSHLayerFit(
            head_dim=int(d),
            num_kv_heads=int(h_kv),
            num_q_heads=int(h_q),
            rope_mode=rope_mode,
            use_hadamard=eff_had,
            k_scales=k_scales,
            k_transform=k_tf,
            q_transform=q_tf,
            v_scales=v_scales,
            v_transform=v_tf,
            o_transform=o_tf,
            k_kurtosis_before=channel_kurtosis(k),
            k_kurtosis_after=channel_kurtosis(k_after),
            v_kurtosis_before=channel_kurtosis(v),
            v_kurtosis_after=channel_kurtosis(v_after),
            k_outlier_ratio_before=channel_outlier_ratio(k),
            k_outlier_ratio_after=channel_outlier_ratio(k_after),
            v_outlier_ratio_before=channel_outlier_ratio(v),
            v_outlier_ratio_after=channel_outlier_ratio(v_after),
            runtime_alu_ops=0,
        )

    @staticmethod
    def fold_weights(
        w_q: np.ndarray,
        w_k: np.ndarray,
        w_v: np.ndarray,
        w_o: np.ndarray,
        fit: WUSHLayerFit,
        *,
        b_q: np.ndarray | None = None,
        b_k: np.ndarray | None = None,
        b_v: np.ndarray | None = None,
        layout: Literal["out_in", "in_out"] = "out_in",
    ) -> dict[str, np.ndarray | None]:
        """Absorb `WUSHLayerFit` offline into `(W_Q, W_K, W_V, W_O)` and optional biases.

        For `layout="out_in"` (PyTorch `nn.Linear`, computing `x @ W.T + b`):
          - `W_Q_folded[q*D:(q+1)*D, :] = T_Q[h].T @ W_Q[q*D:(q+1)*D, :]`
          - `W_K_folded[h*D:(h+1)*D, :] = T_K[h].T @ W_K[h*D:(h+1)*D, :]`
          - `W_V_folded[h*D:(h+1)*D, :] = T_V[h].T @ W_V[h*D:(h+1)*D, :]`
          - `W_O_folded[:, q*D:(q+1)*D] = W_O[:, q*D:(q+1)*D] @ T_O[h].T`
          - `b_Q_folded[q*D:(q+1)*D]    = b_Q[q*D:(q+1)*D] @ T_Q[h]` (etc.)
        """
        h_q = fit.num_q_heads
        h_kv = fit.num_kv_heads
        d = fit.head_dim
        n_rep = h_q // h_kv

        tq = fit.q_transform.astype(np.float64)
        tk = fit.k_transform.astype(np.float64)
        tv = fit.v_transform.astype(np.float64)
        to = fit.o_transform.astype(np.float64)

        wq_in = np.asarray(w_q)
        wk_in = np.asarray(w_k)
        wv_in = np.asarray(w_v)
        wo_in = np.asarray(w_o)

        wq_f = np.empty_like(wq_in, dtype=np.float64)
        wk_f = np.empty_like(wk_in, dtype=np.float64)
        wv_f = np.empty_like(wv_in, dtype=np.float64)
        wo_f = np.empty_like(wo_in, dtype=np.float64)

        if layout == "out_in":
            for q_idx in range(h_q):
                h = q_idx // n_rep
                s0, s1 = q_idx * d, (q_idx + 1) * d
                wq_f[s0:s1, :] = tq[h].T @ wq_in[s0:s1, :].astype(np.float64)
                wo_f[:, s0:s1] = wo_in[:, s0:s1].astype(np.float64) @ to[h].T
            for h in range(h_kv):
                s0, s1 = h * d, (h + 1) * d
                wk_f[s0:s1, :] = tk[h].T @ wk_in[s0:s1, :].astype(np.float64)
                wv_f[s0:s1, :] = tv[h].T @ wv_in[s0:s1, :].astype(np.float64)
        elif layout == "in_out":
            for q_idx in range(h_q):
                h = q_idx // n_rep
                s0, s1 = q_idx * d, (q_idx + 1) * d
                wq_f[:, s0:s1] = wq_in[:, s0:s1].astype(np.float64) @ tq[h]
                wo_f[s0:s1, :] = to[h] @ wo_in[s0:s1, :].astype(np.float64)
            for h in range(h_kv):
                s0, s1 = h * d, (h + 1) * d
                wk_f[:, s0:s1] = wk_in[:, s0:s1].astype(np.float64) @ tk[h]
                wv_f[:, s0:s1] = wv_in[:, s0:s1].astype(np.float64) @ tv[h]
        else:
            raise ValueError(f"Unsupported layout={layout!r}")

        def _fold_bias(b: np.ndarray | None, t_arr: np.ndarray, n_heads: int, rep: int) -> np.ndarray | None:
            if b is None:
                return None
            bi = np.asarray(b)
            bf = np.empty_like(bi, dtype=np.float64)
            for idx in range(n_heads):
                h = idx // rep
                s0, s1 = idx * d, (idx + 1) * d
                bf[s0:s1] = bi[s0:s1].astype(np.float64) @ t_arr[h]
            return bf.astype(bi.dtype, copy=False)

        return {
            "w_q": wq_f.astype(wq_in.dtype, copy=False),
            "w_k": wk_f.astype(wk_in.dtype, copy=False),
            "w_v": wv_f.astype(wv_in.dtype, copy=False),
            "w_o": wo_f.astype(wo_in.dtype, copy=False),
            "b_q": _fold_bias(b_q, tq, h_q, n_rep),
            "b_k": _fold_bias(b_k, tk, h_kv, 1),
            "b_v": _fold_bias(b_v, tv, h_kv, 1),
        }


def compose_vfold_and_wush_wo(
    w_o: np.ndarray,
    vfold_maps: np.ndarray,
    anchor_wush_fit: WUSHLayerFit,
    *,
    w_o_layout: Literal["out_in", "in_out"] = "out_in",
) -> np.ndarray:
    """Compose `VFold` + `WUSH-KV` offline into target-layer `W_O` (0 runtime ALU ops).

    When anchor layer `a` stores WUSH-conditioned values `V_a_tilde = V_a @ T_{V,a}`,
    target layer `t` reconstructs:
        `V_t ~= V_a @ M_h = (V_a_tilde @ T_{O,a}) @ M_h = V_a_tilde @ (T_{O,a} @ M_h)`.
    Folding `M_composed = T_{O,a} @ M_h` directly into `W_{O,t}` allows target layer `t`
    to attend directly over anchor layer `a`'s 3-bit WUSH-conditioned V cache with ZERO
    extra runtime ALU ops.
    """
    h_kv = anchor_wush_fit.num_kv_heads
    composed = np.empty_like(vfold_maps, dtype=np.float64)
    to_a = anchor_wush_fit.o_transform.astype(np.float64)
    m = np.asarray(vfold_maps, dtype=np.float64)
    for h in range(h_kv):
        composed[h] = to_a[h] @ m[h]
    return VFoldCompressor.fold_into_wo(
        w_o,
        composed.astype(np.float32),
        num_q_heads=anchor_wush_fit.num_q_heads,
        w_o_layout=w_o_layout,
    )


__all__ = [
    "VFOLD_WUSH_SCHEMA",
    "VFoldCompressor",
    "VFoldPairFit",
    "WUSHKVConditioner",
    "WUSHLayerFit",
    "channel_kurtosis",
    "channel_outlier_ratio",
    "compose_vfold_and_wush_wo",
    "cosine_and_snr_db",
    "hadamard_matrix",
]
