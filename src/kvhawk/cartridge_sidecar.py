"""Cartridge-Bundled Retrieval Expert Sidecar (`< 1 MiB` inside `.kvimage`, Zero-PyTorch CPU Default).

Implements KVHawk v0.4.2 Cartridge Retrieval Expert Sidecar invariants:
  1. Zero Base LLM Drift: query-side adaptation & read-only `L-8` probing (`0.0` logit drift,
     `0` base-weight updates, `O(1)` mount & unlearn).
  2. Zero Adapter Composition: NEVER sums or composes query adapters across mounted cartridges;
     `MultiCartridgeArbiter.fan_out_queries` executes `N` independent parallel micro-projections
     with per-cartridge background z-score normalization and live `.kvlayer` tombstone filtering.
  3. Hard OOD Safety: residual energy cap (`||alpha * B (A q0)||_2 <= 0.35 * ||q0||_2`) plus
     exact spherical-cap cosine floor (`cos(q_c, q_0) >= 0.94` for EVERY arbitrary OOD input),
     pure-NumPy InfoNCE trainer with residual + exact `O(d * r^2)` orthogonality regularization,
     and build-time OOD negative calibration gate (`delta_mu_ood <= +0.02`, else identity fallback).
  4. Deterministic Multi-Cartridge `L-8` Probe Arbitration:
       - Rule 4: Hop budget (`H_max = 3`) & zero-new-block (`delta_blocks == 0`) monotonic termination.
       - Rule 1: Joint escalation / unanimous abstain (`min_c(p_esc_c) >= tau_esc_all` AND
                 `p_esc_g >= tau_esc_g` AND NOT `kvlayer_exact_symbol_hit`).
       - Rule 2: Global early stop with specialist hop veto (`p_suff_g >= tau_suff_g` AND
                 `max_c(p_hop_c) < tau_hop_veto`).
       - Rule 3: Targeted top-`m` dispatch ranked by `p_hop_c * (1 - p_esc_c) + 0.15 * kvlayer_hit`
                 with strict deterministic 5-level tie-breaking.
  5. Strict `< 1.0 MiB` (`<= 1,048,576` B) serialized payload cap, per-file SHA-256 tamper detection,
     strict `tenant_salt` isolation (`HijackKV`, arXiv:2607.19957) via `TenantIsolationError`, and
     graceful fallback on embedder or LLM hidden-size/model/layer mismatches.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .bandit_router import KVLayerBanditRouter
from .hop_probe import ReadOnlyHopProbe, _stable_sigmoid
from .kv_context_api import TenantIsolationError

SIDECAR_SCHEMA: str = "kvhawk.cartridge_sidecar/v1"
SIDECAR_DIRNAME: str = "sidecar_v1"
MAX_SIDECAR_BYTES: int = 1 * 1024 * 1024  # 1,048,576 bytes (strict 1.0 MiB ceiling)
MAX_ALIAS_DECOMPRESSED_BYTES: int = 16 * 1024 * 1024  # 16 MiB zip-bomb guard on load()
DEFAULT_MAX_RESIDUAL_RATIO: float = 0.35
DEFAULT_MIN_COSINE: float = 0.94
DEFAULT_MAX_OOD_DELTA_MU: float = 0.02
DEFAULT_SCORE_STD_FLOOR: float = 1e-4


# ---------------------------------------------------------------------------
# 1. Tenant Isolation & Calibration Helpers
# ---------------------------------------------------------------------------
def compute_sidecar_tenant_tag(tenant_salt: str | None) -> str | None:
    """Compute non-reversible tenant tag `SHA256("tenant:" || tenant_salt)[:16]` (HijackKV)."""
    if tenant_salt is None:
        return None
    if not isinstance(tenant_salt, str) or len(tenant_salt) == 0:
        raise ValueError("tenant_salt must be None or a non-empty string")
    return hashlib.sha256(b"tenant:" + tenant_salt.encode("utf-8")).hexdigest()[:16]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _normalize_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize 2D float32 array without mutating input; zero vectors stay zero (no NaN)."""
    x32 = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x32, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    out = np.where(norms > 1e-12, x32 / safe_norms, 0.0).astype(np.float32, copy=False)
    return out, norms.astype(np.float32, copy=False)


def _scalar_sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _validate_temperatures(
    temperatures: Sequence[float],
    *,
    name: str = "temperatures",
) -> tuple[float, float, float]:
    """Validate per-head probe temperatures as 3 positive finite floats."""
    if not isinstance(temperatures, (tuple, list, np.ndarray)) or len(temperatures) != 3:
        raise ValueError(f"{name} must have length 3, got {temperatures!r}")
    t0, t1, t2 = float(temperatures[0]), float(temperatures[1]), float(temperatures[2])
    if (
        not (math.isfinite(t0) and math.isfinite(t1) and math.isfinite(t2))
        or t0 <= 0.0
        or t1 <= 0.0
        or t2 <= 0.0
    ):
        raise ValueError(f"{name} must be 3 positive finite floats, got {temperatures!r}")
    return (t0, t1, t2)


def freeze_probe_weights(probe: ReadOnlyHopProbe) -> ReadOnlyHopProbe:
    """Mark all parameter arrays on `probe` strictly read-only (`flags.writeable = False`).

    Enforces physical immutability in NumPy and enables the mathematically sound stacked
    BLAS `sgemv` fast path in `MultiCartridgeArbiter.arbitrate(...)`.
    """
    probe.w1.setflags(write=False)
    probe.b1.setflags(write=False)
    probe.feat_mean.setflags(write=False)
    probe.feat_inv_std.setflags(write=False)
    if probe.w2 is not None:
        probe.w2.setflags(write=False)
    if probe.b2 is not None:
        probe.b2.setflags(write=False)
    return probe


def predict_probe_proba_calibrated(
    probe: ReadOnlyHopProbe,
    hidden_states: np.ndarray,
    *,
    temperatures: Sequence[float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Evaluate `ReadOnlyHopProbe` with per-head temperature scaling without mutating `hidden_states`."""
    t0, t1, t2 = _validate_temperatures(temperatures, name="temperatures")

    logits = probe.predict_logits(hidden_states)
    if logits.ndim == 1:
        return np.array(
            (
                _scalar_sigmoid(float(logits[0]) / t0),
                _scalar_sigmoid(float(logits[1]) / t1),
                _scalar_sigmoid(float(logits[2]) / t2),
            ),
            dtype=np.float32,
        )
    temps = np.array((t0, t1, t2), dtype=np.float64)
    if t0 == 1.0 and t1 == 1.0 and t2 == 1.0:
        return _stable_sigmoid(logits).astype(np.float32)
    scaled = np.asarray(logits, dtype=np.float64) / temps
    return _stable_sigmoid(scaled).astype(np.float32)


def calibrate_probe_temperatures(
    probe: ReadOnlyHopProbe,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    *,
    t_min: float = 0.25,
    t_max: float = 5.0,
) -> tuple[float, float, float]:
    """Pure-NumPy per-head temperature scaling minimizing validation BCE/NLL."""
    logits = np.asarray(probe.predict_logits(X_val), dtype=np.float64)
    y = np.asarray(Y_val, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != 3:
        raise ValueError(f"Expected 2D logits (N, 3), got {logits.shape}")
    if y.shape != logits.shape:
        raise ValueError(f"Y_val shape mismatch: got {y.shape}, expected {logits.shape}")
    if logits.shape[0] == 0:
        return (1.0, 1.0, 1.0)

    lo_t = max(0.05, float(t_min))
    hi_t = max(lo_t + 0.05, float(t_max))
    temps: list[float] = []
    for head in range(3):
        z = logits[:, head]
        yh = y[:, head]

        def _nll(temp: float) -> float:
            s = z / temp
            bce = np.maximum(s, 0.0) - s * yh + np.log1p(np.exp(-np.abs(s)))
            return float(np.mean(bce))

        # Coarse log-spaced grid + golden-section refinement (deterministic, zero deps)
        grid = np.geomspace(lo_t, hi_t, 41)
        losses = [_nll(float(t)) for t in grid]
        best_idx = int(np.argmin(losses))
        a = float(grid[max(0, best_idx - 1)])
        b = float(grid[min(len(grid) - 1, best_idx + 1)])
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        for _ in range(28):
            c = b - phi * (b - a)
            d = a + phi * (b - a)
            if _nll(c) < _nll(d):
                b = d
            else:
                a = c
        best_t = 0.5 * (a + b)
        temps.append(round(float(best_t), 6))
    return (temps[0], temps[1], temps[2])


# ---------------------------------------------------------------------------
# 2. Private Residual Low-Rank Query Adapter (`query_adapter.npz`)
# ---------------------------------------------------------------------------
class CartridgeQueryAdapter:
    """Private per-cartridge residual low-rank query adapter.

    Parameterization:
        `q_c = normalize(q_0 + alpha_c * B_c (A_c q_0))`

    Hard guarantees:
      - Initialized to exact identity (`alpha_c = 0.0`).
      - Residual norm clamped to `||r||_2 <= max_residual_ratio * ||q_0||_2` (default `0.35`).
      - Spherical-cap cosine floor guarantees `cos(q_c, q_0) >= min_cosine` (default `0.94`)
        for EVERY arbitrary input vector (including adversarial OOD vectors).
      - Strict `embedder_id` + `embedder_weight_sha256[:16]` binding: mismatched embedders
        cleanly bypass the adapter and return unit-normalized `q_0`.
      - Read-only: NEVER mutates caller query arrays.
    """

    def __init__(
        self,
        dim: int,
        *,
        rank: int = 32,
        alpha: float = 0.0,
        max_residual_ratio: float = DEFAULT_MAX_RESIDUAL_RATIO,
        min_cosine: float | None = None,
        embedder_id: str = "",
        embedder_weight_sha256: str = "",
        score_mean: float = 0.0,
        score_std: float = 1.0,
        seed: int = 42,
    ) -> None:
        d = int(dim)
        r = int(rank)
        if d <= 0:
            raise ValueError(f"dim must be > 0, got {d}")
        if r <= 0 or r > d:
            raise ValueError(f"rank must be in [1, {d}], got {r}")
        max_r = float(max_residual_ratio)
        if not (0.0 < max_r < 1.0):
            raise ValueError(f"max_residual_ratio must be in (0, 1), got {max_r}")
        if min_cosine is None:
            # Default 0.94 floor when max_residual_ratio <= 0.35; otherwise theoretical floor
            min_cos = DEFAULT_MIN_COSINE if max_r <= DEFAULT_MAX_RESIDUAL_RATIO + 1e-9 else math.sqrt(max(0.0, 1.0 - max_r * max_r))
        else:
            min_cos = float(min_cosine)
        if not (0.0 <= min_cos < 1.0):
            raise ValueError(f"min_cosine must be in [0, 1), got {min_cos}")

        self.dim = d
        self.rank = r
        self.max_residual_ratio = max_r
        self.min_cosine = min_cos
        self.alpha = float(np.clip(float(alpha), 0.0, self.max_residual_ratio))
        self.embedder_id = str(embedder_id)
        self.embedder_weight_sha256 = str(embedder_weight_sha256)
        self.score_mean = float(score_mean)
        self.score_std = float(max(float(score_std), DEFAULT_SCORE_STD_FLOOR))
        self.ood_delta_mu: float | None = None
        self.ood_gate_passed: bool = True

        rng = np.random.default_rng(int(seed))
        self.A = (rng.standard_normal((r, d)) * (1.0 / math.sqrt(float(d)))).astype(np.float32)
        self.B = np.zeros((d, r), dtype=np.float32)

    @property
    def embedder_sha_prefix(self) -> str:
        return self.embedder_weight_sha256[:16]

    @property
    def is_identity(self) -> bool:
        return self.alpha <= 0.0 or not np.any(self.B)

    @property
    def fp16_parameter_bytes(self) -> int:
        return int((self.A.size + self.B.size) * 2)

    def reset_to_identity(self) -> None:
        self.alpha = 0.0
        self.B.fill(0.0)

    def is_embedder_compatible(
        self,
        *,
        embedder_id: str | None = None,
        embedder_weight_sha256: str | None = None,
    ) -> bool:
        """Check strict embedder_id + embedder_weight_sha256[:16] binding."""
        if self.embedder_id and embedder_id is not None:
            if str(embedder_id) != self.embedder_id:
                return False
        if self.embedder_sha_prefix and embedder_weight_sha256 is not None:
            if str(embedder_weight_sha256)[:16] != self.embedder_sha_prefix:
                return False
        return True

    def _apply_clamped_residual(self, q0_hat: np.ndarray, res: np.ndarray) -> np.ndarray:
        """Apply hard residual norm cap and spherical-cap cosine floor without mutating `q0_hat`."""
        # 1. Hard L2 residual energy cap: ||r||_2 <= max_residual_ratio * ||q0_hat||_2
        res_norm = np.linalg.norm(res, axis=-1, keepdims=True)
        norm_scale = np.minimum(1.0, self.max_residual_ratio / np.maximum(res_norm, 1e-12))
        res_c = res * norm_scale

        # 2. Candidate projection
        q_unnorm = q0_hat + res_c
        q_c, _ = _normalize_rows(q_unnorm)

        # 3. Exact spherical-cap cosine floor: guarantee cos(q_c, q_0) >= min_cosine for EVERY vector
        if self.min_cosine > 0.0:
            cos_val = np.sum(q_c * q0_hat, axis=-1, keepdims=True)
            violated = cos_val < self.min_cosine
            if np.any(violated):
                r_par = np.sum(res_c * q0_hat, axis=-1, keepdims=True)
                r_perp = res_c - r_par * q0_hat
                r_perp_norm = np.linalg.norm(r_perp, axis=-1, keepdims=True)
                sin_max = math.sqrt(max(0.0, 1.0 - self.min_cosine * self.min_cosine))
                denom = np.maximum(self.min_cosine * r_perp_norm - sin_max * r_par, 1e-12)
                # Tiny safety factor (1 - 1e-5) keeps float32 cosine strictly >= min_cosine
                gamma = np.clip((sin_max / denom) * (1.0 - 1e-5), 0.0, 1.0)
                res_c = np.where(violated, res_c * gamma, res_c)
                q_c, _ = _normalize_rows(q0_hat + res_c)

        # Zero input vectors stay zero
        q0_is_zero = np.linalg.norm(q0_hat, axis=-1, keepdims=True) <= 1e-12
        if np.any(q0_is_zero):
            q_c = np.where(q0_is_zero, 0.0, q_c).astype(np.float32, copy=False)
        return q_c.astype(np.float32, copy=False)

    def _project_1d_unit_with_cos(self, q0_hat: np.ndarray) -> tuple[np.ndarray, float, bool]:
        """Fast 1D BLAS gemv projection returning `(q_c, cos(q_c, q0_hat), adapter_applied)` for unit float32 `q0_hat`."""
        if self.alpha <= 0.0:
            return q0_hat.copy(), 1.0, False

        # C-contiguous 1D gemv: scale rank-r vector z (r floats) BEFORE B @ z (d floats)
        z = self.A @ q0_hat
        z *= self.alpha
        res = self.B @ z

        # 1. Hard L2 residual energy cap: ||r||_2 <= max_residual_ratio
        res_n2 = float(np.dot(res, res))
        if res_n2 <= 1e-24:
            return q0_hat.copy(), 1.0, False
        max_r = self.max_residual_ratio
        if res_n2 > max_r * max_r:
            res *= max_r / math.sqrt(res_n2)

        # 2. Candidate unit projection
        q_unnorm = q0_hat + res
        u_n2 = float(np.dot(q_unnorm, q_unnorm))
        if u_n2 <= 1e-24:
            return np.zeros((self.dim,), dtype=np.float32), 0.0, True
        q_c = q_unnorm * (1.0 / math.sqrt(u_n2))
        cos_val = float(np.dot(q_c, q0_hat))

        # 3. Exact spherical-cap cosine floor: cos(q_c, q_0) >= min_cosine for EVERY input
        if self.min_cosine > 0.0 and cos_val < self.min_cosine:
            r_par = float(np.dot(res, q0_hat))
            r_perp = res - (r_par * q0_hat)
            r_perp_norm = math.sqrt(max(0.0, float(np.dot(r_perp, r_perp))))
            sin_max = math.sqrt(max(0.0, 1.0 - self.min_cosine * self.min_cosine))
            denom = max(self.min_cosine * r_perp_norm - sin_max * r_par, 1e-12)
            gamma = min(1.0, max(0.0, (sin_max / denom) * (1.0 - 1e-5)))
            res *= gamma
            q_unnorm = q0_hat + res
            u_norm = math.sqrt(max(1e-24, float(np.dot(q_unnorm, q_unnorm))))
            q_c = q_unnorm * (1.0 / u_norm)
            cos_val = float(np.dot(q_c, q0_hat))
        if q_c.dtype != np.float32:
            q_c = q_c.astype(np.float32, copy=False)
        return q_c, cos_val, True

    def _project_1d_unit(self, q0_hat: np.ndarray) -> np.ndarray:
        """Fast 1D BLAS gemv projection for an already unit-normalized 1D float32 query vector."""
        if float(np.dot(q0_hat, q0_hat)) <= 1e-24:
            return np.zeros((self.dim,), dtype=np.float32)
        q_c, _, _ = self._project_1d_unit_with_cos(q0_hat)
        return q_c

    def project(
        self,
        q0: np.ndarray,
        *,
        embedder_id: str | None = None,
        embedder_weight_sha256: str | None = None,
    ) -> np.ndarray:
        """Project 1D `(d,)` or 2D `(B, d)` query vector(s) into this cartridge's key manifold.

        Read-only: NEVER mutates `q0`. Gracefully returns unit-normalized `q0` on embedder mismatch
        or identity adapter (`alpha == 0`).
        """
        arr = np.asarray(q0, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError("q0 contains non-finite values (NaN or Inf)")
        if arr.ndim == 1:
            if arr.shape[0] != self.dim:
                raise ValueError(f"Expected query dim={self.dim}, got {arr.shape[0]}")
            n2 = float(np.dot(arr, arr))
            if n2 <= 1e-24:
                return np.zeros((self.dim,), dtype=np.float32)
            q0_hat = arr * (1.0 / math.sqrt(n2))
            if not self.is_embedder_compatible(
                embedder_id=embedder_id,
                embedder_weight_sha256=embedder_weight_sha256,
            ):
                return q0_hat.astype(np.float32, copy=False)
            return self._project_1d_unit(q0_hat)

        if arr.ndim == 2:
            if arr.shape[1] != self.dim:
                raise ValueError(f"Expected query dim={self.dim}, got {arr.shape[1]}")
            q0_hat_2d, _ = _normalize_rows(arr)
            if not self.is_embedder_compatible(
                embedder_id=embedder_id,
                embedder_weight_sha256=embedder_weight_sha256,
            ) or self.alpha <= 0.0:
                return q0_hat_2d.copy()
            z = q0_hat_2d @ self.A.T
            res = (self.alpha * (z @ self.B.T)).astype(np.float32, copy=False)
            return self._apply_clamped_residual(q0_hat_2d, res)

        raise ValueError(f"q0 must be 1D or 2D, got shape {arr.shape}")

    def normalize_score(self, raw_score: float | np.ndarray) -> float | np.ndarray:
        """Cross-cartridge z-score normalization: `(s - mu_c) / max(sigma_c, 1e-4)`."""
        denom = max(float(self.score_std), DEFAULT_SCORE_STD_FLOOR)
        if isinstance(raw_score, np.ndarray):
            return ((raw_score.astype(np.float64) - self.score_mean) / denom).astype(np.float32)
        return float((float(raw_score) - self.score_mean) / denom)

    def orthogonality_penalty(self) -> float:
        """Exact `||(I + alpha B A)^T (I + alpha B A) - I||_F^2` computed in `O(d * r^2)`."""
        if self.alpha <= 0.0:
            return 0.0
        a64 = self.A.astype(np.float64, copy=False)
        b64 = self.B.astype(np.float64, copy=False)
        r = self.rank
        alpha = float(self.alpha)
        g_bb = b64.T @ b64  # (r, r)
        g_aa = a64 @ a64.T  # (r, r)
        g_ab = a64 @ b64    # (r, r)

        # E = U S U^T where U = [B, A^T] (d x 2r), K = U^T U, S = [[0, aI], [aI, a^2 G_bb]]
        s_mat = np.zeros((2 * r, 2 * r), dtype=np.float64)
        eye_r = np.eye(r, dtype=np.float64)
        s_mat[:r, r:] = alpha * eye_r
        s_mat[r:, :r] = alpha * eye_r
        s_mat[r:, r:] = (alpha * alpha) * g_bb

        k_mat = np.zeros((2 * r, 2 * r), dtype=np.float64)
        k_mat[:r, :r] = g_bb
        k_mat[:r, r:] = g_ab.T
        k_mat[r:, :r] = g_ab
        k_mat[r:, r:] = g_aa

        sk = s_mat @ k_mat
        return float(max(0.0, np.trace(sk @ sk)))

    def _orth_loss_and_grads(self) -> tuple[float, np.ndarray, np.ndarray, float]:
        """Exact `O(d * r^2)` value and gradients of `||(I + alpha B A)^T (I + alpha B A) - I||_F^2`."""
        alpha = float(self.alpha)
        if alpha <= 0.0:
            return 0.0, np.zeros_like(self.A), np.zeros_like(self.B), 0.0
        a64 = self.A.astype(np.float64, copy=False)
        b64 = self.B.astype(np.float64, copy=False)
        r = self.rank
        g_bb = b64.T @ b64  # (r, r)
        g_aa = a64 @ a64.T  # (r, r)
        g_ab = a64 @ b64    # (r, r)

        # Loss via tr((S K)^2)
        s_mat = np.zeros((2 * r, 2 * r), dtype=np.float64)
        eye_r = np.eye(r, dtype=np.float64)
        s_mat[:r, r:] = alpha * eye_r
        s_mat[r:, :r] = alpha * eye_r
        s_mat[r:, r:] = (alpha * alpha) * g_bb

        k_mat = np.zeros((2 * r, 2 * r), dtype=np.float64)
        k_mat[:r, :r] = g_bb
        k_mat[:r, r:] = g_ab.T
        k_mat[r:, :r] = g_ab
        k_mat[r:, r:] = g_aa
        sk = s_mat @ k_mat
        loss = float(max(0.0, np.trace(sk @ sk)))

        # E X = alpha * B (A X) + alpha * A^T (B^T X) + alpha^2 * A^T (G_bb (A X))
        # G_M = 4 (I + alpha B A) E
        # dL/dB = alpha G_M A^T = 4 alpha (I + alpha B A) (E A^T)
        ea_t = (
            alpha * (b64 @ g_aa)
            + alpha * (a64.T @ g_ab.T)
            + (alpha * alpha) * (a64.T @ (g_bb @ g_aa))
        )  # (d, r)
        grad_b = 4.0 * alpha * (ea_t + alpha * (b64 @ (a64 @ ea_t)))  # (d, r)

        # dL/dA = alpha B^T G_M = 4 alpha (B^T + alpha G_bb A) E
        # Let Y = E^T (B + alpha A^T G_bb) = E (B + alpha A^T G_bb) since E is symmetric
        v_mat = b64 + alpha * (a64.T @ g_bb)  # (d, r)
        av = a64 @ v_mat                      # (r, r)
        bv = b64.T @ v_mat                    # (r, r)
        ev = (
            alpha * (b64 @ av)
            + alpha * (a64.T @ bv)
            + (alpha * alpha) * (a64.T @ (g_bb @ av))
        )  # (d, r)
        grad_a = 4.0 * alpha * ev.T  # (r, d)

        # dL/dalpha = tr(B^T G_M A^T) = (1 / alpha) * sum(B * grad_b)
        grad_alpha = float(np.sum(b64 * grad_b) / alpha)
        return loss, grad_a.astype(np.float32), grad_b.astype(np.float32), grad_alpha

    def calibrate_background_scores(
        self,
        queries: np.ndarray,
        corpus_keys: np.ndarray,
        *,
        max_pairs: int = 4096,
        seed: int = 42,
    ) -> tuple[float, float]:
        """Fit background cosine statistics `(mu_c, sigma_c)` for cross-cartridge z-score merge."""
        q_arr = np.asarray(queries, dtype=np.float32)
        k_arr = np.asarray(corpus_keys, dtype=np.float32)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        if k_arr.ndim == 1:
            k_arr = k_arr[None, :]
        if q_arr.shape[0] == 0 or k_arr.shape[0] == 0:
            self.score_mean = 0.0
            self.score_std = 1.0
            return self.score_mean, self.score_std

        q_proj = self.project(q_arr)
        k_hat, _ = _normalize_rows(k_arr)
        n_q, n_k = q_proj.shape[0], k_hat.shape[0]
        if n_q * n_k <= max_pairs:
            scores = (q_proj @ k_hat.T).reshape(-1).astype(np.float64)
        else:
            rng = np.random.default_rng(int(seed))
            qi = rng.integers(0, n_q, size=int(max_pairs))
            ki = rng.integers(0, n_k, size=int(max_pairs))
            scores = np.sum(q_proj[qi] * k_hat[ki], axis=-1, dtype=np.float64)

        self.score_mean = float(np.mean(scores))
        self.score_std = float(max(float(np.std(scores)), DEFAULT_SCORE_STD_FLOOR))
        return self.score_mean, self.score_std

    def evaluate_ood_drift(
        self,
        ood_queries: np.ndarray,
        ood_keys: np.ndarray,
    ) -> dict[str, float]:
        """Measure OOD false-positive score inflation (`delta_mu_ood`) and cosine preservation."""
        q_hat, _ = _normalize_rows(np.asarray(ood_queries, dtype=np.float32))
        k_hat, _ = _normalize_rows(np.asarray(ood_keys, dtype=np.float32))
        if q_hat.ndim == 1:
            q_hat = q_hat[None, :]
        if k_hat.ndim == 1:
            k_hat = k_hat[None, :]
        if q_hat.shape[0] == 0 or k_hat.shape[0] == 0:
            return {
                "mu_ood_raw": 0.0,
                "mu_ood_adapted": 0.0,
                "delta_mu_ood": 0.0,
                "min_cos_to_q0": 1.0,
                "mean_cos_to_q0": 1.0,
            }
        q_c = self.project(q_hat)
        raw_scores = q_hat @ k_hat.T
        adapted_scores = q_c @ k_hat.T
        mu_raw = float(np.mean(raw_scores, dtype=np.float64))
        mu_adapted = float(np.mean(adapted_scores, dtype=np.float64))
        cos_q0 = np.sum(q_c * q_hat, axis=-1, dtype=np.float64)
        return {
            "mu_ood_raw": mu_raw,
            "mu_ood_adapted": mu_adapted,
            "delta_mu_ood": mu_adapted - mu_raw,
            "min_cos_to_q0": float(np.min(cos_q0)),
            "mean_cos_to_q0": float(np.mean(cos_q0)),
        }

    def fit_infonce(
        self,
        queries: np.ndarray,
        pos_keys: np.ndarray,
        *,
        neg_keys: np.ndarray | None = None,
        ood_queries: np.ndarray | None = None,
        ood_keys: np.ndarray | None = None,
        temperature: float = 0.07,
        lambda_res: float = 0.30,
        lambda_orth: float = 0.05,
        max_ood_delta_mu: float = DEFAULT_MAX_OOD_DELTA_MU,
        epochs: int = 80,
        lr: float = 5e-3,
        weight_decay: float = 0.10,
        batch_size: int = 64,
        seed: int = 42,
        calibrate_background: bool = True,
        init_alpha: float | None = None,
    ) -> dict[str, Any]:
        """Pure-NumPy InfoNCE trainer with residual energy, orthogonality penalty, and OOD gate.

        Objective:
            L = L_InfoNCE(q_c, k^+, {k^-}; tau)
                + lambda_res * E[||q_c - q_0||_2^2]
                + lambda_orth * ||(I + alpha B A)^T (I + alpha B A) - I||_F^2

        Build-time OOD gate:
            If `ood_queries` and `ood_keys` are provided and `delta_mu_ood > max_ood_delta_mu`,
            rejects the trained adapter and falls back to exact identity (`alpha = 0, B = 0`).
        """
        q_raw = np.asarray(queries, dtype=np.float32)
        k_raw = np.asarray(pos_keys, dtype=np.float32)
        if not np.all(np.isfinite(q_raw)) or not np.all(np.isfinite(k_raw)):
            raise ValueError("queries and pos_keys must contain finite values")
        q_all, _ = _normalize_rows(q_raw)
        k_all, _ = _normalize_rows(k_raw)
        if q_all.ndim != 2 or q_all.shape[1] != self.dim:
            raise ValueError(f"queries must have shape (N, {self.dim}), got {q_all.shape}")
        if k_all.shape != q_all.shape:
            raise ValueError(f"pos_keys must match queries shape {q_all.shape}, got {k_all.shape}")
        n = int(q_all.shape[0])
        if n < 1:
            raise ValueError("fit_infonce requires at least 1 query-key pair")
        if n < 2 and neg_keys is None:
            raise ValueError("fit_infonce requires at least 2 query-key pairs (or explicit neg_keys)")
        tau = float(temperature)
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"temperature must be positive finite, got {tau}")
        lam_res = float(lambda_res)
        lam_orth = float(lambda_orth)
        if not (math.isfinite(lam_res) and math.isfinite(lam_orth)) or lam_res < 0.0 or lam_orth < 0.0:
            raise ValueError("lambda_res and lambda_orth must be finite and >= 0")

        extra_neg_2d: np.ndarray | None = None
        extra_neg_3d: np.ndarray | None = None
        if neg_keys is not None:
            nk = np.asarray(neg_keys, dtype=np.float32)
            if not np.all(np.isfinite(nk)):
                raise ValueError("neg_keys contains non-finite values")
            if nk.ndim == 2 and nk.shape[1] == self.dim and nk.shape[0] > 0:
                extra_neg_2d, _ = _normalize_rows(nk)
            elif nk.ndim == 3 and nk.shape[0] == n and nk.shape[1] > 0 and nk.shape[2] == self.dim:
                flat, _ = _normalize_rows(nk.reshape(-1, self.dim))
                extra_neg_3d = flat.reshape(n, nk.shape[1], self.dim)
            else:
                raise ValueError(
                    f"neg_keys must have non-empty shape (M, {self.dim}) or ({n}, K, {self.dim}), got {nk.shape}"
                )

        n_epochs = max(0, int(epochs))
        # Initialize alpha away from 0 ONLY if training will run so epochs=0 preserves exact identity
        if n_epochs > 0 and self.alpha <= 0.0:
            start_alpha = min(0.25, self.max_residual_ratio) if init_alpha is None else float(init_alpha)
            self.alpha = float(np.clip(start_alpha, 1e-3, self.max_residual_ratio))

        rng = np.random.default_rng(int(seed))
        bs = max(1, min(int(batch_size), n))

        # Adam states for A, B, alpha
        m_a = np.zeros_like(self.A)
        v_a = np.zeros_like(self.A)
        m_b = np.zeros_like(self.B)
        v_b = np.zeros_like(self.B)
        m_al = 0.0
        v_al = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        initial_loss: float | None = None
        final_loss = 0.0
        final_infonce = 0.0
        final_res_loss = 0.0
        final_orth_loss = 0.0

        for ep in range(n_epochs):
            lr_t = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, n_epochs))))
            perm = rng.permutation(n)
            ep_loss = 0.0
            ep_nce = 0.0
            ep_res = 0.0
            ep_orth = 0.0
            n_batches = 0

            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                qb = q_all[idx]   # (B, d)
                kb = k_all[idx]   # (B, d)
                b_size = int(qb.shape[0])
                if b_size < 2 and extra_neg_2d is None and extra_neg_3d is None:
                    continue

                # Forward: Z = Q A^T, R = alpha Z B^T
                zb = qb @ self.A.T                       # (B, r)
                zb_bt = zb @ self.B.T                    # (B, d)
                rb = self.alpha * zb_bt                  # (B, d)
                rb_norm = np.linalg.norm(rb, axis=-1, keepdims=True)
                clamp_scale = np.minimum(1.0, self.max_residual_ratio / np.maximum(rb_norm, 1e-12))
                rb_c = rb * clamp_scale

                ub = qb + rb_c                           # (B, d)
                ub_norm = np.maximum(np.linalg.norm(ub, axis=-1, keepdims=True), 1e-12)
                q_c = ub / ub_norm                       # (B, d)

                # InfoNCE logits: in-batch positives/negatives + optional explicit negatives
                if extra_neg_2d is not None:
                    cand_k = np.concatenate([kb, extra_neg_2d], axis=0)  # (B + M, d)
                else:
                    cand_k = kb                                          # (B, d)

                logits_main = (q_c @ cand_k.T) / tau  # (B, C)
                if extra_neg_3d is not None:
                    nb_3d = extra_neg_3d[idx]  # (B, K, d)
                    logits_3d = np.einsum("bd,bkd->bk", q_c, nb_3d) / tau
                    logits = np.concatenate([logits_main, logits_3d], axis=1)
                else:
                    nb_3d = None
                    logits = logits_main

                # Stable log-softmax & cross-entropy against diagonal targets 0..B-1
                logits_shift = logits - np.max(logits, axis=1, keepdims=True)
                exp_l = np.exp(logits_shift)
                sum_exp = np.sum(exp_l, axis=1, keepdims=True)
                probs = exp_l / sum_exp
                diag_idx = np.arange(b_size)
                nce_loss = float(-np.mean(logits_shift[diag_idx, diag_idx] - np.log(sum_exp[:, 0])))

                dlogits = probs.copy()
                dlogits[diag_idx, diag_idx] -= 1.0
                dlogits /= float(b_size)

                c_main = cand_k.shape[0]
                dq_c = (dlogits[:, :c_main] @ cand_k) / tau
                if nb_3d is not None:
                    dq_c = dq_c + np.einsum("bk,bkd->bd", dlogits[:, c_main:], nb_3d) / tau

                # Residual energy penalty: lambda_res * E[||q_c - q_0||_2^2]
                diff_q = q_c - qb
                res_loss = float(lam_res * np.mean(np.sum(diff_q * diff_q, axis=-1)))
                if lam_res > 0.0:
                    dq_c = dq_c + (2.0 * lam_res / float(b_size)) * diff_q

                # Exact Jacobian of row-wise L2-normalization q_c = u / ||u||
                dot_g_qc = np.sum(dq_c * q_c, axis=-1, keepdims=True)
                du = (dq_c - q_c * dot_g_qc) / ub_norm
                # Backprop through clamp_scale (straight-through scaled)
                dr = du * clamp_scale

                grad_b = (self.alpha * (dr.T @ zb)).astype(np.float32)
                dz = self.alpha * (dr @ self.B)
                grad_a = (dz.T @ qb).astype(np.float32)
                grad_al = float(np.sum(dr * zb_bt))

                # Orthogonality penalty & exact O(d * r^2) gradient
                if lam_orth > 0.0:
                    orth_raw, ga_o, gb_o, gal_o = self._orth_loss_and_grads()
                    orth_loss = lam_orth * orth_raw
                    grad_a = grad_a + (lam_orth * ga_o)
                    grad_b = grad_b + (lam_orth * gb_o)
                    grad_al = grad_al + (lam_orth * gal_o)
                else:
                    orth_loss = 0.0

                # Zero-leakage isotropic sphere residual anchor:
                # E_{z ~ Unif(S^{d-1})}[||alpha B A z||_2^2] = (alpha^2 / d) * tr((B^T B)(A A^T))
                # Drives adapter weights to zero on all directions orthogonal to the training domain
                # without ever touching held-out OOD queries.
                if lam_res > 0.0 and self.alpha > 0.0:
                    g_bb = self.B.T @ self.B  # (r, r)
                    g_aa = self.A @ self.A.T  # (r, r)
                    iso_coef = (lam_res * (self.alpha * self.alpha)) / float(self.dim)
                    iso_tr = float(np.sum(g_bb * g_aa))
                    res_loss += iso_coef * iso_tr
                    grad_a = grad_a + (2.0 * iso_coef) * (g_bb @ self.A)
                    grad_b = grad_b + (2.0 * iso_coef) * (self.B @ g_aa)
                    grad_al = grad_al + (2.0 * lam_res * self.alpha / float(self.dim)) * iso_tr

                total_loss = nce_loss + res_loss + orth_loss
                if initial_loss is None:
                    initial_loss = total_loss
                ep_loss += total_loss
                ep_nce += nce_loss
                ep_res += res_loss
                ep_orth += orth_loss
                n_batches += 1

                # AdamW step (decoupled weight decay shrinks random init noise in orthogonal OOD subspaces)
                step += 1
                bc1 = 1.0 - (beta1 ** step)
                bc2 = 1.0 - (beta2 ** step)
                wd = max(0.0, float(weight_decay))
                if wd > 0.0:
                    decay_factor = np.float32(max(0.0, 1.0 - lr_t * wd))
                    self.A *= decay_factor
                    self.B *= decay_factor

                m_a = beta1 * m_a + (1.0 - beta1) * grad_a
                v_a = beta2 * v_a + (1.0 - beta2) * (grad_a * grad_a)
                self.A -= (lr_t * (m_a / bc1) / (np.sqrt(v_a / bc2) + eps)).astype(np.float32)

                m_b = beta1 * m_b + (1.0 - beta1) * grad_b
                v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)
                self.B -= (lr_t * (m_b / bc1) / (np.sqrt(v_b / bc2) + eps)).astype(np.float32)

                m_al = beta1 * m_al + (1.0 - beta1) * grad_al
                v_al = beta2 * v_al + (1.0 - beta2) * (grad_al * grad_al)
                al_step = lr_t * (m_al / bc1) / (math.sqrt(v_al / bc2) + eps)
                self.alpha = float(np.clip(self.alpha - al_step, 0.0, self.max_residual_ratio))

            if n_batches > 0:
                final_loss = ep_loss / n_batches
                final_infonce = ep_nce / n_batches
                final_res_loss = ep_res / n_batches
                final_orth_loss = ep_orth / n_batches

        # Build-time OOD negative calibration gate
        fell_back_to_identity = False
        ood_metrics: dict[str, float] | None = None
        ood_q_2d: np.ndarray | None = None
        if ood_queries is not None:
            oq = np.asarray(ood_queries, dtype=np.float32)
            if oq.ndim == 1:
                oq = oq[None, :]
            if oq.ndim != 2 or oq.shape[1] != self.dim:
                raise ValueError(f"ood_queries must have shape (M, {self.dim}), got {oq.shape}")
            if not np.all(np.isfinite(oq)):
                raise ValueError("ood_queries contains non-finite values")
            ood_q_2d = oq
            eff_ood_keys = k_all if ood_keys is None else np.asarray(ood_keys, dtype=np.float32)
            if eff_ood_keys.ndim == 1:
                eff_ood_keys = eff_ood_keys[None, :]
            if eff_ood_keys.ndim != 2 or eff_ood_keys.shape[1] != self.dim:
                raise ValueError(f"ood_keys must have shape (M, {self.dim}), got {eff_ood_keys.shape}")
            if not np.all(np.isfinite(eff_ood_keys)):
                raise ValueError("ood_keys contains non-finite values")
            if ood_q_2d.shape[0] > 0 and eff_ood_keys.shape[0] > 0:
                ood_metrics = self.evaluate_ood_drift(ood_q_2d, eff_ood_keys)
                self.ood_delta_mu = float(ood_metrics["delta_mu_ood"])
                if self.ood_delta_mu > float(max_ood_delta_mu):
                    self.reset_to_identity()
                    self.ood_gate_passed = False
                    fell_back_to_identity = True
                else:
                    self.ood_gate_passed = True
            else:
                self.ood_delta_mu = None
                self.ood_gate_passed = True
        else:
            self.ood_delta_mu = None
            self.ood_gate_passed = True

        # Fit background cosine z-score calibration stats
        if calibrate_background:
            bg_queries = q_all if (ood_q_2d is None or ood_q_2d.shape[0] == 0) else np.concatenate([q_all, ood_q_2d], axis=0)
            self.calibrate_background_scores(bg_queries, k_all, seed=seed)

        # Measure training-set cosine preservation
        q_proj_all = self.project(q_all)
        cos_to_q0 = np.sum(q_proj_all * q_all, axis=-1, dtype=np.float64)
        return {
            "epochs": n_epochs,
            "steps": step,
            "initial_loss": round(float(initial_loss if initial_loss is not None else final_loss), 6),
            "final_loss": round(float(final_loss), 6),
            "final_infonce_loss": round(float(final_infonce), 6),
            "final_res_loss": round(float(final_res_loss), 6),
            "final_orth_loss": round(float(final_orth_loss), 6),
            "alpha": round(float(self.alpha), 6),
            "orth_penalty": round(float(self.orthogonality_penalty()), 6),
            "min_cos_to_q0": round(float(np.min(cos_to_q0)), 6),
            "mean_cos_to_q0": round(float(np.mean(cos_to_q0)), 6),
            "ood_delta_mu": round(float(self.ood_delta_mu), 6) if self.ood_delta_mu is not None else None,
            "ood_gate_passed": self.ood_gate_passed,
            "fell_back_to_identity": fell_back_to_identity,
            "score_mean": round(float(self.score_mean), 6),
            "score_std": round(float(self.score_std), 6),
        }

    def save(self, npz_path: str | Path, *, compress: bool = True) -> dict[str, Any]:
        """Serialize adapter weights as FP16 in `query_adapter.npz`."""
        p = Path(npz_path)
        if p.suffix != ".npz":
            p = p.with_suffix(".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        meta_json = json.dumps(
            {
                "dim": self.dim,
                "rank": self.rank,
                "alpha": float(self.alpha),
                "max_residual_ratio": float(self.max_residual_ratio),
                "min_cosine": float(self.min_cosine),
                "embedder_id": self.embedder_id,
                "embedder_weight_sha256": self.embedder_weight_sha256,
                "score_mean": float(self.score_mean),
                "score_std": float(self.score_std),
                "ood_delta_mu": self.ood_delta_mu,
                "ood_gate_passed": bool(self.ood_gate_passed),
            },
            sort_keys=True,
        )
        arrays = {
            "A": self.A.astype(np.float16),
            "B": self.B.astype(np.float16),
            "meta_json": np.frombuffer(meta_json.encode("utf-8"), dtype=np.uint8),
        }
        if compress:
            np.savez_compressed(p, **arrays)
        else:
            np.savez(p, **arrays)
        n_bytes = int(p.stat().st_size)
        return {
            "path": str(p),
            "bytes": n_bytes,
            "dim": self.dim,
            "rank": self.rank,
            "weight_dtype": "float16",
        }

    @classmethod
    def load(cls, npz_path: str | Path) -> "CartridgeQueryAdapter":
        """Load FP16-serialized `CartridgeQueryAdapter` from `.npz`."""
        p = Path(npz_path)
        with np.load(p) as data:
            meta_bytes = np.asarray(data["meta_json"], dtype=np.uint8).tobytes()
            meta = json.loads(meta_bytes.decode("utf-8"))
            adapter = cls(
                dim=int(meta["dim"]),
                rank=int(meta["rank"]),
                alpha=float(meta.get("alpha", 0.0)),
                max_residual_ratio=float(meta.get("max_residual_ratio", DEFAULT_MAX_RESIDUAL_RATIO)),
                min_cosine=float(meta.get("min_cosine", DEFAULT_MIN_COSINE)),
                embedder_id=str(meta.get("embedder_id", "")),
                embedder_weight_sha256=str(meta.get("embedder_weight_sha256", "")),
                score_mean=float(meta.get("score_mean", 0.0)),
                score_std=float(meta.get("score_std", 1.0)),
            )
            adapter.ood_delta_mu = None if meta.get("ood_delta_mu") is None else float(meta["ood_delta_mu"])
            adapter.ood_gate_passed = bool(meta.get("ood_gate_passed", True))
            a_arr = np.asarray(data["A"], dtype=np.float32).copy()
            b_arr = np.asarray(data["B"], dtype=np.float32).copy()
            if a_arr.shape != (adapter.rank, adapter.dim) or b_arr.shape != (adapter.dim, adapter.rank):
                raise ValueError(
                    f"Adapter weight shape mismatch: got A={a_arr.shape}, B={b_arr.shape}; "
                    f"expected ({adapter.rank}, {adapter.dim}), ({adapter.dim}, {adapter.rank})"
                )
            if not (np.all(np.isfinite(a_arr)) and np.all(np.isfinite(b_arr))):
                raise ValueError("Loaded adapter weights contain non-finite values")
            if not (
                math.isfinite(adapter.alpha)
                and math.isfinite(adapter.score_mean)
                and math.isfinite(adapter.score_std)
            ):
                raise ValueError("Loaded adapter scalar metadata contains non-finite values")
            adapter.A = a_arr
            adapter.B = b_arr
        return adapter


# ---------------------------------------------------------------------------
# 3. Domain Macro / Symbol Alias Graph (`alias_graph.json[.zst|.zlib]`)
# ---------------------------------------------------------------------------
@dataclass
class AliasGraph:
    """Pre-baked AST macro/symbol/typedef expansion rules and negative-noise path filters."""

    expansions: dict[str, list[str]] = field(default_factory=dict)
    negative_filters: list[str] = field(default_factory=list)

    def expand_terms(self, terms: Iterable[str], *, max_expansions: int = 16) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for raw in terms:
            t = str(raw).strip()
            if not t:
                continue
            if t not in seen:
                seen.add(t)
                out.append(t)
            for exp in self.expansions.get(t, ()):
                e = str(exp).strip()
                if e and e not in seen and len(out) < int(max_expansions):
                    seen.add(e)
                    out.append(e)
        return out

    def is_filtered(self, path_or_symbol: str) -> bool:
        s = str(path_or_symbol)
        return any(f and (f in s) for f in self.negative_filters)

    def to_dict(self) -> dict[str, Any]:
        return {
            "expansions": {str(k): [str(v) for v in vals] for k, vals in sorted(self.expansions.items())},
            "negative_filters": [str(f) for f in self.negative_filters],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AliasGraph":
        if not isinstance(data, Mapping):
            raise ValueError("AliasGraph payload must be a mapping")
        raw_exp = data.get("expansions") or {}
        if not isinstance(raw_exp, Mapping):
            raise ValueError("AliasGraph 'expansions' must be a mapping")
        expansions = {str(k): [str(v) for v in vals] for k, vals in raw_exp.items()}
        raw_neg = data.get("negative_filters") or []
        if not isinstance(raw_neg, list):
            raise ValueError("AliasGraph 'negative_filters' must be a list")
        return cls(expansions=expansions, negative_filters=[str(f) for f in raw_neg])


def _write_alias_graph(stage_dir: Path, alias_graph: AliasGraph, compression: str) -> str:
    raw_bytes = (json.dumps(alias_graph.to_dict(), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    comp = str(compression or "zstd").lower()
    if comp == "zstd":
        try:
            import zstandard as zstd  # type: ignore[import-not-found]

            fname = "alias_graph.json.zst"
            cctx = zstd.ZstdCompressor(level=6)
            (stage_dir / fname).write_bytes(cctx.compress(raw_bytes))
            return fname
        except ImportError:
            comp = "zlib"
    if comp == "zlib":
        fname = "alias_graph.json.zlib"
        (stage_dir / fname).write_bytes(zlib.compress(raw_bytes, level=6))
        return fname
    if comp == "none":
        fname = "alias_graph.json"
        (stage_dir / fname).write_bytes(raw_bytes)
        return fname
    raise ValueError(f"Unsupported alias_compression={compression!r}; expected 'zstd', 'zlib', or 'none'")


def _read_alias_graph(path: Path, *, max_decompressed_bytes: int = MAX_ALIAS_DECOMPRESSED_BYTES) -> AliasGraph:
    raw = path.read_bytes()
    name = path.name
    cap = int(max_decompressed_bytes)
    if name.endswith(".zst"):
        import io
        import zstandard as zstd  # type: ignore[import-not-found]

        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(io.BytesIO(raw)) as reader:
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = reader.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > cap:
                    raise ValueError(f"Decompressed alias_graph exceeds {cap:,} byte safety cap")
                chunks.append(chunk)
            payload = b"".join(chunks)
    elif name.endswith(".zlib"):
        decomp = zlib.decompressobj()
        payload = decomp.decompress(raw, cap + 1)
        if len(payload) > cap or not decomp.eof:
            raise ValueError(f"Decompressed alias_graph exceeds {cap:,} byte safety cap")
    else:
        if len(raw) > cap:
            raise ValueError(f"alias_graph exceeds {cap:,} byte safety cap")
        payload = raw
    return AliasGraph.from_dict(json.loads(payload.decode("utf-8")))


# ---------------------------------------------------------------------------
# 4. Cartridge Sidecar Bundle (`sidecar_v1/` inside `.kvimage`, <= 1.0 MiB)
# ---------------------------------------------------------------------------
@dataclass
class CartridgeSidecarBundle:
    """Self-contained Retrieval Expert Sidecar bundled inside `.kvimage/sidecar_v1/`.

    Enforces:
      - Total serialized footprint `<= 1,048,576` bytes (`1.0 MiB`) with zero orphan files on failure.
      - Per-file SHA-256 tamper/corruption verification on `load()`.
      - Strict `tenant_salt` isolation (`HijackKV`) raising `TenantIsolationError` on mismatch.
    """

    cartridge_id: str
    query_adapter: CartridgeQueryAdapter
    l8_hop_probe: ReadOnlyHopProbe | None = None
    probe_temperatures: tuple[float, float, float] = (1.0, 1.0, 1.0)
    alias_graph: AliasGraph = field(default_factory=AliasGraph)
    bandit_prior: KVLayerBanditRouter | dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tenant_tag: str | None = None

    def save(
        self,
        sidecar_dir: str | Path,
        *,
        tenant_salt: str | None = None,
        max_bytes: int = MAX_SIDECAR_BYTES,
        alias_compression: str = "zstd",
        fp16_probe: bool = True,
    ) -> dict[str, Any]:
        """Atomically save `sidecar_v1/` enforcing `<= 1.0 MiB` total size and zero orphan files."""
        target = Path(sidecar_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        limit = int(max_bytes)
        if limit <= 0:
            raise ValueError(f"max_bytes must be > 0, got {limit}")

        t_tag = compute_sidecar_tenant_tag(tenant_salt)
        stage_dir = Path(tempfile.mkdtemp(prefix=".sidecar_stage_", dir=str(target.parent)))
        try:
            files_written: list[str] = []

            # 1. Query micro-adapter (FP16)
            self.query_adapter.save(stage_dir / "query_adapter.npz", compress=True)
            files_written.append("query_adapter.npz")

            # 2. Optional calibrated L-8 hop probe
            probe_meta: dict[str, Any] = {"present": False}
            if self.l8_hop_probe is not None:
                temps = _validate_temperatures(self.probe_temperatures, name="probe_temperatures")
                self.l8_hop_probe.save(
                    stage_dir / "l8_hop_probe.npz",
                    json_path=stage_dir / "l8_hop_probe.json",
                    compress=True,
                    fp16_weights=bool(fp16_probe),
                )
                files_written.extend(["l8_hop_probe.npz", "l8_hop_probe.json"])
                probe_meta = {
                    "present": True,
                    "model_id": self.l8_hop_probe.model_id,
                    "hidden_size": int(self.l8_hop_probe.hidden_size),
                    "layer_offset": int(self.l8_hop_probe.layer_offset),
                    "arch": self.l8_hop_probe.arch,
                    "bottleneck": int(self.l8_hop_probe.bottleneck),
                    "temperatures": list(temps),
                }

            # 3. Domain macro/alias graph
            alias_fname = _write_alias_graph(stage_dir, self.alias_graph, alias_compression)
            files_written.append(alias_fname)

            # 4. Optional warm KVLayerBanditRouter prior
            bandit_present = False
            if self.bandit_prior is not None:
                if isinstance(self.bandit_prior, KVLayerBanditRouter):
                    bp_dict = self.bandit_prior.to_dict()
                elif isinstance(self.bandit_prior, Mapping):
                    bp_dict = dict(self.bandit_prior)
                else:
                    raise TypeError("bandit_prior must be a KVLayerBanditRouter, mapping, or None")
                (stage_dir / "bandit_prior.json").write_text(
                    json.dumps(bp_dict, sort_keys=True, separators=(",", ":")) + "\n",
                    encoding="utf-8",
                )
                files_written.append("bandit_prior.json")
                bandit_present = True

            # 5. Per-file SHA-256 inventory & sidecar_manifest.json
            file_records: dict[str, dict[str, Any]] = {}
            payload_bytes = 0
            for fname in files_written:
                fp = stage_dir / fname
                sz = int(fp.stat().st_size)
                payload_bytes += sz
                file_records[fname] = {
                    "sha256": _sha256_file(fp),
                    "bytes": sz,
                }

            manifest = {
                "schema": SIDECAR_SCHEMA,
                "cartridge_id": str(self.cartridge_id),
                "tenant_tag": t_tag,
                "embedder_id": self.query_adapter.embedder_id,
                "embedder_weight_sha256_prefix": self.query_adapter.embedder_sha_prefix,
                "adapter_dim": int(self.query_adapter.dim),
                "adapter_rank": int(self.query_adapter.rank),
                "score_calibration": {
                    "mu_c": float(self.query_adapter.score_mean),
                    "sigma_c": float(self.query_adapter.score_std),
                },
                "probe_meta": probe_meta,
                "alias_graph_file": alias_fname,
                "bandit_prior_present": bandit_present,
                "metadata": dict(self.metadata),
                "files": file_records,
                "payload_bytes": payload_bytes,
            }
            manifest_path = stage_dir / "sidecar_manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            manifest_bytes = int(manifest_path.stat().st_size)
            total_bytes = payload_bytes + manifest_bytes

            # HARD SIZE GUARD: <= 1.0 MiB (1,048,576 bytes)
            if total_bytes > limit:
                raise ValueError(
                    f"Serialized sidecar exceeds {limit:,} B ({limit / (1024 * 1024):.2f} MiB) ceiling: "
                    f"got {total_bytes:,} B ({total_bytes / (1024 * 1024):.4f} MiB) for cartridge "
                    f"{self.cartridge_id!r}"
                )

            # Commit staged directory atomically with rollback if target already exists
            backup_dir: Path | None = None
            if target.exists() or target.is_symlink():
                if target.is_symlink() or target.is_file():
                    target.unlink()
                else:
                    backup_dir = Path(tempfile.mkdtemp(prefix=".sidecar_bak_", dir=str(target.parent)))
                    backup_dir.rmdir()
                    target.rename(backup_dir)
            try:
                stage_dir.rename(target)
            except Exception:
                if backup_dir is not None and backup_dir.exists() and not target.exists():
                    backup_dir.rename(target)
                raise
            finally:
                if backup_dir is not None and backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
            self.tenant_tag = t_tag
            return {
                "sidecar_dir": str(target),
                "cartridge_id": self.cartridge_id,
                "tenant_tag": t_tag,
                "total_bytes": total_bytes,
                "total_mib": round(total_bytes / (1024.0 * 1024.0), 4),
                "payload_bytes": payload_bytes,
                "manifest_bytes": manifest_bytes,
                "files": file_records,
            }
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    @classmethod
    def load(
        cls,
        sidecar_dir: str | Path,
        *,
        tenant_salt: str | None = None,
        max_bytes: int = MAX_SIDECAR_BYTES,
        freeze_probe: bool = True,
    ) -> "CartridgeSidecarBundle":
        """Load & verify `sidecar_v1/` with strict `tenant_salt` isolation and SHA-256 checks."""
        root = Path(sidecar_dir)
        manifest_path = root / "sidecar_manifest.json"
        if manifest_path.is_symlink():
            raise ValueError(f"Unsafe symlink sidecar manifest: {manifest_path}")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing sidecar manifest: {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, Mapping) or manifest.get("schema") != SIDECAR_SCHEMA:
            raise ValueError(
                f"Unsupported sidecar schema {manifest.get('schema') if isinstance(manifest, Mapping) else None!r}; "
                f"expected {SIDECAR_SCHEMA!r}"
            )

        # 1. STRICT TENANT ISOLATION (HijackKV, arXiv:2607.19957)
        expected_tag = manifest.get("tenant_tag")
        if expected_tag is not None and not isinstance(expected_tag, str):
            raise ValueError(f"Corrupted sidecar manifest: invalid tenant_tag {expected_tag!r}")
        req_tag = compute_sidecar_tenant_tag(tenant_salt)
        if expected_tag != req_tag:
            raise TenantIsolationError(
                f"Sidecar tenant isolation violation for cartridge {manifest.get('cartridge_id')!r}: "
                f"expected tenant_tag={expected_tag!r}, got tenant_tag={req_tag!r}"
            )

        # 2. Per-file SHA-256 integrity, symlink/untracked-file rejection & total footprint verification
        file_records = manifest.get("files")
        if not isinstance(file_records, Mapping) or "query_adapter.npz" not in file_records:
            raise ValueError("Corrupted sidecar manifest: missing 'files' inventory or 'query_adapter.npz'")

        allowed_names = {"sidecar_manifest.json"}
        for fname in file_records:
            rel = Path(str(fname))
            if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 1 or rel.name == "sidecar_manifest.json":
                raise ValueError(f"Unsafe sidecar filename in manifest: {fname!r}")
            allowed_names.add(rel.name)

        # Reject symlinks, subdirectories, or untracked smuggled files inflating directory footprint
        for child in root.iterdir():
            if child.is_symlink():
                raise ValueError(f"Unsafe symlink inside sidecar directory: {child.name!r}")
            if child.is_dir():
                raise ValueError(f"Unexpected subdirectory inside sidecar directory: {child.name!r}")
            if child.name not in allowed_names:
                raise ValueError(f"Unexpected untracked file inside sidecar directory: {child.name!r}")

        root_resolved = root.resolve()
        total_bytes = int(manifest_path.stat().st_size)
        for fname, rec in file_records.items():
            if not isinstance(rec, Mapping):
                raise ValueError(f"Corrupted file record for {fname!r}")
            raw_fp = root / str(fname)
            if raw_fp.is_symlink():
                raise ValueError(f"Unsafe symlink artifact in sidecar: {fname!r}")
            fp = raw_fp.resolve()
            if fp.parent != root_resolved or not fp.is_file():
                raise ValueError(f"Sidecar integrity check failed: missing artifact {fname!r}")
            actual_size = int(fp.stat().st_size)
            expected_size = int(rec.get("bytes", -1))
            if actual_size != expected_size:
                raise ValueError(
                    f"Sidecar integrity check failed for {fname!r}: size mismatch "
                    f"(expected {expected_size}, got {actual_size})"
                )
            actual_sha = _sha256_file(fp)
            expected_sha = str(rec.get("sha256", ""))
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Sidecar integrity check failed for {fname!r}: SHA-256 mismatch "
                    f"(expected {expected_sha}, got {actual_sha})"
                )
            total_bytes += actual_size

        if total_bytes > int(max_bytes):
            raise ValueError(
                f"Sidecar on disk exceeds {int(max_bytes):,} B ceiling: {total_bytes:,} B"
            )

        # 3. Deserialize components & cross-check manifest invariants
        adapter = CartridgeQueryAdapter.load(root / "query_adapter.npz")
        if "adapter_dim" in manifest and int(manifest["adapter_dim"]) != adapter.dim:
            raise ValueError(f"Manifest adapter_dim={manifest['adapter_dim']} != loaded dim={adapter.dim}")
        if "adapter_rank" in manifest and int(manifest["adapter_rank"]) != adapter.rank:
            raise ValueError(f"Manifest adapter_rank={manifest['adapter_rank']} != loaded rank={adapter.rank}")

        probe: ReadOnlyHopProbe | None = None
        probe_temps: tuple[float, float, float] = (1.0, 1.0, 1.0)
        probe_meta = manifest.get("probe_meta") or {}
        if probe_meta.get("present"):
            if "l8_hop_probe.json" not in file_records or "l8_hop_probe.npz" not in file_records:
                raise ValueError("Manifest declares l8_hop_probe present, but probe files are not listed")
            probe_json_path = root / "l8_hop_probe.json"
            probe_json_obj = json.loads(probe_json_path.read_text(encoding="utf-8"))
            weights_ref = str(probe_json_obj.get("weights_file", "l8_hop_probe.npz"))
            if weights_ref != "l8_hop_probe.npz" or (root / weights_ref).resolve() != (root / "l8_hop_probe.npz").resolve():
                raise ValueError(
                    f"Unsafe l8_hop_probe weights_file={weights_ref!r}; must strictly reference 'l8_hop_probe.npz'"
                )
            probe = ReadOnlyHopProbe.load(probe_json_path)
            if "hidden_size" in probe_meta and int(probe_meta["hidden_size"]) != probe.hidden_size:
                raise ValueError(
                    f"Manifest probe hidden_size={probe_meta['hidden_size']} != loaded hidden_size={probe.hidden_size}"
                )
            if "layer_offset" in probe_meta and int(probe_meta["layer_offset"]) != probe.layer_offset:
                raise ValueError(
                    f"Manifest probe layer_offset={probe_meta['layer_offset']} != loaded layer_offset={probe.layer_offset}"
                )
            raw_t = probe_meta.get("temperatures", [1.0, 1.0, 1.0])
            probe_temps = _validate_temperatures(raw_t, name="manifest probe_meta.temperatures")
            if freeze_probe:
                freeze_probe_weights(probe)

        alias_fname = str(manifest.get("alias_graph_file") or "")
        if alias_fname:
            if alias_fname not in file_records:
                raise ValueError(f"Manifest declares alias_graph_file={alias_fname!r}, but file is missing from inventory")
            alias_graph = _read_alias_graph(root / alias_fname)
        else:
            alias_graph = AliasGraph()

        bandit_prior: KVLayerBanditRouter | dict[str, Any] | None = None
        if manifest.get("bandit_prior_present"):
            if "bandit_prior.json" not in file_records:
                raise ValueError("Manifest declares bandit_prior present, but bandit_prior.json is missing")
            bp_raw = json.loads((root / "bandit_prior.json").read_text(encoding="utf-8"))
            if isinstance(bp_raw, Mapping) and bp_raw.get("schema") == "kvhawk.bandit_router/v1":
                bandit_prior = KVLayerBanditRouter.from_dict(bp_raw)
            else:
                bandit_prior = bp_raw

        return cls(
            cartridge_id=str(manifest["cartridge_id"]),
            query_adapter=adapter,
            l8_hop_probe=probe,
            probe_temperatures=probe_temps,
            alias_graph=alias_graph,
            bandit_prior=bandit_prior,
            metadata=dict(manifest.get("metadata") or {}),
            tenant_tag=expected_tag,
        )


# ---------------------------------------------------------------------------
# 5. Multi-Cartridge Query Fan-Out & Deterministic L-8 Probe Arbitration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KVLayerSignals:
    """Live `.kvlayer` overlay signals bound to a mounted cartridge."""

    has_active_patches: bool = False
    exact_symbol_hit: bool = False
    patch_hit: bool = False
    patch_symbol_overlap_score: float = 0.0
    tombstoned_block_ids: frozenset[str] = field(default_factory=frozenset)
    lexical_l0_hits: int = 0

    @property
    def has_live_patch_hit(self) -> bool:
        return bool(self.patch_hit or self.exact_symbol_hit or self.patch_symbol_overlap_score > 0.0)


@dataclass
class MountedCartridge:
    """Descriptor for a cartridge mounted into the active multi-cartridge runtime."""

    cartridge_id: str
    mount_order: int = 0
    sidecar: CartridgeSidecarBundle | None = None
    kvlayer_signals: KVLayerSignals | None = None


@dataclass(frozen=True)
class CandidateBlock:
    """Candidate retrieval block from a base cartridge or its live `.kvlayer` overlay."""

    block_id: str
    cartridge_id: str
    raw_score: float
    is_kvlayer: bool = False
    replaces_block_id: str | None = None
    freshness_rank: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CartridgeQueryProjection:
    """Independent per-cartridge query projection result (ZERO adapter summing)."""

    cartridge_id: str
    query_vector: np.ndarray
    adapter_applied: bool
    embedder_mismatch_bypassed: bool
    cos_to_q0: float
    score_mean: float
    score_std: float
    tombstoned_block_ids: frozenset[str]


@dataclass(frozen=True)
class FanOutResult:
    """Parallel per-cartridge fan-out output."""

    q0_norm: np.ndarray
    per_cartridge: dict[str, CartridgeQueryProjection]
    latency_ms: float

    def get_query(self, cartridge_id: str) -> np.ndarray:
        return self.per_cartridge[cartridge_id].query_vector


@dataclass(frozen=True)
class MergedCandidate:
    """Globally merged candidate after z-score normalization and `.kvlayer` tombstone filtering."""

    block_id: str
    cartridge_id: str
    raw_score: float
    z_score: float
    is_kvlayer: bool
    freshness_rank: int
    mount_order: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class MergeResult:
    """Top-k merged candidates across cartridges with stale-read audit count."""

    candidates: list[MergedCandidate]
    filtered_stale_count: int
    total_input_count: int


@dataclass(frozen=True)
class ArbitrationConfig:
    """Deterministic `L-8` multi-cartridge arbitration thresholds (spec Section 4.2)."""

    tau_esc_global: float = 0.75
    tau_esc_all: float = 0.65
    tau_suff_global: float = 0.60
    tau_hop_veto: float = 0.78
    kvlayer_bonus: float = 0.15
    top_m: int = 2
    max_hops: int = 3
    termination_suff_threshold: float = 0.45


@dataclass(frozen=True)
class CartridgeArbitrationScore:
    """Per-cartridge `L-8` probe score and deterministic ranking tuple."""

    cartridge_id: str
    mount_order: int
    p_sufficient: float
    p_hop_flips: float
    p_escalate: float
    priority: float
    has_live_kvlayer_hit: bool
    exact_symbol_hit: bool
    lexical_l0_hits: int
    used_fallback: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class ArbitrationDecision:
    """Output of `MultiCartridgeArbiter.arbitrate(...)`."""

    action: str  # "answer" | "hop" | "escalate"
    rule_triggered: str
    dispatched_cartridges: list[str]
    ranked_cartridges: list[CartridgeArbitrationScore]
    global_probs: tuple[float, float, float]
    hop_index: int
    delta_blocks: int | None
    latency_ms: float


_EMPTY_KVLAYER_SIGNALS = KVLayerSignals()


class MultiCartridgeArbiter:
    """Edge Cases #1 & #2 engine: Per-Cartridge Query Fan-Out & Deterministic `L-8` Probe Arbitration."""

    def __init__(self, config: ArbitrationConfig | None = None) -> None:
        self.config = config if config is not None else ArbitrationConfig()
        # Stacked multi-probe W1 cache — ONLY populated when EVERY parameter array of every probe
        # has `flags.writeable == False` (physically immutable in NumPy), retaining strong refs to
        # the exact arrays so CPython can never reuse their `id()` while cached. Writeable probes
        # always execute directly with zero caching so in-place mutations are never stale.
        self._stacked_probe_cache: dict[
            tuple[Any, ...],
            tuple[
                tuple[tuple[Any, ...], ...],
                np.ndarray,
                np.ndarray,
                list[tuple[int, int, np.ndarray | None, np.ndarray | None]],
            ],
        ] = {}

    @staticmethod
    def _probe_arrays_readonly(probe: ReadOnlyHopProbe) -> bool:
        if probe.w1.flags.writeable or probe.b1.flags.writeable:
            return False
        if probe.standardize and (probe.feat_mean.flags.writeable or probe.feat_inv_std.flags.writeable):
            return False
        if probe.arch == "mlp":
            if probe.w2 is None or probe.b2 is None:
                return False
            if probe.w2.flags.writeable or probe.b2.flags.writeable:
                return False
        return True

    @staticmethod
    def _build_fused_probe_weights(
        probe: ReadOnlyHopProbe,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        w1 = probe.w1
        b1 = probe.b1
        w2 = probe.w2
        b2 = probe.b2
        if probe.standardize:
            w1_scaled = probe.feat_inv_std[:, None] * w1
            w1_t = np.ascontiguousarray(w1_scaled.T, dtype=np.float32)
            b1_eff = (b1 - (probe.feat_mean * probe.feat_inv_std) @ w1).astype(np.float32, copy=False)
        else:
            w1_t = np.ascontiguousarray(w1.T, dtype=np.float32)
            b1_eff = np.ascontiguousarray(b1, dtype=np.float32)

        if probe.arch == "mlp":
            assert w2 is not None and b2 is not None
            w2_t = np.ascontiguousarray(w2.T, dtype=np.float32)
            b2_eff = np.ascontiguousarray(b2, dtype=np.float32)
        else:
            w2_t = None
            b2_eff = None
        return w1_t, b1_eff, w2_t, b2_eff

    def _eval_probes_1d(
        self,
        probes: list[ReadOnlyHopProbe],
        temps_list: list[tuple[float, float, float]],
        h_f32: np.ndarray,
    ) -> list[tuple[float, float, float]]:
        """Evaluate 1..K same-dim probes over `h_f32` without ever mutating `h_f32` or serving stale weights."""
        if all(self._probe_arrays_readonly(p) for p in probes):
            key = tuple(
                (
                    id(p.w1),
                    id(p.b1),
                    id(p.w2),
                    id(p.b2),
                    id(p.feat_mean),
                    id(p.feat_inv_std),
                    p.standardize,
                    p.arch,
                )
                for p in probes
            )
            entry = self._stacked_probe_cache.get(key)
            if entry is not None:
                arr_refs, w1_stack, b1_stack, slices = entry
                same_refs = all(
                    (
                        p.w1 is r[0]
                        and p.b1 is r[1]
                        and p.w2 is r[2]
                        and p.b2 is r[3]
                        and p.feat_mean is r[4]
                        and p.feat_inv_std is r[5]
                    )
                    for p, r in zip(probes, arr_refs)
                )
                if not same_refs:
                    entry = None

            if entry is None:
                arr_refs = tuple(
                    (p.w1, p.b1, p.w2, p.b2, p.feat_mean, p.feat_inv_std) for p in probes
                )
                w1_parts: list[np.ndarray] = []
                b1_parts: list[np.ndarray] = []
                slices = []
                offset = 0
                for p in probes:
                    w1_t, b1_eff, w2_t, b2_eff = self._build_fused_probe_weights(p)
                    rows = int(w1_t.shape[0])
                    w1_parts.append(w1_t)
                    b1_parts.append(b1_eff)
                    slices.append((offset, offset + rows, w2_t, b2_eff))
                    offset += rows
                w1_stack = np.ascontiguousarray(np.vstack(w1_parts), dtype=np.float32)
                b1_stack = np.ascontiguousarray(np.concatenate(b1_parts), dtype=np.float32)
                if len(self._stacked_probe_cache) >= 64:
                    self._stacked_probe_cache.clear()
                self._stacked_probe_cache[key] = (arr_refs, w1_stack, b1_stack, slices)

            pre_all = w1_stack @ h_f32
            pre_all += b1_stack
            results: list[tuple[float, float, float]] = []
            for (lo, hi, w2_t, b2_eff), (t0, t1, t2) in zip(slices, temps_list):
                seg = pre_all[lo:hi]
                if w2_t is None:
                    logits = seg
                else:
                    assert b2_eff is not None
                    np.maximum(seg, 0.0, out=seg)
                    logits = w2_t @ seg
                    logits += b2_eff
                results.append(
                    (
                        _scalar_sigmoid(float(logits[0]) / t0),
                        _scalar_sigmoid(float(logits[1]) / t1),
                        _scalar_sigmoid(float(logits[2]) / t2),
                    )
                )
            return results

        # Direct uncached path for writeable probes (100% immune to any in-place weight mutation)
        scratch: np.ndarray | None = None
        results = []
        for p, (t0, t1, t2) in zip(probes, temps_list):
            if p.standardize:
                if scratch is None:
                    scratch = np.empty_like(h_f32, dtype=np.float32)
                np.subtract(h_f32, p.feat_mean, out=scratch)
                np.multiply(scratch, p.feat_inv_std, out=scratch)
                x = scratch
            else:
                x = h_f32
            if p.arch == "linear":
                logits = x @ p.w1
                logits += p.b1
            else:
                assert p.w2 is not None and p.b2 is not None
                act = x @ p.w1
                act += p.b1
                np.maximum(act, 0.0, out=act)
                logits = act @ p.w2
                logits += p.b2
            results.append(
                (
                    _scalar_sigmoid(float(logits[0]) / t0),
                    _scalar_sigmoid(float(logits[1]) / t1),
                    _scalar_sigmoid(float(logits[2]) / t2),
                )
            )
        return results

    def fan_out_queries(
        self,
        q0: np.ndarray,
        mounted_cartridges: Sequence[MountedCartridge],
        *,
        embedder_id: str | None = None,
        embedder_weight_sha256: str | None = None,
    ) -> FanOutResult:
        """Compute `N` independent micro-projections `q_{c_i} = f_{c_i}(q_0)` — NEVER sums adapters.

        Read-only: NEVER mutates `q0`.
        """
        t0 = time.perf_counter()
        q0_arr = np.asarray(q0, dtype=np.float32)
        if q0_arr.ndim != 1:
            raise ValueError(f"fan_out_queries expects 1D query vector q0, got shape {q0_arr.shape}")
        if not np.all(np.isfinite(q0_arr)):
            raise ValueError("q0 contains non-finite values (NaN or Inf)")
        q0_n2 = float(np.dot(q0_arr, q0_arr))
        is_nonzero = q0_n2 > 1e-24
        if is_nonzero:
            q0_norm = (q0_arr * (1.0 / math.sqrt(q0_n2))).astype(np.float32, copy=False)
        else:
            q0_norm = np.zeros_like(q0_arr, dtype=np.float32)
        q0_norm.setflags(write=False)
        q0_dim = int(q0_norm.shape[0])

        per_cartridge: dict[str, CartridgeQueryProjection] = {}
        for mc in mounted_cartridges:
            cid = str(mc.cartridge_id)
            if cid in per_cartridge:
                raise ValueError(f"Duplicate cartridge_id in mounted_cartridges: {cid!r}")
            tombstones = mc.kvlayer_signals.tombstoned_block_ids if mc.kvlayer_signals is not None else frozenset()
            adapter = mc.sidecar.query_adapter if mc.sidecar is not None else None
            if adapter is None:
                per_cartridge[cid] = CartridgeQueryProjection(
                    cartridge_id=cid,
                    query_vector=q0_norm.copy(),
                    adapter_applied=False,
                    embedder_mismatch_bypassed=False,
                    cos_to_q0=1.0 if is_nonzero else 0.0,
                    score_mean=0.0,
                    score_std=1.0,
                    tombstoned_block_ids=tombstones,
                )
                continue

            if adapter.dim != q0_dim:
                # Dimension mismatch cleanly falls back to q0 without crashing
                per_cartridge[cid] = CartridgeQueryProjection(
                    cartridge_id=cid,
                    query_vector=q0_norm.copy(),
                    adapter_applied=False,
                    embedder_mismatch_bypassed=True,
                    cos_to_q0=1.0 if is_nonzero else 0.0,
                    score_mean=0.0,
                    score_std=1.0,
                    tombstoned_block_ids=tombstones,
                )
                continue

            compatible = adapter.is_embedder_compatible(
                embedder_id=embedder_id,
                embedder_weight_sha256=embedder_weight_sha256,
            )
            if not compatible:
                q_c = q0_norm.copy()
                cos_val = 1.0 if is_nonzero else 0.0
                applied = False
            elif adapter.alpha <= 0.0 or not is_nonzero:
                q_c = q0_norm.copy()
                cos_val = 1.0 if is_nonzero else 0.0
                applied = False
            else:
                q_c, cos_val, applied = adapter._project_1d_unit_with_cos(q0_norm)

            per_cartridge[cid] = CartridgeQueryProjection(
                cartridge_id=cid,
                query_vector=q_c,
                adapter_applied=applied,
                embedder_mismatch_bypassed=not compatible,
                cos_to_q0=cos_val,
                score_mean=float(adapter.score_mean) if compatible else 0.0,
                score_std=float(adapter.score_std) if compatible else 1.0,
                tombstoned_block_ids=tombstones,
            )

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return FanOutResult(
            q0_norm=q0_norm,
            per_cartridge=per_cartridge,
            latency_ms=lat_ms,
        )

    def merge_ranked_candidates(
        self,
        candidates: Sequence[CandidateBlock],
        mounted_cartridges: Sequence[MountedCartridge],
        *,
        top_k: int = 10,
        kvlayer_signals: Mapping[str, KVLayerSignals] | None = None,
        fan_out: FanOutResult | None = None,
    ) -> MergeResult:
        """Apply per-cartridge z-score normalization, live `.kvlayer` tombstone filtering (`0%` stale reads),
        and deterministic freshness tie-breaking during global top-k merge.
        """
        stats_by_cid: dict[str, tuple[float, float]] = {}
        mount_order_by_cid: dict[str, int] = {}
        tombstones_by_cid: dict[str, set[str]] = {}

        for idx, mc in enumerate(mounted_cartridges):
            cid = str(mc.cartridge_id)
            if cid in mount_order_by_cid:
                raise ValueError(f"Duplicate cartridge_id in mounted_cartridges: {cid!r}")
            mount_order_by_cid[cid] = int(mc.mount_order if mc.mount_order is not None else idx)
            if fan_out is not None and cid in fan_out.per_cartridge:
                proj = fan_out.per_cartridge[cid]
                stats_by_cid[cid] = (
                    float(proj.score_mean),
                    float(max(proj.score_std, DEFAULT_SCORE_STD_FLOOR)),
                )
            elif mc.sidecar is not None and mc.sidecar.query_adapter is not None:
                stats_by_cid[cid] = (
                    float(mc.sidecar.query_adapter.score_mean),
                    float(max(mc.sidecar.query_adapter.score_std, DEFAULT_SCORE_STD_FLOOR)),
                )
            else:
                stats_by_cid[cid] = (0.0, 1.0)
            ts = set(mc.kvlayer_signals.tombstoned_block_ids) if mc.kvlayer_signals is not None else set()
            if kvlayer_signals and cid in kvlayer_signals:
                ts.update(kvlayer_signals[cid].tombstoned_block_ids)
            tombstones_by_cid[cid] = ts

        if kvlayer_signals:
            for cid_raw, sig in kvlayer_signals.items():
                cid_str = str(cid_raw)
                if cid_str not in tombstones_by_cid:
                    tombstones_by_cid[cid_str] = set(sig.tombstoned_block_ids)

        # Also collect implicit tombstones declared by live `.kvlayer` replacement candidates
        for cand in candidates:
            if cand.is_kvlayer and cand.replaces_block_id:
                tombstones_by_cid.setdefault(str(cand.cartridge_id), set()).add(str(cand.replaces_block_id))

        filtered_stale = 0
        merged: list[MergedCandidate] = []
        for cand in candidates:
            cid = str(cand.cartridge_id)
            if (not cand.is_kvlayer) and (str(cand.block_id) in tombstones_by_cid.get(cid, set())):
                filtered_stale += 1
                continue
            mu_c, sigma_c = stats_by_cid.get(cid, (0.0, 1.0))
            z = (float(cand.raw_score) - mu_c) / max(sigma_c, DEFAULT_SCORE_STD_FLOOR)
            merged.append(
                MergedCandidate(
                    block_id=str(cand.block_id),
                    cartridge_id=cid,
                    raw_score=float(cand.raw_score),
                    z_score=float(z),
                    is_kvlayer=bool(cand.is_kvlayer),
                    freshness_rank=int(cand.freshness_rank),
                    mount_order=mount_order_by_cid.get(cid, 1_000_000),
                    metadata=dict(cand.metadata),
                )
            )

        # Deterministic sort: z-score desc, live .kvlayer freshness tie-break, raw_score desc, mount_order asc
        merged.sort(
            key=lambda m: (
                -round(m.z_score, 6),
                0 if m.is_kvlayer else 1,
                -m.freshness_rank,
                -round(m.raw_score, 6),
                m.mount_order,
                m.block_id,
            )
        )
        k = max(0, int(top_k))
        return MergeResult(
            candidates=merged[:k],
            filtered_stale_count=filtered_stale,
            total_input_count=len(candidates),
        )

    def arbitrate(
        self,
        h_l8: np.ndarray,
        mounted_cartridges: Sequence[MountedCartridge],
        global_probe: ReadOnlyHopProbe,
        *,
        kvlayer_signals: Mapping[str, KVLayerSignals] | None = None,
        lexical_l0_hits: Mapping[str, int] | None = None,
        hop_index: int = 0,
        delta_blocks: int | None = None,
        runtime_model_id: str | None = None,
        runtime_layer_offset: int | None = -8,
        top_m: int | None = None,
        global_probe_temperatures: Sequence[float] = (1.0, 1.0, 1.0),
    ) -> ArbitrationDecision:
        """Deterministic multi-cartridge `L-8` probe arbitration (Rules 1-4).

        Read-only: NEVER mutates `h_l8`. Gracefully falls back to `global_probe` for any
        cartridge missing a local probe or with mismatched `hidden_size`/`model_id`/`layer_offset`.
        """
        t0 = time.perf_counter()
        h_arr = np.asarray(h_l8)
        if h_arr.ndim != 1:
            raise ValueError(f"arbitrate expects 1D hidden state h_l8, got shape {h_arr.shape}")
        h_f32 = np.asarray(h_arr, dtype=np.float32)
        if not np.all(np.isfinite(h_f32)):
            raise ValueError("h_l8 contains non-finite values (NaN or Inf)")
        h_dim = int(h_f32.shape[0])
        if global_probe.hidden_size != h_dim:
            raise ValueError(f"Expected global_probe hidden_size={global_probe.hidden_size}, got {h_dim}")

        h_idx = int(hop_index)
        if h_idx < 0:
            raise ValueError(f"hop_index must be >= 0, got {h_idx}")

        g_temps = _validate_temperatures(global_probe_temperatures, name="global_probe_temperatures")
        eff_model_id = runtime_model_id if runtime_model_id is not None else (global_probe.model_id or None)

        cfg = self.config
        eff_top_m = cfg.top_m if top_m is None else max(0, int(top_m))
        sig_override = kvlayer_signals or {}
        l0_override = lexical_l0_hits or {}

        # Collect P_global + all compatible cartridge probes
        probes_to_run: list[ReadOnlyHopProbe] = [global_probe]
        temps_to_run: list[tuple[float, float, float]] = [g_temps]
        cartridge_meta: list[tuple[str, int, KVLayerSignals, int, bool, int, str | None]] = []
        seen_cids: set[str] = set()
        any_exact_symbol_hit = False

        for idx, mc in enumerate(mounted_cartridges):
            cid = str(mc.cartridge_id)
            if cid in seen_cids:
                raise ValueError(f"Duplicate cartridge_id in mounted_cartridges: {cid!r}")
            seen_cids.add(cid)
            m_order = int(mc.mount_order if mc.mount_order is not None else idx)
            sig = sig_override.get(cid, mc.kvlayer_signals)
            if sig is None:
                sig = _EMPTY_KVLAYER_SIGNALS
            l0_hits = int(l0_override.get(cid, sig.lexical_l0_hits))
            has_patch_hit = sig.has_live_patch_hit
            if sig.exact_symbol_hit:
                any_exact_symbol_hit = True

            # Check cartridge probe compatibility; fall back cleanly to P_global on any mismatch
            local_probe = mc.sidecar.l8_hop_probe if mc.sidecar is not None else None
            fallback_reason: str | None = None
            if local_probe is None:
                fallback_reason = "no_local_probe"
            elif local_probe.hidden_size != h_dim:
                fallback_reason = f"hidden_size_mismatch:{local_probe.hidden_size}!={h_dim}"
            elif eff_model_id and local_probe.model_id and local_probe.model_id != eff_model_id:
                fallback_reason = f"model_id_mismatch:{local_probe.model_id}!={eff_model_id}"
            elif runtime_layer_offset is not None and local_probe.layer_offset != int(runtime_layer_offset):
                fallback_reason = f"layer_offset_mismatch:{local_probe.layer_offset}!={int(runtime_layer_offset)}"

            if fallback_reason is None:
                assert local_probe is not None and mc.sidecar is not None
                c_temps = _validate_temperatures(
                    mc.sidecar.probe_temperatures,
                    name=f"cartridge[{cid!r}].probe_temperatures",
                )
                probe_slot = len(probes_to_run)
                probes_to_run.append(local_probe)
                temps_to_run.append(c_temps)
            else:
                probe_slot = 0  # inherit P_global at slot 0

            cartridge_meta.append((cid, m_order, sig, l0_hits, has_patch_hit, probe_slot, fallback_reason))

        # Execute P_global + all compatible cartridge probes (stacked BLAS for frozen probes, direct for writeable)
        all_probs = self._eval_probes_1d(probes_to_run, temps_to_run, h_f32)
        p_suff_g, p_hop_g, p_esc_g = all_probs[0]
        global_probs = (p_suff_g, p_hop_g, p_esc_g)

        scored: list[CartridgeArbitrationScore] = []
        for cid, m_order, sig, l0_hits, has_patch_hit, probe_slot, fallback_reason in cartridge_meta:
            p_suff_c, p_hop_c, p_esc_c = all_probs[probe_slot]
            priority = p_hop_c * (1.0 - p_esc_c) + (cfg.kvlayer_bonus if has_patch_hit else 0.0)
            scored.append(
                CartridgeArbitrationScore(
                    cartridge_id=cid,
                    mount_order=m_order,
                    p_sufficient=p_suff_c,
                    p_hop_flips=p_hop_c,
                    p_escalate=p_esc_c,
                    priority=float(priority),
                    has_live_kvlayer_hit=has_patch_hit,
                    exact_symbol_hit=bool(sig.exact_symbol_hit),
                    lexical_l0_hits=l0_hits,
                    used_fallback=fallback_reason is not None,
                    fallback_reason=fallback_reason,
                )
            )

        # Strict deterministic 5-level tie-break ordering (Rule 3)
        scored.sort(
            key=lambda s: (
                -round(s.priority, 6),
                0 if s.has_live_kvlayer_hit else 1,
                -s.p_hop_flips,
                -s.lexical_l0_hits,
                s.mount_order,
                s.cartridge_id,
            )
        )

        # Rule 4: Hop Budget & Monotonic Termination
        if h_idx >= int(cfg.max_hops) or (h_idx > 0 and delta_blocks is not None and int(delta_blocks) <= 0):
            action = "answer" if p_suff_g >= float(cfg.termination_suff_threshold) else "escalate"
            reason = "rule4_hop_budget_exhausted" if h_idx >= int(cfg.max_hops) else "rule4_zero_delta_blocks"
            return ArbitrationDecision(
                action=action,
                rule_triggered=reason,
                dispatched_cartridges=[],
                ranked_cartridges=scored,
                global_probs=global_probs,
                hop_index=h_idx,
                delta_blocks=delta_blocks,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Rule 1: Joint Escalation / Unanimous Abstain
        if scored:
            min_esc_c = min(s.p_escalate for s in scored)
            joint_escalate = (
                (p_esc_g >= float(cfg.tau_esc_global))
                and (min_esc_c >= float(cfg.tau_esc_all))
                and (not any_exact_symbol_hit)
            )
        else:
            joint_escalate = (p_esc_g >= float(cfg.tau_esc_global)) and (not any_exact_symbol_hit)

        if joint_escalate:
            return ArbitrationDecision(
                action="escalate",
                rule_triggered="rule1_joint_escalate",
                dispatched_cartridges=[],
                ranked_cartridges=scored,
                global_probs=global_probs,
                hop_index=h_idx,
                delta_blocks=delta_blocks,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Rule 2: Global Early Stop with Specialist Hop Veto
        max_hop_c = max((s.p_hop_flips for s in scored), default=p_hop_g)
        if (p_suff_g >= float(cfg.tau_suff_global)) and (max_hop_c < float(cfg.tau_hop_veto)):
            return ArbitrationDecision(
                action="answer",
                rule_triggered="rule2_early_stop",
                dispatched_cartridges=[],
                ranked_cartridges=scored,
                global_probs=global_probs,
                hop_index=h_idx,
                delta_blocks=delta_blocks,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Rule 3: Targeted Top-m Dispatch (if no cartridges can be dispatched, terminate cleanly)
        dispatched = [s.cartridge_id for s in scored[:eff_top_m]]
        if not dispatched:
            action = "answer" if p_suff_g >= float(cfg.termination_suff_threshold) else "escalate"
            return ArbitrationDecision(
                action=action,
                rule_triggered="rule3_no_cartridges_to_dispatch",
                dispatched_cartridges=[],
                ranked_cartridges=scored,
                global_probs=global_probs,
                hop_index=h_idx,
                delta_blocks=delta_blocks,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return ArbitrationDecision(
            action="hop",
            rule_triggered="rule3_targeted_hop",
            dispatched_cartridges=dispatched,
            ranked_cartridges=scored,
            global_probs=global_probs,
            hop_index=h_idx,
            delta_blocks=delta_blocks,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


__all__ = [
    "DEFAULT_MAX_OOD_DELTA_MU",
    "DEFAULT_MAX_RESIDUAL_RATIO",
    "DEFAULT_MIN_COSINE",
    "MAX_SIDECAR_BYTES",
    "SIDECAR_DIRNAME",
    "SIDECAR_SCHEMA",
    "AliasGraph",
    "ArbitrationConfig",
    "ArbitrationDecision",
    "CandidateBlock",
    "CartridgeArbitrationScore",
    "CartridgeQueryAdapter",
    "CartridgeQueryProjection",
    "CartridgeSidecarBundle",
    "FanOutResult",
    "KVLayerSignals",
    "MergeResult",
    "MergedCandidate",
    "MountedCartridge",
    "MultiCartridgeArbiter",
    "TenantIsolationError",
    "calibrate_probe_temperatures",
    "compute_sidecar_tenant_tag",
    "freeze_probe_weights",
    "predict_probe_proba_calibrated",
]
