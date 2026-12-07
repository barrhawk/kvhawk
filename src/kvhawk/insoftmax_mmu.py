"""KVHawk v1.2.0 — In-Softmax Centroid MMU (ZERO_TORCH_OK).

Upgrades KVHawk's Decode-Time Retrieval (`decode_time_retrieval.py`) into true
virtual-memory demand paging where **the model's own attention heads act as the
MMU (page-fault detector)** with ZERO external router weights and ZERO training:

  1. `CentroidStubBank` (`GatingKVEvict`, KVH-272):
     Stores one compact mean-K/V centroid (`k_bar_c`, `v_bar_c`, weighted by
     `log(N_c)`) per unmounted 3-bit `.kvimage` cartridge permanently inside the
     online log-sum-exp softmax denominator. Preserves exact softmax mass
     (`sum(p_live) + sum(p_stubs) == 1.0`) and exposes free per-step in-attention
     trigger scores `s_c = (q . k_bar_c) / sqrt(d) + log(N_c)` on every decode step.

  2. `NoPESalienceSelector` (`VestigeKV`, KVH-281):
     Natively operates on NoPE channels (Gemma-4 75% NoPE / 1.1T Ergo 16 Global
     NoPE layers) with zero RoPE rotation, plus Pre-RoPE / low-frequency RoPE-safe
     fallback for pure-RoPE models (Qwen2.5). Computes token salience weights so
     centroid construction can suppress BOS/sink pollution.

  3. `ShelfKVDeskPark` (`ShelfKV`, KVH-246):
     Pre-allocated parked desk slots for `< 1 ms` non-destructive `.kvimage`
     page-in splices with ZERO Chain-of-Thought (CoT) token eviction. Splicing a
     cartridge atomically replaces its centroid stub with the real 3-bit tokens
     in the parked slot without reallocating the live KV desk or interrupting
     generation.

  4. `CompAbstainGate` (`CompAbstain`, KVH-279):
     Confidence-calibrated abstention gate combining in-softmax centroid attention
     mass `p_c`, top-1 vs top-2 logit margin, cross-stub z-score, and optional
     token Shannon entropy `H(p_t)`. Fires `PAGE_IN` when a cartridge crosses the
     confidence floor, and emits `ABSTAIN` (suppressing false page-ins) when the
     model is uncertain but no unmounted cartridge matches.

Strict invariant: ZERO_TORCH_OK — never imports `torch` or `triton` at module load.
"""
from __future__ import annotations

import math
import time
from collections import UserDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence

import numpy as np

from kvhawk.decode_time_retrieval import shannon_entropy_bits


# ---------------------------------------------------------------------------
# Helpers (pure NumPy, numerically stable)
# ---------------------------------------------------------------------------


def _logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Numerically stable log-sum-exp in float32/float64."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[axis] == 0:
        out_shape = list(arr.shape)
        if keepdims:
            out_shape[axis] = 1
        else:
            out_shape.pop(axis)
        return np.full(out_shape, -np.inf, dtype=np.float64)
    m = np.max(arr, axis=axis, keepdims=True)
    # Guard against all -inf slices
    safe_m = np.where(np.isfinite(m), m, 0.0)
    res = safe_m + np.log(np.sum(np.exp(arr - safe_m), axis=axis, keepdims=True))
    res = np.where(np.isfinite(m), res, -np.inf)
    if not keepdims:
        res = np.squeeze(res, axis=axis)
    return res


def _quantize_int8_symmetric(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row Int8 quantization for compact centroid stub storage."""
    x = np.asarray(vec, dtype=np.float32)
    orig_ndim = x.ndim
    if orig_ndim == 1:
        x = x.reshape(1, -1)
    max_abs = np.max(np.abs(x), axis=-1, keepdims=True)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.rint(x / scales).clip(-127, 127).astype(np.int8)
    if orig_ndim == 1:
        return q.reshape(-1), scales.reshape(())
    return q, scales.squeeze(-1)


def _dequantize_int8_symmetric(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    if q.ndim == 1:
        return (q.astype(np.float32) * float(scales)).astype(np.float32)
    return (q.astype(np.float32) * scales.astype(np.float32)[..., None]).astype(np.float32)


def _expand_gqa(kv: np.ndarray, num_q_heads: int, kv_head_axis: int) -> np.ndarray:
    """Repeat KV heads to match `num_q_heads` for Grouped-Query Attention (GQA)."""
    num_kv_heads = kv.shape[kv_head_axis]
    if num_kv_heads == num_q_heads:
        return kv
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
        )
    repeats = num_q_heads // num_kv_heads
    return np.repeat(kv, repeats=repeats, axis=kv_head_axis)


# ---------------------------------------------------------------------------
# 1. NoPESalienceSelector (VestigeKV, KVH-281)
# ---------------------------------------------------------------------------


class NoPEMode(str, Enum):
    """Supported channel selection modes for position-invariant centroid routing."""

    GEMMA4_NOPE = "gemma4_nope"          # Partial RoPE (e.g. 25% RoPE, 75% NoPE tail)
    ERGO_GLOBAL_NOPE = "ergo_global_nope"  # 100% NoPE global layers (zero RoPE rotation)
    PRE_ROPE = "pre_rope"                # Pure-RoPE models (Qwen2.5) captured before RoPE
    LOW_FREQ_ROPE = "low_freq_rope"      # Post-RoPE fallback: lowest-frequency tail pairs


@dataclass(frozen=True)
class NoPESalienceConfig:
    """Configuration for `NoPESalienceSelector` (`VestigeKV`, KVH-281)."""

    mode: NoPEMode = NoPEMode.GEMMA4_NOPE
    head_dim: int = 256
    rope_fraction: float = 0.25          # For GEMMA4_NOPE: first 25% RoPE, last 75% NoPE
    low_freq_fraction: float = 0.25      # For LOW_FREQ_ROPE: lowest 25% frequency pairs
    bos_strip: int = 1                   # Strip leading BOS attention sink(s)
    salience_weighting: str = "uniform"  # "uniform" | "vestige_norm" | "vestige_centered"
    salience_temperature: float = 1.0


class NoPESalienceSelector:
    """Extracts position-invariant NoPE (or Pre-RoPE / low-freq RoPE) channels (`KVH-281`).

    - On Gemma-4 global layers (partial RoPE, 75% NoPE) and Ergo 1.1T (16 Global NoPE
      layers), operates directly on the unrotated NoPE channel subspace with zero phase
      drift across arbitrary sequence positions.
    - On pure-RoPE models (e.g. Qwen2.5-Coder-7B), supports exact Pre-RoPE capture
      (`PRE_ROPE`) or post-RoPE lowest-frequency channel extraction (`LOW_FREQ_ROPE`,
      exploiting `theta_i = base^(-2i/d)` in `rotate_half` layout).
    """

    def __init__(self, config: NoPESalienceConfig | None = None) -> None:
        self.config = config or NoPESalienceConfig()
        self._channel_indices = self._compute_channel_indices()
        self._corpus_mean: np.ndarray | None = None
        self._boilerplate_basis: np.ndarray | None = None

    def fit_boilerplate_subspace(
        self,
        k_corpus: np.ndarray,
        *,
        rank: int = 4,
    ) -> None:
        """Fit training-free corpus DC mean + top-`rank` boilerplate SVD directions (`KVH-281`).

        Suppresses shared syntax/anisotropy directions (e.g., `def`, `return`, indentation)
        purely from the unmounted cartridge keys so unique file/symbol identities dominate.
        """
        k = np.asarray(k_corpus, dtype=np.float32)
        if k.ndim == 2:
            k = k[:, None, :]
        if k.shape[-1] == self.config.head_dim:
            k = self.select_channels(k)
        self._corpus_mean = np.mean(k, axis=0, keepdims=True).astype(np.float32)
        centered = (k - self._corpus_mean).reshape(k.shape[0], -1)
        eff_r = min(int(rank), centered.shape[0], centered.shape[1])
        if eff_r > 0:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            self._boilerplate_basis = vt[:eff_r].astype(np.float32)
        else:
            self._boilerplate_basis = None

    def remove_boilerplate(self, k_sel: np.ndarray) -> np.ndarray:
        """Project selected NoPE keys orthogonal to the fitted corpus boilerplate subspace."""
        arr = np.asarray(k_sel, dtype=np.float32)
        if self._corpus_mean is None:
            return arr
        out = arr - self._corpus_mean
        if self._boilerplate_basis is not None:
            orig_shape = out.shape
            feat_dim = self._boilerplate_basis.shape[1]
            flat = out.reshape(-1, feat_dim)
            u = self._boilerplate_basis
            flat = flat - (flat @ u.T) @ u
            out = flat.reshape(orig_shape)
        return out.astype(np.float32, copy=False)

    def _compute_channel_indices(self) -> np.ndarray:
        d = int(self.config.head_dim)
        if d <= 0:
            raise ValueError(f"head_dim must be positive, got {d}")
        mode = NoPEMode(self.config.mode)

        if mode in (NoPEMode.ERGO_GLOBAL_NOPE, NoPEMode.PRE_ROPE):
            return np.arange(d, dtype=np.int64)

        if mode == NoPEMode.GEMMA4_NOPE:
            rope_dim = int(round(d * float(self.config.rope_fraction)))
            rope_dim = max(0, min(d - 1, rope_dim))
            return np.arange(rope_dim, d, dtype=np.int64)

        if mode == NoPEMode.LOW_FREQ_ROPE:
            # In HuggingFace `rotate_half` RoPE layout, pair i uses dims (i, i + d//2)
            # with frequency base^(-2i/d). The lowest-frequency pairs are the tail of
            # each half: [half - k, half) and [d - k, d).
            half = d // 2
            k = max(1, int(round(half * float(self.config.low_freq_fraction))))
            k = min(half, k)
            lo_first = np.arange(half - k, half, dtype=np.int64)
            lo_second = np.arange(d - k, d, dtype=np.int64)
            return np.concatenate([lo_first, lo_second], axis=0)

        raise ValueError(f"Unsupported NoPEMode: {mode}")

    @property
    def channel_indices(self) -> np.ndarray:
        """Exact 1D integer index array of selected channels within `head_dim`."""
        return self._channel_indices.copy()

    @property
    def selected_dim(self) -> int:
        return int(self._channel_indices.shape[0])

    @property
    def is_zero_rope(self) -> bool:
        return NoPEMode(self.config.mode) in (
            NoPEMode.GEMMA4_NOPE,
            NoPEMode.ERGO_GLOBAL_NOPE,
            NoPEMode.PRE_ROPE,
        )

    def select_channels(self, x: np.ndarray) -> np.ndarray:
        """Project tensor `x` of shape `(..., head_dim)` onto selected NoPE/safe channels."""
        arr = np.asarray(x, dtype=np.float32)
        if arr.shape[-1] != self.config.head_dim:
            raise ValueError(
                f"Expected last dim {self.config.head_dim}, got shape {arr.shape}"
            )
        if self.selected_dim == self.config.head_dim:
            return arr
        return np.take(arr, self._channel_indices, axis=-1)

    def strip_bos(self, x: np.ndarray, bos_strip: int | None = None) -> np.ndarray:
        """Strip leading BOS sink token(s) along axis 0 (`N_tokens`)."""
        strip = self.config.bos_strip if bos_strip is None else int(bos_strip)
        if strip <= 0 or x.shape[0] <= strip:
            return x
        return x[strip:]

    def compute_salience_weights(
        self,
        k_tokens: np.ndarray,
        *,
        weighting: str | None = None,
    ) -> np.ndarray:
        """Compute normalized per-token VestigeKV salience weights `w ∈ R^N`, `sum(w) == 1`.

        Args:
            k_tokens: Array of shape `(N, H_kv, D_sel)` or `(N, D_sel)`.
            weighting: `"uniform"` (exact GatingKVEvict mean), `"vestige_norm"` (L2 norm),
                or `"vestige_centered"` (distance from page mean, highlighting unique
                content tokens like identifiers/constants over boilerplate).
        """
        k = np.asarray(k_tokens, dtype=np.float32)
        n = int(k.shape[0])
        if n == 0:
            raise ValueError("Cannot compute salience weights on empty token array")
        mode = weighting or self.config.salience_weighting
        if mode == "uniform" or n == 1:
            return np.full((n,), 1.0 / n, dtype=np.float32)

        flat = k.reshape(n, -1)
        if mode == "vestige_power2":
            norms = np.linalg.norm(flat, axis=1)
            mx = float(np.max(norms))
            if mx < 1e-8:
                return np.full((n,), 1.0 / n, dtype=np.float32)
            w = (norms / mx) ** 2
            w = w / np.sum(w)
            return w.astype(np.float32)
        if mode == "vestige_norm":
            raw = np.linalg.norm(flat, axis=1)
        elif mode == "vestige_centered":
            mean_v = np.mean(flat, axis=0, keepdims=True)
            raw = np.linalg.norm(flat - mean_v, axis=1)
        else:
            raise ValueError(f"Unknown salience weighting mode: {mode!r}")

        # Temperature-scaled softmax over standardized salience energies
        std = float(np.std(raw))
        if std < 1e-8:
            return np.full((n,), 1.0 / n, dtype=np.float32)
        z = (raw - float(np.mean(raw))) / (std * max(1e-3, float(self.config.salience_temperature)))
        z = z - np.max(z)
        w = np.exp(z)
        w = w / np.sum(w)
        return w.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. CentroidStubBank (GatingKVEvict, KVH-272)
# ---------------------------------------------------------------------------


@dataclass
class CentroidStub:
    """Compact mean-K/V centroid stub for one unmounted 3-bit `.kvimage` cartridge.

    Lives permanently in the online log-sum-exp softmax denominator with logit
    `s_c = (q . k_bar_c) / sqrt(d) + log(N_c)` until paged in.
    """

    cartridge_id: str
    file_path: str
    num_tokens: int               # Effective tokens N_c (after BOS strip)
    bos_strip: int
    log_mass: float               # log(N_c) softmax bias weight
    k_bar: np.ndarray             # shape (H_kv, D_sel), float32
    v_bar: np.ndarray             # shape (H_kv, D_v), float32
    k_trigger_int8: np.ndarray    # Compact 1D Int8 trigger centroid (<= 128 B target)
    k_trigger_scale: float        # fp32 scale for k_trigger_int8
    active: bool = True           # False once paged into ShelfKVDeskPark
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def stub_bytes(self) -> int:
        """Exact byte footprint of the compact off-desk trigger stub."""
        # Int8 trigger vector + fp32 scale (4B) + fp32 log_mass (4B)
        return int(self.k_trigger_int8.nbytes + 8)

    @property
    def full_centroid_bytes(self) -> int:
        """Byte footprint of full per-head fp16-equivalent (k_bar, v_bar) + log_mass."""
        return int((self.k_bar.size + self.v_bar.size) * 2 + 4)


@dataclass(frozen=True)
class OnlineSoftmaxResult:
    """Result of exact online log-sum-exp attention with active centroid stubs."""

    output: np.ndarray            # shape (H_q, D_v), float32
    lse_all: np.ndarray           # shape (H_q,), float64
    lse_live: np.ndarray          # shape (H_q,), float64
    stub_logits: np.ndarray       # shape (H_q, C_active), float32
    stub_mass: np.ndarray         # shape (H_q, C_active), float32
    live_mass: np.ndarray         # shape (H_q,), float32
    total_mass: np.ndarray        # shape (H_q,), float32 (must be ~1.0)
    active_ids: tuple[str, ...]


@dataclass(frozen=True)
class StubScoreReport:
    """Per-step MMU trigger report across all active unmounted cartridge stubs."""

    active_ids: tuple[str, ...]
    stub_logits: np.ndarray       # shape (C_active,), aggregated across heads
    stub_mass: np.ndarray         # shape (C_active,), in-softmax attention mass p_c
    raw_dots: np.ndarray          # shape (C_active,), (q . k_bar_c) / sqrt(d) without log(N_c)
    top1_id: str | None
    top1_logit: float
    top1_mass: float
    top2_id: str | None
    top2_logit: float
    margin: float                 # top1_logit - top2_logit
    zscore: float                 # (top1_logit - mean) / std across active stubs
    scoring_ms: float


class CentroidStubBank:
    """Permanent in-softmax centroid stub bank (`GatingKVEvict`, KVH-272).

    Each unmounted `.kvimage` cartridge is represented by a single mean-K/V
    centroid `(k_bar_c, v_bar_c)` with additive softmax bias `log(N_c)`.
    """

    def __init__(
        self,
        selector: NoPESalienceSelector | None = None,
        *,
        trigger_stub_dim: int = 120,
    ) -> None:
        self.selector = selector
        # 120 int8 + 4B scale + 4B log_mass = 128 B exact compact stub budget
        self.trigger_stub_dim = int(trigger_stub_dim)
        self._stubs: list[CentroidStub] = []
        self._id_to_idx: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._stubs)

    @property
    def stubs(self) -> list[CentroidStub]:
        return list(self._stubs)

    @property
    def active_stubs(self) -> list[CentroidStub]:
        return [s for s in self._stubs if s.active]

    @property
    def total_stub_bytes(self) -> int:
        return sum(s.stub_bytes for s in self._stubs)

    def get_stub(self, cartridge_id: str) -> CentroidStub:
        return self._stubs[self._id_to_idx[cartridge_id]]

    def is_active(self, cartridge_id: str) -> bool:
        return self._stubs[self._id_to_idx[cartridge_id]].active

    def deactivate_stub(self, cartridge_id: str) -> None:
        """Atomically mask out a stub when its real 3-bit cartridge is paged in."""
        self._stubs[self._id_to_idx[cartridge_id]].active = False

    def reactivate_stub(self, cartridge_id: str) -> None:
        """Re-enable a stub when a parked slot is swapped back out."""
        self._stubs[self._id_to_idx[cartridge_id]].active = True

    def reset_active_flags(self) -> None:
        for s in self._stubs:
            s.active = True

    def add_cartridge(
        self,
        cartridge_id: str,
        file_path: str,
        k_tokens: np.ndarray,
        v_tokens: np.ndarray,
        *,
        bos_strip: int | None = None,
        salience_weighting: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CentroidStub:
        """Build and register a `CentroidStub` from a cartridge's `(K, V)` tensors.

        Args:
            cartridge_id: Unique cartridge identifier.
            file_path: Source file path represented by this `.kvimage`.
            k_tokens: Shape `(N, H_kv, D)` or `(N, D)`.
            v_tokens: Shape `(N, H_kv, D_v)` or `(N, D_v)`.
            bos_strip: Leading BOS sink tokens to strip (defaults to selector config or 0).
            salience_weighting: `"uniform"` (exact GatingKVEvict identity) or
                `"vestige_norm"` / `"vestige_centered"`.
        """
        k = np.asarray(k_tokens, dtype=np.float32)
        v = np.asarray(v_tokens, dtype=np.float32)
        if k.ndim == 2:
            k = k[:, None, :]
        if v.ndim == 2:
            v = v[:, None, :]
        if k.ndim != 3 or v.ndim != 3:
            raise ValueError(f"Expected 2D or 3D K/V arrays, got K={k.shape}, V={v.shape}")
        if k.shape[0] != v.shape[0] or k.shape[1] != v.shape[1]:
            raise ValueError(f"K/V shape mismatch: K={k.shape}, V={v.shape}")

        strip = bos_strip
        if strip is None:
            strip = self.selector.config.bos_strip if self.selector is not None else 0
        if strip > 0 and k.shape[0] > strip:
            k = k[strip:]
            v = v[strip:]
        else:
            strip = 0

        if self.selector is not None:
            k_sel = self.selector.select_channels(k)
            w = self.selector.compute_salience_weights(k_sel, weighting=salience_weighting)
        else:
            k_sel = k
            w = np.full((k_sel.shape[0],), 1.0 / max(1, k_sel.shape[0]), dtype=np.float32)

        n_eff = int(k_sel.shape[0])
        if n_eff == 0:
            raise ValueError(f"Cartridge {cartridge_id!r} has 0 effective tokens")

        # Weighted mean centroid: (H_kv, D_sel) and (H_kv, D_v)
        w_b = w.reshape(n_eff, 1, 1)
        k_bar = np.sum(k_sel * w_b, axis=0).astype(np.float32)
        v_bar = np.sum(v * w_b, axis=0).astype(np.float32)
        log_mass = float(math.log(max(1, n_eff)))

        # Compact <= 128 B Int8 trigger centroid (head-averaged, truncated/padded to trigger_stub_dim)
        k_flat = np.mean(k_bar, axis=0)  # (D_sel,)
        t_dim = min(self.trigger_stub_dim, k_flat.shape[0])
        k_trig_q, k_trig_scale = _quantize_int8_symmetric(k_flat[:t_dim])

        stub = CentroidStub(
            cartridge_id=cartridge_id,
            file_path=file_path,
            num_tokens=n_eff,
            bos_strip=int(strip),
            log_mass=log_mass,
            k_bar=k_bar,
            v_bar=v_bar,
            k_trigger_int8=k_trig_q,
            k_trigger_scale=float(k_trig_scale),
            active=True,
            metadata=dict(metadata or {}),
        )
        if cartridge_id in self._id_to_idx:
            self._stubs[self._id_to_idx[cartridge_id]] = stub
        else:
            self._id_to_idx[cartridge_id] = len(self._stubs)
            self._stubs.append(stub)
        return stub

    def _gather_active(
        self, include_inactive: bool = False
    ) -> tuple[list[CentroidStub], np.ndarray, np.ndarray, np.ndarray]:
        chosen = self._stubs if include_inactive else [s for s in self._stubs if s.active]
        if not chosen:
            return [], np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        k_stack = np.stack([s.k_bar for s in chosen], axis=0)  # (C, H_kv, D_sel)
        v_stack = np.stack([s.v_bar for s in chosen], axis=0)  # (C, H_kv, D_v)
        log_m = np.array([s.log_mass for s in chosen], dtype=np.float32)  # (C,)
        return chosen, k_stack, v_stack, log_m

    def online_softmax_with_stubs(
        self,
        q: np.ndarray,
        k_live: np.ndarray,
        v_live: np.ndarray,
        *,
        scale: float | None = None,
        include_inactive: bool = False,
    ) -> OnlineSoftmaxResult:
        """Exact single-query attention over `[K_live, V_live]` + active centroid stubs.

        Args:
            q: Query vector of shape `(H_q, D)` or `(D,)`.
            k_live: Live desk keys of shape `(L_live, H_kv, D)` or `(L_live, D)`.
            v_live: Live desk values of shape `(L_live, H_kv, D_v)` or `(L_live, D_v)`.
            scale: Attention scale; defaults to `1 / sqrt(D_sel)`.
            include_inactive: If True, include deactivated stubs (for diagnostics).
        """
        q_arr = np.asarray(q, dtype=np.float32)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        kl = np.asarray(k_live, dtype=np.float32)
        vl = np.asarray(v_live, dtype=np.float32)
        if kl.ndim == 2:
            kl = kl[:, None, :]
        if vl.ndim == 2:
            vl = vl[:, None, :]

        if self.selector is not None and q_arr.shape[-1] == self.selector.config.head_dim:
            q_sel = self.selector.select_channels(q_arr)
        else:
            q_sel = q_arr
        if self.selector is not None and kl.shape[-1] == self.selector.config.head_dim:
            kl_sel = self.selector.select_channels(kl)
        else:
            kl_sel = kl

        h_q, d_sel = q_sel.shape
        inv_sqrt_d = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_sel)))

        kl_exp = _expand_gqa(kl_sel, h_q, kv_head_axis=1)  # (L_live, H_q, D_sel)
        vl_exp = _expand_gqa(vl, h_q, kv_head_axis=1)      # (L_live, H_q, D_v)

        # Live logits: (H_q, L_live)
        z_live = np.einsum("hd,lhd->hl", q_sel, kl_exp, optimize=True).astype(np.float64) * inv_sqrt_d
        lse_live = _logsumexp(z_live, axis=-1)  # (H_q,)

        chosen, k_stubs, v_stubs, log_m = self._gather_active(include_inactive=include_inactive)
        active_ids = tuple(s.cartridge_id for s in chosen)

        if not chosen:
            p_live = np.exp(z_live - lse_live[:, None])
            out = np.einsum("hl,lhv->hv", p_live, vl_exp, optimize=True).astype(np.float32)
            live_mass = np.sum(p_live, axis=-1).astype(np.float32)
            return OnlineSoftmaxResult(
                output=out,
                lse_all=lse_live,
                lse_live=lse_live,
                stub_logits=np.zeros((h_q, 0), dtype=np.float32),
                stub_mass=np.zeros((h_q, 0), dtype=np.float32),
                live_mass=live_mass,
                total_mass=live_mass,
                active_ids=active_ids,
            )

        ks_exp = _expand_gqa(k_stubs, h_q, kv_head_axis=1)  # (C, H_q, D_sel)
        vs_exp = _expand_gqa(v_stubs, h_q, kv_head_axis=1)  # (C, H_q, D_v)

        # Exact GatingKVEvict stub logits: s_c = (q . k_bar_c)/sqrt(d) + log(N_c)
        s_stubs = (
            np.einsum("hd,chd->hc", q_sel, ks_exp, optimize=True).astype(np.float64) * inv_sqrt_d
            + log_m[None, :].astype(np.float64)
        )  # (H_q, C)

        lse_stubs = _logsumexp(s_stubs, axis=-1)  # (H_q,)
        lse_all = np.logaddexp(lse_live, lse_stubs)  # (H_q,)

        p_live = np.exp(z_live - lse_all[:, None])   # (H_q, L_live)
        p_stubs = np.exp(s_stubs - lse_all[:, None])  # (H_q, C)

        o_live = np.einsum("hl,lhv->hv", p_live, vl_exp, optimize=True)
        o_stubs = np.einsum("hc,chv->hv", p_stubs, vs_exp, optimize=True)
        out = (o_live + o_stubs).astype(np.float32)

        live_mass = np.sum(p_live, axis=-1).astype(np.float32)
        stub_mass_sum = np.sum(p_stubs, axis=-1).astype(np.float32)
        total_mass = (live_mass + stub_mass_sum).astype(np.float32)

        return OnlineSoftmaxResult(
            output=out,
            lse_all=lse_all,
            lse_live=lse_live,
            stub_logits=s_stubs.astype(np.float32),
            stub_mass=p_stubs.astype(np.float32),
            live_mass=live_mass,
            total_mass=total_mass,
            active_ids=active_ids,
        )

    def merge_lse_with_stubs(
        self,
        o_live: np.ndarray,
        lse_live: np.ndarray,
        q: np.ndarray,
        *,
        scale: float | None = None,
        include_inactive: bool = False,
    ) -> OnlineSoftmaxResult:
        """FlashAttention-style O(C) online LSE merge without touching `K_live`/`V_live`.

        Given `(o_live, lse_live)` returned by the live desk attention kernel, merges
        all active centroid stubs into the softmax denominator in O(C * D) time.
        """
        q_arr = np.asarray(q, dtype=np.float32)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        o_l = np.asarray(o_live, dtype=np.float64)
        if o_l.ndim == 1:
            o_l = o_l[None, :]
        lse_l = np.asarray(lse_live, dtype=np.float64).reshape(-1)

        if self.selector is not None and q_arr.shape[-1] == self.selector.config.head_dim:
            q_sel = self.selector.select_channels(q_arr)
        else:
            q_sel = q_arr

        h_q, d_sel = q_sel.shape
        inv_sqrt_d = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_sel)))

        chosen, k_stubs, v_stubs, log_m = self._gather_active(include_inactive=include_inactive)
        active_ids = tuple(s.cartridge_id for s in chosen)
        if not chosen:
            ones = np.ones((h_q,), dtype=np.float32)
            return OnlineSoftmaxResult(
                output=o_l.astype(np.float32),
                lse_all=lse_l,
                lse_live=lse_l,
                stub_logits=np.zeros((h_q, 0), dtype=np.float32),
                stub_mass=np.zeros((h_q, 0), dtype=np.float32),
                live_mass=ones,
                total_mass=ones,
                active_ids=active_ids,
            )

        ks_exp = _expand_gqa(k_stubs, h_q, kv_head_axis=1)
        vs_exp = _expand_gqa(v_stubs, h_q, kv_head_axis=1)

        s_stubs = (
            np.einsum("hd,chd->hc", q_sel, ks_exp, optimize=True).astype(np.float64) * inv_sqrt_d
            + log_m[None, :].astype(np.float64)
        )
        lse_stubs = _logsumexp(s_stubs, axis=-1)
        lse_all = np.logaddexp(lse_l, lse_stubs)

        w_live = np.exp(lse_l - lse_all)            # (H_q,)
        p_stubs = np.exp(s_stubs - lse_all[:, None])  # (H_q, C)

        o_merged = o_l * w_live[:, None] + np.einsum("hc,chv->hv", p_stubs, vs_exp, optimize=True)
        live_mass = w_live.astype(np.float32)
        total_mass = (w_live + np.sum(p_stubs, axis=-1)).astype(np.float32)

        return OnlineSoftmaxResult(
            output=o_merged.astype(np.float32),
            lse_all=lse_all,
            lse_live=lse_l,
            stub_logits=s_stubs.astype(np.float32),
            stub_mass=p_stubs.astype(np.float32),
            live_mass=live_mass,
            total_mass=total_mass,
            active_ids=active_ids,
        )

    def score_stubs(
        self,
        q: np.ndarray,
        *,
        lse_live: np.ndarray | None = None,
        scale: float | None = None,
        head_agg: str = "max",
        include_log_mass: bool = True,
        length_normalized_ranking: bool = False,
    ) -> StubScoreReport:
        """Compute free per-step in-attention trigger scores `s_c` and softmax masses `p_c`.

        Args:
            q: Current decode query `(H_q, D)` or `(D,)`.
            lse_live: Optional live-desk log-sum-exp `(H_q,)` or scalar. If provided,
                `p_c = exp(s_c - logaddexp(lse_live, lse_stubs))` is the exact attention
                mass stolen by stub `c` from the live desk. If None, `p_c` is the softmax
                distribution over active stubs alone.
            scale: Attention scale (`1 / sqrt(d)` default).
            head_agg: `"max"` | `"mean"` | `"top2_mean"` across query heads.
            include_log_mass: If True, adds `log(N_c)` (exact GatingKVEvict formula).
        """
        t0 = time.perf_counter()
        q_arr = np.asarray(q, dtype=np.float32)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        if self.selector is not None and q_arr.shape[-1] == self.selector.config.head_dim:
            q_sel = self.selector.select_channels(q_arr)
        else:
            q_sel = q_arr

        chosen, k_stubs, _, log_m = self._gather_active(include_inactive=False)
        active_ids = tuple(s.cartridge_id for s in chosen)
        if not chosen:
            return StubScoreReport(
                active_ids=(),
                stub_logits=np.zeros((0,), dtype=np.float32),
                stub_mass=np.zeros((0,), dtype=np.float32),
                raw_dots=np.zeros((0,), dtype=np.float32),
                top1_id=None,
                top1_logit=-math.inf,
                top1_mass=0.0,
                top2_id=None,
                top2_logit=-math.inf,
                margin=0.0,
                zscore=0.0,
                scoring_ms=(time.perf_counter() - t0) * 1000.0,
            )

        h_q, d_sel = q_sel.shape
        inv_sqrt_d = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_sel)))
        ks_exp = _expand_gqa(k_stubs, h_q, kv_head_axis=1)  # (C, H_q, D_sel)

        raw_hc = np.einsum("hd,chd->hc", q_sel, ks_exp, optimize=True).astype(np.float64) * inv_sqrt_d
        s_hc = raw_hc + (log_m[None, :].astype(np.float64) if include_log_mass else 0.0)

        lse_stubs = _logsumexp(s_hc, axis=-1)  # (H_q,)
        if lse_live is not None:
            lse_l = np.broadcast_to(np.asarray(lse_live, dtype=np.float64).reshape(-1), (h_q,))
            lse_all = np.logaddexp(lse_l, lse_stubs)
        else:
            lse_all = lse_stubs
        p_hc = np.exp(s_hc - lse_all[:, None])  # (H_q, C)

        if head_agg == "max":
            agg_logits = np.max(s_hc, axis=0)
            agg_mass = np.max(p_hc, axis=0)
            agg_raw = np.max(raw_hc, axis=0)
        elif head_agg == "mean":
            agg_logits = np.mean(s_hc, axis=0)
            agg_mass = np.mean(p_hc, axis=0)
            agg_raw = np.mean(raw_hc, axis=0)
        elif head_agg == "top2_mean":
            k_top = min(2, h_q)
            agg_logits = np.mean(np.sort(s_hc, axis=0)[-k_top:], axis=0)
            agg_mass = np.mean(np.sort(p_hc, axis=0)[-k_top:], axis=0)
            agg_raw = np.mean(np.sort(raw_hc, axis=0)[-k_top:], axis=0)
        else:
            raise ValueError(f"Unsupported head_agg: {head_agg!r}")

        rank_vec = agg_raw if length_normalized_ranking else agg_logits
        order = np.argsort(rank_vec)[::-1]
        i1 = int(order[0])
        top1_id = active_ids[i1]
        top1_logit = float(rank_vec[i1])
        top1_mass = float(agg_mass[i1])

        if len(order) >= 2:
            i2 = int(order[1])
            top2_id: str | None = active_ids[i2]
            top2_logit = float(rank_vec[i2])
            margin = top1_logit - top2_logit
        else:
            top2_id = None
            top2_logit = -math.inf
            margin = float("inf")

        if len(rank_vec) >= 2:
            std = float(np.std(rank_vec))
            zscore = (top1_logit - float(np.mean(rank_vec))) / std if std > 1e-8 else 0.0
        else:
            zscore = 0.0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return StubScoreReport(
            active_ids=active_ids,
            stub_logits=agg_logits.astype(np.float32),
            stub_mass=agg_mass.astype(np.float32),
            raw_dots=agg_raw.astype(np.float32),
            top1_id=top1_id,
            top1_logit=top1_logit,
            top1_mass=top1_mass,
            top2_id=top2_id,
            top2_logit=top2_logit,
            margin=float(margin),
            zscore=float(zscore),
            scoring_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# 3. ShelfKVDeskPark (ShelfKV, KVH-246) — Non-Destructive Slot Parking
# ---------------------------------------------------------------------------


@dataclass
class ParkedSlot:
    """Metadata for one pre-allocated non-destructive GPU/CPU desk slot."""

    slot_id: int
    capacity_tokens: int
    virtual_pos_start: int
    cartridge_id: str | None = None
    valid_tokens: int = 0
    mount_step: int = -1
    last_hit_step: int = -1

    @property
    def is_empty(self) -> bool:
        return self.cartridge_id is None


@dataclass(frozen=True)
class ShelfSpliceResult:
    """Record of one `< 1 ms` non-destructive `.kvimage` splice into a parked slot."""

    slot_id: int
    cartridge_id: str
    tokens_spliced: int
    truncated_tokens: int
    evicted_parked_cartridge_id: str | None
    virtual_pos_start: int
    splice_ms: float
    cot_tokens_evicted: int = 0  # Structural invariant: ALWAYS 0


class ShelfKVDeskPark:
    """Pre-allocated non-destructive desk slot pool (`ShelfKV`, KVH-246).

    Live prompt + CoT tokens occupy `[0, live_reserved_tokens)` and are NEVER
    evicted. Paged-in 3-bit `.kvimage` cartridges are spliced directly into a
    pre-allocated parked slot `[virtual_pos_start, virtual_pos_start + capacity)`
    in `< 1 ms` without reallocating the live KV tensor or interrupting decode.
    """

    def __init__(
        self,
        num_slots: int = 4,
        slot_capacity_tokens: int = 512,
        *,
        live_reserved_tokens: int = 4096,
        allocate_cpu_buffers: bool = False,
        num_kv_heads: int = 1,
        head_dim: int = 64,
        v_head_dim: int | None = None,
    ) -> None:
        if num_slots < 1:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        if slot_capacity_tokens < 1:
            raise ValueError(f"slot_capacity_tokens must be >= 1, got {slot_capacity_tokens}")
        self.num_slots = int(num_slots)
        self.slot_capacity_tokens = int(slot_capacity_tokens)
        self.live_reserved_tokens = int(live_reserved_tokens)
        self.slots: list[ParkedSlot] = [
            ParkedSlot(
                slot_id=i,
                capacity_tokens=self.slot_capacity_tokens,
                virtual_pos_start=self.live_reserved_tokens + i * self.slot_capacity_tokens,
            )
            for i in range(self.num_slots)
        ]
        self._cot_tokens_evicted: int = 0
        self.splice_history: list[ShelfSpliceResult] = []

        self._k_buf: np.ndarray | None = None
        self._v_buf: np.ndarray | None = None
        if allocate_cpu_buffers:
            vd = int(v_head_dim) if v_head_dim is not None else int(head_dim)
            self._k_buf = np.zeros(
                (self.num_slots, self.slot_capacity_tokens, int(num_kv_heads), int(head_dim)),
                dtype=np.float32,
            )
            self._v_buf = np.zeros(
                (self.num_slots, self.slot_capacity_tokens, int(num_kv_heads), vd),
                dtype=np.float32,
            )

    @property
    def total_cot_tokens_evicted(self) -> int:
        return self._cot_tokens_evicted

    @property
    def mounted_cartridge_ids(self) -> set[str]:
        return {s.cartridge_id for s in self.slots if s.cartridge_id is not None}

    def reset(self) -> None:
        for s in self.slots:
            s.cartridge_id = None
            s.valid_tokens = 0
            s.mount_step = -1
            s.last_hit_step = -1
        self.splice_history.clear()
        self._cot_tokens_evicted = 0

    def _select_target_slot(self) -> ParkedSlot:
        for s in self.slots:
            if s.is_empty:
                return s
        # All parked slots full -> evict LRU parked slot (NEVER touches live CoT!)
        return min(self.slots, key=lambda s: (s.last_hit_step, s.mount_step, s.slot_id))

    def splice(
        self,
        cartridge_id: str,
        *,
        step_idx: int,
        num_tokens: int | None = None,
        k_page: np.ndarray | None = None,
        v_page: np.ndarray | None = None,
        splice_fn: Callable[[int, int], None] | None = None,
    ) -> ShelfSpliceResult:
        """Splice an unmounted `.kvimage` cartridge into a pre-allocated parked slot."""
        t0 = time.perf_counter()

        # If already mounted, touch LRU timestamp and return O(1) hit
        for s in self.slots:
            if s.cartridge_id == cartridge_id:
                s.last_hit_step = int(step_idx)
                return ShelfSpliceResult(
                    slot_id=s.slot_id,
                    cartridge_id=cartridge_id,
                    tokens_spliced=s.valid_tokens,
                    truncated_tokens=0,
                    evicted_parked_cartridge_id=None,
                    virtual_pos_start=s.virtual_pos_start,
                    splice_ms=(time.perf_counter() - t0) * 1000.0,
                    cot_tokens_evicted=0,
                )

        slot = self._select_target_slot()
        evicted_id = slot.cartridge_id

        if k_page is not None:
            kp = np.asarray(k_page, dtype=np.float32)
            if kp.ndim == 2:
                kp = kp[:, None, :]
            raw_tokens = int(kp.shape[0])
        elif num_tokens is not None:
            kp = None
            raw_tokens = int(num_tokens)
        else:
            raise ValueError("Must supply either `k_page` or `num_tokens`")

        n_copy = min(raw_tokens, slot.capacity_tokens)
        truncated = max(0, raw_tokens - n_copy)

        if self._k_buf is not None and kp is not None:
            self._k_buf[slot.slot_id, :n_copy] = kp[:n_copy]
        if self._v_buf is not None and v_page is not None:
            vp = np.asarray(v_page, dtype=np.float32)
            if vp.ndim == 2:
                vp = vp[:, None, :]
            self._v_buf[slot.slot_id, :n_copy] = vp[:n_copy]

        if splice_fn is not None:
            splice_fn(slot.slot_id, n_copy)

        slot.cartridge_id = cartridge_id
        slot.valid_tokens = n_copy
        slot.mount_step = int(step_idx)
        slot.last_hit_step = int(step_idx)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res = ShelfSpliceResult(
            slot_id=slot.slot_id,
            cartridge_id=cartridge_id,
            tokens_spliced=n_copy,
            truncated_tokens=truncated,
            evicted_parked_cartridge_id=evicted_id,
            virtual_pos_start=slot.virtual_pos_start,
            splice_ms=elapsed_ms,
            cot_tokens_evicted=0,
        )
        self.splice_history.append(res)
        return res

    def get_active_kv_cpu(self) -> tuple[np.ndarray, np.ndarray]:
        """Return concatenated valid `(K, V)` across all mounted CPU parked slots."""
        if self._k_buf is None or self._v_buf is None:
            raise RuntimeError("CPU buffers were not allocated (`allocate_cpu_buffers=True` required)")
        ks: list[np.ndarray] = []
        vs: list[np.ndarray] = []
        for s in self.slots:
            if s.cartridge_id is not None and s.valid_tokens > 0:
                ks.append(self._k_buf[s.slot_id, : s.valid_tokens])
                vs.append(self._v_buf[s.slot_id, : s.valid_tokens])
        if not ks:
            h_kv, d_k = self._k_buf.shape[2], self._k_buf.shape[3]
            d_v = self._v_buf.shape[3]
            return (
                np.zeros((0, h_kv, d_k), dtype=np.float32),
                np.zeros((0, h_kv, d_v), dtype=np.float32),
            )
        return np.concatenate(ks, axis=0), np.concatenate(vs, axis=0)


# ---------------------------------------------------------------------------
# 4. CompAbstainGate (CompAbstain, KVH-279)
# ---------------------------------------------------------------------------


class MMUAction(str, Enum):
    CONTINUE = "continue"
    PAGE_IN = "page_in"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class CompAbstainConfig:
    """Thresholds for `CompAbstainGate` (`CompAbstain`, KVH-279)."""

    tau_mass: float = 0.05           # Minimum centroid softmax attention mass p_c
    tau_margin: float = 0.35         # Minimum top-1 minus top-2 stub logit margin
    tau_zscore: float = 1.25         # Minimum z-score across >= 3 active stubs
    tau_entropy_bits: float = 0.80   # Token Shannon entropy threshold (bits)
    require_entropy: bool = False    # If True, only page-in when entropy >= tau_entropy_bits
    max_page_ins: int = 2
    cooldown_steps: int = 4
    min_step: int = 0


@dataclass(frozen=True)
class AbstainDecision:
    action: MMUAction
    reason: str
    selected_cartridge_id: str | None
    top1_mass: float
    margin: float
    zscore: float
    entropy_bits: float


class CompAbstainGate:
    """Confidence-calibrated abstention gate (`CompAbstain`, KVH-279).

    Suppresses false page-ins on negative probes where the answer is NOT in any
    unmounted cartridge: if no centroid stub clears `(tau_mass, tau_margin, tau_zscore)`,
    the gate abstains cleanly instead of splicing an irrelevant `.kvimage`.
    """

    def __init__(self, config: CompAbstainConfig | None = None) -> None:
        self.config = config or CompAbstainConfig()
        self.reset()

    def reset(self) -> None:
        self.total_steps: int = 0
        self.page_ins_done: int = 0
        self.abstentions: int = 0
        self.last_page_in_step: int = -10_000

    def evaluate(
        self,
        report: StubScoreReport,
        *,
        step_idx: int,
        logits: np.ndarray | None = None,
        entropy_bits: float | None = None,
    ) -> AbstainDecision:
        cfg = self.config
        self.total_steps += 1

        if entropy_bits is not None:
            h_bits = float(entropy_bits)
        elif logits is not None:
            h_bits = float(shannon_entropy_bits(logits))
        else:
            h_bits = 0.0

        if report.top1_id is None:
            return AbstainDecision(
                action=MMUAction.CONTINUE,
                reason="no_active_stubs",
                selected_cartridge_id=None,
                top1_mass=0.0,
                margin=0.0,
                zscore=0.0,
                entropy_bits=h_bits,
            )

        if (
            self.page_ins_done >= cfg.max_page_ins
            or step_idx < cfg.min_step
            or (step_idx - self.last_page_in_step) < cfg.cooldown_steps
        ):
            return AbstainDecision(
                action=MMUAction.CONTINUE,
                reason="budget_or_cooldown",
                selected_cartridge_id=None,
                top1_mass=report.top1_mass,
                margin=report.margin,
                zscore=report.zscore,
                entropy_bits=h_bits,
            )

        n_active = len(report.active_ids)
        mass_ok = report.top1_mass >= cfg.tau_mass
        margin_ok = report.margin >= cfg.tau_margin
        zscore_ok = (report.zscore >= cfg.tau_zscore) if n_active >= 3 else True
        stub_confident = mass_ok and margin_ok and zscore_ok
        uncertain = h_bits >= cfg.tau_entropy_bits

        if cfg.require_entropy:
            if uncertain and stub_confident:
                self.page_ins_done += 1
                self.last_page_in_step = step_idx
                return AbstainDecision(
                    action=MMUAction.PAGE_IN,
                    reason="entropy_and_centroid_fault",
                    selected_cartridge_id=report.top1_id,
                    top1_mass=report.top1_mass,
                    margin=report.margin,
                    zscore=report.zscore,
                    entropy_bits=h_bits,
                )
            if uncertain and not stub_confident:
                self.abstentions += 1
                return AbstainDecision(
                    action=MMUAction.ABSTAIN,
                    reason="abstain_below_confidence_floor",
                    selected_cartridge_id=None,
                    top1_mass=report.top1_mass,
                    margin=report.margin,
                    zscore=report.zscore,
                    entropy_bits=h_bits,
                )
            return AbstainDecision(
                action=MMUAction.CONTINUE,
                reason="confident_decode",
                selected_cartridge_id=None,
                top1_mass=report.top1_mass,
                margin=report.margin,
                zscore=report.zscore,
                entropy_bits=h_bits,
            )

        # Demand-paging MMU mode: attention head centroid mass itself triggers fault
        if stub_confident:
            self.page_ins_done += 1
            self.last_page_in_step = step_idx
            return AbstainDecision(
                action=MMUAction.PAGE_IN,
                reason="insoftmax_centroid_fault",
                selected_cartridge_id=report.top1_id,
                top1_mass=report.top1_mass,
                margin=report.margin,
                zscore=report.zscore,
                entropy_bits=h_bits,
            )

        if uncertain:
            self.abstentions += 1
            return AbstainDecision(
                action=MMUAction.ABSTAIN,
                reason="abstain_no_matching_cartridge",
                selected_cartridge_id=None,
                top1_mass=report.top1_mass,
                margin=report.margin,
                zscore=report.zscore,
                entropy_bits=h_bits,
            )

        return AbstainDecision(
            action=MMUAction.CONTINUE,
            reason="below_fault_threshold",
            selected_cartridge_id=None,
            top1_mass=report.top1_mass,
            margin=report.margin,
            zscore=report.zscore,
            entropy_bits=h_bits,
        )


# ---------------------------------------------------------------------------
# 5. Unified Controller: InSoftmaxCentroidMMU
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MMUStepResult:
    """Full telemetry for one decode step through `InSoftmaxCentroidMMU`."""

    step_idx: int
    action: MMUAction
    reason: str
    selected_cartridge_id: str | None
    top1_id: str | None
    top1_logit: float
    top1_mass: float
    margin: float
    zscore: float
    entropy_bits: float
    scoring_ms: float
    splice_result: ShelfSpliceResult | None = None


class InSoftmaxCentroidMMU:
    """End-to-end In-Softmax Centroid MMU (`GatingKVEvict` + `VestigeKV` + `ShelfKV` + `CompAbstain`).

    Coordinates:
      - `NoPESalienceSelector` (`KVH-281`): position-invariant channel slicing
      - `CentroidStubBank` (`KVH-272`): in-softmax `log(N_c)` centroid stubs
      - `ShelfKVDeskPark` (`KVH-246`): `< 1 ms` non-destructive parked desk slots
      - `CompAbstainGate` (`KVH-279`): false-trigger abstention gate
    """

    def __init__(
        self,
        selector: NoPESalienceSelector | None = None,
        bank: CentroidStubBank | None = None,
        desk_park: ShelfKVDeskPark | None = None,
        gate: CompAbstainGate | None = None,
        *,
        head_agg: str = "max",
    ) -> None:
        self.selector = selector if selector is not None else NoPESalienceSelector()
        self.bank = bank if bank is not None else CentroidStubBank(selector=self.selector)
        self.desk_park = desk_park if desk_park is not None else ShelfKVDeskPark()
        self.gate = gate if gate is not None else CompAbstainGate()
        self.head_agg = str(head_agg)
        self._step_idx: int = 0
        self.history: list[MMUStepResult] = []

    def reset_decode_session(self) -> None:
        """Reset decode-time paging state while keeping registered centroid stubs."""
        self.bank.reset_active_flags()
        self.desk_park.reset()
        self.gate.reset()
        self._step_idx = 0
        self.history.clear()

    def register_cartridge(
        self,
        cartridge_id: str,
        file_path: str,
        k_tokens: np.ndarray,
        v_tokens: np.ndarray,
        *,
        bos_strip: int | None = None,
        salience_weighting: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CentroidStub:
        return self.bank.add_cartridge(
            cartridge_id=cartridge_id,
            file_path=file_path,
            k_tokens=k_tokens,
            v_tokens=v_tokens,
            bos_strip=bos_strip,
            salience_weighting=salience_weighting,
            metadata=metadata,
        )

    def step(
        self,
        q_step: np.ndarray,
        *,
        lse_live: np.ndarray | None = None,
        logits: np.ndarray | None = None,
        entropy_bits: float | None = None,
        step_idx: int | None = None,
        page_loader: Callable[[str], tuple[np.ndarray, np.ndarray]] | None = None,
        splice_fn: Callable[[str, int, int], None] | None = None,
    ) -> MMUStepResult:
        """Execute one decode-time MMU check and optional non-destructive page-in."""
        s_idx = self._step_idx if step_idx is None else int(step_idx)
        self._step_idx = s_idx + 1

        report = self.bank.score_stubs(
            q_step,
            lse_live=lse_live,
            head_agg=self.head_agg,
        )
        decision = self.gate.evaluate(
            report,
            step_idx=s_idx,
            logits=logits,
            entropy_bits=entropy_bits,
        )

        splice_res: ShelfSpliceResult | None = None
        if decision.action == MMUAction.PAGE_IN and decision.selected_cartridge_id is not None:
            cid = decision.selected_cartridge_id
            stub = self.bank.get_stub(cid)
            k_page: np.ndarray | None = None
            v_page: np.ndarray | None = None
            if page_loader is not None:
                k_page, v_page = page_loader(cid)

            cb = (
                (lambda slot_id, n_tok: splice_fn(cid, slot_id, n_tok))
                if splice_fn is not None
                else None
            )
            splice_res = self.desk_park.splice(
                cid,
                step_idx=s_idx,
                num_tokens=stub.num_tokens,
                k_page=k_page,
                v_page=v_page,
                splice_fn=cb,
            )
            # Atomically replace centroid stub with real paged-in tokens
            self.bank.deactivate_stub(cid)
            # If a previously parked cartridge was LRU-evicted, restore its stub
            if splice_res.evicted_parked_cartridge_id is not None:
                self.bank.reactivate_stub(splice_res.evicted_parked_cartridge_id)

        result = MMUStepResult(
            step_idx=s_idx,
            action=decision.action,
            reason=decision.reason,
            selected_cartridge_id=decision.selected_cartridge_id,
            top1_id=report.top1_id,
            top1_logit=report.top1_logit,
            top1_mass=report.top1_mass,
            margin=report.margin,
            zscore=report.zscore,
            entropy_bits=decision.entropy_bits,
            scoring_ms=report.scoring_ms,
            splice_result=splice_res,
        )
        self.history.append(result)
        return result


# ---------------------------------------------------------------------------
# 6. Gemma-4 KV-Sharing Splice Adapter (`KVSharingDict`, ZERO_TORCH_OK)
# ---------------------------------------------------------------------------


class KVSharingDict(UserDict):
    """Alias-preserving KV cache view for Gemma-4 KV-sharing architectures (`ZERO_TORCH_OK`).

    Stores ONLY physical (non-shared) KV layers `[0, first_kv_shared_layer_idx)` and
    resolves shared upper layers `[first_kv_shared_layer_idx, num_hidden_layers)` by
    exact object-identity aliasing to their parent physical layer (matching HuggingFace
    `Gemma4TextAttention`'s `shared_kv_states[layer_type]` contract).
    """

    def __init__(
        self,
        physical_kv: dict[int, tuple[Any, Any]],
        layer_to_parent: dict[int, int],
        parent_by_layer_type: dict[str, int],
    ) -> None:
        super().__init__()
        self._layer_to_parent: dict[int, int] = dict(layer_to_parent)
        self._parent_by_layer_type: dict[str, int] = dict(parent_by_layer_type)
        for li, kv in physical_kv.items():
            parent_li = self._layer_to_parent.get(int(li), int(li))
            if parent_li != int(li):
                raise ValueError(
                    f"Cannot materialize shared layer {li}; it must alias physical parent {parent_li}"
                )
            self.data[int(li)] = kv

    @property
    def physical_layer_count(self) -> int:
        return len(self.data)

    @property
    def logical_layer_count(self) -> int:
        return len(self._layer_to_parent)

    def resolve_layer_idx(self, layer_idx: int) -> int:
        li = int(layer_idx)
        return self._layer_to_parent.get(li, li)

    def __getitem__(self, key: int | str) -> tuple[Any, Any]:
        if isinstance(key, str):
            if key not in self._parent_by_layer_type:
                raise KeyError(f"Unknown layer_type {key!r}")
            return self.data[self._parent_by_layer_type[key]]
        return self.data[self.resolve_layer_idx(int(key))]

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            return key in self._parent_by_layer_type and self._parent_by_layer_type[key] in self.data
        if isinstance(key, int):
            return self.resolve_layer_idx(key) in self.data
        return False

    def shared_kv_states_by_type(self) -> UserDict:
        """Return a `UserDict` mapping `layer_type -> (K, V)` for HF `Gemma4TextModel`."""
        out: UserDict = UserDict()
        for ltype, parent_li in self._parent_by_layer_type.items():
            if parent_li in self.data:
                out[ltype] = self.data[parent_li]
        return out


@dataclass(frozen=True)
class Gemma4KVSharingPlan:
    """Immutable physical-vs-shared layer layout for a Gemma-4 model."""

    num_hidden_layers: int
    num_kv_shared_layers: int
    first_kv_shared_layer_idx: int
    layer_types: tuple[str, ...]
    physical_layer_indices: tuple[int, ...]
    shared_layer_indices: tuple[int, ...]
    parent_by_layer_type: dict[str, int]
    layer_to_physical_parent: dict[int, int]
    shared_to_parent: dict[int, int]
    store_full_length_kv_layers: frozenset[int]


class Gemma4KVSharingSpliceAdapter:
    """KVSharingDict-aware splice adapter for `Gemma4ForConditionalGeneration` (`ZERO_TORCH_OK`).

    Ensures that when splicing a 3-bit `.kvimage` cartridge into a Gemma-4 model with
    `num_kv_shared_layers > 0` (e.g., Gemma-4-E4B-it: 42 layers = 24 physical + 18 shared):
      1. ONLY physical layers `[0, first_kv_shared_layer_idx)` are materialized in the
         parked GPU slab and `DynamicCache(config=model.config)`.
      2. Shared upper layers `[first_kv_shared_layer_idx, num_hidden_layers)` NEVER
         allocate duplicate KV buffers; they alias the exact spliced parent physical
         layer tensors (`last physical layer of matching layer_type`).
      3. Preserves `DynamicSlidingWindowLayer` vs `DynamicLayer` types via `config` so
         sliding-window masks, `position_ids`, and `cache_position` stay synchronized.
    """

    def __init__(
        self,
        layer_types: Sequence[str],
        num_kv_shared_layers: int = 0,
    ) -> None:
        lt = tuple(str(x) for x in layer_types)
        n_layers = len(lt)
        if n_layers == 0:
            raise ValueError("layer_types must be non-empty")
        n_shared = max(0, int(num_kv_shared_layers))
        if n_shared >= n_layers:
            raise ValueError(
                f"num_kv_shared_layers ({n_shared}) must be < num_hidden_layers ({n_layers})"
            )
        first_shared = n_layers - n_shared
        prev_layers = list(lt[:first_shared])

        parent_by_type: dict[str, int] = {}
        for ltype in dict.fromkeys(prev_layers):
            parent_by_type[ltype] = len(prev_layers) - 1 - prev_layers[::-1].index(ltype)

        layer_to_parent: dict[int, int] = {}
        shared_to_parent: dict[int, int] = {}
        for i in range(n_layers):
            if i < first_shared:
                layer_to_parent[i] = i
            else:
                ltype = lt[i]
                if ltype not in parent_by_type:
                    raise ValueError(
                        f"Shared layer {i} has layer_type {ltype!r} not present in physical layers 0..{first_shared - 1}"
                    )
                p_idx = parent_by_type[ltype]
                layer_to_parent[i] = p_idx
                shared_to_parent[i] = p_idx

        self.plan = Gemma4KVSharingPlan(
            num_hidden_layers=n_layers,
            num_kv_shared_layers=n_shared,
            first_kv_shared_layer_idx=first_shared,
            layer_types=lt,
            physical_layer_indices=tuple(range(first_shared)),
            shared_layer_indices=tuple(range(first_shared, n_layers)),
            parent_by_layer_type=parent_by_type,
            layer_to_physical_parent=layer_to_parent,
            shared_to_parent=shared_to_parent,
            store_full_length_kv_layers=frozenset(parent_by_type.values()),
        )

    @classmethod
    def from_config(cls, config: Any) -> "Gemma4KVSharingSpliceAdapter":
        """Build adapter directly from a HuggingFace model config (or text_config)."""
        tc = getattr(config, "text_config", config)
        n_layers = int(getattr(tc, "num_hidden_layers", 0))
        n_shared = int(getattr(tc, "num_kv_shared_layers", 0) or 0)
        layer_types = getattr(tc, "layer_types", None)
        if not layer_types:
            layer_types = ["full_attention"] * n_layers
        return cls(layer_types=layer_types, num_kv_shared_layers=n_shared)

    def is_physical_layer(self, layer_idx: int) -> bool:
        return 0 <= int(layer_idx) < self.plan.first_kv_shared_layer_idx

    def is_shared_layer(self, layer_idx: int) -> bool:
        return self.plan.first_kv_shared_layer_idx <= int(layer_idx) < self.plan.num_hidden_layers

    def parent_layer_idx(self, layer_idx: int) -> int:
        return self.plan.layer_to_physical_parent[int(layer_idx)]

    def filter_physical_layers(
        self,
        kv_layers: Sequence[tuple[Any, Any] | None],
    ) -> dict[int, tuple[Any, Any]]:
        """Extract ONLY physical non-shared layers `[0, first_kv_shared_layer_idx)`."""
        physical: dict[int, tuple[Any, Any]] = {}
        for li in self.plan.physical_layer_indices:
            if li >= len(kv_layers):
                break
            entry = kv_layers[li]
            if entry is None:
                continue
            k, v = entry
            if k is not None and v is not None:
                physical[li] = (k, v)
        return physical

    def build_kv_sharing_dict(
        self,
        physical_kv: dict[int, tuple[Any, Any]] | Sequence[tuple[Any, Any] | None],
    ) -> KVSharingDict:
        """Build an alias-preserving `KVSharingDict` over the spliced physical layers."""
        if isinstance(physical_kv, dict):
            phys_map = {
                int(li): kv
                for li, kv in physical_kv.items()
                if self.is_physical_layer(int(li)) and kv is not None and kv[0] is not None and kv[1] is not None
            }
        else:
            phys_map = self.filter_physical_layers(physical_kv)
        return KVSharingDict(
            physical_kv=phys_map,
            layer_to_parent=self.plan.layer_to_physical_parent,
            parent_by_layer_type=self.plan.parent_by_layer_type,
        )

    def build_dynamic_cache(
        self,
        physical_kv: dict[int, tuple[Any, Any]],
        *,
        cache_cls: Any,
        config: Any | None = None,
    ) -> tuple[Any, KVSharingDict]:
        """Materialize a config-aware `DynamicCache` for physical layers + `KVSharingDict`.

        Calls `cache_cls(config=config)` when `config` is provided so HuggingFace
        `Gemma4TextModel` preserves `DynamicSlidingWindowLayer` vs `DynamicLayer`
        metadata and only populates `[0, first_kv_shared_layer_idx)`.
        """
        cache = cache_cls(config=config) if config is not None else cache_cls()
        kv_dict = self.build_kv_sharing_dict(physical_kv)
        for li in self.plan.physical_layer_indices:
            if li in kv_dict.data:
                k_view, v_view = kv_dict.data[li]
                cache.update(k_view, v_view, li)
        return cache, kv_dict


__all__ = [
    "AbstainDecision",
    "CentroidStub",
    "CentroidStubBank",
    "CompAbstainConfig",
    "CompAbstainGate",
    "Gemma4KVSharingPlan",
    "Gemma4KVSharingSpliceAdapter",
    "InSoftmaxCentroidMMU",
    "KVSharingDict",
    "MMUAction",
    "MMUStepResult",
    "NoPEMode",
    "NoPESalienceConfig",
    "NoPESalienceSelector",
    "OnlineSoftmaxResult",
    "ParkedSlot",
    "ShelfKVDeskPark",
    "ShelfSpliceResult",
    "StubScoreReport",
]
