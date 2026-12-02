"""Zero-Token Latent `L-8` Memory Paging Projector & Subconscious System-1 Hop Controller.

Pure Python stdlib + NumPy implementation (ZERO `torch`, `triton`, `transformers`,
`sklearn`, `modal`, or `colab` imports at module load time — Zero-PyTorch CPU default).

Architecture & guarantees:
  1. 100% Read-Only: projects frozen model `L-8` residual hidden states
     `h_{L-8} in R^{hidden_dim}` (e.g. `2816` for Gemma-4 26B-A4B or `1536` for E2B)
     through a compact bottleneck MLP into L2-normalized `.kvimage` query space
     `q_hat in R^{embed_dim}` (e.g. `384` for `BAAI/bge-small-en-v1.5`).
     NEVER mutates input hidden states (`0.0` mutation, `0.0` base LLM drift).
  2. Strict `< 1 MiB` (`< 1,048,576` B) Serialized Budget:
     FP16 `.npz` weights + `.json` manifest stay `<= 768 KiB` for `hidden_dim=2816`,
     `bottleneck_dim in {64, 96}`, `embed_dim=384`, with SHA-256 tamper checks and
     strict path-traversal / symlink rejection on `load()`.
  3. Zero-Token Subconscious System-1 Hop (`decode_tokens_spent == 0`):
     `SubconsciousHopController` consumes `WSMHopProbe` (`p_hop_flips`) +
     `LatentHopProjector`:
       - If `p_hop_flips < hop_threshold`: `0` tokens generated, `0` extra blocks fetched
         (`action="answer"`).
       - If `p_hop_flips >= hop_threshold`: projects `h_{L-8} -> q_hat` in `< 0.1 ms`,
         retrieves top-`K` missing blocks strictly excluding already-mounted `hop1_bids`
         and tombstoned `.kvlayer` blocks (with optional symbol-graph 1-hop expansion),
         and emits a `LatentHopPlan` ready for an O(1) `swap_pool0_slab(...)`.
  4. Exact Pure-NumPy Analytical InfoNCE + Cosine-Margin AdamW Trainer:
     `fit_latent_hop_projector(...)` trains the `< 1 MiB` head deterministically in pure
     NumPy with zero PyTorch dependency.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .hop_probe import ReadOnlyHopProbe, RoutingPolicy, _stable_sigmoid

LATENT_HOP_PROJECTOR_SCHEMA: str = "kvhawk.latent_hop_projector/v1"
MAX_PROJECTOR_SERIALIZED_BYTES: int = 1 * 1024 * 1024  # 1,048,576 B strict < 1 MiB ceiling
RECOMMENDED_FP16_BUDGET_BYTES: int = 768 * 1024  # 786,432 B (768 KiB target)
VALID_ACTIVATIONS: tuple[str, ...] = ("silu", "relu", "gelu")
_L2_NORM_EPS: float = 1e-12
_GELU_COEF: float = math.sqrt(2.0 / math.pi)
_GELU_CUBIC: float = 0.044715

# Alias matching v0.7.0 terminology ("WSMHopProbe" == ReadOnlyHopProbe)
WSMHopProbe = ReadOnlyHopProbe


# ---------------------------------------------------------------------------
# 1. Low-Level Pure-NumPy Math, Security & Hashing Helpers
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _normalize_rows_f64(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x64, axis=-1, keepdims=True)
    safe = np.where(norms > _L2_NORM_EPS, norms, 1.0)
    return np.where(norms > _L2_NORM_EPS, x64 / safe, 0.0)


def _normalize_rows_f32(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x32, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return np.where(norms > 1e-12, x32 / safe, 0.0).astype(np.float32, copy=False)


def _activation_f32(z: np.ndarray, activation: str) -> np.ndarray:
    if activation == "silu":
        zc = np.clip(z, -60.0, 60.0)
        sig = 1.0 / (1.0 + np.exp(-zc))
        return np.where(z > -60.0, z * sig, 0.0).astype(np.float32, copy=False)
    if activation == "relu":
        return np.maximum(0.0, z).astype(np.float32, copy=False)
    if activation == "gelu":
        inner = _GELU_COEF * (z + _GELU_CUBIC * (z * z * z))
        return (0.5 * z * (1.0 + np.tanh(inner))).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported activation={activation!r}; expected one of {VALID_ACTIVATIONS}")


def _activation_and_grad_f64(z: np.ndarray, activation: str) -> tuple[np.ndarray, np.ndarray]:
    z64 = np.asarray(z, dtype=np.float64)
    if activation == "silu":
        sig = _stable_sigmoid(z64)
        h = z64 * sig
        grad = sig * (1.0 + z64 * (1.0 - sig))
        return h, grad
    if activation == "relu":
        mask = (z64 > 0.0).astype(np.float64)
        return np.maximum(0.0, z64), mask
    if activation == "gelu":
        z2 = z64 * z64
        inner = _GELU_COEF * (z64 + _GELU_CUBIC * z2 * z64)
        t = np.tanh(inner)
        h = 0.5 * z64 * (1.0 + t)
        dt_dz = (1.0 - t * t) * _GELU_COEF * (1.0 + 3.0 * _GELU_CUBIC * z2)
        grad = 0.5 * (1.0 + t) + 0.5 * z64 * dt_dz
        return h, grad
    raise ValueError(f"Unsupported activation={activation!r}; expected one of {VALID_ACTIVATIONS}")


def _validate_safe_single_filename(raw_name: Any, *, field_name: str = "weights_file") -> str:
    """Strictly reject path traversal (`..`), absolute paths, subdirectories, and separators."""
    if not isinstance(raw_name, str) or not raw_name.strip() or raw_name != raw_name.strip():
        raise ValueError(f"Unsafe {field_name}: must be a clean non-empty filename string, got {raw_name!r}")
    if "\x00" in raw_name or "/" in raw_name or "\\" in raw_name:
        raise ValueError(f"Unsafe {field_name} (path separator/traversal rejected): {raw_name!r}")
    rel = Path(raw_name)
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 1 or rel.name in (".", ".."):
        raise ValueError(f"Unsafe {field_name} (path traversal rejected): {raw_name!r}")
    return rel.name


# ---------------------------------------------------------------------------
# 2. Projector Configuration & Read-Only Bottleneck Projector (`< 1 MiB`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LatentHopProjectorConfig:
    """Configuration for the read-only `< 1 MiB` `L-8` latent hop projector."""

    hidden_dim: int
    embed_dim: int = 384
    bottleneck_dim: int = 64
    activation: str = "silu"
    standardize: bool = True
    layer_offset: int = -8
    model_id: str = ""
    embedder_id: str = "BAAI/bge-small-en-v1.5"
    temperature: float = 0.07
    cosine_margin: float = 0.0
    align_weight: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if int(self.hidden_dim) <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {self.hidden_dim}")
        if int(self.embed_dim) <= 0:
            raise ValueError(f"embed_dim must be > 0, got {self.embed_dim}")
        if int(self.bottleneck_dim) <= 0:
            raise ValueError(f"bottleneck_dim must be > 0, got {self.bottleneck_dim}")
        act = str(self.activation).lower()
        if act not in VALID_ACTIVATIONS:
            raise ValueError(f"activation must be one of {VALID_ACTIVATIONS}, got {self.activation!r}")
        object.__setattr__(self, "activation", act)
        if not math.isfinite(float(self.temperature)) or float(self.temperature) <= 0.0:
            raise ValueError(f"temperature must be positive finite, got {self.temperature}")
        if not math.isfinite(float(self.cosine_margin)) or float(self.cosine_margin) < 0.0:
            raise ValueError(f"cosine_margin must be finite >= 0, got {self.cosine_margin}")
        if not math.isfinite(float(self.align_weight)) or float(self.align_weight) < 0.0:
            raise ValueError(f"align_weight must be finite >= 0, got {self.align_weight}")

        est_fp16 = self.estimated_fp16_bytes()
        if est_fp16 >= MAX_PROJECTOR_SERIALIZED_BYTES:
            raise ValueError(
                f"LatentHopProjectorConfig FP16 footprint ({est_fp16:,} B) reaches/exceeds "
                f"1 MiB ceiling ({MAX_PROJECTOR_SERIALIZED_BYTES:,} B). "
                f"Reduce bottleneck_dim={self.bottleneck_dim}."
            )

    @property
    def num_parameters(self) -> int:
        d_in = int(self.hidden_dim)
        r = int(self.bottleneck_dim)
        d_out = int(self.embed_dim)
        tot = d_in * r + r + r * d_out + d_out
        if self.standardize:
            tot += 2 * d_in
        return tot

    def estimated_fp16_bytes(self) -> int:
        """Estimated raw bytes when weight matrices are FP16 and biases/stats are FP32."""
        d_in = int(self.hidden_dim)
        r = int(self.bottleneck_dim)
        d_out = int(self.embed_dim)
        weight_bytes = (d_in * r + r * d_out) * 2
        bias_bytes = (r + d_out) * 4
        stat_bytes = (2 * d_in * 4) if self.standardize else 0
        return weight_bytes + bias_bytes + stat_bytes

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LatentHopProjectorConfig":
        if not isinstance(data, Mapping) or "hidden_dim" not in data:
            raise ValueError("LatentHopProjectorConfig payload must be a mapping containing 'hidden_dim'")
        return cls(
            hidden_dim=int(data["hidden_dim"]),
            embed_dim=int(data.get("embed_dim", 384)),
            bottleneck_dim=int(data.get("bottleneck_dim", 64)),
            activation=str(data.get("activation", "silu")),
            standardize=bool(data.get("standardize", True)),
            layer_offset=int(data.get("layer_offset", -8)),
            model_id=str(data.get("model_id", "")),
            embedder_id=str(data.get("embedder_id", "BAAI/bge-small-en-v1.5")),
            temperature=float(data.get("temperature", 0.07)),
            cosine_margin=float(data.get("cosine_margin", 0.0)),
            align_weight=float(data.get("align_weight", 0.0)),
            seed=int(data.get("seed", 42)),
        )


class LatentHopProjector:
    """Compact, read-only `< 1 MiB` bottleneck head mapping `h_{L-8} -> q_hat in R^{embed_dim}`.

    Forward pass (zero mutation to `h_l8`):
        x = (h_l8 - feat_mean) * feat_inv_std   (if `config.standardize`)
        h = act(x @ W1 + b1)                    (`r`-dim bottleneck, e.g. `64` or `96`)
        u = h @ W2 + b2
        q_hat = u / sqrt(||u||_2^2 + eps)       (unit vector in `.kvimage` embedding space)
    """

    def __init__(self, config: LatentHopProjectorConfig) -> None:
        if not isinstance(config, LatentHopProjectorConfig):
            raise TypeError(f"Expected LatentHopProjectorConfig, got {type(config).__name__}")
        self.config = config
        d_in = int(config.hidden_dim)
        r = int(config.bottleneck_dim)
        d_out = int(config.embed_dim)

        rng = np.random.default_rng(int(config.seed))
        s1 = math.sqrt(2.0 / float(d_in))
        s2 = math.sqrt(1.0 / float(r))
        self.w1: np.ndarray = np.ascontiguousarray((rng.standard_normal((d_in, r)) * s1).astype(np.float32))
        self.b1: np.ndarray = np.zeros((r,), dtype=np.float32)
        self.w2: np.ndarray = np.ascontiguousarray((rng.standard_normal((r, d_out)) * s2).astype(np.float32))
        self.b2: np.ndarray = np.zeros((d_out,), dtype=np.float32)
        self.feat_mean: np.ndarray = np.zeros((d_in,), dtype=np.float32)
        self.feat_inv_std: np.ndarray = np.ones((d_in,), dtype=np.float32)

    @property
    def hidden_dim(self) -> int:
        return int(self.config.hidden_dim)

    @property
    def embed_dim(self) -> int:
        return int(self.config.embed_dim)

    @property
    def bottleneck_dim(self) -> int:
        return int(self.config.bottleneck_dim)

    @property
    def num_parameters(self) -> int:
        return self.config.num_parameters

    def estimated_fp16_bytes(self) -> int:
        return self.config.estimated_fp16_bytes()

    def freeze(self) -> "LatentHopProjector":
        """Mark all parameter arrays strictly read-only (`flags.writeable = False`)."""
        for arr in (self.w1, self.b1, self.w2, self.b2, self.feat_mean, self.feat_inv_std):
            arr.setflags(write=False)
        return self

    def project(self, h_l8: np.ndarray) -> np.ndarray:
        """Pure-NumPy forward pass (`< 0.1 ms` single-sample CPU latency, `0.0` mutation to `h_l8`).

        Accepts 1D `(hidden_dim,)` or 2D `(N, hidden_dim)` float array (including read-only arrays)
        and returns L2-normalized `q_hat` in `float32` of shape `(embed_dim,)` or `(N, embed_dim)`.
        """
        arr = np.asarray(h_l8)
        if arr.ndim == 1:
            if arr.shape[0] != self.hidden_dim:
                raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {arr.shape[0]}")
            x = arr if arr.dtype == np.float32 else arr.astype(np.float32)
            if not bool(np.all(np.isfinite(x))):
                return np.zeros((self.embed_dim,), dtype=np.float32)
            if self.config.standardize:
                x = (x - self.feat_mean) * self.feat_inv_std
            z = x @ self.w1 + self.b1
            h = _activation_f32(z, self.config.activation)
            u = h @ self.w2 + self.b2
            u64 = u.astype(np.float64, copy=False)
            if not bool(np.all(np.isfinite(u64))):
                return np.zeros((self.embed_dim,), dtype=np.float32)
            n2 = float(np.dot(u64, u64))
            if not math.isfinite(n2) or n2 <= 1e-24:
                return np.zeros((self.embed_dim,), dtype=np.float32)
            inv_r = 1.0 / math.sqrt(n2 + _L2_NORM_EPS)
            return (u64 * inv_r).astype(np.float32)

        if arr.ndim == 2:
            if arr.shape[1] != self.hidden_dim:
                raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {arr.shape[1]}")
            if arr.shape[0] == 0:
                return np.zeros((0, self.embed_dim), dtype=np.float32)
            x = arr if arr.dtype == np.float32 else arr.astype(np.float32)
            in_finite = np.all(np.isfinite(x), axis=1, keepdims=True)
            if not bool(np.all(in_finite)):
                x = np.where(in_finite, x, 0.0)
            if self.config.standardize:
                x = (x - self.feat_mean) * self.feat_inv_std
            z = x @ self.w1 + self.b1
            h = _activation_f32(z, self.config.activation)
            u = h @ self.w2 + self.b2
            u64 = u.astype(np.float64, copy=False)
            row_finite = in_finite & np.all(np.isfinite(u64), axis=1, keepdims=True)
            u_safe = np.where(row_finite, u64, 0.0)
            n2 = np.sum(u_safe * u_safe, axis=1, keepdims=True)
            valid = row_finite & np.isfinite(n2) & (n2 > 1e-24)
            inv_r = np.where(valid, 1.0 / np.sqrt(np.where(valid, n2, 1.0) + _L2_NORM_EPS), 0.0)
            return (np.where(valid, u_safe, 0.0) * inv_r).astype(np.float32)

        raise ValueError(f"h_l8 must be 1D or 2D, got shape {arr.shape}")

    def _snapshot_weights(self) -> dict[str, np.ndarray]:
        return {
            "w1": self.w1.copy(),
            "b1": self.b1.copy(),
            "w2": self.w2.copy(),
            "b2": self.b2.copy(),
            "feat_mean": self.feat_mean.copy(),
            "feat_inv_std": self.feat_inv_std.copy(),
        }

    def _restore_weights(self, snap: Mapping[str, np.ndarray]) -> None:
        self.w1 = np.ascontiguousarray(snap["w1"].astype(np.float32, copy=True))
        self.b1 = np.ascontiguousarray(snap["b1"].astype(np.float32, copy=True))
        self.w2 = np.ascontiguousarray(snap["w2"].astype(np.float32, copy=True))
        self.b2 = np.ascontiguousarray(snap["b2"].astype(np.float32, copy=True))
        self.feat_mean = np.ascontiguousarray(snap["feat_mean"].astype(np.float32, copy=True))
        self.feat_inv_std = np.ascontiguousarray(snap["feat_inv_std"].astype(np.float32, copy=True))

    def infonce_loss_and_grads(
        self,
        h_l8_batch: np.ndarray,
        target_emb_batch: np.ndarray,
        *,
        hard_neg_emb: np.ndarray | None = None,
        temperature: float | None = None,
        cosine_margin: float | None = None,
        align_weight: float | None = None,
        already_standardized: bool = False,
        params_override: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Exact pure-NumPy InfoNCE + optional CosFace margin & cosine alignment loss and gradients.

        All forward/backward computations run in `float64` for exact analytical gradients
        (finite-difference `max_rel_err < 1e-6`, zero PyTorch dependency).

        Args:
            h_l8_batch: `(B, hidden_dim)` frozen `L-8` hidden states.
            target_emb_batch: `(B, embed_dim)` oracle missing block embeddings.
            hard_neg_emb: Optional shared `(M, embed_dim)` or per-sample `(B, K_neg, embed_dim)`
                hard-negative block embeddings (e.g. Hop-1 distractors / same-file non-oracle blocks).
            temperature: InfoNCE softmax temperature `tau > 0` (defaults to `config.temperature`).
            cosine_margin: Subtractive CosFace margin on positive cosine similarity (defaults to `config.cosine_margin`).
            align_weight: Auxiliary `mean(1 - cos(q_hat, k_pos))` weight (defaults to `config.align_weight`).
            already_standardized: If True, skips `(h - feat_mean) * feat_inv_std`.
            params_override: Optional mapping `{"w1", "b1", "w2", "b2"}` (e.g. float64 weights for gradcheck).
        """
        x_raw = np.asarray(h_l8_batch, dtype=np.float64)
        k_raw = np.asarray(target_emb_batch, dtype=np.float64)
        if x_raw.ndim != 2 or x_raw.shape[1] != self.hidden_dim:
            raise ValueError(f"h_l8_batch must have shape (B, {self.hidden_dim}), got {x_raw.shape}")
        if k_raw.ndim != 2 or k_raw.shape != (x_raw.shape[0], self.embed_dim):
            raise ValueError(f"target_emb_batch must have shape ({x_raw.shape[0]}, {self.embed_dim}), got {k_raw.shape}")
        if not (np.all(np.isfinite(x_raw)) and np.all(np.isfinite(k_raw))):
            raise ValueError("h_l8_batch and target_emb_batch must contain finite values")

        bsz = int(x_raw.shape[0])
        if bsz == 0:
            raise ValueError("Cannot compute InfoNCE loss on an empty batch")

        tau = float(self.config.temperature if temperature is None else temperature)
        margin = float(self.config.cosine_margin if cosine_margin is None else cosine_margin)
        w_align = float(self.config.align_weight if align_weight is None else align_weight)
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"temperature must be positive finite, got {tau}")
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError(f"cosine_margin must be finite >= 0, got {margin}")
        if not math.isfinite(w_align) or w_align < 0.0:
            raise ValueError(f"align_weight must be finite >= 0, got {w_align}")

        hn_2d: np.ndarray | None = None
        hn_3d: np.ndarray | None = None
        if hard_neg_emb is not None:
            hn = np.asarray(hard_neg_emb, dtype=np.float64)
            if not np.all(np.isfinite(hn)):
                raise ValueError("hard_neg_emb contains non-finite values")
            if hn.ndim == 2 and hn.shape[1] == self.embed_dim and hn.shape[0] > 0:
                hn_2d = _normalize_rows_f64(hn)
            elif hn.ndim == 3 and hn.shape[0] == bsz and hn.shape[1] > 0 and hn.shape[2] == self.embed_dim:
                hn_3d = _normalize_rows_f64(hn.reshape(-1, self.embed_dim)).reshape(bsz, hn.shape[1], self.embed_dim)
            else:
                raise ValueError(
                    f"hard_neg_emb must have shape (M, {self.embed_dim}) or ({bsz}, K_neg, {self.embed_dim}), "
                    f"got {hn.shape}"
                )

        if bsz < 2 and hn_2d is None and hn_3d is None and w_align == 0.0:
            raise ValueError("InfoNCE requires batch_size >= 2, hard_neg_emb, or align_weight > 0")

        if self.config.standardize and not already_standardized:
            x = (x_raw - self.feat_mean.astype(np.float64)) * self.feat_inv_std.astype(np.float64)
        else:
            x = x_raw

        k_pos = _normalize_rows_f64(k_raw)

        if params_override is not None:
            w1 = np.asarray(params_override["w1"], dtype=np.float64)
            b1 = np.asarray(params_override["b1"], dtype=np.float64)
            w2 = np.asarray(params_override["w2"], dtype=np.float64)
            b2 = np.asarray(params_override["b2"], dtype=np.float64)
        else:
            w1 = self.w1.astype(np.float64, copy=False)
            b1 = self.b1.astype(np.float64, copy=False)
            w2 = self.w2.astype(np.float64, copy=False)
            b2 = self.b2.astype(np.float64, copy=False)

        # Forward
        z = x @ w1 + b1
        h, act_grad = _activation_and_grad_f64(z, self.config.activation)
        u = h @ w2 + b2
        norm_sq = np.sum(u * u, axis=1, keepdims=True)
        r = np.sqrt(norm_sq + _L2_NORM_EPS)
        q = u / r

        # InfoNCE logits
        idx = np.arange(bsz)
        sim_ib = q @ k_pos.T  # (B, B)
        if margin != 0.0:
            sim_ib = sim_ib.copy()
            sim_ib[idx, idx] -= margin

        if hn_2d is not None:
            sim_hn = q @ hn_2d.T  # (B, M)
            logits = np.concatenate([sim_ib, sim_hn], axis=1) / tau
        elif hn_3d is not None:
            sim_hn = np.einsum("bd,bkd->bk", q, hn_3d)  # (B, K_neg)
            logits = np.concatenate([sim_ib, sim_hn], axis=1) / tau
        else:
            logits = sim_ib / tau

        l_max = np.max(logits, axis=1, keepdims=True)
        shifted = logits - l_max
        exp_s = np.exp(shifted)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        log_sum_exp = l_max[:, 0] + np.log(sum_exp[:, 0])
        pos_logits = logits[idx, idx]
        loss_nce = float(np.mean(log_sum_exp - pos_logits))

        # Backward through InfoNCE
        dlogits = exp_s / sum_exp
        dlogits[idx, idx] -= 1.0
        dlogits /= float(bsz)

        dq = (dlogits[:, :bsz] @ k_pos) / tau
        if hn_2d is not None:
            dq = dq + (dlogits[:, bsz:] @ hn_2d) / tau
        elif hn_3d is not None:
            dq = dq + np.einsum("bk,bkd->bd", dlogits[:, bsz:], hn_3d) / tau

        total_loss = loss_nce
        if w_align > 0.0:
            pos_cos = np.sum(q * k_pos, axis=1)
            total_loss += float(w_align * np.mean(1.0 - pos_cos))
            dq = dq - (w_align / float(bsz)) * k_pos

        # Exact Jacobian of L2 normalization q = u / sqrt(||u||^2 + eps)
        dot_gq_q = np.sum(dq * q, axis=1, keepdims=True)
        du = (dq - dot_gq_q * q) / r

        # Backward through MLP
        dw2 = h.T @ du
        db2 = np.sum(du, axis=0)
        dh = du @ w2.T
        dz = dh * act_grad
        dw1 = x.T @ dz
        db1 = np.sum(dz, axis=0)

        grads = {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2}
        return float(total_loss), grads

    def fit(
        self,
        h_l8_train: np.ndarray,
        target_emb_train: np.ndarray,
        *,
        hard_neg_emb: np.ndarray | None = None,
        h_l8_val: np.ndarray | None = None,
        target_emb_val: np.ndarray | None = None,
        epochs: int = 80,
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 64,
        temperature: float | None = None,
        cosine_margin: float | None = None,
        align_weight: float | None = None,
        grad_clip_norm: float = 5.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Deterministic pure-NumPy AdamW trainer with cosine LR decay and best-checkpoint selection."""
        x_tr = np.asarray(h_l8_train, dtype=np.float32)
        y_tr = np.asarray(target_emb_train, dtype=np.float32)
        if x_tr.ndim != 2 or x_tr.shape[1] != self.hidden_dim:
            raise ValueError(f"h_l8_train must have shape (N, {self.hidden_dim}), got {x_tr.shape}")
        if y_tr.ndim != 2 or y_tr.shape != (x_tr.shape[0], self.embed_dim):
            raise ValueError(f"target_emb_train must have shape ({x_tr.shape[0]}, {self.embed_dim}), got {y_tr.shape}")
        if not (np.all(np.isfinite(x_tr)) and np.all(np.isfinite(y_tr))):
            raise ValueError("h_l8_train and target_emb_train must contain finite values")

        n = int(x_tr.shape[0])
        if n < 2 and hard_neg_emb is None:
            raise ValueError("Training requires at least 2 samples (or explicit hard_neg_emb)")

        hn_2d: np.ndarray | None = None
        hn_3d: np.ndarray | None = None
        if hard_neg_emb is not None:
            hn = np.asarray(hard_neg_emb, dtype=np.float32)
            if not np.all(np.isfinite(hn)):
                raise ValueError("hard_neg_emb contains non-finite values")
            if hn.ndim == 2 and hn.shape[1] == self.embed_dim and hn.shape[0] > 0:
                hn_2d = _normalize_rows_f32(hn)
            elif hn.ndim == 3 and hn.shape[0] == n and hn.shape[1] > 0 and hn.shape[2] == self.embed_dim:
                hn_3d = _normalize_rows_f32(hn.reshape(-1, self.embed_dim)).reshape(n, hn.shape[1], self.embed_dim)
            else:
                raise ValueError(
                    f"hard_neg_emb must have shape (M, {self.embed_dim}) or ({n}, K_neg, {self.embed_dim}), "
                    f"got {hn.shape}"
                )

        if int(epochs) < 0:
            raise ValueError(f"epochs must be >= 0, got {epochs}")
        if not math.isfinite(float(lr)) or float(lr) <= 0.0:
            raise ValueError(f"lr must be positive finite, got {lr}")
        if not math.isfinite(float(weight_decay)) or float(weight_decay) < 0.0:
            raise ValueError(f"weight_decay must be finite >= 0, got {weight_decay}")
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        # Ensure writable copies before training (in case caller previously froze weights)
        self.w1 = np.ascontiguousarray(self.w1.astype(np.float32, copy=True))
        self.b1 = np.ascontiguousarray(self.b1.astype(np.float32, copy=True))
        self.w2 = np.ascontiguousarray(self.w2.astype(np.float32, copy=True))
        self.b2 = np.ascontiguousarray(self.b2.astype(np.float32, copy=True))

        # Fit standardization strictly on training split (never leaks validation statistics)
        if self.config.standardize:
            mean = np.mean(x_tr, axis=0, dtype=np.float64).astype(np.float32)
            std = np.std(x_tr, axis=0, dtype=np.float64).astype(np.float32)
            self.feat_mean = np.ascontiguousarray(mean)
            self.feat_inv_std = np.ascontiguousarray(
                np.where(std > 1e-6, 1.0 / np.maximum(std, 1e-6), 1.0).astype(np.float32)
            )
            x_norm = ((x_tr - self.feat_mean) * self.feat_inv_std).astype(np.float64)
        else:
            self.feat_mean = np.zeros((self.hidden_dim,), dtype=np.float32)
            self.feat_inv_std = np.ones((self.hidden_dim,), dtype=np.float32)
            x_norm = x_tr.astype(np.float64)

        y_norm = _normalize_rows_f64(y_tr)

        params_f64: dict[str, np.ndarray] = {
            "w1": self.w1.astype(np.float64, copy=True),
            "b1": self.b1.astype(np.float64, copy=True),
            "w2": self.w2.astype(np.float64, copy=True),
            "b2": self.b2.astype(np.float64, copy=True),
        }
        m_state = {k: np.zeros_like(v) for k, v in params_f64.items()}
        v_state = {k: np.zeros_like(v) for k, v in params_f64.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        tau = float(self.config.temperature if temperature is None else temperature)
        margin = float(self.config.cosine_margin if cosine_margin is None else cosine_margin)
        w_align = float(self.config.align_weight if align_weight is None else align_weight)
        clip_norm = float(grad_clip_norm)
        n_epochs = max(0, int(epochs))
        bs = max(2 if (hn_2d is None and hn_3d is None and w_align == 0.0) else 1, min(int(batch_size), n))
        rng = np.random.default_rng(int(seed))

        val_x: np.ndarray | None = None
        val_y_norm: np.ndarray | None = None
        if h_l8_val is not None or target_emb_val is not None:
            if h_l8_val is None or target_emb_val is None:
                raise ValueError("Both h_l8_val and target_emb_val must be provided together")
            vx = np.asarray(h_l8_val, dtype=np.float32)
            vy = np.asarray(target_emb_val, dtype=np.float32)
            if vx.ndim != 2 or vx.shape[1] != self.hidden_dim:
                raise ValueError(f"h_l8_val must have shape (N_val, {self.hidden_dim}), got {vx.shape}")
            if vy.ndim != 2 or vy.shape != (vx.shape[0], self.embed_dim):
                raise ValueError(f"target_emb_val must have shape ({vx.shape[0]}, {self.embed_dim}), got {vy.shape}")
            if not (np.all(np.isfinite(vx)) and np.all(np.isfinite(vy))):
                raise ValueError("h_l8_val and target_emb_val must contain finite values")
            if vx.shape[0] > 0:
                val_x = vx
                val_y_norm = _normalize_rows_f32(vy)

        def _sync_to_self() -> None:
            self.w1 = np.ascontiguousarray(params_f64["w1"].astype(np.float32))
            self.b1 = np.ascontiguousarray(params_f64["b1"].astype(np.float32))
            self.w2 = np.ascontiguousarray(params_f64["w2"].astype(np.float32))
            self.b2 = np.ascontiguousarray(params_f64["b2"].astype(np.float32))

        best_score = -float("inf")
        best_snap = self._snapshot_weights()
        first_loss: float | None = None
        last_loss = 0.0
        step = 0

        for ep in range(n_epochs):
            lr_t = float(lr) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, n_epochs))))
            perm = rng.permutation(n)
            ep_loss = 0.0
            n_batches = 0

            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                if idx.shape[0] < 2 and hn_2d is None and hn_3d is None and w_align == 0.0:
                    continue
                xb = x_norm[idx]
                yb = y_norm[idx]
                hnb = hn_3d[idx] if hn_3d is not None else hn_2d

                loss, grads = self.infonce_loss_and_grads(
                    xb,
                    yb,
                    hard_neg_emb=hnb,
                    temperature=tau,
                    cosine_margin=margin,
                    align_weight=w_align,
                    already_standardized=True,
                    params_override=params_f64,
                )

                if clip_norm > 0.0:
                    total_norm_sq = sum(float(np.sum(g * g)) for g in grads.values())
                    total_norm = math.sqrt(total_norm_sq)
                    if total_norm > clip_norm:
                        scale = clip_norm / (total_norm + 1e-12)
                        for k in grads:
                            grads[k] = grads[k] * scale

                step += 1
                bc1 = 1.0 - (beta1 ** step)
                bc2 = 1.0 - (beta2 ** step)
                for name, p_arr in params_f64.items():
                    g = grads[name]
                    if name.startswith("w") and weight_decay > 0.0:
                        p_arr *= (1.0 - lr_t * float(weight_decay))
                    m_state[name] = beta1 * m_state[name] + (1.0 - beta1) * g
                    v_state[name] = beta2 * v_state[name] + (1.0 - beta2) * (g * g)
                    m_hat = m_state[name] / bc1
                    v_hat = v_state[name] / bc2
                    p_arr -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

                ep_loss += loss
                n_batches += 1

            last_loss = ep_loss / max(1, n_batches)
            if first_loss is None:
                first_loss = last_loss

            _sync_to_self()
            if val_x is not None and val_y_norm is not None:
                qv = self.project(val_x)
                val_pos_cos = float(np.mean(np.sum(qv * val_y_norm, axis=1, dtype=np.float64)))
                score = val_pos_cos
            else:
                score = -last_loss

            if score > best_score:
                best_score = score
                best_snap = self._snapshot_weights()

        self._restore_weights(best_snap)
        return {
            "epochs": n_epochs,
            "steps": step,
            "initial_train_loss": round(float(first_loss if first_loss is not None else 0.0), 6),
            "final_train_loss": round(float(last_loss), 6),
            "best_selection_score": round(float(best_score), 6) if math.isfinite(best_score) else None,
            "num_parameters": self.num_parameters,
            "estimated_fp16_bytes": self.estimated_fp16_bytes(),
        }

    def save(
        self,
        npz_path: str | Path,
        *,
        json_path: str | Path | None = None,
        compress: bool = True,
        fp16_weights: bool = True,
        max_bytes: int = MAX_PROJECTOR_SERIALIZED_BYTES,
    ) -> dict[str, Any]:
        """Atomically serialize weights (`.npz`) + verified manifest (`.json`), enforcing `< 1 MiB`."""
        limit = int(max_bytes)
        if limit <= 0 or limit > MAX_PROJECTOR_SERIALIZED_BYTES:
            raise ValueError(f"max_bytes must be in (0, {MAX_PROJECTOR_SERIALIZED_BYTES}], got {limit}")

        p_npz = Path(npz_path)
        if p_npz.suffix != ".npz":
            p_npz = p_npz.with_suffix(".npz")
        p_json = Path(json_path) if json_path is not None else p_npz.with_suffix(".json")
        if p_npz.is_symlink() or p_json.is_symlink():
            raise ValueError(f"Unsafe symlink target rejected on save: npz={p_npz}, json={p_json}")
        if p_npz.resolve().parent != p_json.resolve().parent:
            raise ValueError(
                f"npz_path ({p_npz}) and json_path ({p_json}) must reside in the same directory "
                f"for safe path-traversal-free loading"
            )
        p_npz.parent.mkdir(parents=True, exist_ok=True)
        weights_fname = _validate_safe_single_filename(p_npz.name, field_name="weights_file")
        if weights_fname == p_json.name:
            raise ValueError("npz_path and json_path must not refer to the same filename")

        w_dtype = np.float16 if fp16_weights else np.float32
        with np.errstate(over="ignore", invalid="ignore"):
            arrays: dict[str, np.ndarray] = {
                "w1": self.w1.astype(w_dtype),
                "b1": self.b1.astype(np.float32),
                "w2": self.w2.astype(w_dtype),
                "b2": self.b2.astype(np.float32),
                "feat_mean": self.feat_mean.astype(np.float32),
                "feat_inv_std": self.feat_inv_std.astype(np.float32),
            }
        for arr_name, arr_val in arrays.items():
            if not np.all(np.isfinite(arr_val)):
                raise ValueError(
                    f"Cannot save LatentHopProjector: array {arr_name!r} contains non-finite values "
                    f"after casting to {arr_val.dtype} (fp16_weights={fp16_weights})"
                )

        # Stage atomically in target directory so zero orphan files remain on failure
        fd_npz, tmp_npz_s = tempfile.mkstemp(prefix=".lhop_npz_", suffix=".npz", dir=str(p_npz.parent))
        os.close(fd_npz)
        tmp_npz = Path(tmp_npz_s)
        fd_json, tmp_json_s = tempfile.mkstemp(prefix=".lhop_json_", suffix=".json", dir=str(p_json.parent))
        os.close(fd_json)
        tmp_json = Path(tmp_json_s)
        try:
            if compress:
                np.savez_compressed(tmp_npz, **arrays)
            else:
                np.savez(tmp_npz, **arrays)

            npz_bytes = int(tmp_npz.stat().st_size)
            npz_sha = _sha256_file(tmp_npz)
            meta = {
                "schema": LATENT_HOP_PROJECTOR_SCHEMA,
                "config": self.config.to_dict(),
                "weight_dtype": "float16" if fp16_weights else "float32",
                "num_parameters": self.num_parameters,
                "weights_file": weights_fname,
                "weights_bytes": npz_bytes,
                "weights_sha256": npz_sha,
            }
            tmp_json.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            json_bytes = int(tmp_json.stat().st_size)
            total_bytes = npz_bytes + json_bytes

            if total_bytes >= limit:
                raise ValueError(
                    f"Serialized LatentHopProjector reaches/exceeds {limit:,} B ceiling: "
                    f"got {total_bytes:,} B ({total_bytes / (1024.0 * 1024.0):.4f} MiB)"
                )

            os.replace(tmp_npz, p_npz)
            os.replace(tmp_json, p_json)
            return {
                "npz_path": str(p_npz),
                "json_path": str(p_json),
                "npz_bytes": npz_bytes,
                "json_bytes": json_bytes,
                "total_bytes": total_bytes,
                "total_kib": round(total_bytes / 1024.0, 2),
                "total_mib": round(total_bytes / (1024.0 * 1024.0), 4),
                "within_768kib_target": bool(total_bytes <= RECOMMENDED_FP16_BUDGET_BYTES),
                "within_1mib_ceiling": bool(total_bytes < MAX_PROJECTOR_SERIALIZED_BYTES),
                "weights_sha256": npz_sha,
            }
        except Exception:
            tmp_npz.unlink(missing_ok=True)
            tmp_json.unlink(missing_ok=True)
            raise

    @classmethod
    def load(
        cls,
        npz_or_json_path: str | Path,
        *,
        max_bytes: int = MAX_PROJECTOR_SERIALIZED_BYTES,
        verify_sha256: bool = True,
    ) -> "LatentHopProjector":
        """Load & verify `.npz` + `.json` projector with strict SHA-256 and path-traversal guards."""
        limit = int(max_bytes)
        if limit <= 0 or limit > MAX_PROJECTOR_SERIALIZED_BYTES:
            raise ValueError(f"max_bytes must be in (0, {MAX_PROJECTOR_SERIALIZED_BYTES}], got {limit}")

        p = Path(npz_or_json_path)
        if p.is_symlink():
            raise ValueError(f"Unsafe symlink path rejected: {p}")

        if p.suffix == ".json":
            p_json = p
            p_npz_req: Path | None = None
        else:
            p_npz_req = p if p.suffix == ".npz" else p.with_suffix(".npz")
            if p_npz_req.is_symlink():
                raise ValueError(f"Unsafe symlink weights path rejected: {p_npz_req}")
            p_json = p_npz_req.with_suffix(".json")

        if p_json.is_symlink():
            raise ValueError(f"Unsafe symlink manifest rejected: {p_json}")
        if not p_json.is_file():
            raise FileNotFoundError(f"Missing LatentHopProjector manifest: {p_json}")

        # Enforce manifest size ceiling BEFORE reading into memory (guards against huge JSON bombs)
        json_bytes = int(p_json.stat().st_size)
        if json_bytes >= limit:
            raise ValueError(
                f"LatentHopProjector manifest reaches/exceeds {limit:,} B ceiling: {json_bytes:,} B"
            )
        try:
            meta = json.loads(p_json.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupted LatentHopProjector manifest {p_json}: {exc}") from exc
        if not isinstance(meta, Mapping) or meta.get("schema") != LATENT_HOP_PROJECTOR_SCHEMA:
            raise ValueError(
                f"Unsupported LatentHopProjector schema "
                f"{meta.get('schema') if isinstance(meta, Mapping) else None!r}; "
                f"expected {LATENT_HOP_PROJECTOR_SCHEMA!r}"
            )

        weights_fname = _validate_safe_single_filename(meta.get("weights_file"), field_name="weights_file")
        if weights_fname == p_json.name or not weights_fname.endswith(".npz"):
            raise ValueError(f"Unsafe weights_file in manifest: {weights_fname!r}")

        p_json_dir = p_json.parent.resolve()
        raw_npz = p_json.parent / weights_fname
        if raw_npz.is_symlink():
            raise ValueError(f"Unsafe symlink weights artifact rejected: {weights_fname!r}")
        p_npz = raw_npz.resolve()
        if p_npz.parent != p_json_dir:
            raise ValueError(f"Path traversal detected for weights_file={weights_fname!r}")
        if not p_npz.is_file():
            raise FileNotFoundError(f"Missing LatentHopProjector weights file: {p_npz}")

        if p_npz_req is not None and p_npz_req.resolve() != p_npz:
            raise ValueError(
                f"Requested weights file {p_npz_req.name!r} does not match manifest weights_file {weights_fname!r}"
            )

        npz_bytes = int(p_npz.stat().st_size)
        if npz_bytes + json_bytes >= limit:
            raise ValueError(
                f"Loaded LatentHopProjector reaches/exceeds {limit:,} B ceiling: {npz_bytes + json_bytes:,} B"
            )

        if verify_sha256 or "weights_bytes" in meta:
            expected_bytes = meta.get("weights_bytes")
            if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or expected_bytes != npz_bytes:
                raise ValueError(
                    f"LatentHopProjector integrity check failed: size mismatch "
                    f"(expected {expected_bytes!r}, got {npz_bytes})"
                )

        if verify_sha256:
            expected_sha = meta.get("weights_sha256")
            if not isinstance(expected_sha, str) or len(expected_sha) != 64:
                raise ValueError("Corrupted LatentHopProjector manifest: missing or invalid weights_sha256")
            actual_sha = _sha256_file(p_npz)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"LatentHopProjector integrity check failed: SHA-256 mismatch "
                    f"(expected {expected_sha}, got {actual_sha})"
                )

        expected_members = {
            "w1.npy",
            "b1.npy",
            "w2.npy",
            "b2.npy",
            "feat_mean.npy",
            "feat_inv_std.npy",
        }
        # Guard against zip-bomb decompression, corrupted archives, and smuggled zip entries inside `.npz`
        try:
            with zipfile.ZipFile(p_npz, "r") as zf:
                infos = zf.infolist()
                member_names = {info.filename for info in infos}
                if member_names != expected_members:
                    extra = sorted(member_names - expected_members)
                    missing = sorted(expected_members - member_names)
                    raise ValueError(
                        f"Unexpected .npz archive entries in {p_npz.name}: extra={extra}, missing={missing}"
                    )
                uncompressed_total = sum(info.file_size for info in infos)
                if uncompressed_total > 8 * MAX_PROJECTOR_SERIALIZED_BYTES:
                    raise ValueError(
                        f"Uncompressed .npz payload ({uncompressed_total:,} B) exceeds safety cap"
                    )
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Corrupted LatentHopProjector weights archive {p_npz}: {exc}") from exc

        cfg = LatentHopProjectorConfig.from_dict(meta.get("config"))
        proj = cls(cfg)
        try:
            with np.load(p_npz, allow_pickle=False) as data:
                expected_shapes = {
                    "w1": (cfg.hidden_dim, cfg.bottleneck_dim),
                    "b1": (cfg.bottleneck_dim,),
                    "w2": (cfg.bottleneck_dim, cfg.embed_dim),
                    "b2": (cfg.embed_dim,),
                    "feat_mean": (cfg.hidden_dim,),
                    "feat_inv_std": (cfg.hidden_dim,),
                }
                loaded: dict[str, np.ndarray] = {}
                for key, exp_shape in expected_shapes.items():
                    if key not in data:
                        raise ValueError(f"Corrupted LatentHopProjector weights: missing array {key!r}")
                    arr = np.ascontiguousarray(np.asarray(data[key], dtype=np.float32).copy())
                    if arr.shape != exp_shape:
                        raise ValueError(f"Shape mismatch for {key!r}: got {arr.shape}, expected {exp_shape}")
                    if not np.all(np.isfinite(arr)):
                        raise ValueError(f"Loaded array {key!r} contains non-finite values")
                    loaded[key] = arr
        except (zipfile.BadZipFile, EOFError, OSError) as exc:
            raise ValueError(f"Corrupted LatentHopProjector weights archive {p_npz}: {exc}") from exc

        proj._restore_weights(loaded)
        return proj


def fit_latent_hop_projector(
    h_l8_train: np.ndarray,
    target_emb_train: np.ndarray,
    hard_neg_emb: np.ndarray | None = None,
    *,
    config: LatentHopProjectorConfig | None = None,
    bottleneck_dim: int = 64,
    activation: str = "silu",
    standardize: bool = True,
    layer_offset: int = -8,
    model_id: str = "",
    embedder_id: str = "BAAI/bge-small-en-v1.5",
    h_l8_val: np.ndarray | None = None,
    target_emb_val: np.ndarray | None = None,
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
    temperature: float | None = None,
    cosine_margin: float | None = None,
    align_weight: float | None = None,
    grad_clip_norm: float = 5.0,
    seed: int = 42,
    projector: LatentHopProjector | None = None,
) -> tuple[LatentHopProjector, dict[str, Any]]:
    """Construct (or reuse) and fit a `LatentHopProjector` in pure NumPy (zero PyTorch)."""
    x_tr = np.asarray(h_l8_train)
    y_tr = np.asarray(target_emb_train)
    if x_tr.ndim != 2 or y_tr.ndim != 2:
        raise ValueError(
            f"h_l8_train and target_emb_train must be 2D arrays, got {x_tr.shape} and {y_tr.shape}"
        )

    if projector is None:
        cfg = config if config is not None else LatentHopProjectorConfig(
            hidden_dim=int(x_tr.shape[1]),
            embed_dim=int(y_tr.shape[1]),
            bottleneck_dim=int(bottleneck_dim),
            activation=activation,
            standardize=standardize,
            layer_offset=layer_offset,
            model_id=model_id,
            embedder_id=embedder_id,
            temperature=0.07 if temperature is None else float(temperature),
            cosine_margin=0.0 if cosine_margin is None else float(cosine_margin),
            align_weight=0.05 if align_weight is None else float(align_weight),
            seed=seed,
        )
        projector = LatentHopProjector(cfg)

    metrics = projector.fit(
        x_tr,
        y_tr,
        hard_neg_emb=hard_neg_emb,
        h_l8_val=h_l8_val,
        target_emb_val=target_emb_val,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        temperature=temperature,
        cosine_margin=cosine_margin,
        align_weight=align_weight,
        grad_clip_norm=grad_clip_norm,
        seed=seed,
    )
    return projector, metrics


# ---------------------------------------------------------------------------
# 3. Retrieval Metrics (`compute_recall_at_k`, `compute_mrr`)
# ---------------------------------------------------------------------------
def _dedup_ordered(ids: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    seen: set[Any] = set()
    for item in ids:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def compute_recall_at_k(
    retrieved_ids_list: Sequence[Sequence[Any]],
    oracle_ids_list: Sequence[Iterable[Any]],
    *,
    k: int = 5,
) -> float:
    """Mean Recall@K across queries: `mean_i(|R_i[:k] & O_i| / |O_i|)`."""
    if int(k) <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    if len(retrieved_ids_list) != len(oracle_ids_list):
        raise ValueError(
            f"Length mismatch: retrieved={len(retrieved_ids_list)} vs oracle={len(oracle_ids_list)}"
        )
    if len(retrieved_ids_list) == 0:
        return float("nan")

    recalls: list[float] = []
    for ret, orc in zip(retrieved_ids_list, oracle_ids_list):
        oracle_set = set(orc) if not isinstance(orc, (int, str, bytes)) else {orc}
        if not oracle_set:
            continue
        top_k = set(_dedup_ordered(ret)[: int(k)])
        recalls.append(float(len(top_k & oracle_set)) / float(len(oracle_set)))
    return float(np.mean(recalls)) if recalls else float("nan")


def compute_hit_at_k(
    retrieved_ids_list: Sequence[Sequence[Any]],
    oracle_ids_list: Sequence[Iterable[Any]],
    *,
    k: int = 5,
) -> float:
    """Mean Hit@K across queries (`1.0` if any oracle block appears in top-K, else `0.0`)."""
    if int(k) <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    if len(retrieved_ids_list) != len(oracle_ids_list):
        raise ValueError(
            f"Length mismatch: retrieved={len(retrieved_ids_list)} vs oracle={len(oracle_ids_list)}"
        )
    if len(retrieved_ids_list) == 0:
        return float("nan")

    hits: list[float] = []
    for ret, orc in zip(retrieved_ids_list, oracle_ids_list):
        oracle_set = set(orc) if not isinstance(orc, (int, str, bytes)) else {orc}
        if not oracle_set:
            continue
        top_k = set(_dedup_ordered(ret)[: int(k)])
        hits.append(1.0 if (top_k & oracle_set) else 0.0)
    return float(np.mean(hits)) if hits else float("nan")


def compute_mrr(
    retrieved_ids_list: Sequence[Sequence[Any]],
    oracle_ids_list: Sequence[Iterable[Any]],
    *,
    k: int | None = None,
) -> float:
    """Mean Reciprocal Rank (MRR) across queries (optionally truncated at `@k`)."""
    if k is not None and int(k) <= 0:
        raise ValueError(f"k must be > 0 or None, got {k}")
    if len(retrieved_ids_list) != len(oracle_ids_list):
        raise ValueError(
            f"Length mismatch: retrieved={len(retrieved_ids_list)} vs oracle={len(oracle_ids_list)}"
        )
    if len(retrieved_ids_list) == 0:
        return float("nan")

    rrs: list[float] = []
    for ret, orc in zip(retrieved_ids_list, oracle_ids_list):
        oracle_set = set(orc) if not isinstance(orc, (int, str, bytes)) else {orc}
        if not oracle_set:
            continue
        dedup = _dedup_ordered(ret)
        if k is not None:
            dedup = dedup[: int(k)]
        rr = 0.0
        for rank_idx, bid in enumerate(dedup, start=1):
            if bid in oracle_set:
                rr = 1.0 / float(rank_idx)
                break
        rrs.append(rr)
    return float(np.mean(rrs)) if rrs else float("nan")


# ---------------------------------------------------------------------------
# 4. Subconscious System-1 Hop Plan & Controller (`decode_tokens_spent == 0`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LatentHopPlan:
    """Execution plan emitted by `SubconsciousHopController` ready for O(1) `swap_pool0_slab(...)`."""

    action: str  # "answer" | "latent_hop"
    should_hop: bool
    p_sufficient: float
    p_hop_flips: float
    p_escalate: float
    hop_threshold: float
    decode_tokens_spent: int
    query_vector: np.ndarray | None
    selected_block_ids: tuple[int | str, ...]
    selected_scores: tuple[float, ...]
    expanded_block_ids: tuple[int | str, ...]
    mounted_pool0_block_ids: tuple[int | str, ...]
    probe_ms: float
    projection_ms: float
    retrieval_ms: float
    total_ms: float
    excluded_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def swap_payload(self) -> dict[str, Any]:
        """Compact Pool 0 slab layout payload ready for `TwoPointerModelKVCache.swap_pool0_slab(...)`."""
        return {
            "action": self.action,
            "should_hop": self.should_hop,
            "decode_tokens_spent": int(self.decode_tokens_spent),
            "pool0_block_ids": list(self.mounted_pool0_block_ids),
            "added_block_ids": list(self.selected_block_ids),
            "expanded_block_ids": list(self.expanded_block_ids),
            "selected_scores": [round(float(s), 6) for s in self.selected_scores],
            "projection_ms": round(float(self.projection_ms), 5),
            "retrieval_ms": round(float(self.retrieval_ms), 5),
        }

    def execute_pool0_swap(
        self,
        kv_cache: Any,
        slab_builder: Callable[[tuple[int | str, ...]], Any],
    ) -> dict[str, Any]:
        """Apply this plan to a `TwoPointerModelKVCache` or `TwoPointerKVCacheHandle` via `swap_pool0_slab`.

        Pure duck-typed zero-PyTorch wrapper: works with real GPU `TwoPointerModelKVCache`
        (`kv_cache.handles[layer].swap_pool0_slab(...)`), direct `TwoPointerKVCacheHandle`
        (`kv_cache.swap_pool0_slab(...)`), or CPU mock handles in tests.
        """
        if not self.should_hop or not self.selected_block_ids:
            return {
                "swapped": False,
                "decode_tokens_spent": int(self.decode_tokens_spent),
                "swap_ns": 0.0,
                "pool0_block_ids": list(self.mounted_pool0_block_ids),
                "old_slabs": None,
            }

        built = slab_builder(self.mounted_pool0_block_ids)
        t0 = time.perf_counter_ns()
        if hasattr(kv_cache, "swap_pool0_slab"):
            old_slabs: Any = kv_cache.swap_pool0_slab(built)
        elif hasattr(kv_cache, "handles") and isinstance(kv_cache.handles, Mapping):
            handles = kv_cache.handles
            if isinstance(built, Mapping):
                missing_layers = [li for li in handles if li not in built]
                if missing_layers:
                    raise KeyError(
                        f"slab_builder mapping missing global layer(s) {missing_layers} required by kv_cache.handles"
                    )
            old_slabs = {}
            swapped_order: list[Any] = []
            prev_layer_len = dict(kv_cache.layer_len) if hasattr(kv_cache, "layer_len") and isinstance(kv_cache.layer_len, Mapping) else None
            prev_seq_len = getattr(kv_cache, "seq_len", None)
            try:
                for li, handle in handles.items():
                    new_slab = built[li] if isinstance(built, Mapping) else built
                    old_slabs[li] = handle.swap_pool0_slab(new_slab)
                    swapped_order.append(li)
                if handles:
                    total_lens = {li: int(handle.total_len) for li, handle in handles.items()}
                    unique_lens = set(total_lens.values())
                    if len(unique_lens) != 1:
                        raise ValueError(
                            f"Pool 0 swap produced mismatched total_len across global layers: {total_lens}"
                        )
                    unified_len = next(iter(unique_lens))
                    if hasattr(kv_cache, "layer_len"):
                        for li, tlen in total_lens.items():
                            kv_cache.layer_len[li] = tlen
                    if hasattr(kv_cache, "seq_len"):
                        kv_cache.seq_len = unified_len
            except Exception:
                # Atomic rollback of all already-swapped layers so kv_cache never enters split-brain state
                for done_li in reversed(swapped_order):
                    handles[done_li].swap_pool0_slab(old_slabs[done_li])
                if prev_layer_len is not None and hasattr(kv_cache, "layer_len"):
                    kv_cache.layer_len.clear()
                    kv_cache.layer_len.update(prev_layer_len)
                if prev_seq_len is not None and hasattr(kv_cache, "seq_len"):
                    kv_cache.seq_len = prev_seq_len
                raise
        else:
            raise TypeError(
                "kv_cache must expose `swap_pool0_slab(new_slab)` or a `.handles` mapping of swap handles"
            )
        swap_ns = float(time.perf_counter_ns() - t0)
        return {
            "swapped": True,
            "decode_tokens_spent": int(self.decode_tokens_spent),
            "swap_ns": swap_ns,
            "pool0_block_ids": list(self.mounted_pool0_block_ids),
            "old_slabs": old_slabs,
        }


def _symbol_graph_neighbors_1hop(
    symbol_graph: Any,
    seed_bids: Iterable[int | str],
    *,
    tombstones: set[int | str] | None = None,
    max_neighbors_per_seed: int = 8,
) -> set[int | str]:
    """Extract 1-hop neighbor block IDs from `SymbolGraphIndex` or plain adjacency mapping."""
    neighbors: set[int | str] = set()
    if symbol_graph is None:
        return neighbors

    seeds_list = list(seed_bids)
    if not seeds_list:
        return neighbors

    lim = max(1, int(max_neighbors_per_seed))
    if isinstance(symbol_graph, Mapping):
        for sid in seeds_list:
            nbs = symbol_graph.get(sid)
            if nbs is not None:
                for idx, nb in enumerate(nbs):
                    if idx >= lim:
                        break
                    neighbors.add(nb)
        return neighbors

    # Prefer `SymbolGraphIndex.neighbors(...)` per seed so both outgoing AND incoming edges are traversed
    # and a neighbor is never suppressed simply because it also appears in another seed position.
    neighbors_fn = getattr(symbol_graph, "neighbors", None)
    if callable(neighbors_fn):
        int_seeds = [s for s in seeds_list if isinstance(s, (int, np.integer)) and not isinstance(s, bool)]
        if int_seeds:
            int_tombs = {
                int(t) for t in (tombstones or set()) if isinstance(t, (int, np.integer)) and not isinstance(t, bool)
            }
            used_neighbors = False
            for sid in int_seeds:
                try:
                    disc, _edges = neighbors_fn(
                        [int(sid)],
                        tombstones=int_tombs,
                        direction="both",
                        depth=1,
                        max_nodes=lim,
                    )
                    used_neighbors = True
                    for nb in disc:
                        neighbors.add(nb)
                except (TypeError, ValueError, KeyError):
                    pass
            if used_neighbors:
                return neighbors

    get_out = getattr(symbol_graph, "get_out_edges", None)
    get_in = getattr(symbol_graph, "get_in_edges", None)
    for sid in seeds_list:
        added = 0
        if callable(get_out):
            try:
                for nb in get_out(sid):
                    neighbors.add(nb)
                    added += 1
                    if added >= lim:
                        break
            except (TypeError, ValueError, KeyError):
                pass
        if callable(get_in) and added < lim:
            try:
                for nb in get_in(sid):
                    neighbors.add(nb)
                    added += 1
                    if added >= lim:
                        break
            except (TypeError, ValueError, KeyError):
                pass
    return neighbors


class SubconsciousHopController:
    """Zero-token System-1 hop controller pairing `WSMHopProbe` (`p_hop_flips`) + `LatentHopProjector`."""

    def __init__(
        self,
        projector: LatentHopProjector,
        hop_probe: ReadOnlyHopProbe | Any | None = None,
        *,
        hop_threshold: float = 0.45,
        top_k: int = 5,
        symbol_graph: Any | None = None,
        graph_expansion_weight: float = 0.15,
        graph_expansion_max_neighbors: int = 8,
        probe_temperatures: Sequence[float] | None = None,
    ) -> None:
        if not isinstance(projector, LatentHopProjector):
            raise TypeError(f"Expected LatentHopProjector, got {type(projector).__name__}")
        if not (0.0 <= float(hop_threshold) <= 1.0):
            raise ValueError(f"hop_threshold must be in [0, 1], got {hop_threshold}")
        if int(top_k) <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        if not math.isfinite(float(graph_expansion_weight)) or float(graph_expansion_weight) < 0.0:
            raise ValueError(f"graph_expansion_weight must be finite >= 0, got {graph_expansion_weight}")

        self.projector = projector
        self.hop_probe = hop_probe
        self.hop_threshold = float(hop_threshold)
        self.top_k = int(top_k)
        self.symbol_graph = symbol_graph
        self.graph_expansion_weight = float(graph_expansion_weight)
        self.graph_expansion_max_neighbors = int(graph_expansion_max_neighbors)
        self.probe_temperatures: tuple[float, float, float] | None = None
        if probe_temperatures is not None:
            t_list = [float(t) for t in probe_temperatures]
            if len(t_list) != 3 or any((not math.isfinite(t)) or t <= 0.0 for t in t_list):
                raise ValueError(f"probe_temperatures must be 3 positive finite floats, got {probe_temperatures!r}")
            self.probe_temperatures = (t_list[0], t_list[1], t_list[2])

    def _eval_probe(self, h_probe: np.ndarray) -> tuple[float, float, float]:
        if self.hop_probe is None:
            raise ValueError("SubconsciousHopController requires `hop_probe` or explicit `p_hop_flips_override`")
        if self.probe_temperatures is not None and hasattr(self.hop_probe, "predict_logits"):
            logits = np.asarray(self.hop_probe.predict_logits(h_probe), dtype=np.float64).reshape(-1)
            probs = _stable_sigmoid(logits / np.asarray(self.probe_temperatures, dtype=np.float64))
            return float(probs[0]), float(probs[1]), float(probs[2])
        if hasattr(self.hop_probe, "predict_dict"):
            d = self.hop_probe.predict_dict(h_probe)
            return (
                float(d.get("p_sufficient", 0.0)),
                float(d["p_hop_flips"]),
                float(d.get("p_escalate", 0.0)),
            )
        if hasattr(self.hop_probe, "predict_proba"):
            probs = np.asarray(self.hop_probe.predict_proba(h_probe), dtype=np.float64).reshape(-1)
            if probs.shape[0] < 2:
                raise ValueError(f"hop_probe.predict_proba must return at least 2 probabilities, got {probs.shape}")
            p_esc = float(probs[2]) if probs.shape[0] >= 3 else 0.0
            return float(probs[0]), float(probs[1]), p_esc
        raise TypeError("hop_probe must expose predict_dict(...) or predict_proba(...)")

    def plan_hop(
        self,
        h_l8: np.ndarray,
        block_embeddings: np.ndarray,
        block_ids: Sequence[int | str] | None = None,
        *,
        hop1_bids: Iterable[int | str] = (),
        tombstoned_bids: Iterable[int | str] = (),
        top_k: int | None = None,
        symbol_graph: Any | None = None,
        p_hop_flips_override: float | None = None,
        probe_hidden_state: np.ndarray | None = None,
        block_embeddings_normalized: bool = False,
    ) -> LatentHopPlan:
        """Evaluate probe gate and, if triggered, execute zero-token latent projection & masked top-K retrieval."""
        t_start = time.perf_counter()
        k_req = int(self.top_k if top_k is None else top_k)
        if k_req <= 0:
            raise ValueError(f"top_k must be > 0, got {k_req}")

        h_arr = np.asarray(h_l8)
        if h_arr.ndim != 1 or h_arr.shape[0] != self.projector.hidden_dim:
            raise ValueError(
                f"SubconsciousHopController.plan_hop expects 1D h_l8 of length {self.projector.hidden_dim}, "
                f"got shape {h_arr.shape}"
            )

        hop1_list = list(hop1_bids)
        tomb_set = set(tombstoned_bids)
        live_hop1 = tuple(bid for bid in _dedup_ordered(hop1_list) if bid not in tomb_set)
        excluded_set = set(hop1_list) | tomb_set

        # 1. Read-only WSMHopProbe gate
        t_probe0 = time.perf_counter()
        non_finite_gate = False
        if p_hop_flips_override is not None:
            p_hop = float(p_hop_flips_override)
            if not math.isfinite(p_hop):
                raise ValueError(f"p_hop_flips_override must be finite, got {p_hop}")
            p_suff = max(0.0, min(1.0, 1.0 - p_hop))
            p_esc = 0.0
        else:
            h_for_probe = h_arr if probe_hidden_state is None else np.asarray(probe_hidden_state)
            if not bool(np.all(np.isfinite(h_for_probe))):
                p_suff, p_hop, p_esc = 0.0, 0.0, 0.0
                non_finite_gate = True
            else:
                p_suff, p_hop, p_esc = self._eval_probe(h_for_probe)
                if not math.isfinite(p_hop):
                    p_suff = p_suff if math.isfinite(p_suff) else 0.0
                    p_esc = p_esc if math.isfinite(p_esc) else 0.0
                    p_hop = 0.0
                    non_finite_gate = True
        probe_ms = (time.perf_counter() - t_probe0) * 1000.0

        # Branch A: Below hop threshold (or non-finite probe state) -> 0 decode tokens, 0 extra blocks fetched
        if non_finite_gate or p_hop < self.hop_threshold:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return LatentHopPlan(
                action="answer",
                should_hop=False,
                p_sufficient=p_suff,
                p_hop_flips=p_hop,
                p_escalate=p_esc,
                hop_threshold=self.hop_threshold,
                decode_tokens_spent=0,
                query_vector=None,
                selected_block_ids=(),
                selected_scores=(),
                expanded_block_ids=(),
                mounted_pool0_block_ids=live_hop1,
                probe_ms=probe_ms,
                projection_ms=0.0,
                retrieval_ms=0.0,
                total_ms=total_ms,
                excluded_count=len(excluded_set),
                metadata={"reason": "non_finite_probe_state" if non_finite_gate else "below_hop_threshold"},
            )

        # Branch B: Zero-token latent projection h_{L-8} -> q_hat
        t_proj0 = time.perf_counter()
        q_hat = self.projector.project(h_arr)
        projection_ms = (time.perf_counter() - t_proj0) * 1000.0

        # Branch B2: Masked cosine retrieval + optional symbol-graph 1-hop expansion
        t_ret0 = time.perf_counter()
        emb_arr = np.asarray(block_embeddings)
        if emb_arr.ndim != 2 or emb_arr.shape[1] != self.projector.embed_dim:
            raise ValueError(
                f"block_embeddings must have shape (N_blocks, {self.projector.embed_dim}), got {emb_arr.shape}"
            )
        n_blocks = int(emb_arr.shape[0])
        if block_ids is None:
            bids: tuple[int | str, ...] = tuple(range(n_blocks))
        else:
            bids = tuple(block_ids)
            if len(bids) != n_blocks:
                raise ValueError(f"block_ids length ({len(bids)}) != block_embeddings rows ({n_blocks})")

        if n_blocks == 0:
            retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return LatentHopPlan(
                action="latent_hop",
                should_hop=True,
                p_sufficient=p_suff,
                p_hop_flips=p_hop,
                p_escalate=p_esc,
                hop_threshold=self.hop_threshold,
                decode_tokens_spent=0,
                query_vector=q_hat,
                selected_block_ids=(),
                selected_scores=(),
                expanded_block_ids=(),
                mounted_pool0_block_ids=live_hop1,
                probe_ms=probe_ms,
                projection_ms=projection_ms,
                retrieval_ms=retrieval_ms,
                total_ms=total_ms,
                excluded_count=len(excluded_set),
                metadata={"n_candidates": 0},
            )

        emb_norm = (
            np.asarray(emb_arr, dtype=np.float32)
            if block_embeddings_normalized
            else _normalize_rows_f32(emb_arr)
        )
        raw_scores = (emb_norm @ q_hat).astype(np.float64, copy=False)

        # Mask out already-mounted hop1_bids and tombstoned .kvlayer blocks
        valid_mask = np.ones((n_blocks,), dtype=bool)
        bid_to_indices: dict[int | str, list[int]] = {}
        excluded_in_pool = 0
        for i, bid in enumerate(bids):
            if bid in excluded_set:
                valid_mask[i] = False
                excluded_in_pool += 1
            else:
                bid_to_indices.setdefault(bid, []).append(i)

        scores = np.where(valid_mask & np.isfinite(raw_scores), raw_scores, -np.inf)

        # Optional 1-hop symbol-graph expansion seeded from live_hop1 + initial top dense hits
        active_graph = self.symbol_graph if symbol_graph is None else symbol_graph
        graph_boosted_bids: set[int | str] = set()
        if active_graph is not None and self.graph_expansion_weight > 0.0 and np.any(valid_mask):
            valid_idx = np.flatnonzero(valid_mask)
            dense_order = valid_idx[np.argsort(-scores[valid_idx], kind="mergesort")]
            seed_bids: list[int | str] = list(live_hop1)
            for idx_d in dense_order[:k_req]:
                seed_bids.append(bids[int(idx_d)])
            one_hop = _symbol_graph_neighbors_1hop(
                active_graph,
                seed_bids,
                tombstones=tomb_set,
                max_neighbors_per_seed=self.graph_expansion_max_neighbors,
            )
            for nb in one_hop:
                if nb in excluded_set:
                    continue
                idxs = bid_to_indices.get(nb)
                if idxs:
                    for idx_nb in idxs:
                        if np.isfinite(scores[idx_nb]):
                            scores[idx_nb] += self.graph_expansion_weight
                            graph_boosted_bids.add(nb)

        # Deterministic selection of top-K unique valid block IDs
        valid_indices = [i for i in range(n_blocks) if np.isfinite(scores[i])]
        valid_indices.sort(key=lambda i: (-float(scores[i]), i))

        selected_ids: list[int | str] = []
        selected_scores: list[float] = []
        expanded_selected: list[int | str] = []
        seen_selected: set[int | str] = set()
        for idx_i in valid_indices:
            bid = bids[idx_i]
            if bid in excluded_set or bid in seen_selected:
                continue
            seen_selected.add(bid)
            selected_ids.append(bid)
            selected_scores.append(float(scores[idx_i]))
            if bid in graph_boosted_bids:
                expanded_selected.append(bid)
            if len(selected_ids) >= k_req:
                break

        mounted_pool0 = live_hop1 + tuple(selected_ids)
        retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return LatentHopPlan(
            action="latent_hop",
            should_hop=True,
            p_sufficient=p_suff,
            p_hop_flips=p_hop,
            p_escalate=p_esc,
            hop_threshold=self.hop_threshold,
            decode_tokens_spent=0,
            query_vector=q_hat,
            selected_block_ids=tuple(selected_ids),
            selected_scores=tuple(selected_scores),
            expanded_block_ids=tuple(expanded_selected),
            mounted_pool0_block_ids=mounted_pool0,
            probe_ms=probe_ms,
            projection_ms=projection_ms,
            retrieval_ms=retrieval_ms,
            total_ms=total_ms,
            excluded_count=excluded_in_pool,
            metadata={
                "n_candidates": n_blocks,
                "n_valid_candidates": len(valid_indices),
                "n_graph_boosted": len(graph_boosted_bids),
            },
        )

    def evaluate_retrieval(
        self,
        h_l8_eval: np.ndarray,
        block_embeddings: np.ndarray,
        oracle_block_ids: Sequence[Iterable[int | str] | int | str],
        *,
        block_ids: Sequence[int | str] | None = None,
        hop1_bids_list: Sequence[Iterable[int | str]] | None = None,
        tombstoned_bids_list: Sequence[Iterable[int | str]] | None = None,
        symbol_graph: Any | None = None,
        ks: Sequence[int] = (1, 5, 10),
        force_hop: bool = True,
        bench_latency_iters: int = 200,
    ) -> dict[str, Any]:
        """Evaluate zero-token retrieval `Recall@K`, `Hit@K`, `MRR`, latency, and exclusion safety."""
        x_eval = np.asarray(h_l8_eval, dtype=np.float32)
        if x_eval.ndim != 2 or x_eval.shape[1] != self.projector.hidden_dim:
            raise ValueError(f"h_l8_eval must have shape (N, {self.projector.hidden_dim}), got {x_eval.shape}")
        n = int(x_eval.shape[0])
        if len(oracle_block_ids) != n:
            raise ValueError(f"oracle_block_ids length ({len(oracle_block_ids)}) != N ({n})")
        if hop1_bids_list is not None and len(hop1_bids_list) != n:
            raise ValueError(f"hop1_bids_list length ({len(hop1_bids_list)}) != N ({n})")
        if tombstoned_bids_list is not None and len(tombstoned_bids_list) != n:
            raise ValueError(f"tombstoned_bids_list length ({len(tombstoned_bids_list)}) != N ({n})")

        emb_raw = np.asarray(block_embeddings, dtype=np.float32)
        if emb_raw.ndim != 2 or emb_raw.shape[1] != self.projector.embed_dim:
            raise ValueError(
                f"block_embeddings must have shape (N_blocks, {self.projector.embed_dim}), got {emb_raw.shape}"
            )
        max_k = max(max(int(k) for k in ks), self.top_k) if ks else self.top_k
        emb_norm = _normalize_rows_f32(emb_raw)
        bids = tuple(range(emb_norm.shape[0])) if block_ids is None else tuple(block_ids)
        if len(bids) != emb_norm.shape[0]:
            raise ValueError(f"block_ids length ({len(bids)}) != block_embeddings rows ({emb_norm.shape[0]})")

        retrieved_lists: list[tuple[int | str, ...]] = []
        oracle_sets: list[set[int | str]] = []
        proj_times: list[float] = []
        ret_times: list[float] = []
        leaks = 0
        hops_triggered = 0
        total_decode_tokens = 0

        for i in range(n):
            h1 = tuple(hop1_bids_list[i]) if hop1_bids_list is not None else ()
            tomb = tuple(tombstoned_bids_list[i]) if tombstoned_bids_list is not None else ()
            excl = set(h1) | set(tomb)
            plan = self.plan_hop(
                x_eval[i],
                emb_norm,
                block_ids=bids,
                hop1_bids=h1,
                tombstoned_bids=tomb,
                top_k=max_k,
                symbol_graph=symbol_graph,
                p_hop_flips_override=1.0 if force_hop else None,
                block_embeddings_normalized=True,
            )
            total_decode_tokens += int(plan.decode_tokens_spent)
            if plan.should_hop:
                hops_triggered += 1
                proj_times.append(plan.projection_ms)
                ret_times.append(plan.retrieval_ms)
            if set(plan.selected_block_ids) & excl:
                leaks += 1
            retrieved_lists.append(plan.selected_block_ids)
            orc = oracle_block_ids[i]
            oracle_sets.append(set(orc) if not isinstance(orc, (int, str, bytes)) else {orc})

        # Micro-benchmark single-sample projection latency on a read-only hidden vector
        sample = np.array(x_eval[0], dtype=np.float32, copy=True) if n > 0 else np.zeros((self.projector.hidden_dim,), dtype=np.float32)
        sample.setflags(write=False)
        for _ in range(15):
            _ = self.projector.project(sample)
        bench_samples: list[float] = []
        for _ in range(max(20, int(bench_latency_iters))):
            t0 = time.perf_counter()
            _ = self.projector.project(sample)
            bench_samples.append((time.perf_counter() - t0) * 1000.0)

        mrr_val = compute_mrr(retrieved_lists, oracle_sets) if n > 0 else float("nan")
        out: dict[str, Any] = {
            "n_queries": n,
            "hops_triggered": hops_triggered,
            "decode_tokens_spent": total_decode_tokens,
            "excluded_block_leaks": leaks,
            "mrr": round(mrr_val, 6) if math.isfinite(mrr_val) else None,
            "projection_ms_p50": round(float(np.percentile(bench_samples, 50)), 5),
            "projection_ms_p95": round(float(np.percentile(bench_samples, 95)), 5),
            "retrieval_ms_p50": round(float(np.percentile(ret_times, 50)), 5) if ret_times else 0.0,
        }
        for k in ks:
            ki = int(k)
            r_k = compute_recall_at_k(retrieved_lists, oracle_sets, k=ki)
            h_k = compute_hit_at_k(retrieved_lists, oracle_sets, k=ki)
            out[f"recall_at_{ki}"] = round(r_k, 6) if math.isfinite(r_k) else None
            out[f"hit_at_{ki}"] = round(h_k, 6) if math.isfinite(h_k) else None
        return out


# ---------------------------------------------------------------------------
# 5. Optional Lazy-PyTorch Read-Only `L-8` Forward Hook (Zero Import at Load)
# ---------------------------------------------------------------------------
def attach_readonly_l8_hook(
    module: Any,
    sink: list[np.ndarray],
) -> Any:
    """Attach a strictly read-only forward hook capturing the last-token `L-8` hidden state.

    Lazily imports `torch` ONLY when invoked. Returns `None` from the hook so the model's
    residual stream tensor is NEVER modified (`0.0` logit drift, `0.0` weight drift).
    """
    import torch

    def _hook(_mod: Any, _inp: Any, output: Any) -> None:
        tensor: Any = None
        if isinstance(output, torch.Tensor):
            tensor = output
        elif hasattr(output, "last_hidden_state") and isinstance(output.last_hidden_state, torch.Tensor):
            tensor = output.last_hidden_state
        elif isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
            tensor = output[0]

        if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
            vec = tensor.detach()
            if vec.ndim == 3:
                vec = vec[0, -1, :]
            elif vec.ndim == 2:
                vec = vec[-1, :]
            h_np = vec.to(device="cpu", dtype=torch.float32).numpy().copy()
            h_np.setflags(write=False)
            sink.append(h_np)
        return None

    return module.register_forward_hook(_hook)


# ---------------------------------------------------------------------------
# 6. Gemma-4 `k=0` Hidden-State Boundary Spiral Gate (`KVH-131`, `< 16 KiB`)
# ---------------------------------------------------------------------------
BOUNDARY_SPIRAL_GATE_SCHEMA: str = "kvhawk.boundary_spiral_gate/v1"
MAX_BOUNDARY_GATE_BYTES: int = 16 * 1024  # Strict < 16 KiB serialized ceiling
GEMMA4_BOUNDARY_TAP_LAYERS: dict[str, int] = {
    "gemma-4-12b": 33,       # L33 / 48 (0.923 verified AUC in arXiv:2611.41565v1)
    "gemma-4-31b": 39,       # L39 / 60 (0.890 verified AUC)
    "gemma-4-26b-a4b": 22,   # Co-located at L-8 = Layer 22 / 30 (shares LatentHopProjector hook)
    "gemma-4-26b-a4b-68pct": 20,  # ~68% depth alternative (Layer 20 / 30)
}


@dataclass(frozen=True)
class BoundaryGateDecision:
    """System-1 routing decision from the `k=0` hidden-state Boundary Spiral Gate."""

    p_unknown: float
    threshold: float
    short_circuit: bool
    action: str  # "answer" | "page_hop2"
    suppress_thought_spiral: bool
    latency_ms: float
    layer_index: int


def _compute_binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact pure-NumPy Mann-Whitney U AUROC (handles ties cleanly)."""
    yt = np.asarray(y_true, dtype=np.int32).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    pos = yt == 1
    neg = yt == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    ys_s = ys[order]
    yt_s = yt[order]
    # Average ranks for ties (1-based)
    n = len(ys_s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_s[j] == ys_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    rank_sum_pos = float(np.sum(ranks[yt_s == 1]))
    auc = (rank_sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


class BoundarySpiralGate:
    """`< 16 KiB` `k=0` Gram-space L2 ridge probe detecting unmemorized queries before generation.

    Reference: "Ignorance Is Shared, Knowledge Is Private" (arXiv:2611.41565v1).
    Co-located on the read-only `L-8` activation hook (`attach_readonly_l8_hook`) so
    `kvhawkd` / `kvhawk up --gpu` can compute `p_unknown = sigmoid(dot(w, h) + b)` in
    `< 0.05 ms` and immediately short-circuit ungrounded `<thought>` spirals into Hop-2
    `.kvimage` paging.
    """

    def __init__(
        self,
        w_boundary: np.ndarray,
        b_boundary: float,
        *,
        layer_index: int = 22,
        threshold: float = 0.5,
        model_id: str = "google/gemma-4-26B-A4B-it",
        cv_auroc: float | None = None,
        best_lambda: float | None = None,
    ) -> None:
        w16 = np.ascontiguousarray(np.asarray(w_boundary, dtype=np.float16).ravel())
        if w16.ndim != 1 or w16.size == 0:
            raise ValueError(f"w_boundary must be non-empty 1D, got shape {w16.shape}")
        self.w_boundary: np.ndarray = w16  # float16[d_model]
        self._w_f32: np.ndarray = w16.astype(np.float32)
        self.b_boundary: float = float(np.float32(b_boundary))
        self.layer_index: int = int(layer_index)
        self.threshold: float = float(threshold)
        self.model_id: str = str(model_id)
        self.cv_auroc: float | None = None if cv_auroc is None else float(cv_auroc)
        self.best_lambda: float | None = None if best_lambda is None else float(best_lambda)

    @property
    def hidden_dim(self) -> int:
        return int(self.w_boundary.shape[0])

    @property
    def raw_weight_bytes(self) -> int:
        return int(self.w_boundary.nbytes + 4)  # float16[d] + float32 bias

    def predict_logit(self, h_last: np.ndarray) -> np.ndarray:
        """Compute raw linear decision logit `dot(w, h) + b` (100% read-only)."""
        h32 = np.asarray(h_last, dtype=np.float32)
        if h32.shape[-1] != self.hidden_dim:
            raise ValueError(f"Hidden dim mismatch: got {h32.shape[-1]}, expected {self.hidden_dim}")
        return h32 @ self._w_f32 + np.float32(self.b_boundary)

    def predict_unknown_prob(self, h_last: np.ndarray) -> np.ndarray | float:
        """Compute `p_unknown = sigmoid(dot(w_boundary, h_last) + b_boundary)`."""
        logit = self.predict_logit(h_last)
        prob = _stable_sigmoid(np.asarray(logit, dtype=np.float64))
        if np.asarray(h_last).ndim == 1:
            return float(prob)
        return prob.astype(np.float32)

    def evaluate_routing(
        self,
        h_last: np.ndarray,
        *,
        has_mounted_cartridge: bool = False,
        threshold: float | None = None,
    ) -> BoundaryGateDecision:
        """Run System-1 boundary gate routing in `< 0.3 ms` (0 generated tokens)."""
        tau = self.threshold if threshold is None else float(threshold)
        t0 = time.perf_counter()
        p_unk = float(self.predict_unknown_prob(np.asarray(h_last, dtype=np.float32).ravel()))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        trigger = (p_unk >= tau) and (not bool(has_mounted_cartridge))
        return BoundaryGateDecision(
            p_unknown=p_unk,
            threshold=tau,
            short_circuit=trigger,
            action="page_hop2" if trigger else "answer",
            suppress_thought_spiral=trigger,
            latency_ms=dt_ms,
            layer_index=self.layer_index,
        )

    def to_bytes(self) -> bytes:
        """Serialize gate into a compact self-contained binary blob (`< 16 KiB`)."""
        meta = {
            "schema": BOUNDARY_SPIRAL_GATE_SCHEMA,
            "hidden_dim": self.hidden_dim,
            "b_boundary": self.b_boundary,
            "layer_index": self.layer_index,
            "threshold": self.threshold,
            "model_id": self.model_id,
            "cv_auroc": self.cv_auroc,
            "best_lambda": self.best_lambda,
            "w_sha256": hashlib.sha256(self.w_boundary.tobytes()).hexdigest(),
        }
        meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
        w_bytes = self.w_boundary.tobytes()
        header = b"BSG1" + len(meta_bytes).to_bytes(4, "little")
        blob = header + meta_bytes + w_bytes
        if len(blob) > MAX_BOUNDARY_GATE_BYTES:
            raise ValueError(
                f"BoundarySpiralGate serialized size {len(blob)} B exceeds strict {MAX_BOUNDARY_GATE_BYTES} B limit"
            )
        return blob

    @classmethod
    def from_bytes(cls, blob: bytes) -> "BoundarySpiralGate":
        if len(blob) < 8 or blob[:4] != b"BSG1":
            raise ValueError("Invalid BoundarySpiralGate magic (expected b'BSG1')")
        meta_len = int.from_bytes(blob[4:8], "little")
        if 8 + meta_len > len(blob):
            raise ValueError("Truncated BoundarySpiralGate metadata")
        meta = json.loads(blob[8 : 8 + meta_len].decode("utf-8"))
        if meta.get("schema") != BOUNDARY_SPIRAL_GATE_SCHEMA:
            raise ValueError(f"Unsupported schema: {meta.get('schema')!r}")
        w_bytes = blob[8 + meta_len :]
        d = int(meta["hidden_dim"])
        if len(w_bytes) != d * 2:
            raise ValueError(f"Weight byte mismatch: got {len(w_bytes)}, expected {d * 2}")
        if hashlib.sha256(w_bytes).hexdigest() != meta.get("w_sha256"):
            raise ValueError("BoundarySpiralGate SHA-256 integrity mismatch")
        w16 = np.frombuffer(w_bytes, dtype=np.float16).copy()
        return cls(
            w_boundary=w16,
            b_boundary=float(meta["b_boundary"]),
            layer_index=int(meta.get("layer_index", 22)),
            threshold=float(meta.get("threshold", 0.5)),
            model_id=str(meta.get("model_id", "")),
            cv_auroc=meta.get("cv_auroc"),
            best_lambda=meta.get("best_lambda"),
        )

    def save(self, path: str | Path) -> int:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        blob = self.to_bytes()
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, p)
        return len(blob)

    @classmethod
    def load(cls, path: str | Path) -> "BoundarySpiralGate":
        p = Path(path)
        if p.is_symlink():
            raise ValueError(f"Refusing to load BoundarySpiralGate from symlink: {p}")
        return cls.from_bytes(p.read_bytes())


def fit_boundary_spiral_gate(
    X: np.ndarray,
    y_unknown: np.ndarray,
    *,
    lambdas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
    n_folds: int = 5,
    layer_index: int = 22,
    model_id: str = "google/gemma-4-26B-A4B-it",
    seed: int = 42,
) -> BoundarySpiralGate:
    """Fit an exact Gram-space L2 ridge `BoundarySpiralGate` via stratified K-fold CV.

    Solves the dual Gram system `(X X^T + lambda I) alpha = y_centered` (fast even when
    `d_model >= N`), selects `lambda` maximizing out-of-fold AUROC, calibrates intercept `b`
    for balanced probability calibration, and exports `w_boundary` in FP16 (`< 16 KiB`).
    """
    x64 = np.asarray(X, dtype=np.float64)
    y = np.asarray(y_unknown, dtype=np.int32).ravel()
    if x64.ndim != 2 or x64.shape[0] != y.shape[0]:
        raise ValueError(f"X shape {x64.shape} incompatible with y_unknown shape {y.shape}")
    n_samples, d_model = x64.shape
    if n_samples < 4 or len(np.unique(y)) < 2:
        raise ValueError("fit_boundary_spiral_gate requires >= 4 samples with both classes (0 and 1)")

    # Center features for numerical stability; absorb mean into intercept b
    x_mean = np.mean(x64, axis=0, keepdims=True)
    xc = x64 - x_mean
    # Targets in {-1, +1}
    yt = np.where(y > 0, 1.0, -1.0)

    # Stratified K-fold split
    rng = np.random.default_rng(int(seed))
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    k_folds = max(2, min(int(n_folds), len(pos_idx), len(neg_idx)))
    fold_ids = np.zeros(n_samples, dtype=np.int32)
    for i, idx in enumerate(pos_idx):
        fold_ids[idx] = i % k_folds
    for i, idx in enumerate(neg_idx):
        fold_ids[idx] = i % k_folds

    def _solve_gram_ridge(x_tr: np.ndarray, y_tr: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
        n_tr = x_tr.shape[0]
        xm = np.mean(x_tr, axis=0, keepdims=True)
        xtr_c = x_tr - xm
        ym = float(np.mean(y_tr))
        ytr_c = y_tr - ym
        if n_tr <= d_model:
            # Dual Gram solve: O(N^3)
            G = xtr_c @ xtr_c.T
            G.flat[:: n_tr + 1] += float(lam)
            alpha = np.linalg.solve(G, ytr_c)
            w = xtr_c.T @ alpha
        else:
            # Primal ridge solve: O(D^3)
            A = xtr_c.T @ xtr_c
            A.flat[:: d_model + 1] += float(lam)
            w = np.linalg.solve(A, xtr_c.T @ ytr_c)
        b = ym - float(np.asarray(xm @ w).item())
        return w, b

    best_lam = float(lambdas[0])
    best_auc = -1.0
    for lam in lambdas:
        oof_scores = np.zeros(n_samples, dtype=np.float64)
        for f in range(k_folds):
            val_m = fold_ids == f
            tr_m = ~val_m
            w_f, b_f = _solve_gram_ridge(x64[tr_m], yt[tr_m], float(lam))
            oof_scores[val_m] = x64[val_m] @ w_f + b_f
        auc = _compute_binary_auroc(y, oof_scores)
        if auc > best_auc:
            best_auc = auc
            best_lam = float(lam)

    w_full, b_full = _solve_gram_ridge(x64, yt, best_lam)
    # Calibrate linear logit scale slightly so sigmoid(logit) spans clean probability range
    raw_logits = x64 @ w_full + b_full
    std_l = float(np.std(raw_logits))
    scale_cal = 2.0 / max(std_l, 1e-6)
    w_cal = (w_full * scale_cal).astype(np.float16)
    b_cal = float(b_full * scale_cal)

    return BoundarySpiralGate(
        w_boundary=w_cal,
        b_boundary=b_cal,
        layer_index=layer_index,
        threshold=0.5,
        model_id=model_id,
        cv_auroc=best_auc,
        best_lambda=best_lam,
    )


__all__ = [
    "BOUNDARY_SPIRAL_GATE_SCHEMA",
    "GEMMA4_BOUNDARY_TAP_LAYERS",
    "LATENT_HOP_PROJECTOR_SCHEMA",
    "MAX_BOUNDARY_GATE_BYTES",
    "MAX_PROJECTOR_SERIALIZED_BYTES",
    "RECOMMENDED_FP16_BUDGET_BYTES",
    "VALID_ACTIVATIONS",
    "WSMHopProbe",
    "BoundaryGateDecision",
    "BoundarySpiralGate",
    "LatentHopPlan",
    "LatentHopProjector",
    "LatentHopProjectorConfig",
    "SubconsciousHopController",
    "attach_readonly_l8_hook",
    "compute_hit_at_k",
    "compute_mrr",
    "compute_recall_at_k",
    "fit_boundary_spiral_gate",
    "fit_latent_hop_projector",
]
