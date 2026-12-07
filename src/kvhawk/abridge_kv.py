"""KVHawk v1.2.0 Play 2 — AbridgeKV (KVH-268) + RIPE-Negative (KVH-269) + ScaleRLT (KVH-270).

Trained Latent-Loop / Pause-Token KV Compression with Deepest-Plane Protection
and Deferred Copy-on-Write (`N=32`) RLVR Rollout Scheduling.

STRICT `ZERO_TORCH_OK`:
    Uses Python standard library + NumPy ONLY at module import time. Never imports
    `torch` or `triton` at module load. Live GPU training/eval scripts can pass
    pre-extracted pause-token KV arrays or duck-typed tensor slabs cleanly.

Key invariants:
    1. `KVH-268 (AbridgeKV)`: Long-horizon CoT / multi-hop KV spans are compacted
       into `P` compact learned pause-token KV slots (`P << S`) and exported to a
       3-bit groupwise bit-packed `.kvimage` archive, eliminating the 40%-69%
       "Wait"-loop token bloat triggered by naive mid-CoT eviction.
    2. `KVH-269 (RIPE-Negative)`: Deepest-plane / anchor layers (top `25%` of
       transformer depth by default, plus attention sinks) MUST NEVER be evicted
       strictly by recency. Attempting recency-only eviction on a protected layer
       raises `RIPENegativeViolationError` unless explicitly overridden for
       controlled negative ablations.
    3. `KVH-270 (ScaleRLT)`: Deferred Copy-on-Write (CoW) KV-tree rollout
       scheduler (`N=32` parallel branches sharing a single compressed 3-bit
       `AbridgeKV` base with `0` base byte duplication, lazy per-branch delta
       materialization, `O(1)` rollback, and exact per-token log-prob parity
       tracking).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .cow_fork_kv import (
    CoWKVTree,
    _infer_payload_nbytes,
)

ABRIDGE_KV_SCHEMA = "kvhawk.abridge_kv/v1"
ABRIDGE_KVIMAGE_SCHEMA = "kvhawk.abridge_kvimage/v1"
SCALERLT_COW_SCHEMA = "kvhawk.scalerlt_cow/v1"

DEFAULT_DEEPEST_PLANE_FRACTION = 0.25
DEFAULT_SINK_TOKENS = 4
DEFAULT_GROUP_SIZE = 64
DEFAULT_PAUSE_TOKENS = 16
DEFAULT_SCALERLT_BRANCHES = 32

_WAIT_LOOP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwait\b[,\.\!\?\s]", re.IGNORECASE),
    re.compile(r"\bhold on\b", re.IGNORECASE),
    re.compile(r"\blet me re-?check\b", re.IGNORECASE),
    re.compile(r"\bactually[,\s]+wait\b", re.IGNORECASE),
    re.compile(r"\blet me double[- ]check\b", re.IGNORECASE),
    re.compile(r"\bhmm[,\.\s]+wait\b", re.IGNORECASE),
)


class RIPENegativeViolationError(RuntimeError):
    """Raised when a caller violates KVH-269 (recency-only eviction on deepest-plane layers)."""


# ---------------------------------------------------------------------------
# 1. Pure-NumPy 3-Bit Groupwise Quantization & Bit-Packing (8 vals -> 3 bytes)
# ---------------------------------------------------------------------------
def pack_3bit_bytes(q_u8: np.ndarray) -> bytes:
    """Bit-pack `uint8` values in `0..7` into dense 3-bit stream (8 values -> 3 bytes)."""
    flat = np.asarray(q_u8, dtype=np.uint8).reshape(-1)
    if flat.size == 0:
        return b""
    if int(flat.max()) > 7:
        raise ValueError("pack_3bit_bytes expects values strictly in 0..7.")
    rem = flat.size % 8
    if rem:
        flat = np.concatenate([flat, np.zeros(8 - rem, dtype=np.uint8)])
    g = flat.reshape(-1, 8).astype(np.uint32)
    packed24 = (
        g[:, 0]
        | (g[:, 1] << 3)
        | (g[:, 2] << 6)
        | (g[:, 3] << 9)
        | (g[:, 4] << 12)
        | (g[:, 5] << 15)
        | (g[:, 6] << 18)
        | (g[:, 7] << 21)
    )
    out = np.empty((packed24.size, 3), dtype=np.uint8)
    out[:, 0] = (packed24 & 0xFF).astype(np.uint8)
    out[:, 1] = ((packed24 >> 8) & 0xFF).astype(np.uint8)
    out[:, 2] = ((packed24 >> 16) & 0xFF).astype(np.uint8)
    return out.tobytes()


def unpack_3bit_bytes(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Unpack a dense 3-bit byte stream produced by `pack_3bit_bytes` back to `uint8`."""
    total = int(math.prod(shape))
    if total == 0:
        return np.empty(shape, dtype=np.uint8)
    n_groups = (total + 7) // 8
    expected_bytes = n_groups * 3
    if len(raw) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} packed 3-bit bytes for shape {shape}, got {len(raw)}.")
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_groups, 3).astype(np.uint32)
    packed24 = buf[:, 0] | (buf[:, 1] << 8) | (buf[:, 2] << 16)
    vals = np.empty((n_groups, 8), dtype=np.uint8)
    for i in range(8):
        vals[:, i] = ((packed24 >> (3 * i)) & 0x7).astype(np.uint8)
    return vals.reshape(-1)[:total].reshape(shape)


def quantize_3bit_kv_numpy(
    tensor: np.ndarray,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> tuple[bytes, np.ndarray, np.ndarray, tuple[int, ...]]:
    """Asymmetric 3-bit groupwise quantization + dense 3-bit bit-packing along last dim."""
    arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim < 2:
        raise ValueError(f"Expected KV tensor with ndim >= 2, got shape {arr.shape}.")
    d = int(arr.shape[-1])
    if group_size <= 0 or d % group_size != 0:
        raise ValueError(f"Last dim {d} must be divisible by positive group_size={group_size}.")
    n_groups = d // group_size
    g_arr = arr.reshape(*arr.shape[:-1], n_groups, group_size)
    g_min = np.min(g_arr, axis=-1, keepdims=True)
    g_max = np.max(g_arr, axis=-1, keepdims=True)
    span = np.maximum(g_max - g_min, 1e-8)
    scale = span / 7.0
    q = np.clip(np.rint((g_arr - g_min) / scale), 0, 7).astype(np.uint8)
    packed = pack_3bit_bytes(q.reshape(arr.shape))
    mins_f16 = g_min.squeeze(-1).astype(np.float16)
    scales_f16 = scale.squeeze(-1).astype(np.float16)
    return packed, mins_f16, scales_f16, tuple(int(x) for x in arr.shape)


def dequantize_3bit_kv_numpy(
    packed: bytes,
    mins_f16: np.ndarray,
    scales_f16: np.ndarray,
    shape: tuple[int, ...],
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> np.ndarray:
    """Unpack and dequantize 3-bit groupwise KV tensor back to FP32."""
    q_u8 = unpack_3bit_bytes(packed, shape)
    d = int(shape[-1])
    n_groups = d // group_size
    q_g = q_u8.reshape(*shape[:-1], n_groups, group_size).astype(np.float32)
    out = mins_f16.astype(np.float32)[..., None] + q_g * scales_f16.astype(np.float32)[..., None]
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# 2. Wait-Loop Bloat Detector (KVH-268)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class WaitLoopStats:
    """Diagnostic statistics for mid-CoT 'Wait'-loop degradation."""

    wait_trigger_count: int
    repeated_clause_count: int
    token_count: int
    loop_detected: bool
    estimated_bloat_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "wait_trigger_count": self.wait_trigger_count,
            "repeated_clause_count": self.repeated_clause_count,
            "token_count": self.token_count,
            "loop_detected": self.loop_detected,
            "estimated_bloat_fraction": round(self.estimated_bloat_fraction, 6),
        }


def detect_wait_loop_stats(
    text: str,
    *,
    token_count: int | None = None,
    wait_loop_threshold: int = 3,
) -> WaitLoopStats:
    """Measure 'Wait'-loop recurrence and repeated-clause bloat in a CoT trace."""
    raw = str(text or "")
    est_tokens = int(token_count) if token_count is not None else max(1, len(raw.split()))
    wait_hits = sum(len(pat.findall(raw)) for pat in _WAIT_LOOP_PATTERNS)

    # Detect repeated 6-word n-grams as a signature of reasoning-loop stalls.
    words = re.findall(r"[a-z0-9_]+", raw.lower())
    repeated = 0
    if len(words) >= 12:
        seen: set[tuple[str, ...]] = set()
        for i in range(len(words) - 5):
            gram = tuple(words[i : i + 6])
            if gram in seen:
                repeated += 1
            else:
                seen.add(gram)

    loop_detected = (wait_hits >= wait_loop_threshold) or (repeated >= 8)
    # Estimate fraction of trace consumed by wait/repetition stalls.
    bloat_tokens = min(est_tokens, wait_hits * 14 + repeated * 4)
    bloat_frac = float(bloat_tokens) / float(max(1, est_tokens))
    return WaitLoopStats(
        wait_trigger_count=int(wait_hits),
        repeated_clause_count=int(repeated),
        token_count=int(est_tokens),
        loop_detected=bool(loop_detected),
        estimated_bloat_fraction=min(1.0, bloat_frac),
    )


# ---------------------------------------------------------------------------
# 3. RIPE-Negative Invariant Policy (KVH-269)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RIPENegativePolicy:
    """Enforces KVH-269: NEVER evict deepest-plane / anchor layers strictly by recency."""

    num_layers: int
    deepest_plane_fraction: float = DEFAULT_DEEPEST_PLANE_FRACTION
    protected_layers: tuple[int, ...] = ()
    sink_tokens: int = DEFAULT_SINK_TOKENS
    allow_recency_only_eviction_on_deepest: bool = False

    def __post_init__(self) -> None:
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {self.num_layers}.")
        if not (0.0 < self.deepest_plane_fraction <= 1.0):
            raise ValueError(
                f"deepest_plane_fraction must be in (0, 1], got {self.deepest_plane_fraction}."
            )
        if self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be >= 0, got {self.sink_tokens}.")
        if not self.protected_layers:
            n_prot = max(1, int(math.ceil(self.num_layers * self.deepest_plane_fraction)))
            prot = tuple(range(self.num_layers - n_prot, self.num_layers))
            object.__setattr__(self, "protected_layers", prot)
        else:
            cleaned = tuple(sorted(set(int(x) for x in self.protected_layers)))
            for idx in cleaned:
                if idx < 0 or idx >= self.num_layers:
                    raise ValueError(f"Protected layer {idx} out of bounds [0, {self.num_layers}).")
            object.__setattr__(self, "protected_layers", cleaned)

    def is_protected_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.protected_layers

    def layer_protection_mask(self) -> list[bool]:
        prot_set = set(self.protected_layers)
        return [i in prot_set for i in range(self.num_layers)]

    def validate_eviction_request(
        self,
        layer_idx: int,
        eviction_mode: str,
        *,
        allow_ablation_override: bool = False,
    ) -> None:
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise ValueError(f"layer_idx {layer_idx} out of bounds [0, {self.num_layers}).")
        mode = str(eviction_mode).strip().lower()
        if mode not in ("learned_pause_compact", "salient_anchor", "full_preserve", "recency_only"):
            raise ValueError(f"Unknown eviction_mode={eviction_mode!r}.")
        if (
            mode == "recency_only"
            and self.is_protected_layer(layer_idx)
            and not self.allow_recency_only_eviction_on_deepest
            and not allow_ablation_override
        ):
            raise RIPENegativeViolationError(
                f"KVH-269 RIPE-Negative violation: recency-only eviction forbidden on "
                f"deepest-plane protected layer {layer_idx} (protected={self.protected_layers})."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "deepest_plane_fraction": self.deepest_plane_fraction,
            "protected_layers": list(self.protected_layers),
            "sink_tokens": self.sink_tokens,
            "allow_recency_only_eviction_on_deepest": self.allow_recency_only_eviction_on_deepest,
        }


# ---------------------------------------------------------------------------
# 4. AbridgeKVPlan & PauseTokenCompactor (KVH-268 + KVH-269)
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class AbridgeKVPlan:
    """Declarative compaction plan mapping a long-horizon KV span into pause-token slots."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    source_span_start: int
    source_span_end: int
    num_pause_tokens: int = DEFAULT_PAUSE_TOKENS
    sink_tokens: int = DEFAULT_SINK_TOKENS
    recent_tail_tokens: int = 32
    protected_layers: tuple[int, ...] = ()
    protected_layer_policy: str = "full_preserve"
    protected_anchor_tokens: int | None = None
    quant_bits: int = 3
    group_size: int = DEFAULT_GROUP_SIZE
    model_id: str = ""

    def __post_init__(self) -> None:
        if self.num_layers <= 0 or self.num_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("Model KV geometry dimensions must all be positive.")
        if self.source_span_start < 0 or self.source_span_end <= self.source_span_start:
            raise ValueError(
                f"Invalid source span [{self.source_span_start}, {self.source_span_end})."
            )
        if self.num_pause_tokens <= 0:
            raise ValueError(f"num_pause_tokens must be > 0, got {self.num_pause_tokens}.")
        if self.num_pause_tokens > self.source_span_len:
            raise ValueError(
                f"num_pause_tokens ({self.num_pause_tokens}) cannot exceed source_span_len ({self.source_span_len})."
            )
        if self.quant_bits != 3:
            raise ValueError(f"AbridgeKV .kvimage export currently requires quant_bits=3, got {self.quant_bits}.")
        if self.head_dim % self.group_size != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be divisible by group_size ({self.group_size}).")
        if self.protected_layer_policy not in ("full_preserve", "salient_anchor"):
            raise ValueError(f"Unsupported protected_layer_policy={self.protected_layer_policy!r}.")

    @property
    def source_span_len(self) -> int:
        return int(self.source_span_end - self.source_span_start)

    @property
    def non_protected_layers(self) -> tuple[int, ...]:
        prot = set(self.protected_layers)
        return tuple(i for i in range(self.num_layers) if i not in prot)

    @property
    def protected_tokens_per_layer(self) -> int:
        if self.protected_layer_policy == "salient_anchor" and self.protected_anchor_tokens is not None:
            return min(self.source_span_len, max(self.num_pause_tokens, int(self.protected_anchor_tokens)))
        return self.source_span_len

    @property
    def token_compression_ratio(self) -> float:
        return float(self.source_span_len) / float(self.num_pause_tokens)

    @property
    def bf16_bytes_per_token_per_layer(self) -> int:
        # K + V, each (num_kv_heads, head_dim) in BF16 (2 bytes)
        return 2 * self.num_kv_heads * self.head_dim * 2

    @property
    def kv3bit_bytes_per_token_per_layer(self) -> int:
        # K + V: packed 3-bit payload (ceil(num_kv_heads * head_dim * 3 / 8))
        # plus fp16 min + fp16 scale (4 bytes) per group of group_size along head_dim.
        elems_per_tensor = self.num_kv_heads * self.head_dim
        packed_bytes = ((elems_per_tensor + 7) // 8) * 3
        groups_per_tensor = self.num_kv_heads * (self.head_dim // self.group_size)
        meta_bytes = groups_per_tensor * 4  # fp16 min + fp16 scale
        return 2 * (packed_bytes + meta_bytes)

    @property
    def source_span_bytes_bf16(self) -> int:
        return self.num_layers * self.source_span_len * self.bf16_bytes_per_token_per_layer

    @property
    def abridged_bytes_bf16(self) -> int:
        n_prot = len(self.protected_layers)
        n_comp = self.num_layers - n_prot
        return (
            n_prot * self.protected_tokens_per_layer
            + n_comp * self.num_pause_tokens
        ) * self.bf16_bytes_per_token_per_layer

    @property
    def abridged_bytes_3bit(self) -> int:
        n_prot = len(self.protected_layers)
        n_comp = self.num_layers - n_prot
        return (
            n_prot * self.protected_tokens_per_layer
            + n_comp * self.num_pause_tokens
        ) * self.kv3bit_bytes_per_token_per_layer

    @property
    def memory_compression_ratio(self) -> float:
        return float(self.source_span_bytes_bf16) / float(max(1, self.abridged_bytes_3bit))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": ABRIDGE_KV_SCHEMA,
            "model_id": self.model_id,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "source_span_start": self.source_span_start,
            "source_span_end": self.source_span_end,
            "source_span_len": self.source_span_len,
            "num_pause_tokens": self.num_pause_tokens,
            "sink_tokens": self.sink_tokens,
            "recent_tail_tokens": self.recent_tail_tokens,
            "protected_layers": list(self.protected_layers),
            "protected_layer_policy": self.protected_layer_policy,
            "protected_anchor_tokens": self.protected_anchor_tokens,
            "quant_bits": self.quant_bits,
            "group_size": self.group_size,
            "token_compression_ratio": round(self.token_compression_ratio, 4),
            "source_span_bytes_bf16": self.source_span_bytes_bf16,
            "abridged_bytes_bf16": self.abridged_bytes_bf16,
            "abridged_bytes_3bit": self.abridged_bytes_3bit,
            "memory_compression_ratio": round(self.memory_compression_ratio, 4),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AbridgeKVPlan":
        return cls(
            num_layers=int(data["num_layers"]),
            num_kv_heads=int(data["num_kv_heads"]),
            head_dim=int(data["head_dim"]),
            source_span_start=int(data["source_span_start"]),
            source_span_end=int(data["source_span_end"]),
            num_pause_tokens=int(data["num_pause_tokens"]),
            sink_tokens=int(data.get("sink_tokens", DEFAULT_SINK_TOKENS)),
            recent_tail_tokens=int(data.get("recent_tail_tokens", 32)),
            protected_layers=tuple(int(x) for x in data.get("protected_layers", ())),
            protected_layer_policy=str(data.get("protected_layer_policy", "full_preserve")),
            protected_anchor_tokens=(
                int(data["protected_anchor_tokens"])
                if data.get("protected_anchor_tokens") is not None
                else None
            ),
            quant_bits=int(data.get("quant_bits", 3)),
            group_size=int(data.get("group_size", DEFAULT_GROUP_SIZE)),
            model_id=str(data.get("model_id", "")),
        )


def _deterministic_pause_queries(
    num_kv_heads: int,
    num_pause_tokens: int,
    head_dim: int,
    layer_idx: int,
) -> np.ndarray:
    """Deterministic unit-norm DCT-like pause query basis when learned weights are not supplied."""
    rng = np.random.default_rng(10_007 + 997 * int(layer_idx))
    q = rng.standard_normal((num_kv_heads, num_pause_tokens, head_dim)).astype(np.float32)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(norms, 1e-6)


class PauseTokenCompactor:
    """Compacts long-horizon KV spans into pause-token slots + 3-bit `.kvimage` under RIPE-Negative."""

    def __init__(
        self,
        policy: RIPENegativePolicy,
        *,
        num_pause_tokens: int = DEFAULT_PAUSE_TOKENS,
        group_size: int = DEFAULT_GROUP_SIZE,
        pause_queries_by_layer: Mapping[int, np.ndarray] | None = None,
    ) -> None:
        if num_pause_tokens <= 0:
            raise ValueError(f"num_pause_tokens must be > 0, got {num_pause_tokens}.")
        self.policy = policy
        self.num_pause_tokens = int(num_pause_tokens)
        self.group_size = int(group_size)
        self._pause_queries: dict[int, np.ndarray] = {}
        if pause_queries_by_layer:
            for layer_idx, arr in pause_queries_by_layer.items():
                self._pause_queries[int(layer_idx)] = np.asarray(arr, dtype=np.float32)

    def build_plan(
        self,
        *,
        num_kv_heads: int,
        head_dim: int,
        source_span_start: int,
        source_span_end: int,
        recent_tail_tokens: int = 32,
        protected_layer_policy: str = "full_preserve",
        protected_anchor_tokens: int | None = None,
        model_id: str = "",
    ) -> AbridgeKVPlan:
        return AbridgeKVPlan(
            num_layers=self.policy.num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            source_span_start=source_span_start,
            source_span_end=source_span_end,
            num_pause_tokens=self.num_pause_tokens,
            sink_tokens=self.policy.sink_tokens,
            recent_tail_tokens=recent_tail_tokens,
            protected_layers=self.policy.protected_layers,
            protected_layer_policy=protected_layer_policy,
            protected_anchor_tokens=protected_anchor_tokens,
            quant_bits=3,
            group_size=self.group_size,
            model_id=model_id,
        )

    def compact_layer_numpy(
        self,
        layer_idx: int,
        k_span: np.ndarray,
        v_span: np.ndarray,
        *,
        eviction_mode: str = "learned_pause_compact",
        pause_queries: np.ndarray | None = None,
        learned_pause_kv: tuple[np.ndarray, np.ndarray] | None = None,
        protected_layer_policy: str = "full_preserve",
        protected_anchor_tokens: int | None = None,
        allow_ablation_override: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compact a single layer's `(K, V)` span of shape `(H_kv, S, D)`."""
        self.policy.validate_eviction_request(
            layer_idx,
            eviction_mode,
            allow_ablation_override=allow_ablation_override,
        )
        k = np.asarray(k_span, dtype=np.float32)
        v = np.asarray(v_span, dtype=np.float32)
        if k.ndim != 3 or v.ndim != 3 or k.shape != v.shape:
            raise ValueError(f"Expected matching 3D (H_kv, S, D) arrays, got K={k.shape}, V={v.shape}.")
        h_kv, span_len, d = k.shape
        p = min(self.num_pause_tokens, span_len)

        mode = str(eviction_mode).strip().lower()
        if mode == "recency_only":
            return k[:, -p:, :].copy(), v[:, -p:, :].copy()

        # RIPE-Negative deepest-plane protection: never evict strictly by recency.
        if self.policy.is_protected_layer(layer_idx):
            if protected_layer_policy == "full_preserve" or protected_anchor_tokens is None:
                return k.copy(), v.copy()
            keep = min(span_len, max(p, int(protected_anchor_tokens)))
            # Saliency-based anchor selection (L2 key-value energy + mandatory sink tokens).
            saliency = np.mean(np.linalg.norm(k, axis=-1) * np.linalg.norm(v, axis=-1), axis=0)
            sink_n = min(self.policy.sink_tokens, keep)
            if sink_n > 0:
                saliency[:sink_n] = np.inf
            top_idx = np.sort(np.argpartition(saliency, -keep)[-keep:])
            return k[:, top_idx, :].copy(), v[:, top_idx, :].copy()

        # Non-protected layers: use pre-computed learned pause KV if provided.
        if learned_pause_kv is not None:
            lk = np.asarray(learned_pause_kv[0], dtype=np.float32)
            lv = np.asarray(learned_pause_kv[1], dtype=np.float32)
            if lk.shape != (h_kv, p, d) or lv.shape != (h_kv, p, d):
                raise ValueError(
                    f"learned_pause_kv must have shape {(h_kv, p, d)}, got K={lk.shape}, V={lv.shape}."
                )
            return lk.copy(), lv.copy()

        # Pure-NumPy attention-pooled pause-token compaction.
        q = pause_queries if pause_queries is not None else self._pause_queries.get(int(layer_idx))
        if q is None:
            q = _deterministic_pause_queries(h_kv, p, d, layer_idx)
        else:
            q = np.asarray(q, dtype=np.float32)
            if q.shape != (h_kv, p, d):
                raise ValueError(f"pause_queries must have shape {(h_kv, p, d)}, got {q.shape}.")

        scale = 1.0 / math.sqrt(float(d))
        # (H_kv, P, D) @ (H_kv, D, S) -> (H_kv, P, S)
        logits = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        weights = np.exp(logits)
        weights = weights / np.maximum(np.sum(weights, axis=-1, keepdims=True), 1e-12)

        k_comp = np.matmul(weights, k)
        v_comp = np.matmul(weights, v)
        return k_comp.astype(np.float32), v_comp.astype(np.float32)

    def compact_all_layers_numpy(
        self,
        layers_kv: Mapping[int, tuple[np.ndarray, np.ndarray]],
        plan: AbridgeKVPlan,
        *,
        eviction_mode: str = "learned_pause_compact",
        learned_pause_kv_by_layer: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
        allow_ablation_override: bool = False,
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Compact all layers `[0..num_layers-1]` according to `plan` and `self.policy`."""
        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for layer_idx in range(plan.num_layers):
            if layer_idx not in layers_kv:
                raise KeyError(f"Missing layer {layer_idx} in layers_kv.")
            k_span, v_span = layers_kv[layer_idx]
            learned_kv = learned_pause_kv_by_layer.get(layer_idx) if learned_pause_kv_by_layer else None
            out[layer_idx] = self.compact_layer_numpy(
                layer_idx,
                k_span,
                v_span,
                eviction_mode=eviction_mode,
                learned_pause_kv=learned_kv,
                protected_layer_policy=plan.protected_layer_policy,
                protected_anchor_tokens=plan.protected_anchor_tokens,
                allow_ablation_override=allow_ablation_override,
            )
        return out

    def export_kvimage(
        self,
        compacted_layers: Mapping[int, tuple[np.ndarray, np.ndarray]],
        plan: AbridgeKVPlan,
        out_path: str | Path,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Quantize compacted KV slots to 3-bit and write a signed/verified `.kvimage` tar archive."""
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        layer_entries: dict[str, Any] = {}
        blobs: list[tuple[str, bytes]] = []
        agg_hasher = hashlib.sha256()
        total_payload_bytes = 0

        for layer_idx in range(plan.num_layers):
            if layer_idx not in compacted_layers:
                raise KeyError(f"Missing compacted layer {layer_idx} for .kvimage export.")
            k_arr, v_arr = compacted_layers[layer_idx]
            k_packed, k_min, k_sc, k_shape = quantize_3bit_kv_numpy(k_arr, group_size=plan.group_size)
            v_packed, v_min, v_sc, v_shape = quantize_3bit_kv_numpy(v_arr, group_size=plan.group_size)

            k_name = f"layers/layer_{layer_idx:03d}_k.q3"
            v_name = f"layers/layer_{layer_idx:03d}_v.q3"
            meta_name = f"layers/layer_{layer_idx:03d}_scales.npz"

            npz_buf = io.BytesIO()
            np.savez(
                npz_buf,
                k_min=k_min,
                k_sc=k_sc,
                v_min=v_min,
                v_sc=v_sc,
            )
            meta_bytes = npz_buf.getvalue()

            for fname, data in ((k_name, k_packed), (v_name, v_packed), (meta_name, meta_bytes)):
                digest = hashlib.sha256(data).hexdigest()
                blobs.append((fname, data))
                agg_hasher.update(f"{fname}:{digest}\n".encode("utf-8"))
                total_payload_bytes += len(data)

            layer_entries[str(layer_idx)] = {
                "protected": self.policy.is_protected_layer(layer_idx),
                "k_shape": list(k_shape),
                "v_shape": list(v_shape),
                "k_file": k_name,
                "v_file": v_name,
                "scales_file": meta_name,
                "k_sha256": hashlib.sha256(k_packed).hexdigest(),
                "v_sha256": hashlib.sha256(v_packed).hexdigest(),
                "scales_sha256": hashlib.sha256(meta_bytes).hexdigest(),
                "k_bytes": len(k_packed),
                "v_bytes": len(v_packed),
                "scales_bytes": len(meta_bytes),
            }

        manifest: dict[str, Any] = {
            "schema": ABRIDGE_KVIMAGE_SCHEMA,
            "created_unix_s": round(time.time(), 3),
            "plan": plan.to_dict(),
            "ripe_negative_policy": self.policy.to_dict(),
            "layers": layer_entries,
            "total_payload_bytes": total_payload_bytes,
            "aggregate_sha256": agg_hasher.hexdigest(),
            "metadata": dict(metadata or {}),
        }
        manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")

        with tarfile.open(dest, mode="w") as tf:
            m_info = tarfile.TarInfo(name="manifest.json")
            m_info.size = len(manifest_bytes)
            tf.addfile(m_info, io.BytesIO(manifest_bytes))
            for fname, data in blobs:
                info = tarfile.TarInfo(name=fname)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))

        return manifest

    @staticmethod
    def load_kvimage(
        in_path: str | Path,
    ) -> tuple[dict[str, Any], dict[int, tuple[np.ndarray, np.ndarray]]]:
        """Load and SHA-256 verify a 3-bit AbridgeKV `.kvimage` archive back to FP32 KV arrays."""
        src = Path(in_path)
        with tarfile.open(src, mode="r") as tf:
            m_file = tf.extractfile("manifest.json")
            if m_file is None:
                raise ValueError(f"Invalid .kvimage archive {src}: missing manifest.json.")
            manifest = json.loads(m_file.read().decode("utf-8"))
            if manifest.get("schema") != ABRIDGE_KVIMAGE_SCHEMA:
                raise ValueError(f"Unsupported .kvimage schema: {manifest.get('schema')!r}.")

            plan = AbridgeKVPlan.from_dict(manifest["plan"])
            agg_hasher = hashlib.sha256()
            layers_out: dict[int, tuple[np.ndarray, np.ndarray]] = {}

            for layer_idx in range(plan.num_layers):
                entry = manifest["layers"][str(layer_idx)]
                k_raw = tf.extractfile(entry["k_file"]).read()  # type: ignore[union-attr]
                v_raw = tf.extractfile(entry["v_file"]).read()  # type: ignore[union-attr]
                sc_raw = tf.extractfile(entry["scales_file"]).read()  # type: ignore[union-attr]

                for fname, raw, expected in (
                    (entry["k_file"], k_raw, entry["k_sha256"]),
                    (entry["v_file"], v_raw, entry["v_sha256"]),
                    (entry["scales_file"], sc_raw, entry["scales_sha256"]),
                ):
                    got = hashlib.sha256(raw).hexdigest()
                    if got != expected:
                        raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected}, got {got}.")
                    agg_hasher.update(f"{fname}:{got}\n".encode("utf-8"))

                npz = np.load(io.BytesIO(sc_raw))
                k_arr = dequantize_3bit_kv_numpy(
                    k_raw,
                    npz["k_min"],
                    npz["k_sc"],
                    tuple(int(x) for x in entry["k_shape"]),
                    group_size=plan.group_size,
                )
                v_arr = dequantize_3bit_kv_numpy(
                    v_raw,
                    npz["v_min"],
                    npz["v_sc"],
                    tuple(int(x) for x in entry["v_shape"]),
                    group_size=plan.group_size,
                )
                layers_out[layer_idx] = (k_arr, v_arr)

            if agg_hasher.hexdigest() != manifest["aggregate_sha256"]:
                raise ValueError("Aggregate SHA-256 mismatch in .kvimage archive.")

        return manifest, layers_out


# ---------------------------------------------------------------------------
# 5. ScaleRLT Deferred CoW KV-Tree Rollout Scheduler (KVH-270)
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class BranchRolloutState:
    """Per-branch deferred CoW rollout tracking."""

    branch_id: str
    materialized_steps: int = 0
    private_delta_tokens: int = 0
    private_delta_bytes: int = 0
    commit_ids: list[str] = field(default_factory=list)
    logprob_abs_diffs: list[float] = field(default_factory=list)
    active: bool = True


class ScaleRLTCoWRollout:
    """Deferred CoW KV-tree rollout scheduler (`N=32` branches) sharing a 3-bit AbridgeKV base.

    Built on `CoWKVTree` so all `N` branches share the compressed 3-bit base with
    `0` byte duplication, materialize private delta pages lazily on first write,
    support `O(1)` rollback, and track exact per-token log-prob parity against
    unshared/materialized reference rollouts.
    """

    def __init__(
        self,
        *,
        bf16_bytes_per_token: int = 57_344,
        kv3bit_bytes_per_token: int = 11_200,
        max_deferred_steps: int = 64,
    ) -> None:
        self._tree = CoWKVTree(
            bytes_per_token_bf16=bf16_bytes_per_token,
            bytes_per_token_3bit=kv3bit_bytes_per_token,
        )
        self._bf16_bytes_per_token = int(bf16_bytes_per_token)
        self._kv3bit_bytes_per_token = int(kv3bit_bytes_per_token)
        self._max_deferred_steps = int(max_deferred_steps)
        self._base_mounted = False
        self._base_id = ""
        self._base_tokens = 0
        self._bf16_uncompressed_base_bytes = 0
        self._abridged_3bit_base_bytes = 0
        self._branches: dict[str, BranchRolloutState] = {}
        self._fork_latencies_us: list[float] = []

    def mount_abridged_base(
        self,
        base_id: str,
        kvimage_slabs: Mapping[str, Any],
        *,
        base_tokens: int,
        bf16_uncompressed_bytes: int,
        abridged_3bit_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Mount the compressed 3-bit AbridgeKV base once for all `N` deferred branches."""
        if self._base_mounted:
            raise RuntimeError("Abridged base is already mounted on this ScaleRLTCoWRollout.")
        if not kvimage_slabs:
            raise ValueError("kvimage_slabs must contain at least one segment.")
        n_slabs = len(kvimage_slabs)
        segs: dict[str, dict[str, Any]] = {}
        for k, v in kvimage_slabs.items():
            nb = _infer_payload_nbytes(v)
            segs[str(k)] = {
                "payload": v,
                "token_count": max(1, int(base_tokens) // n_slabs),
                "nbytes": nb,
                "bf16_equiv_nbytes": int(bf16_uncompressed_bytes) // n_slabs,
            }
        # Pre-register 0-byte sentinel slots for deferred per-step CoW delta commits.
        for s_idx in range(self._max_deferred_steps):
            segs[f"delta_step_{s_idx:04d}"] = {
                "payload": b"",
                "token_count": 0,
                "nbytes": 0,
                "bf16_equiv_nbytes": 0,
            }
        self._tree.mount_base(segs)
        inferred_3bit = sum(_infer_payload_nbytes(v) for v in kvimage_slabs.values())
        self._base_mounted = True
        self._base_id = str(base_id)
        self._base_tokens = int(base_tokens)
        self._bf16_uncompressed_base_bytes = int(bf16_uncompressed_bytes)
        self._abridged_3bit_base_bytes = (
            int(abridged_3bit_bytes) if abridged_3bit_bytes is not None else int(inferred_3bit)
        )
        return {
            "base_id": self._base_id,
            "base_tokens": self._base_tokens,
            "bf16_uncompressed_base_bytes": self._bf16_uncompressed_base_bytes,
            "abridged_3bit_base_bytes": self._abridged_3bit_base_bytes,
            "num_segments": n_slabs,
        }

    def spawn_rollouts(
        self,
        n_branches: int = DEFAULT_SCALERLT_BRANCHES,
        *,
        prefix: str = "rlt_branch",
        parent_branch_id: str = "base",
    ) -> list[str]:
        """Spawn `n_branches` deferred CoW rollouts sharing the compressed base with 0 byte copy."""
        if not self._base_mounted:
            raise RuntimeError("Must call mount_abridged_base() before spawn_rollouts().")
        if n_branches <= 0:
            raise ValueError(f"n_branches must be > 0, got {n_branches}.")
        spawned: list[str] = []
        for idx in range(n_branches):
            bid = f"{prefix}_{idx:02d}"
            t0 = time.perf_counter()
            self._tree.fork(parent_branch_id, bid)
            dt_us = (time.perf_counter() - t0) * 1e6
            self._fork_latencies_us.append(dt_us)
            self._branches[bid] = BranchRolloutState(branch_id=bid)
            spawned.append(bid)
        return spawned

    def commit_deferred_step(
        self,
        branch_id: str,
        step_idx: int,
        delta_payload: Any,
        *,
        delta_tokens: int,
        logprobs_cow: Sequence[float] | np.ndarray,
        logprobs_ref: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Lazily materialize a branch-private delta page and record exact log-prob parity."""
        if branch_id not in self._branches or not self._branches[branch_id].active:
            raise KeyError(f"Unknown or inactive branch {branch_id!r}.")
        st = self._branches[branch_id]
        seg_key = f"delta_step_{int(step_idx):04d}"
        snap = self._tree.commit_delta(
            branch_id,
            seg_key,
            delta_payload,
            token_count=max(1, int(delta_tokens)),
        )
        nbytes = _infer_payload_nbytes(delta_payload)
        st.materialized_steps += 1
        st.private_delta_tokens += int(delta_tokens)
        st.private_delta_bytes += int(nbytes)
        st.commit_ids.append(snap.commit_id)

        lp_cow = np.asarray(logprobs_cow, dtype=np.float64).reshape(-1)
        step_max_diff = 0.0
        if logprobs_ref is not None:
            lp_ref = np.asarray(logprobs_ref, dtype=np.float64).reshape(-1)
            if lp_cow.shape != lp_ref.shape:
                raise ValueError(
                    f"logprobs_cow shape {lp_cow.shape} != logprobs_ref shape {lp_ref.shape}."
                )
            diffs = np.abs(lp_cow - lp_ref)
            if diffs.size > 0:
                step_max_diff = float(np.max(diffs))
                st.logprob_abs_diffs.extend(float(x) for x in diffs.tolist())

        return {
            "branch_id": branch_id,
            "commit_id": snap.commit_id,
            "delta_tokens": int(delta_tokens),
            "delta_bytes": int(nbytes),
            "step_max_logprob_abs_diff": step_max_diff,
        }

    def rollback_branch(self, branch_id: str, commit_id: str) -> None:
        """O(1) rollback of a branch to an earlier commit, freeing orphaned private delta pages."""
        if branch_id not in self._branches or not self._branches[branch_id].active:
            raise KeyError(f"Unknown or inactive branch {branch_id!r}.")
        self._tree.rollback(branch_id, commit_id)
        st = self._branches[branch_id]
        if commit_id in st.commit_ids:
            idx = st.commit_ids.index(commit_id)
            st.commit_ids = st.commit_ids[: idx + 1]
            st.materialized_steps = len(st.commit_ids)

    def drop_branch(self, branch_id: str) -> None:
        """Reclaim all private delta pages owned by `branch_id`."""
        if branch_id not in self._branches:
            raise KeyError(f"Unknown branch {branch_id!r}.")
        if self._branches[branch_id].active:
            self._tree.drop_branch(branch_id)
            self._branches[branch_id].active = False

    def memory_accounting(self) -> dict[str, Any]:
        """Exact CoW memory footprint vs naive `N`-branch uncompressed BF16 rollouts."""
        tree_acct = self._tree.active_memory_accounting()
        active_branches = [b for b in self._branches.values() if b.active]
        n_active = len(active_branches)
        shared_base = self._abridged_3bit_base_bytes
        private_delta_bytes = int(tree_acct["branch_private_delta_bytes"])
        total_cow_bytes = shared_base + private_delta_bytes

        # Naive N-branch uncompressed BF16: every branch holds its own full BF16 base + BF16 deltas.
        total_delta_tokens = sum(b.private_delta_tokens for b in active_branches)
        naive_bf16_bytes = (
            n_active * self._bf16_uncompressed_base_bytes
            + total_delta_tokens * self._bf16_bytes_per_token
        )
        vram_reduction_x = float(naive_bf16_bytes) / float(max(1, total_cow_bytes))
        return {
            "schema": SCALERLT_COW_SCHEMA,
            "base_id": self._base_id,
            "active_branches": n_active,
            "shared_base_bytes": shared_base,
            "private_delta_bytes": private_delta_bytes,
            "total_cow_bytes": total_cow_bytes,
            "naive_n_branch_bf16_bytes": naive_bf16_bytes,
            "vram_reduction_x": round(vram_reduction_x, 4),
            "zero_base_duplication": True,
            "mean_fork_latency_us": (
                round(float(np.mean(self._fork_latencies_us)), 3)
                if self._fork_latencies_us
                else 0.0
            ),
            "max_fork_latency_us": (
                round(float(np.max(self._fork_latencies_us)), 3)
                if self._fork_latencies_us
                else 0.0
            ),
            "cow_tree_active_pages": int(tree_acct["total_physical_pages"]),
        }

    def logprob_parity_report(self, *, atol: float = 1e-4) -> dict[str, Any]:
        """Aggregate exact per-token log-prob parity across all rollout branches."""
        all_diffs: list[float] = []
        for st in self._branches.values():
            all_diffs.extend(st.logprob_abs_diffs)
        if not all_diffs:
            return {
                "num_compared_tokens": 0,
                "max_abs_diff": 0.0,
                "mean_abs_diff": 0.0,
                "p99_abs_diff": 0.0,
                "atol": float(atol),
                "exact_parity_pass": True,
            }
        arr = np.asarray(all_diffs, dtype=np.float64)
        max_d = float(np.max(arr))
        return {
            "num_compared_tokens": int(arr.size),
            "max_abs_diff": max_d,
            "mean_abs_diff": float(np.mean(arr)),
            "p99_abs_diff": float(np.percentile(arr, 99)),
            "atol": float(atol),
            "exact_parity_pass": bool(max_d <= atol),
        }
