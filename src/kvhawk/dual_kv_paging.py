"""Model-Agnostic Dual-Buffer (`K != V`) 3-Bit Pre-RoPE `.kvimage` Engine.

Unlike Gemma-4's `K == V` single-buffer global layers (`1,940 B/tok`), standard
GQA/RoPE transformers (Qwen2.5-Coder, Qwen3-Coder, Llama-3, Mistral) maintain
distinct `k_proj` and `v_proj` projections across every transformer layer.

This module provides a reusable, Zero-PyTorch-default dual-buffer 3-bit
Lloyd-Max Pre-RoPE `.kvimage` codec, on-disk store, incremental `.kvlayer`
per-file swapper, `BlockJackMACGuard` block-table binding, and lazy-Torch GPU
mint + RoPE-on-page-in `DynamicCache` mounter.

Zero-PyTorch default:
    Importing `kvhawk.dual_kv_paging` imports ZERO `torch`, `triton`, or
    `transformers` at module level. All GPU paths import `torch` /
    `transformers` lazily inside function bodies.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .kv_block_guard import BlockJackMACGuard, canonical_data_ptr

DUAL_KV_IMAGE_SCHEMA = "kvhawk.dual_kv_3bit_image/v1"
DUAL_KV_CODEC_MODE = "pure3b_lloyd_max_dual_kv"
DEFAULT_BASE_SEED = 20260401
DEFAULT_LEFT_CTX_TOKENS = 256
DEFAULT_SEGMENT_MAX_TOKENS = 4096


# ---------------------------------------------------------------------------
# 1. Geometry & Exact Bytes/Token Accounting
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DualKVGeometry:
    """Transformer KV geometry for standard GQA/RoPE (`K != V`) models."""

    model_id: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int | None = None
    rope_theta: float = 1_000_000.0

    def __post_init__(self) -> None:
        if self.num_layers <= 0 or self.num_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError(
                f"Invalid geometry: layers={self.num_layers}, heads={self.num_kv_heads}, head_dim={self.head_dim}"
            )
        if (self.head_dim & (self.head_dim - 1)) != 0 or self.head_dim < 8:
            raise ValueError(f"head_dim must be a power of 2 >= 8 for FWHT + 3-bit packing, got {self.head_dim}")
        rdim = self.head_dim if self.rotary_dim is None else int(self.rotary_dim)
        if rdim <= 0 or rdim > self.head_dim:
            raise ValueError(f"Invalid rotary_dim={rdim} for head_dim={self.head_dim}")
        object.__setattr__(self, "rotary_dim", rdim)

    @property
    def packed_dim_bytes(self) -> int:
        """Exact 3-bit packed byte width for one vector of length `head_dim`."""
        return (self.head_dim // 8) * 3

    @property
    def bytes_per_vec_3bit(self) -> int:
        """Exact bytes per 3-bit quantized vector (packed 3-bit indices + FP16 L2 norm)."""
        return self.packed_dim_bytes + 2

    @property
    def bytes_per_token_bf16(self) -> int:
        """Exact BF16 dual `K + V` bytes per token across all layers & KV heads."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * 2

    @property
    def bytes_per_token_3bit(self) -> int:
        """Exact 3-bit Lloyd-Max dual `K + V` bytes per token across all layers & KV heads."""
        return 2 * self.num_layers * self.num_kv_heads * self.bytes_per_vec_3bit

    @property
    def compression_ratio(self) -> float:
        """Exact compression factor of 3-bit dual `K + V` vs BF16 dual `K + V`."""
        return self.bytes_per_token_bf16 / float(self.bytes_per_token_3bit)

    def segment_nbytes(self, num_tokens: int) -> int:
        """Exact raw binary size of a `.kvseg` file for `num_tokens` tokens."""
        return int(num_tokens) * self.bytes_per_token_3bit

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "num_layers": int(self.num_layers),
            "num_kv_heads": int(self.num_kv_heads),
            "head_dim": int(self.head_dim),
            "rotary_dim": int(self.rotary_dim or self.head_dim),
            "rope_theta": float(self.rope_theta),
            "bytes_per_token_bf16": int(self.bytes_per_token_bf16),
            "bytes_per_token_3bit": int(self.bytes_per_token_3bit),
            "compression_ratio": round(self.compression_ratio, 6),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DualKVGeometry:
        return cls(
            model_id=str(data["model_id"]),
            num_layers=int(data["num_layers"]),
            num_kv_heads=int(data["num_kv_heads"]),
            head_dim=int(data["head_dim"]),
            rotary_dim=int(data.get("rotary_dim", data["head_dim"])),
            rope_theta=float(data.get("rope_theta", 1_000_000.0)),
        )

    @classmethod
    def from_hf_config(cls, config: Any, *, model_id: str | None = None) -> DualKVGeometry:
        """Extract `DualKVGeometry` from any HuggingFace-style model config (duck-typed)."""
        num_layers = int(getattr(config, "num_hidden_layers"))
        num_heads = int(getattr(config, "num_attention_heads"))
        num_kv_heads = int(getattr(config, "num_key_value_heads", num_heads))
        hidden_size = int(getattr(config, "hidden_size"))
        head_dim = int(getattr(config, "head_dim", None) or (hidden_size // num_heads))
        rope_theta = float(getattr(config, "rope_theta", 1_000_000.0))
        partial_rotary = float(getattr(config, "partial_rotary_factor", 1.0))
        rotary_dim = int(round(head_dim * partial_rotary))
        mid = model_id or str(getattr(config, "_name_or_path", "unknown"))
        return cls(
            model_id=mid,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            rope_theta=rope_theta,
        )


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Exact Beta Lloyd-Max Codebook + FWHT + 3-Bit Bit-Packing
# ---------------------------------------------------------------------------
@lru_cache(maxsize=32)
def solve_beta_lloyd_max_np(dim: int, bits: int = 3, n_iters: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Exact Lloyd-Max centroids & midpoints for unit-sphere `Beta((D-1)/2, (D-1)/2)` marginal."""
    n_levels = 1 << int(bits)
    bound = min(0.9999, 5.5 / math.sqrt(float(dim)))
    grid = np.linspace(-bound, bound, 16001, dtype=np.float64)
    log_pdf = 0.5 * (float(dim) - 3.0) * np.log1p(-(grid ** 2))
    log_pdf -= log_pdf.max()
    pdf = np.exp(log_pdf)
    pdf /= pdf.sum()
    cdf = np.cumsum(pdf)

    qs = (np.arange(n_levels, dtype=np.float64) + 0.5) / float(n_levels)
    centroids = np.interp(qs, cdf, grid)
    for _ in range(n_iters):
        bounds = 0.5 * (centroids[:-1] + centroids[1:])
        edges = np.concatenate(([-bound - 1e-6], bounds, [bound + 1e-6]))
        new_c = centroids.copy()
        for k in range(n_levels):
            m = (grid >= edges[k]) & (grid < edges[k + 1])
            w = pdf[m].sum()
            if w > 1e-15:
                new_c[k] = (grid[m] * pdf[m]).sum() / w
        if np.max(np.abs(new_c - centroids)) < 1e-10:
            centroids = new_c
            break
        centroids = new_c
    thresholds = 0.5 * (centroids[:-1] + centroids[1:])
    c_arr = centroids.astype(np.float32)
    t_arr = thresholds.astype(np.float32)
    c_arr.setflags(write=False)
    t_arr.setflags(write=False)
    return c_arr, t_arr


def fwht_normalized_np(x: np.ndarray) -> np.ndarray:
    """Orthonormal Walsh-Hadamard transform along last dim `D` (power of 2) in pure NumPy."""
    d = int(x.shape[-1])
    if (d & (d - 1)) != 0 or d <= 0:
        raise ValueError(f"FWHT requires power-of-2 dim, got {d}")
    orig_shape = x.shape
    h = np.asarray(x, dtype=np.float32).reshape(-1, d).copy()
    step = 1
    while step < d:
        v = h.reshape(-1, d // (2 * step), 2, step)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :]
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        step *= 2
    h *= float(d ** -0.5)
    return h.reshape(orig_shape)


def pack_3bit_np(idx: np.ndarray) -> np.ndarray:
    """Pack 8 values in `{0..7}` along last dim into 3 `uint8` bytes (exact 3.00 bits/coord)."""
    arr = np.asarray(idx, dtype=np.uint32)
    s = arr.shape
    if s[-1] % 8 != 0:
        raise ValueError(f"Last dim must be divisible by 8, got {s[-1]}")
    v = arr.reshape(*s[:-1], s[-1] // 8, 8)
    packed24 = (
        v[..., 0]
        | (v[..., 1] << 3)
        | (v[..., 2] << 6)
        | (v[..., 3] << 9)
        | (v[..., 4] << 12)
        | (v[..., 5] << 15)
        | (v[..., 6] << 18)
        | (v[..., 7] << 21)
    )
    b0 = (packed24 & 0xFF).astype(np.uint8)
    b1 = ((packed24 >> 8) & 0xFF).astype(np.uint8)
    b2 = ((packed24 >> 16) & 0xFF).astype(np.uint8)
    return np.stack((b0, b1, b2), axis=-1).reshape(*s[:-1], (s[-1] // 8) * 3)


def unpack_3bit_np(packed: np.ndarray) -> np.ndarray:
    """Unpack 3 `uint8` bytes into 8 values in `{0..7}`."""
    arr = np.asarray(packed, dtype=np.uint8)
    s = arr.shape
    if s[-1] % 3 != 0:
        raise ValueError(f"Last dim must be divisible by 3, got {s[-1]}")
    g = arr.reshape(*s[:-1], s[-1] // 3, 3).astype(np.uint32)
    p24 = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16)
    vals = [((p24 >> (3 * i)) & 7).astype(np.uint8) for i in range(8)]
    return np.stack(vals, axis=-1).reshape(*s[:-1], (s[-1] // 3) * 8)


def _make_rht_signs(dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic `{-1, +1}` float32 sign vectors for 2-stage Randomized Hadamard Transform."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    d1 = (rng.integers(0, 2, size=(dim,), dtype=np.int8) * 2 - 1).astype(np.float32)
    d2 = (rng.integers(0, 2, size=(dim,), dtype=np.int8) * 2 - 1).astype(np.float32)
    return d1, d2


class DualKV3BitCodec:
    """3-bit Lloyd-Max + 2-stage Randomized FWHT codec for dual `K_pre_rope` & `V` buffers.

    Supports both pure-NumPy CPU execution (Zero-PyTorch) and lazy-Torch CUDA execution
    with bit-exact sign schedules and identical Lloyd-Max codebooks.
    """

    def __init__(self, head_dim: int, *, num_layers: int, base_seed: int = DEFAULT_BASE_SEED) -> None:
        if (head_dim & (head_dim - 1)) != 0 or head_dim < 8:
            raise ValueError(f"head_dim must be power of 2 >= 8, got {head_dim}")
        self.head_dim = int(head_dim)
        self.num_layers = int(num_layers)
        self.base_seed = int(base_seed)
        self.centroids_np, self.thresholds_np = solve_beta_lloyd_max_np(self.head_dim, bits=3)

        self._k_signs_np: list[tuple[np.ndarray, np.ndarray]] = []
        self._v_signs_np: list[tuple[np.ndarray, np.ndarray]] = []
        for li in range(self.num_layers):
            self._k_signs_np.append(_make_rht_signs(self.head_dim, self.base_seed + li * 1009 + 17))
            self._v_signs_np.append(_make_rht_signs(self.head_dim, self.base_seed + li * 1009 + 53))

        self._torch_cache: dict[str, dict[str, Any]] = {}

    def fingerprint(self) -> str:
        """Deterministic SHA-256 hex digest of codebook and all layer K/V orthogonal signs."""
        h = hashlib.sha256()
        h.update(f"{DUAL_KV_CODEC_MODE}:{self.head_dim}:{self.num_layers}:{self.base_seed}".encode("utf-8"))
        h.update(self.centroids_np.tobytes())
        h.update(self.thresholds_np.tobytes())
        for li in range(self.num_layers):
            kd1, kd2 = self._k_signs_np[li]
            vd1, vd2 = self._v_signs_np[li]
            h.update(kd1.tobytes())
            h.update(kd2.tobytes())
            h.update(vd1.tobytes())
            h.update(vd2.tobytes())
        return h.hexdigest()

    # -- Pure-NumPy CPU path ------------------------------------------------
    def encode_np(self, x: np.ndarray, *, layer_idx: int, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """Quantize `[..., D]` float array -> `(packed_uint8[..., (D//8)*3], norm_fp16[...])`."""
        d1, d2 = self._k_signs_np[layer_idx] if kind == "k" else self._v_signs_np[layer_idx]
        xf = np.asarray(x, dtype=np.float32)
        norms = np.linalg.norm(xf, axis=-1, keepdims=True)
        safe = np.maximum(norms, 1e-8)
        unit = xf / safe
        rot = fwht_normalized_np(fwht_normalized_np(unit * d1) * d2)
        idx = np.searchsorted(self.thresholds_np, rot, side="right").astype(np.uint8)
        packed = pack_3bit_np(idx)
        return packed, norms.squeeze(-1).astype(np.float16)

    def decode_np(self, packed: np.ndarray, norms: np.ndarray, *, layer_idx: int, kind: str) -> np.ndarray:
        """Dequantize `(packed_uint8, norm_fp16)` -> float32 `[..., D]`."""
        d1, d2 = self._k_signs_np[layer_idx] if kind == "k" else self._v_signs_np[layer_idx]
        idx = unpack_3bit_np(packed)
        q_rot = self.centroids_np[idx]
        unit_hat = fwht_normalized_np(fwht_normalized_np(q_rot) * d2) * d1
        return (unit_hat * np.asarray(norms, dtype=np.float32)[..., None]).astype(np.float32)

    # -- Lazy-Torch GPU fast path -------------------------------------------
    def _get_torch_buffers(self, device: Any) -> dict[str, Any]:
        import torch

        dev = torch.device(device)
        key = str(dev)
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached
        bufs = {
            "centroids": torch.from_numpy(self.centroids_np.copy()).to(device=dev, dtype=torch.float32),
            "thresholds": torch.from_numpy(self.thresholds_np.copy()).to(device=dev, dtype=torch.float32),
            "k_d1": [torch.from_numpy(d1.copy()).to(device=dev, dtype=torch.float32) for d1, _ in self._k_signs_np],
            "k_d2": [torch.from_numpy(d2.copy()).to(device=dev, dtype=torch.float32) for _, d2 in self._k_signs_np],
            "v_d1": [torch.from_numpy(d1.copy()).to(device=dev, dtype=torch.float32) for d1, _ in self._v_signs_np],
            "v_d2": [torch.from_numpy(d2.copy()).to(device=dev, dtype=torch.float32) for _, d2 in self._v_signs_np],
        }
        self._torch_cache[key] = bufs
        return bufs

    @staticmethod
    def _fwht_torch(x: Any) -> Any:
        import torch

        d = x.shape[-1]
        orig_shape = x.shape
        h = x.reshape(-1, d)
        step = 1
        while step < d:
            h = h.view(-1, d // (2 * step), 2, step)
            a = h[:, :, 0, :]
            b = h[:, :, 1, :]
            h = torch.stack((a + b, a - b), dim=2).reshape(-1, d)
            step *= 2
        return (h * (d ** -0.5)).reshape(orig_shape)

    @staticmethod
    def _pack_3bit_torch(idx: Any) -> Any:
        import torch

        s = idx.shape
        v = idx.view(*s[:-1], s[-1] // 8, 8).to(torch.int32)
        p24 = (
            v[..., 0]
            | (v[..., 1] << 3)
            | (v[..., 2] << 6)
            | (v[..., 3] << 9)
            | (v[..., 4] << 12)
            | (v[..., 5] << 15)
            | (v[..., 6] << 18)
            | (v[..., 7] << 21)
        )
        b0 = (p24 & 0xFF).to(torch.uint8)
        b1 = ((p24 >> 8) & 0xFF).to(torch.uint8)
        b2 = ((p24 >> 16) & 0xFF).to(torch.uint8)
        return torch.stack((b0, b1, b2), dim=-1).view(*s[:-1], (s[-1] // 8) * 3)

    @staticmethod
    def _unpack_3bit_torch(packed: Any) -> Any:
        import torch

        s = packed.shape
        g = packed.view(*s[:-1], s[-1] // 3, 3).to(torch.int32)
        p24 = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16)
        vals = [(p24 >> (3 * i)) & 7 for i in range(8)]
        return torch.stack(vals, dim=-1).view(*s[:-1], (s[-1] // 3) * 8).long()

    def encode_torch(self, x: Any, *, layer_idx: int, kind: str) -> tuple[Any, Any]:
        """Vectorized PyTorch CUDA/CPU 3-bit Lloyd-Max encode."""
        import torch

        bufs = self._get_torch_buffers(x.device)
        d1 = bufs["k_d1"][layer_idx] if kind == "k" else bufs["v_d1"][layer_idx]
        d2 = bufs["k_d2"][layer_idx] if kind == "k" else bufs["v_d2"][layer_idx]
        xf = x.float()
        norms = xf.norm(dim=-1, keepdim=True)
        unit = xf / norms.clamp_min(1e-8)
        rot = self._fwht_torch(self._fwht_torch(unit * d1) * d2)
        idx = torch.bucketize(rot, bufs["thresholds"], right=True).to(torch.uint8)
        packed = self._pack_3bit_torch(idx)
        return packed, norms.squeeze(-1).to(torch.float16)

    def decode_torch(self, packed: Any, norms: Any, *, layer_idx: int, kind: str, dtype: Any = None) -> Any:
        """Vectorized PyTorch CUDA/CPU 3-bit Lloyd-Max decode."""
        import torch

        bufs = self._get_torch_buffers(packed.device)
        d1 = bufs["k_d1"][layer_idx] if kind == "k" else bufs["v_d1"][layer_idx]
        d2 = bufs["k_d2"][layer_idx] if kind == "k" else bufs["v_d2"][layer_idx]
        idx = self._unpack_3bit_torch(packed)
        q_rot = bufs["centroids"][idx]
        unit_hat = self._fwht_torch(self._fwht_torch(q_rot) * d2) * d1
        out = unit_hat * norms.float().unsqueeze(-1)
        return out.to(dtype) if dtype is not None else out


# ---------------------------------------------------------------------------
# 3. Dual-Buffer `.kvimage` On-Disk Store + Incremental `.kvlayer` Swap + BlockJack
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class DualKVSegmentMeta:
    """Manifest metadata for a single dual-KV `.kvseg` segment."""

    seg_id: str
    rel_path: str
    num_tokens: int
    token_start: int
    filename: str
    sha256: str
    nbytes: int
    generation_id: int = 1
    source_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DualKVSegmentMeta:
        return cls(
            seg_id=str(data["seg_id"]),
            rel_path=str(data["rel_path"]),
            num_tokens=int(data["num_tokens"]),
            token_start=int(data["token_start"]),
            filename=str(data["filename"]),
            sha256=str(data["sha256"]),
            nbytes=int(data["nbytes"]),
            generation_id=int(data.get("generation_id", 1)),
            source_sha256=str(data.get("source_sha256", "")),
        )


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(payload)
        fh.flush()
    os.replace(tmp, path)


def serialize_dual_kv_segment(
    geometry: DualKVGeometry,
    k_idx: np.ndarray,
    k_norm: np.ndarray,
    v_idx: np.ndarray,
    v_norm: np.ndarray,
) -> bytes:
    """Pack `(k_idx, k_norm, v_idx, v_norm)` into exact raw binary `.kvseg` payload."""
    L, H, P = geometry.num_layers, geometry.num_kv_heads, geometry.packed_dim_bytes
    T = int(k_idx.shape[2])
    expected_idx = (L, H, T, P)
    expected_norm = (L, H, T)
    if k_idx.shape != expected_idx or v_idx.shape != expected_idx:
        raise ValueError(f"Expected idx shape {expected_idx}, got K={k_idx.shape}, V={v_idx.shape}")
    if k_norm.shape != expected_norm or v_norm.shape != expected_norm:
        raise ValueError(f"Expected norm shape {expected_norm}, got K={k_norm.shape}, V={v_norm.shape}")
    parts = [
        np.ascontiguousarray(k_idx, dtype=np.uint8).tobytes(),
        np.ascontiguousarray(k_norm, dtype=np.float16).tobytes(),
        np.ascontiguousarray(v_idx, dtype=np.uint8).tobytes(),
        np.ascontiguousarray(v_norm, dtype=np.float16).tobytes(),
    ]
    raw = b"".join(parts)
    if len(raw) != geometry.segment_nbytes(T):
        raise AssertionError(f"Segment size mismatch: {len(raw)} != {geometry.segment_nbytes(T)}")
    return raw


def deserialize_dual_kv_segment(
    geometry: DualKVGeometry,
    raw: bytes | memoryview,
    num_tokens: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-copy view of raw binary `.kvseg` payload into `(k_idx, k_norm, v_idx, v_norm)`."""
    L, H, P = geometry.num_layers, geometry.num_kv_heads, geometry.packed_dim_bytes
    T = int(num_tokens)
    expected = geometry.segment_nbytes(T)
    if len(raw) != expected:
        raise ValueError(f"Corrupt .kvseg length: got {len(raw)} bytes, expected {expected} for T={T}")
    idx_bytes = L * H * T * P
    norm_bytes = L * H * T * 2
    off = 0
    k_idx = np.frombuffer(raw, dtype=np.uint8, count=idx_bytes, offset=off).reshape(L, H, T, P)
    off += idx_bytes
    k_norm = np.frombuffer(raw, dtype=np.float16, count=L * H * T, offset=off).reshape(L, H, T)
    off += norm_bytes
    v_idx = np.frombuffer(raw, dtype=np.uint8, count=idx_bytes, offset=off).reshape(L, H, T, P)
    off += idx_bytes
    v_norm = np.frombuffer(raw, dtype=np.float16, count=L * H * T, offset=off).reshape(L, H, T)
    return k_idx, k_norm, v_idx, v_norm


class DualKV3BitImage:
    """SHA-256-pinned Dual-Buffer (`K != V`) 3-bit Pre-RoPE `.kvimage` directory."""

    def __init__(
        self,
        image_dir: str | Path,
        *,
        geometry: DualKVGeometry,
        codec_fingerprint: str,
        base_seed: int = DEFAULT_BASE_SEED,
        left_ctx_tokens: int = DEFAULT_LEFT_CTX_TOKENS,
        segment_max_tokens: int = DEFAULT_SEGMENT_MAX_TOKENS,
        segments: list[DualKVSegmentMeta] | None = None,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.image_dir = Path(image_dir).resolve()
        self.geometry = geometry
        self.codec_fingerprint = str(codec_fingerprint)
        self.base_seed = int(base_seed)
        self.left_ctx_tokens = int(left_ctx_tokens)
        self.segment_max_tokens = int(segment_max_tokens)
        self.segments: list[DualKVSegmentMeta] = list(segments or [])
        self.extra_meta: dict[str, Any] = dict(extra_meta or {})
        self._sha256_verified: bool = False
        self._verified_generation_sig: tuple[tuple[str, int, str], ...] | None = None
        self._verify_once_ms: float = 0.0
        self._pinned_host: dict[str, Any] | None = None
        self._pinned_generation_sig: tuple[tuple[str, int, str], ...] | None = None

    def _generation_signature(self) -> tuple[tuple[str, int, str], ...]:
        return tuple((s.filename, int(s.generation_id), s.sha256) for s in self.segments)

    @property
    def is_sha256_verified(self) -> bool:
        """True if all current-generation segments passed SHA-256 verification."""
        return bool(self._sha256_verified and self._verified_generation_sig == self._generation_signature())

    @property
    def verify_once_ms(self) -> float:
        """Elapsed ms of the one-time SHA-256 verification on `open(..., verify_once=True)`."""
        return float(self._verify_once_ms)

    @property
    def has_pinned_host(self) -> bool:
        """True if current-generation segments are preloaded in pinned host memory."""
        return bool(self._pinned_host is not None and self._pinned_generation_sig == self._generation_signature())

    @property
    def manifest_path(self) -> Path:
        return self.image_dir / "manifest.json"

    @property
    def total_tokens(self) -> int:
        return sum(s.num_tokens for s in self.segments)

    @property
    def total_segment_bytes(self) -> int:
        return sum(s.nbytes for s in self.segments)

    def _recompute_offsets(self) -> None:
        cursor = 0
        for seg in self.segments:
            seg.token_start = cursor
            cursor += seg.num_tokens

    def save_manifest(self) -> Path:
        self._recompute_offsets()
        self.image_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": DUAL_KV_IMAGE_SCHEMA,
            "codec_mode": DUAL_KV_CODEC_MODE,
            "codec_fingerprint": self.codec_fingerprint,
            "base_seed": int(self.base_seed),
            "left_ctx_tokens": int(self.left_ctx_tokens),
            "segment_max_tokens": int(self.segment_max_tokens),
            "geometry": self.geometry.to_dict(),
            "total_tokens": int(self.total_tokens),
            "total_segment_bytes": int(self.total_segment_bytes),
            "bytes_per_token_3bit": int(self.geometry.bytes_per_token_3bit),
            "bytes_per_token_bf16": int(self.geometry.bytes_per_token_bf16),
            "compression_ratio": round(self.geometry.compression_ratio, 6),
            "segments": [s.to_dict() for s in self.segments],
            "files_sha256": {s.filename: s.sha256 for s in self.segments},
            "extra_meta": self.extra_meta,
        }
        _atomic_write_bytes(self.manifest_path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
        return self.manifest_path

    @classmethod
    def open(cls, image_dir: str | Path, *, verify: bool = True, verify_once: bool = False) -> DualKV3BitImage:
        root = Path(image_dir).resolve()
        mpath = root / "manifest.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing DualKV3BitImage manifest: {mpath}")
        data = json.loads(mpath.read_text(encoding="utf-8"))
        if data.get("schema") != DUAL_KV_IMAGE_SCHEMA:
            raise ValueError(f"Unsupported manifest schema: {data.get('schema')!r}")
        geom = DualKVGeometry.from_dict(data["geometry"])
        segs = [DualKVSegmentMeta.from_dict(s) for s in data["segments"]]
        img = cls(
            root,
            geometry=geom,
            codec_fingerprint=str(data["codec_fingerprint"]),
            base_seed=int(data.get("base_seed", DEFAULT_BASE_SEED)),
            left_ctx_tokens=int(data.get("left_ctx_tokens", DEFAULT_LEFT_CTX_TOKENS)),
            segment_max_tokens=int(data.get("segment_max_tokens", DEFAULT_SEGMENT_MAX_TOKENS)),
            segments=segs,
            extra_meta=data.get("extra_meta") or {},
        )
        if verify or verify_once:
            t0 = time.perf_counter()
            img.verify_all_sha256()
            img._verify_once_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return img

    def verify_all_sha256(self) -> dict[str, str]:
        """Verify exact SHA-256 and byte length of every `.kvseg` file on disk."""
        verified: dict[str, str] = {}
        for seg in self.segments:
            p = self.image_dir / seg.filename
            if not p.is_file():
                raise FileNotFoundError(f"Missing segment file: {p}")
            actual_size = p.stat().st_size
            expected_size = self.geometry.segment_nbytes(seg.num_tokens)
            if actual_size != seg.nbytes or actual_size != expected_size:
                raise ValueError(
                    f"Segment size mismatch for {seg.filename}: disk={actual_size}, "
                    f"manifest={seg.nbytes}, expected={expected_size}"
                )
            digest = sha256_file(p)
            if digest != seg.sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {seg.filename}: expected {seg.sha256}, got {digest}"
                )
            verified[seg.filename] = digest
        self._sha256_verified = True
        self._verified_generation_sig = self._generation_signature()
        return verified

    def preload_pinned_host(self, *, pin_memory: bool | None = None) -> dict[str, Any]:
        """Preload all `.kvseg` tensors into contiguous pinned host memory (`torch.empty(..., pin_memory=True)`).

        Eliminates per-query disk I/O and CPU staging copies so `page_in_dual_kv_to_dynamic_cache`
        streams per-layer 3-bit K/V tensors directly via `non_blocking=True` async H2D DMA.
        Imports `torch` lazily to preserve Zero-PyTorch default on module import.
        """
        import torch

        t0 = time.perf_counter()
        if not self.segments:
            raise ValueError("Cannot preload_pinned_host on an image with zero segments")

        k_idx_parts, k_norm_parts, v_idx_parts, v_norm_parts = [], [], [], []
        for idx in range(len(self.segments)):
            ki, kn, vi, vn = self.load_segment_arrays(idx)
            k_idx_parts.append(ki)
            k_norm_parts.append(kn)
            v_idx_parts.append(vi)
            v_norm_parts.append(vn)

        k_idx_all = np.concatenate(k_idx_parts, axis=2) if len(k_idx_parts) > 1 else k_idx_parts[0]
        k_norm_all = np.concatenate(k_norm_parts, axis=2) if len(k_norm_parts) > 1 else k_norm_parts[0]
        v_idx_all = np.concatenate(v_idx_parts, axis=2) if len(v_idx_parts) > 1 else v_idx_parts[0]
        v_norm_all = np.concatenate(v_norm_parts, axis=2) if len(v_norm_parts) > 1 else v_norm_parts[0]

        want_pin = bool(torch.cuda.is_available()) if pin_memory is None else bool(pin_memory)
        use_pin = want_pin and bool(torch.cuda.is_available())

        def _alloc_host(arr: np.ndarray) -> Any:
            src = torch.from_numpy(np.ascontiguousarray(arr))
            buf = torch.empty(src.shape, dtype=src.dtype, pin_memory=use_pin)
            buf.copy_(src)
            return buf

        L = int(self.geometry.num_layers)
        k_idx_layers = [_alloc_host(k_idx_all[li]) for li in range(L)]
        k_norm_layers = [_alloc_host(k_norm_all[li]) for li in range(L)]
        v_idx_layers = [_alloc_host(v_idx_all[li]) for li in range(L)]
        v_norm_layers = [_alloc_host(v_norm_all[li]) for li in range(L)]

        total_bytes = sum(
            int(t.numel() * t.element_size())
            for group in (k_idx_layers, k_norm_layers, v_idx_layers, v_norm_layers)
            for t in group
        )
        preload_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        meta = {
            "n_tokens": int(k_idx_all.shape[2]),
            "n_layers": L,
            "total_bytes": int(total_bytes),
            "pinned": bool(use_pin),
            "preload_ms": preload_ms,
        }
        self._pinned_host = {
            "k_idx_layers": k_idx_layers,
            "k_norm_layers": k_norm_layers,
            "v_idx_layers": v_idx_layers,
            "v_norm_layers": v_norm_layers,
            "n_tokens": int(k_idx_all.shape[2]),
            "meta": meta,
        }
        self._pinned_generation_sig = self._generation_signature()
        return meta

    def release_pinned_host(self) -> None:
        """Release cached pinned host buffers."""
        self._pinned_host = None
        self._pinned_generation_sig = None

    def write_segment(
        self,
        *,
        seg_id: str,
        rel_path: str,
        k_idx: np.ndarray,
        k_norm: np.ndarray,
        v_idx: np.ndarray,
        v_norm: np.ndarray,
        generation_id: int = 1,
        source_sha256: str = "",
        filename: str | None = None,
    ) -> DualKVSegmentMeta:
        """Write a single `.kvseg` file and append its metadata (call `save_manifest()` after)."""
        raw = serialize_dual_kv_segment(self.geometry, k_idx, k_norm, v_idx, v_norm)
        fname = filename or f"segments/{len(self.segments):03d}_{seg_id}.kvseg"
        fpath = self.image_dir / fname
        _atomic_write_bytes(fpath, raw)
        digest = hashlib.sha256(raw).hexdigest()
        meta = DualKVSegmentMeta(
            seg_id=seg_id,
            rel_path=rel_path,
            num_tokens=int(k_idx.shape[2]),
            token_start=self.total_tokens,
            filename=fname,
            sha256=digest,
            nbytes=len(raw),
            generation_id=int(generation_id),
            source_sha256=str(source_sha256),
        )
        self.segments.append(meta)
        return meta

    def load_segment_arrays(self, seg_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seg = self.segments[seg_index]
        raw = (self.image_dir / seg.filename).read_bytes()
        return deserialize_dual_kv_segment(self.geometry, raw, seg.num_tokens)

    def swap_segment(
        self,
        seg_index: int,
        *,
        k_idx: np.ndarray,
        k_norm: np.ndarray,
        v_idx: np.ndarray,
        v_norm: np.ndarray,
        source_sha256: str = "",
        blockjack_guard: BlockJackMACGuard | None = None,
        tenant_id: str | None = None,
    ) -> DualKVSegmentMeta:
        """Incremental per-file `.kvlayer` swap: replace ONLY `seg_index` without touching others."""
        old = self.segments[seg_index]
        new_gen = int(old.generation_id) + 1
        raw = serialize_dual_kv_segment(self.geometry, k_idx, k_norm, v_idx, v_norm)
        new_fname = f"segments/{seg_index:03d}_{old.seg_id}_g{new_gen}.kvseg"
        _atomic_write_bytes(self.image_dir / new_fname, raw)
        digest = hashlib.sha256(raw).hexdigest()
        updated = DualKVSegmentMeta(
            seg_id=old.seg_id,
            rel_path=old.rel_path,
            num_tokens=int(k_idx.shape[2]),
            token_start=old.token_start,
            filename=new_fname,
            sha256=digest,
            nbytes=len(raw),
            generation_id=new_gen,
            source_sha256=str(source_sha256),
        )
        self.segments[seg_index] = updated
        self._pinned_host = None
        self._pinned_generation_sig = None
        self._sha256_verified = False
        self._verified_generation_sig = None
        self.save_manifest()
        if blockjack_guard is not None and tenant_id is not None:
            ptrs = self._segment_dual_ptr_map(seg_index, updated)
            blockjack_guard.bind_block_table_entry(
                tenant_id=tenant_id,
                logical_block_id=seg_index,
                slab_id=f"{updated.seg_id}:g{updated.generation_id}",
                data_ptr=ptrs,
                seq_len=updated.num_tokens,
                generation_id=updated.generation_id,
                allocated_bytes=updated.nbytes,
            )
        return updated

    @staticmethod
    def _segment_dual_ptr_map(seg_index: int, seg: DualKVSegmentMeta) -> dict[str, int]:
        """Derive deterministic 64-bit K/V buffer capability addresses from SHA-256 for CPU/disk binding."""
        digest_bytes = bytes.fromhex(seg.sha256)
        k_ptr = int.from_bytes(digest_bytes[0:8], "little") | (1 << 40)
        v_ptr = int.from_bytes(digest_bytes[8:16], "little") | (1 << 41)
        return {"k_slab_ptr": k_ptr, "v_slab_ptr": v_ptr}

    def bind_blockjack_guard(
        self,
        guard: BlockJackMACGuard,
        tenant_id: str,
        *,
        live_ptrs: Mapping[int, Mapping[str, int]] | None = None,
    ) -> list[Any]:
        """Bind every segment in this dual-KV image into `BlockJackMACGuard`'s block table."""
        entries = []
        for idx, seg in enumerate(self.segments):
            ptr_map = live_ptrs[idx] if (live_ptrs is not None and idx in live_ptrs) else self._segment_dual_ptr_map(idx, seg)
            entry = guard.bind_block_table_entry(
                tenant_id=tenant_id,
                logical_block_id=idx,
                slab_id=f"{seg.seg_id}:g{seg.generation_id}",
                data_ptr=ptr_map,
                seq_len=seg.num_tokens,
                generation_id=seg.generation_id,
                allocated_bytes=seg.nbytes,
            )
            entries.append(entry)
        return entries

    def verify_blockjack_guard(
        self,
        guard: BlockJackMACGuard,
        tenant_id: str,
        *,
        live_ptrs: Mapping[int, Mapping[str, int]] | None = None,
    ) -> int:
        """Verify every segment entry in `BlockJackMACGuard` before page-in; raises `BlockJackFaultError`."""
        verified = 0
        for idx, seg in enumerate(self.segments):
            entry = guard._block_table.get((str(tenant_id), int(idx)))
            if entry is None:
                from .kv_block_guard import BlockJackFaultError

                guard.fault_count += 1
                raise BlockJackFaultError(
                    f"Missing BlockJack block-table entry for tenant={tenant_id!r}, block={idx}",
                    fault_class="missing_block_entry",
                    tenant_id=str(tenant_id),
                    slab_id=f"{seg.seg_id}:g{seg.generation_id}",
                )
            ptr_map = live_ptrs[idx] if (live_ptrs is not None and idx in live_ptrs) else self._segment_dual_ptr_map(idx, seg)
            expected_ptr = canonical_data_ptr(ptr_map)
            guard.verify_entry(
                tenant_id=tenant_id,
                slab_id=f"{seg.seg_id}:g{seg.generation_id}",
                data_ptr=expected_ptr,
                seq_len=seg.num_tokens,
                generation_id=seg.generation_id,
                mac=entry.mac,
                logical_block_id=idx,
            )
            verified += 1
        return verified


# ---------------------------------------------------------------------------
# 4. Lazy-Torch GPU Minting & Target-Position RoPE Page-In
# ---------------------------------------------------------------------------
def _rotate_half_torch(x: Any) -> Any:
    import torch

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_on_page_in(k_pre_rope: Any, position_ids: Any, rotary_emb: Any) -> Any:
    """Apply target-position RoPE to dequantized pre-RoPE Keys `[B, H, T, D]` at page-in time."""
    cos, sin = rotary_emb(k_pre_rope, position_ids)
    cos = cos.unsqueeze(1)  # [B, 1, T, D]
    sin = sin.unsqueeze(1)
    rot_dim = cos.shape[-1]
    if rot_dim == k_pre_rope.shape[-1]:
        return ((k_pre_rope * cos) + (_rotate_half_torch(k_pre_rope) * sin)).to(k_pre_rope.dtype)
    k_rot, k_pass = k_pre_rope[..., :rot_dim], k_pre_rope[..., rot_dim:]
    k_rot = (k_rot * cos) + (_rotate_half_torch(k_rot) * sin)
    import torch

    return torch.cat((k_rot, k_pass), dim=-1).to(k_pre_rope.dtype)


def _get_decoder_layers(model: Any) -> Any:
    base = getattr(model, "model", model)
    if hasattr(base, "layers"):
        return base.layers
    raise AttributeError(f"Could not locate decoder layers on {type(model).__name__}")


def _get_rotary_emb(model: Any) -> Any:
    base = getattr(model, "model", model)
    if hasattr(base, "rotary_emb"):
        return base.rotary_emb
    layers = _get_decoder_layers(model)
    if layers and hasattr(layers[0].self_attn, "rotary_emb"):
        return layers[0].self_attn.rotary_emb
    raise AttributeError(f"Could not locate rotary_emb on {type(model).__name__}")


def _get_kv_biases(model: Any, geometry: DualKVGeometry) -> tuple[list[Any], list[Any]]:
    """Return per-layer `(k_bias, v_bias)` reshaped to `[H_kv, 1, D]` (or `None` if biasless / QK-normed).

    Models like Qwen2.5 have large static per-channel `k_proj.bias` outliers (e.g., |b| ~ 100).
    Subtracting `k_proj.bias` / `v_proj.bias` before 3-bit Lloyd-Max quantization and adding it
    back on page-in (before RoPE) cuts quantization RMSE by >10x at ZERO extra bytes/token.
    """
    layers = _get_decoder_layers(model)
    H, D = geometry.num_kv_heads, geometry.head_dim
    k_biases: list[Any] = []
    v_biases: list[Any] = []
    for li in range(geometry.num_layers):
        attn = layers[li].self_attn
        has_knorm = getattr(attn, "k_norm", None) is not None
        kb = getattr(attn.k_proj, "bias", None)
        vb = getattr(attn.v_proj, "bias", None)
        k_biases.append(kb.detach().view(H, 1, D) if (kb is not None and not has_knorm) else None)
        v_biases.append(vb.detach().view(H, 1, D) if vb is not None else None)
    return k_biases, v_biases


def extract_dual_kv_pre_rope(
    model: Any,
    input_ids: Any,
    *,
    geometry: DualKVGeometry,
    drop_prefix: int = 0,
    subtract_proj_bias: bool = True,
) -> tuple[list[Any], list[Any]]:
    """Run a single forward pass hooking `k_proj` (pre-RoPE!) and `v_proj` across all layers.

    If a model uses QK-Norm (e.g. Qwen3 `self_attn.k_norm`), applies `k_norm` before capturing
    so the stored tensor is the exact pre-RoPE Key input to `apply_rotary_pos_emb`.
    When `subtract_proj_bias=True` (default) and `k_norm` is absent, subtracts static
    `k_proj.bias` / `v_proj.bias` so 3-bit quantization spends 100% of its dynamic range on
    token-dependent signal; `page_in_dual_kv_to_dynamic_cache` adds the exact bias back before RoPE.
    """
    import torch

    layers = _get_decoder_layers(model)
    num_layers = geometry.num_layers
    num_kv_heads = geometry.num_kv_heads
    head_dim = geometry.head_dim
    k_biases, v_biases = _get_kv_biases(model, geometry) if subtract_proj_bias else ([None] * num_layers, [None] * num_layers)

    captured_k: list[Any] = [None] * num_layers
    captured_v: list[Any] = [None] * num_layers
    hooks = []

    def _make_k_hook(li: int, attn: Any):
        k_norm = getattr(attn, "k_norm", None)
        kb = k_biases[li]

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            # out: [B, S, H_kv * D]
            b, s, _ = out.shape
            k = out.view(b, s, num_kv_heads, head_dim)
            if k_norm is not None:
                k = k_norm(k)
            k = k.transpose(1, 2)  # [B, H_kv, S, D]
            k_kept = k[0, :, drop_prefix:, :].detach()
            if kb is not None:
                k_kept = k_kept - kb.to(device=k_kept.device, dtype=k_kept.dtype)
            captured_k[li] = k_kept

        return _hook

    def _make_v_hook(li: int):
        vb = v_biases[li]

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            b, s, _ = out.shape
            v = out.view(b, s, num_kv_heads, head_dim).transpose(1, 2)
            v_kept = v[0, :, drop_prefix:, :].detach()
            if vb is not None:
                v_kept = v_kept - vb.to(device=v_kept.device, dtype=v_kept.dtype)
            captured_v[li] = v_kept

        return _hook

    for li in range(num_layers):
        attn = layers[li].self_attn
        hooks.append(attn.k_proj.register_forward_hook(_make_k_hook(li, attn)))
        hooks.append(attn.v_proj.register_forward_hook(_make_v_hook(li)))

    try:
        with torch.inference_mode():
            model(input_ids=input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    for li in range(num_layers):
        if captured_k[li] is None or captured_v[li] is None:
            raise RuntimeError(f"Failed to capture pre-RoPE K/V at layer {li}")
    return captured_k, captured_v


def encode_dual_kv_segment_gpu(
    model: Any,
    codec: DualKV3BitCodec,
    geometry: DualKVGeometry,
    *,
    sink_ids: Sequence[int],
    left_ctx_ids: Sequence[int],
    segment_token_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mint a single segment on GPU: prefill `[sink + left_ctx + segment]`, drop prefix, 3-bit encode K & V."""
    import torch

    device = next(model.parameters()).device
    prefix = list(sink_ids) + list(left_ctx_ids)
    full_ids = prefix + list(segment_token_ids)
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)

    k_list, v_list = extract_dual_kv_pre_rope(
        model,
        inp,
        geometry=geometry,
        drop_prefix=len(prefix),
    )

    L, H, P = geometry.num_layers, geometry.num_kv_heads, geometry.packed_dim_bytes
    T = len(segment_token_ids)
    k_idx_np = np.empty((L, H, T, P), dtype=np.uint8)
    k_norm_np = np.empty((L, H, T), dtype=np.float16)
    v_idx_np = np.empty((L, H, T, P), dtype=np.uint8)
    v_norm_np = np.empty((L, H, T), dtype=np.float16)

    with torch.inference_mode():
        for li in range(L):
            kp, kn = codec.encode_torch(k_list[li], layer_idx=li, kind="k")
            vp, vn = codec.encode_torch(v_list[li], layer_idx=li, kind="v")
            k_idx_np[li] = kp.cpu().numpy()
            k_norm_np[li] = kn.cpu().numpy()
            v_idx_np[li] = vp.cpu().numpy()
            v_norm_np[li] = vn.cpu().numpy()

    return k_idx_np, k_norm_np, v_idx_np, v_norm_np


def mint_dual_kv_image(
    model: Any,
    segment_specs: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    sink_ids: Sequence[int],
    initial_left_ctx_ids: Sequence[int] = (),
    left_ctx_tokens: int = DEFAULT_LEFT_CTX_TOKENS,
    segment_max_tokens: int = DEFAULT_SEGMENT_MAX_TOKENS,
    base_seed: int = DEFAULT_BASE_SEED,
    model_id: str | None = None,
) -> tuple[DualKV3BitImage, dict[str, Any]]:
    """Mint a full SHA-256-pinned Dual-Buffer 3-bit Pre-RoPE `.kvimage` on GPU."""
    import torch

    geom = DualKVGeometry.from_hf_config(model.config, model_id=model_id)
    codec = DualKV3BitCodec(geom.head_dim, num_layers=geom.num_layers, base_seed=base_seed)
    img = DualKV3BitImage(
        output_dir,
        geometry=geom,
        codec_fingerprint=codec.fingerprint(),
        base_seed=base_seed,
        left_ctx_tokens=left_ctx_tokens,
        segment_max_tokens=segment_max_tokens,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    rolling_left = list(initial_left_ctx_ids)[-left_ctx_tokens:] if left_ctx_tokens > 0 else []
    per_seg_ms: list[float] = []

    for spec in segment_specs:
        ts = time.perf_counter()
        tok_ids = list(spec["token_ids"])
        k_idx, k_norm, v_idx, v_norm = encode_dual_kv_segment_gpu(
            model,
            codec,
            geom,
            sink_ids=sink_ids,
            left_ctx_ids=rolling_left,
            segment_token_ids=tok_ids,
        )
        img.write_segment(
            seg_id=str(spec["seg_id"]),
            rel_path=str(spec["rel_path"]),
            k_idx=k_idx,
            k_norm=k_norm,
            v_idx=v_idx,
            v_norm=v_norm,
            source_sha256=str(spec.get("source_sha256", "")),
        )
        if left_ctx_tokens > 0:
            rolling_left = (rolling_left + tok_ids)[-left_ctx_tokens:]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        per_seg_ms.append(round((time.perf_counter() - ts) * 1000.0, 2))

    img.save_manifest()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    stats = {
        "mint_total_s": round(total_s, 3),
        "mint_tokens": int(img.total_tokens),
        "mint_tok_per_s": round(img.total_tokens / max(total_s, 1e-6), 1),
        "n_segments": len(img.segments),
        "per_segment_ms": per_seg_ms,
        "total_segment_bytes": int(img.total_segment_bytes),
        "bytes_per_token_3bit": int(geom.bytes_per_token_3bit),
        "bytes_per_token_bf16": int(geom.bytes_per_token_bf16),
        "compression_ratio": round(geom.compression_ratio, 4),
    }
    return img, stats


def page_in_dual_kv_to_dynamic_cache(
    image: DualKV3BitImage,
    model: Any,
    *,
    header_kv: Sequence[tuple[Any, Any]] | None = None,
    header_len: int = 0,
    verify_sha256: bool = True,
    verify_once: bool = False,
    use_pinned_host: bool = True,
    blockjack_guard: BlockJackMACGuard | None = None,
    tenant_id: str | None = None,
    codec: DualKV3BitCodec | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Page-in dual-KV 3-bit image into a HuggingFace `DynamicCache`.

    When `verify_once=True` and `image.is_sha256_verified` is already True (from `DualKV3BitImage.open(..., verify_once=True)`),
    skips per-query disk SHA-256 re-hashing and relies on `BlockJackMACGuard` (`~5 us`) for per-query integrity.
    When `use_pinned_host=True` and `image.has_pinned_host` is True (from `image.preload_pinned_host()`),
    skips disk I/O and issues `non_blocking=True` async H2D transfers directly from pinned host memory.
    """
    import torch
    from transformers.cache_utils import DynamicCache

    device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    geom = image.geometry
    cd = codec or DualKV3BitCodec(geom.head_dim, num_layers=geom.num_layers, base_seed=image.base_seed)
    if cd.fingerprint() != image.codec_fingerprint:
        raise ValueError(
            f"Codec fingerprint mismatch: image={image.codec_fingerprint[:12]}, codec={cd.fingerprint()[:12]}"
        )

    t_start = time.perf_counter()
    did_sha256 = False
    if verify_sha256 and not (verify_once and image.is_sha256_verified):
        image.verify_all_sha256()
        did_sha256 = True
    t_bj0 = time.perf_counter()
    did_blockjack = False
    if blockjack_guard is not None and tenant_id is not None:
        image.verify_blockjack_guard(blockjack_guard, tenant_id)
        did_blockjack = True
    t_verify = time.perf_counter()
    blockjack_verify_us = (t_verify - t_bj0) * 1_000_000.0 if did_blockjack else 0.0

    used_pinned = bool(use_pinned_host and image.has_pinned_host and image._pinned_host is not None)
    if used_pinned:
        ph = image._pinned_host
        assert ph is not None
        k_idx_layers = ph["k_idx_layers"]
        k_norm_layers = ph["k_norm_layers"]
        v_idx_layers = ph["v_idx_layers"]
        v_norm_layers = ph["v_norm_layers"]
        total_paged = int(ph["n_tokens"])
        t_io = time.perf_counter()
    else:
        # Read all segments from disk (OS page cache / NVMe)
        k_idx_parts, k_norm_parts, v_idx_parts, v_norm_parts = [], [], [], []
        for idx in range(len(image.segments)):
            ki, kn, vi, vn = image.load_segment_arrays(idx)
            k_idx_parts.append(ki)
            k_norm_parts.append(kn)
            v_idx_parts.append(vi)
            v_norm_parts.append(vn)

        k_idx_all = np.concatenate(k_idx_parts, axis=2) if len(k_idx_parts) > 1 else k_idx_parts[0]
        k_norm_all = np.concatenate(k_norm_parts, axis=2) if len(k_norm_parts) > 1 else k_norm_parts[0]
        v_idx_all = np.concatenate(v_idx_parts, axis=2) if len(v_idx_parts) > 1 else v_idx_parts[0]
        v_norm_all = np.concatenate(v_norm_parts, axis=2) if len(v_norm_parts) > 1 else v_norm_parts[0]
        total_paged = int(k_idx_all.shape[2])
        t_io = time.perf_counter()

    pos_ids = torch.arange(header_len, header_len + total_paged, device=device, dtype=torch.long).unsqueeze(0)
    rotary_emb = _get_rotary_emb(model)
    k_biases, v_biases = _get_kv_biases(model, geom)
    cache = DynamicCache()

    with torch.inference_mode():
        for li in range(geom.num_layers):
            if used_pinned:
                ki_g = k_idx_layers[li].to(device=device, non_blocking=True)
                kn_g = k_norm_layers[li].to(device=device, non_blocking=True)
                vi_g = v_idx_layers[li].to(device=device, non_blocking=True)
                vn_g = v_norm_layers[li].to(device=device, non_blocking=True)
            else:
                ki_g = torch.from_numpy(np.ascontiguousarray(k_idx_all[li])).to(device=device, non_blocking=True)
                kn_g = torch.from_numpy(np.ascontiguousarray(k_norm_all[li])).to(device=device, non_blocking=True)
                vi_g = torch.from_numpy(np.ascontiguousarray(v_idx_all[li])).to(device=device, non_blocking=True)
                vn_g = torch.from_numpy(np.ascontiguousarray(v_norm_all[li])).to(device=device, non_blocking=True)

            k_pre = cd.decode_torch(ki_g, kn_g, layer_idx=li, kind="k", dtype=model_dtype)
            v_dec = cd.decode_torch(vi_g, vn_g, layer_idx=li, kind="v", dtype=model_dtype)
            if k_biases[li] is not None:
                k_pre = k_pre + k_biases[li].to(device=device, dtype=model_dtype)
            if v_biases[li] is not None:
                v_dec = v_dec + v_biases[li].to(device=device, dtype=model_dtype)
            k_roped = apply_rope_on_page_in(k_pre.unsqueeze(0), pos_ids, rotary_emb)
            v_dec = v_dec.unsqueeze(0)

            if header_kv is not None:
                hk, hv = header_kv[li]
                k_full = torch.cat((hk, k_roped), dim=2)
                v_full = torch.cat((hv, v_dec), dim=2)
            else:
                k_full = k_roped
                v_full = v_dec
            cache.update(k_full, v_full, li)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_end = time.perf_counter()

    telemetry = {
        "verify_ms": round((t_verify - t_start) * 1000.0, 2),
        "blockjack_verify_us": round(blockjack_verify_us, 2),
        "sha256_reverified": bool(did_sha256),
        "blockjack_verified": bool(did_blockjack),
        "used_pinned_host": bool(used_pinned),
        "disk_io_ms": round((t_io - t_verify) * 1000.0, 2),
        "h2d_dequant_rope_ms": round((t_end - t_io) * 1000.0, 2),
        "total_page_in_ms": round((t_end - t_start) * 1000.0, 2),
        "paged_tokens": total_paged,
        "header_len": int(header_len),
        "total_mounted_tokens": int(header_len + total_paged),
    }
    return cache, telemetry


__all__ = [
    "DEFAULT_BASE_SEED",
    "DEFAULT_LEFT_CTX_TOKENS",
    "DEFAULT_SEGMENT_MAX_TOKENS",
    "DUAL_KV_CODEC_MODE",
    "DUAL_KV_IMAGE_SCHEMA",
    "DualKV3BitCodec",
    "DualKV3BitImage",
    "DualKVGeometry",
    "DualKVSegmentMeta",
    "apply_rope_on_page_in",
    "deserialize_dual_kv_segment",
    "encode_dual_kv_segment_gpu",
    "extract_dual_kv_pre_rope",
    "fwht_normalized_np",
    "mint_dual_kv_image",
    "pack_3bit_np",
    "page_in_dual_kv_to_dynamic_cache",
    "serialize_dual_kv_segment",
    "sha256_file",
    "solve_beta_lloyd_max_np",
    "unpack_3bit_np",
]
