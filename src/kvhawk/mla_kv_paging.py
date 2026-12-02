"""Model-Agnostic 3-Bit Pre-RoPE MLA `.kvimage` Engine (DeepSeek-V2 / V3 / R1 / GLM-5.3).

Multi-Head Latent Attention (MLA) compresses the per-layer KV state into:
  - A position-invariant (NoPE) latent `c_KV` of dimension `kv_lora_rank` (e.g. `512`),
    captured directly after `kv_a_layernorm`.
  - A single shared Pre-RoPE positional key `k_pe` of dimension `qk_rope_head_dim`
    (e.g. `64`), split from `kv_a_proj_with_mqa` BEFORE rotary embedding.

Because `c_KV` is completely Pre-RoPE (NoPE) and `k_pe` is captured Pre-RoPE, a
`.kvimage` stores ONLY `(c_KV, k_pe)` per token per layer — never the expanded
multi-head `(K_nope, K_pe, V)` tensors! Quantizing `c_KV` (and optionally `k_pe`)
with 3-bit Beta Lloyd-Max + 2-stage Randomized FWHT compresses:
  - `~5.24x` vs BF16 MLA latent (`5,940 B/tok` vs `31,104 B/tok` on DeepSeek-V2-Lite),
  - `~46.55x` vs uncompressed BF16 MHA (`5,940 B/tok` vs `276,480 B/tok`),
  - and `~372.36x` vs uncompressed BF16 MHA on DeepSeek-V3 (`13,420 B/tok` vs `4,997,120 B/tok`).

At page-in time, the engine streams the compact 3-bit `(c_KV, k_pe)` tensors from
pinned host memory over async H2D DMA, verifies `BlockJackMACGuard` (`~5 us`),
dequantizes on GPU, expands `c_KV -> (K_nope, V)` via each layer's `kv_b_proj`,
applies target-position interleaved RoPE to `k_pe`, and mounts the resulting
`(K, V)` into HuggingFace `DynamicCache`.

Zero-PyTorch default:
    Importing `kvhawk.mla_kv_paging` imports ZERO `torch`, `triton`, or
    `transformers` at module level. All GPU paths import `torch` / `transformers`
    lazily inside function bodies.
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

from .kv_block_guard import BlockJackFaultError, BlockJackMACGuard, canonical_data_ptr

MLA_KV_IMAGE_SCHEMA = "kvhawk.mla_3bit_image/v1"
MLA_KV_CODEC_MODE = "pure3b_lloyd_max_mla"
DEFAULT_BASE_SEED = 20260501
DEFAULT_LEFT_CTX_TOKENS = 256
DEFAULT_SEGMENT_MAX_TOKENS = 4096
VALID_K_PE_MODES = ("3bit", "fp16")
DEFAULT_K_PE_MODE = "fp16"
DEFAULT_MLA_WIRE_PROFILE = "MLA_3B_FP16KPE"
MLA_3B_FP16KPE_WIRE_BYTES_PER_LAYER = 324  # 194 B 3-bit c_KV + 128 B FP16 k_pe + 2 B FP16 norm/align
MLA_3B_FP16KPE_FCD_KL = 0.0002


# ---------------------------------------------------------------------------
# 1. MLA Geometry & Exact Bytes/Token Accounting
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MLAGeometry:
    """Transformer KV geometry for Multi-Head Latent Attention (MLA) models.

    Defaults to `MLA_3B_FP16KPE` (`k_pe_mode="fp16"`, `324 B/layer/tok` 4-byte aligned wire
    profile, `FCD=0.0002`). Pass `k_pe_mode="3bit"` for opt-in max-compression (`220 B/layer/tok`).
    """

    model_id: str
    num_layers: int
    num_attention_heads: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    k_pe_mode: str = DEFAULT_K_PE_MODE
    rope_theta: float = 10_000.0
    rope_interleaved: bool = True

    def __post_init__(self) -> None:
        if self.num_layers <= 0 or self.num_attention_heads <= 0:
            raise ValueError(
                f"Invalid layer/head counts: layers={self.num_layers}, heads={self.num_attention_heads}"
            )
        if self.kv_lora_rank < 8 or (self.kv_lora_rank & (self.kv_lora_rank - 1)) != 0:
            raise ValueError(
                f"kv_lora_rank must be a power of 2 >= 8 for FWHT + 3-bit packing, got {self.kv_lora_rank}"
            )
        if self.qk_nope_head_dim <= 0 or self.v_head_dim <= 0 or self.qk_rope_head_dim <= 0:
            raise ValueError(
                f"Invalid head dims: nope={self.qk_nope_head_dim}, rope={self.qk_rope_head_dim}, v={self.v_head_dim}"
            )
        if self.k_pe_mode not in VALID_K_PE_MODES:
            raise ValueError(f"k_pe_mode must be one of {VALID_K_PE_MODES}, got {self.k_pe_mode!r}")
        if self.k_pe_mode == "3bit":
            if self.qk_rope_head_dim < 8 or (self.qk_rope_head_dim & (self.qk_rope_head_dim - 1)) != 0:
                raise ValueError(
                    f"qk_rope_head_dim must be a power of 2 >= 8 for 3-bit mode, got {self.qk_rope_head_dim}"
                )

    @property
    def c_kv_packed_bytes(self) -> int:
        """Exact 3-bit packed byte width for one `c_KV` vector of length `kv_lora_rank`."""
        return (self.kv_lora_rank // 8) * 3

    @property
    def c_kv_bytes_per_vec_3bit(self) -> int:
        """Exact bytes per 3-bit quantized `c_KV` vector (packed 3-bit indices + FP16 L2 norm)."""
        return self.c_kv_packed_bytes + 2

    @property
    def k_pe_packed_bytes(self) -> int:
        """Exact payload bytes for `k_pe` indices (3-bit) or raw FP16 elements."""
        if self.k_pe_mode == "3bit":
            return (self.qk_rope_head_dim // 8) * 3
        return self.qk_rope_head_dim * 2

    @property
    def k_pe_bytes_per_vec(self) -> int:
        """Exact bytes per stored `k_pe` vector (3-bit + FP16 norm, or raw FP16)."""
        if self.k_pe_mode == "3bit":
            return self.k_pe_packed_bytes + 2
        return self.qk_rope_head_dim * 2

    @property
    def bytes_per_layer_3bit(self) -> int:
        """Exact stored bytes per layer per token (`c_KV` + `k_pe`)."""
        return self.c_kv_bytes_per_vec_3bit + self.k_pe_bytes_per_vec

    @property
    def wire_profile(self) -> str:
        """Canonical connector wire profile name (`MLA_3B_FP16KPE` default, `MLA_3B_FULL` opt-in)."""
        return "MLA_3B_FP16KPE" if self.k_pe_mode == "fp16" else "MLA_3B_FULL"

    @property
    def wire_bytes_per_layer(self) -> int:
        """Exact 4-byte aligned wire bytes per layer per token (`324 B` for `MLA_3B_FP16KPE`, `220 B` for `3bit`)."""
        if self.k_pe_mode == "fp16":
            return self.c_kv_bytes_per_vec_3bit + self.k_pe_bytes_per_vec + 2
        return self.bytes_per_layer_3bit

    @property
    def bytes_per_token_3bit(self) -> int:
        """Exact 3-bit MLA bytes per token across all layers."""
        return self.num_layers * self.bytes_per_layer_3bit

    @property
    def bytes_per_token_bf16_mla(self) -> int:
        """Exact BF16 MLA latent `(c_KV + k_pe)` bytes per token across all layers."""
        return self.num_layers * (self.kv_lora_rank + self.qk_rope_head_dim) * 2

    @property
    def bytes_per_token_bf16_mha(self) -> int:
        """Exact uncompressed BF16 MHA `(K_nope + K_pe + V)` bytes per token across all layers & heads."""
        per_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim + self.v_head_dim
        return self.num_layers * self.num_attention_heads * per_head_dim * 2

    @property
    def compression_vs_bf16_mla(self) -> float:
        """Exact compression factor of 3-bit MLA vs BF16 MLA latent."""
        return self.bytes_per_token_bf16_mla / float(self.bytes_per_token_3bit)

    @property
    def compression_vs_bf16_mha(self) -> float:
        """Exact compression factor of 3-bit MLA vs uncompressed BF16 MHA."""
        return self.bytes_per_token_bf16_mha / float(self.bytes_per_token_3bit)

    @property
    def mla_latent_compression_vs_mha(self) -> float:
        """Architectural compression factor of BF16 MLA latent vs uncompressed BF16 MHA."""
        return self.bytes_per_token_bf16_mha / float(self.bytes_per_token_bf16_mla)

    def segment_nbytes(self, num_tokens: int) -> int:
        """Exact raw binary size of a `.kvseg` file for `num_tokens` tokens."""
        return int(num_tokens) * self.bytes_per_token_3bit

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "num_layers": int(self.num_layers),
            "num_attention_heads": int(self.num_attention_heads),
            "kv_lora_rank": int(self.kv_lora_rank),
            "qk_nope_head_dim": int(self.qk_nope_head_dim),
            "qk_rope_head_dim": int(self.qk_rope_head_dim),
            "v_head_dim": int(self.v_head_dim),
            "k_pe_mode": str(self.k_pe_mode),
            "wire_profile": self.wire_profile,
            "wire_bytes_per_layer": int(self.wire_bytes_per_layer),
            "rope_theta": float(self.rope_theta),
            "rope_interleaved": bool(self.rope_interleaved),
            "bytes_per_layer_3bit": int(self.bytes_per_layer_3bit),
            "bytes_per_token_3bit": int(self.bytes_per_token_3bit),
            "bytes_per_token_bf16_mla": int(self.bytes_per_token_bf16_mla),
            "bytes_per_token_bf16_mha": int(self.bytes_per_token_bf16_mha),
            "compression_vs_bf16_mla": round(self.compression_vs_bf16_mla, 6),
            "compression_vs_bf16_mha": round(self.compression_vs_bf16_mha, 6),
            "mla_latent_compression_vs_mha": round(self.mla_latent_compression_vs_mha, 6),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MLAGeometry:
        return cls(
            model_id=str(data["model_id"]),
            num_layers=int(data["num_layers"]),
            num_attention_heads=int(data["num_attention_heads"]),
            kv_lora_rank=int(data["kv_lora_rank"]),
            qk_nope_head_dim=int(data["qk_nope_head_dim"]),
            qk_rope_head_dim=int(data["qk_rope_head_dim"]),
            v_head_dim=int(data["v_head_dim"]),
            k_pe_mode=str(data.get("k_pe_mode", DEFAULT_K_PE_MODE)),
            rope_theta=float(data.get("rope_theta", 10_000.0)),
            rope_interleaved=bool(data.get("rope_interleaved", True)),
        )

    @classmethod
    def from_hf_config(
        cls,
        config: Any,
        *,
        model_id: str | None = None,
        k_pe_mode: str = DEFAULT_K_PE_MODE,
        rope_interleaved: bool | None = None,
    ) -> MLAGeometry:
        """Extract `MLAGeometry` from any HuggingFace-style MLA model config (duck-typed)."""
        num_layers = int(getattr(config, "num_hidden_layers"))
        num_heads = int(getattr(config, "num_attention_heads"))
        kv_lora_rank = int(getattr(config, "kv_lora_rank"))
        qk_nope_head_dim = int(getattr(config, "qk_nope_head_dim"))
        qk_rope_head_dim = int(getattr(config, "qk_rope_head_dim"))
        v_head_dim = int(getattr(config, "v_head_dim"))
        rope_theta = float(getattr(config, "rope_theta", 10_000.0))
        if rope_interleaved is None:
            rope_interleaved = bool(getattr(config, "rope_interleave", True))
        mid = model_id or str(getattr(config, "_name_or_path", "unknown"))
        return cls(
            model_id=mid,
            num_layers=num_layers,
            num_attention_heads=num_heads,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            k_pe_mode=k_pe_mode,
            rope_theta=rope_theta,
            rope_interleaved=rope_interleaved,
        )


# Canonical MLA architecture presets for offline accounting & cross-model comparison
DEEPSEEK_V2_LITE_GEOMETRY = MLAGeometry(
    model_id="deepseek-ai/DeepSeek-V2-Lite-Chat",
    num_layers=27,
    num_attention_heads=16,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    k_pe_mode="3bit",
    rope_theta=10_000.0,
    rope_interleaved=True,
)

DEEPSEEK_V3_GEOMETRY = MLAGeometry(
    model_id="deepseek-ai/DeepSeek-V3",
    num_layers=61,
    num_attention_heads=128,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    k_pe_mode="3bit",
    rope_theta=10_000.0,
    rope_interleaved=True,
)

GLM_5_3_GEOMETRY = MLAGeometry(
    model_id="zai-org/GLM-5.3",
    num_layers=78,
    num_attention_heads=64,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    k_pe_mode="3bit",
    rope_theta=1_000_000.0,
    rope_interleaved=True,
)

# Default production MLA_3B_FP16KPE presets (k_pe_mode="fp16", 324 B/layer/tok wire, FCD=0.0002)
DEEPSEEK_V2_LITE_FP16KPE_GEOMETRY = MLAGeometry(
    model_id="deepseek-ai/DeepSeek-V2-Lite-Chat",
    num_layers=27,
    num_attention_heads=16,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    k_pe_mode="fp16",
    rope_theta=10_000.0,
    rope_interleaved=True,
)

DEEPSEEK_V3_FP16KPE_GEOMETRY = MLAGeometry(
    model_id="deepseek-ai/DeepSeek-V3",
    num_layers=61,
    num_attention_heads=128,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    k_pe_mode="fp16",
    rope_theta=10_000.0,
    rope_interleaved=True,
)

GLM_5_3_FP16KPE_GEOMETRY = MLAGeometry(
    model_id="zai-org/GLM-5.3",
    num_layers=78,
    num_attention_heads=64,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    k_pe_mode="fp16",
    rope_theta=1_000_000.0,
    rope_interleaved=True,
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


class MLA3BitCodec:
    """3-bit Lloyd-Max + 2-stage Randomized FWHT codec for MLA `(c_KV, k_pe)` latents.

    - `c_KV` (`kv_lora_rank`, e.g. `512`) is always encoded with 3-bit Beta Lloyd-Max + RHT.
    - `k_pe` (`qk_rope_head_dim`, e.g. `64`) is encoded either with 3-bit Beta Lloyd-Max + RHT
      (`k_pe_mode="3bit"`) or stored directly as FP16 (`k_pe_mode="fp16"`).

    Supports pure-NumPy CPU execution (Zero-PyTorch) and lazy-Torch CUDA execution with
    bit-exact sign schedules and identical codebooks.
    """

    def __init__(
        self,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        *,
        num_layers: int,
        k_pe_mode: str = DEFAULT_K_PE_MODE,
        base_seed: int = DEFAULT_BASE_SEED,
    ) -> None:
        if kv_lora_rank < 8 or (kv_lora_rank & (kv_lora_rank - 1)) != 0:
            raise ValueError(f"kv_lora_rank must be power of 2 >= 8, got {kv_lora_rank}")
        if k_pe_mode not in VALID_K_PE_MODES:
            raise ValueError(f"k_pe_mode must be in {VALID_K_PE_MODES}, got {k_pe_mode!r}")
        if k_pe_mode == "3bit" and (qk_rope_head_dim < 8 or (qk_rope_head_dim & (qk_rope_head_dim - 1)) != 0):
            raise ValueError(f"qk_rope_head_dim must be power of 2 >= 8 for 3bit mode, got {qk_rope_head_dim}")

        self.kv_lora_rank = int(kv_lora_rank)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.num_layers = int(num_layers)
        self.k_pe_mode = str(k_pe_mode)
        self.base_seed = int(base_seed)

        self.c_kv_centroids_np, self.c_kv_thresholds_np = solve_beta_lloyd_max_np(self.kv_lora_rank, bits=3)
        self._c_kv_signs_np: list[tuple[np.ndarray, np.ndarray]] = [
            _make_rht_signs(self.kv_lora_rank, self.base_seed + li * 1009 + 19) for li in range(self.num_layers)
        ]

        if self.k_pe_mode == "3bit":
            self.k_pe_centroids_np: np.ndarray | None
            self.k_pe_thresholds_np: np.ndarray | None
            self.k_pe_centroids_np, self.k_pe_thresholds_np = solve_beta_lloyd_max_np(self.qk_rope_head_dim, bits=3)
            self._k_pe_signs_np: list[tuple[np.ndarray, np.ndarray]] = [
                _make_rht_signs(self.qk_rope_head_dim, self.base_seed + li * 1009 + 71)
                for li in range(self.num_layers)
            ]
        else:
            self.k_pe_centroids_np = None
            self.k_pe_thresholds_np = None
            self._k_pe_signs_np = []

        self._torch_cache: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_geometry(cls, geometry: MLAGeometry, *, base_seed: int = DEFAULT_BASE_SEED) -> MLA3BitCodec:
        return cls(
            geometry.kv_lora_rank,
            geometry.qk_rope_head_dim,
            num_layers=geometry.num_layers,
            k_pe_mode=geometry.k_pe_mode,
            base_seed=base_seed,
        )

    def fingerprint(self) -> str:
        """Deterministic SHA-256 hex digest of codebooks, `k_pe_mode`, and all layer RHT signs."""
        h = hashlib.sha256()
        h.update(
            f"{MLA_KV_CODEC_MODE}:{self.kv_lora_rank}:{self.qk_rope_head_dim}:"
            f"{self.num_layers}:{self.k_pe_mode}:{self.base_seed}".encode("utf-8")
        )
        h.update(self.c_kv_centroids_np.tobytes())
        h.update(self.c_kv_thresholds_np.tobytes())
        for d1, d2 in self._c_kv_signs_np:
            h.update(d1.tobytes())
            h.update(d2.tobytes())
        if self.k_pe_mode == "3bit":
            assert self.k_pe_centroids_np is not None and self.k_pe_thresholds_np is not None
            h.update(self.k_pe_centroids_np.tobytes())
            h.update(self.k_pe_thresholds_np.tobytes())
            for d1, d2 in self._k_pe_signs_np:
                h.update(d1.tobytes())
                h.update(d2.tobytes())
        return h.hexdigest()

    # -- Pure-NumPy CPU path ------------------------------------------------
    def encode_c_kv_np(self, c_kv: np.ndarray, *, layer_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Quantize `[..., kv_lora_rank]` -> `(packed_uint8, norm_fp16)`."""
        d1, d2 = self._c_kv_signs_np[layer_idx]
        xf = np.asarray(c_kv, dtype=np.float32)
        norms = np.linalg.norm(xf, axis=-1, keepdims=True)
        unit = xf / np.maximum(norms, 1e-8)
        rot = fwht_normalized_np(fwht_normalized_np(unit * d1) * d2)
        idx = np.searchsorted(self.c_kv_thresholds_np, rot, side="right").astype(np.uint8)
        return pack_3bit_np(idx), norms.squeeze(-1).astype(np.float16)

    def decode_c_kv_np(self, packed: np.ndarray, norms: np.ndarray, *, layer_idx: int) -> np.ndarray:
        """Dequantize `(packed_uint8, norm_fp16)` -> float32 `[..., kv_lora_rank]`."""
        d1, d2 = self._c_kv_signs_np[layer_idx]
        idx = unpack_3bit_np(packed)
        q_rot = self.c_kv_centroids_np[idx]
        unit_hat = fwht_normalized_np(fwht_normalized_np(q_rot) * d2) * d1
        return (unit_hat * np.asarray(norms, dtype=np.float32)[..., None]).astype(np.float32)

    def encode_k_pe_np(self, k_pe: np.ndarray, *, layer_idx: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Encode `[..., qk_rope_head_dim]` -> `(packed_uint8, norm_fp16)` in 3bit mode, or `(fp16, None)`."""
        if self.k_pe_mode == "fp16":
            return np.asarray(k_pe, dtype=np.float16), None
        assert self.k_pe_thresholds_np is not None
        d1, d2 = self._k_pe_signs_np[layer_idx]
        xf = np.asarray(k_pe, dtype=np.float32)
        norms = np.linalg.norm(xf, axis=-1, keepdims=True)
        unit = xf / np.maximum(norms, 1e-8)
        rot = fwht_normalized_np(fwht_normalized_np(unit * d1) * d2)
        idx = np.searchsorted(self.k_pe_thresholds_np, rot, side="right").astype(np.uint8)
        return pack_3bit_np(idx), norms.squeeze(-1).astype(np.float16)

    def decode_k_pe_np(
        self, payload: np.ndarray, norms: np.ndarray | None, *, layer_idx: int
    ) -> np.ndarray:
        """Decode `k_pe` payload -> float32 `[..., qk_rope_head_dim]`."""
        if self.k_pe_mode == "fp16":
            return np.asarray(payload, dtype=np.float32)
        assert self.k_pe_centroids_np is not None and norms is not None
        d1, d2 = self._k_pe_signs_np[layer_idx]
        idx = unpack_3bit_np(payload)
        q_rot = self.k_pe_centroids_np[idx]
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
        bufs: dict[str, Any] = {
            "c_kv_centroids": torch.from_numpy(self.c_kv_centroids_np.copy()).to(device=dev, dtype=torch.float32),
            "c_kv_thresholds": torch.from_numpy(self.c_kv_thresholds_np.copy()).to(device=dev, dtype=torch.float32),
            "c_kv_d1": [torch.from_numpy(d1.copy()).to(device=dev, dtype=torch.float32) for d1, _ in self._c_kv_signs_np],
            "c_kv_d2": [torch.from_numpy(d2.copy()).to(device=dev, dtype=torch.float32) for _, d2 in self._c_kv_signs_np],
        }
        if self.k_pe_mode == "3bit":
            assert self.k_pe_centroids_np is not None and self.k_pe_thresholds_np is not None
            bufs["k_pe_centroids"] = torch.from_numpy(self.k_pe_centroids_np.copy()).to(device=dev, dtype=torch.float32)
            bufs["k_pe_thresholds"] = torch.from_numpy(self.k_pe_thresholds_np.copy()).to(device=dev, dtype=torch.float32)
            bufs["k_pe_d1"] = [
                torch.from_numpy(d1.copy()).to(device=dev, dtype=torch.float32) for d1, _ in self._k_pe_signs_np
            ]
            bufs["k_pe_d2"] = [
                torch.from_numpy(d2.copy()).to(device=dev, dtype=torch.float32) for _, d2 in self._k_pe_signs_np
            ]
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

    def encode_c_kv_torch(self, c_kv: Any, *, layer_idx: int) -> tuple[Any, Any]:
        """Vectorized PyTorch CUDA/CPU 3-bit Lloyd-Max encode for `c_KV`."""
        import torch

        bufs = self._get_torch_buffers(c_kv.device)
        d1 = bufs["c_kv_d1"][layer_idx]
        d2 = bufs["c_kv_d2"][layer_idx]
        xf = c_kv.float()
        norms = xf.norm(dim=-1, keepdim=True)
        unit = xf / norms.clamp_min(1e-8)
        rot = self._fwht_torch(self._fwht_torch(unit * d1) * d2)
        idx = torch.bucketize(rot, bufs["c_kv_thresholds"], right=True).to(torch.uint8)
        return self._pack_3bit_torch(idx), norms.squeeze(-1).to(torch.float16)

    def decode_c_kv_torch(self, packed: Any, norms: Any, *, layer_idx: int, dtype: Any = None) -> Any:
        """Vectorized PyTorch CUDA/CPU 3-bit Lloyd-Max decode for `c_KV`."""
        bufs = self._get_torch_buffers(packed.device)
        d1 = bufs["c_kv_d1"][layer_idx]
        d2 = bufs["c_kv_d2"][layer_idx]
        idx = self._unpack_3bit_torch(packed)
        q_rot = bufs["c_kv_centroids"][idx]
        unit_hat = self._fwht_torch(self._fwht_torch(q_rot) * d2) * d1
        out = unit_hat * norms.float().unsqueeze(-1)
        return out.to(dtype) if dtype is not None else out

    def encode_k_pe_torch(self, k_pe: Any, *, layer_idx: int) -> tuple[Any, Any | None]:
        """Vectorized PyTorch CUDA/CPU encode for `k_pe` (3-bit or FP16)."""
        import torch

        if self.k_pe_mode == "fp16":
            return k_pe.to(torch.float16), None
        bufs = self._get_torch_buffers(k_pe.device)
        d1 = bufs["k_pe_d1"][layer_idx]
        d2 = bufs["k_pe_d2"][layer_idx]
        xf = k_pe.float()
        norms = xf.norm(dim=-1, keepdim=True)
        unit = xf / norms.clamp_min(1e-8)
        rot = self._fwht_torch(self._fwht_torch(unit * d1) * d2)
        idx = torch.bucketize(rot, bufs["k_pe_thresholds"], right=True).to(torch.uint8)
        return self._pack_3bit_torch(idx), norms.squeeze(-1).to(torch.float16)

    def decode_k_pe_torch(
        self, payload: Any, norms: Any | None, *, layer_idx: int, dtype: Any = None
    ) -> Any:
        """Vectorized PyTorch CUDA/CPU decode for `k_pe` (3-bit or FP16)."""
        if self.k_pe_mode == "fp16":
            return payload.to(dtype) if dtype is not None else payload.float()
        bufs = self._get_torch_buffers(payload.device)
        d1 = bufs["k_pe_d1"][layer_idx]
        d2 = bufs["k_pe_d2"][layer_idx]
        idx = self._unpack_3bit_torch(payload)
        q_rot = bufs["k_pe_centroids"][idx]
        unit_hat = self._fwht_torch(self._fwht_torch(q_rot) * d2) * d1
        out = unit_hat * norms.float().unsqueeze(-1)
        return out.to(dtype) if dtype is not None else out


# ---------------------------------------------------------------------------
# 3. MLA `.kvimage` On-Disk Store + Incremental `.kvlayer` Swap + BlockJack
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class MLASegmentMeta:
    """Manifest metadata for a single MLA `.kvseg` segment."""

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
    def from_dict(cls, data: Mapping[str, Any]) -> MLASegmentMeta:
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


def serialize_mla_segment(
    geometry: MLAGeometry,
    c_kv_idx: np.ndarray,
    c_kv_norm: np.ndarray,
    k_pe_payload: np.ndarray,
    k_pe_norm: np.ndarray | None = None,
) -> bytes:
    """Pack `(c_kv_idx, c_kv_norm, k_pe_payload, k_pe_norm)` into exact raw binary `.kvseg`."""
    L = geometry.num_layers
    T = int(c_kv_idx.shape[1])
    P_c = geometry.c_kv_packed_bytes
    if c_kv_idx.shape != (L, T, P_c):
        raise ValueError(f"Expected c_kv_idx shape {(L, T, P_c)}, got {c_kv_idx.shape}")
    if c_kv_norm.shape != (L, T):
        raise ValueError(f"Expected c_kv_norm shape {(L, T)}, got {c_kv_norm.shape}")

    parts = [
        np.ascontiguousarray(c_kv_idx, dtype=np.uint8).tobytes(),
        np.ascontiguousarray(c_kv_norm, dtype=np.float16).tobytes(),
    ]
    if geometry.k_pe_mode == "3bit":
        P_k = geometry.k_pe_packed_bytes
        if k_pe_payload.shape != (L, T, P_k):
            raise ValueError(f"Expected k_pe_idx shape {(L, T, P_k)}, got {k_pe_payload.shape}")
        if k_pe_norm is None or k_pe_norm.shape != (L, T):
            raise ValueError(
                f"Expected k_pe_norm shape {(L, T)}, got {None if k_pe_norm is None else k_pe_norm.shape}"
            )
        parts.append(np.ascontiguousarray(k_pe_payload, dtype=np.uint8).tobytes())
        parts.append(np.ascontiguousarray(k_pe_norm, dtype=np.float16).tobytes())
    else:
        D_r = geometry.qk_rope_head_dim
        if k_pe_payload.shape != (L, T, D_r):
            raise ValueError(f"Expected k_pe_fp16 shape {(L, T, D_r)}, got {k_pe_payload.shape}")
        parts.append(np.ascontiguousarray(k_pe_payload, dtype=np.float16).tobytes())

    raw = b"".join(parts)
    if len(raw) != geometry.segment_nbytes(T):
        raise AssertionError(f"MLA segment size mismatch: {len(raw)} != {geometry.segment_nbytes(T)}")
    return raw


def deserialize_mla_segment(
    geometry: MLAGeometry,
    raw: bytes | memoryview,
    num_tokens: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Zero-copy view of raw binary `.kvseg` into `(c_kv_idx, c_kv_norm, k_pe_payload, k_pe_norm)`."""
    L = geometry.num_layers
    T = int(num_tokens)
    expected = geometry.segment_nbytes(T)
    if len(raw) != expected:
        raise ValueError(f"Corrupt MLA .kvseg length: got {len(raw)} bytes, expected {expected} for T={T}")
    P_c = geometry.c_kv_packed_bytes
    off = 0
    c_idx_bytes = L * T * P_c
    c_kv_idx = np.frombuffer(raw, dtype=np.uint8, count=c_idx_bytes, offset=off).reshape(L, T, P_c)
    off += c_idx_bytes
    c_kv_norm = np.frombuffer(raw, dtype=np.float16, count=L * T, offset=off).reshape(L, T)
    off += L * T * 2

    if geometry.k_pe_mode == "3bit":
        P_k = geometry.k_pe_packed_bytes
        k_idx_bytes = L * T * P_k
        k_pe_idx = np.frombuffer(raw, dtype=np.uint8, count=k_idx_bytes, offset=off).reshape(L, T, P_k)
        off += k_idx_bytes
        k_pe_norm = np.frombuffer(raw, dtype=np.float16, count=L * T, offset=off).reshape(L, T)
        return c_kv_idx, c_kv_norm, k_pe_idx, k_pe_norm

    D_r = geometry.qk_rope_head_dim
    k_pe_fp16 = np.frombuffer(raw, dtype=np.float16, count=L * T * D_r, offset=off).reshape(L, T, D_r)
    return c_kv_idx, c_kv_norm, k_pe_fp16, None


class MLA3BitImage:
    """SHA-256-pinned 3-bit Pre-RoPE MLA `.kvimage` directory."""

    def __init__(
        self,
        image_dir: str | Path,
        *,
        geometry: MLAGeometry,
        codec_fingerprint: str,
        base_seed: int = DEFAULT_BASE_SEED,
        left_ctx_tokens: int = DEFAULT_LEFT_CTX_TOKENS,
        segment_max_tokens: int = DEFAULT_SEGMENT_MAX_TOKENS,
        segments: list[MLASegmentMeta] | None = None,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.image_dir = Path(image_dir).resolve()
        self.geometry = geometry
        self.codec_fingerprint = str(codec_fingerprint)
        self.base_seed = int(base_seed)
        self.left_ctx_tokens = int(left_ctx_tokens)
        self.segment_max_tokens = int(segment_max_tokens)
        self.segments: list[MLASegmentMeta] = list(segments or [])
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
        return bool(self._sha256_verified and self._verified_generation_sig == self._generation_signature())

    @property
    def verify_once_ms(self) -> float:
        return float(self._verify_once_ms)

    @property
    def has_pinned_host(self) -> bool:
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
            "schema": MLA_KV_IMAGE_SCHEMA,
            "codec_mode": MLA_KV_CODEC_MODE,
            "codec_fingerprint": self.codec_fingerprint,
            "base_seed": int(self.base_seed),
            "left_ctx_tokens": int(self.left_ctx_tokens),
            "segment_max_tokens": int(self.segment_max_tokens),
            "geometry": self.geometry.to_dict(),
            "total_tokens": int(self.total_tokens),
            "total_segment_bytes": int(self.total_segment_bytes),
            "bytes_per_token_3bit": int(self.geometry.bytes_per_token_3bit),
            "bytes_per_token_bf16_mla": int(self.geometry.bytes_per_token_bf16_mla),
            "bytes_per_token_bf16_mha": int(self.geometry.bytes_per_token_bf16_mha),
            "compression_vs_bf16_mla": round(self.geometry.compression_vs_bf16_mla, 6),
            "compression_vs_bf16_mha": round(self.geometry.compression_vs_bf16_mha, 6),
            "segments": [s.to_dict() for s in self.segments],
            "files_sha256": {s.filename: s.sha256 for s in self.segments},
            "extra_meta": self.extra_meta,
        }
        _atomic_write_bytes(self.manifest_path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
        return self.manifest_path

    @classmethod
    def open(cls, image_dir: str | Path, *, verify: bool = True, verify_once: bool = False) -> MLA3BitImage:
        root = Path(image_dir).resolve()
        mpath = root / "manifest.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing MLA3BitImage manifest: {mpath}")
        data = json.loads(mpath.read_text(encoding="utf-8"))
        if data.get("schema") != MLA_KV_IMAGE_SCHEMA:
            raise ValueError(f"Unsupported manifest schema: {data.get('schema')!r}")
        geom = MLAGeometry.from_dict(data["geometry"])
        segs = [MLASegmentMeta.from_dict(s) for s in data["segments"]]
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
        """Preload all `.kvseg` tensors into contiguous pinned host memory for async H2D DMA."""
        import torch

        t0 = time.perf_counter()
        if not self.segments:
            raise ValueError("Cannot preload_pinned_host on an image with zero segments")

        c_idx_parts, c_norm_parts, k_pay_parts, k_norm_parts = [], [], [], []
        for idx in range(len(self.segments)):
            ci, cn, kp, kn = self.load_segment_arrays(idx)
            c_idx_parts.append(ci)
            c_norm_parts.append(cn)
            k_pay_parts.append(kp)
            if kn is not None:
                k_norm_parts.append(kn)

        c_idx_all = np.concatenate(c_idx_parts, axis=1) if len(c_idx_parts) > 1 else c_idx_parts[0]
        c_norm_all = np.concatenate(c_norm_parts, axis=1) if len(c_norm_parts) > 1 else c_norm_parts[0]
        k_pay_all = np.concatenate(k_pay_parts, axis=1) if len(k_pay_parts) > 1 else k_pay_parts[0]
        k_norm_all = (
            (np.concatenate(k_norm_parts, axis=1) if len(k_norm_parts) > 1 else k_norm_parts[0])
            if k_norm_parts
            else None
        )

        want_pin = bool(torch.cuda.is_available()) if pin_memory is None else bool(pin_memory)
        use_pin = want_pin and bool(torch.cuda.is_available())

        def _alloc_host(arr: np.ndarray) -> Any:
            src = torch.from_numpy(np.ascontiguousarray(arr))
            buf = torch.empty(src.shape, dtype=src.dtype, pin_memory=use_pin)
            buf.copy_(src)
            return buf

        L = int(self.geometry.num_layers)
        c_idx_layers = [_alloc_host(c_idx_all[li]) for li in range(L)]
        c_norm_layers = [_alloc_host(c_norm_all[li]) for li in range(L)]
        k_pay_layers = [_alloc_host(k_pay_all[li]) for li in range(L)]
        k_norm_layers = [_alloc_host(k_norm_all[li]) for li in range(L)] if k_norm_all is not None else None

        groups = [c_idx_layers, c_norm_layers, k_pay_layers]
        if k_norm_layers is not None:
            groups.append(k_norm_layers)
        total_bytes = sum(int(t.numel() * t.element_size()) for grp in groups for t in grp)
        preload_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        meta = {
            "n_tokens": int(c_idx_all.shape[1]),
            "n_layers": L,
            "total_bytes": int(total_bytes),
            "pinned": bool(use_pin),
            "preload_ms": preload_ms,
        }
        self._pinned_host = {
            "c_idx_layers": c_idx_layers,
            "c_norm_layers": c_norm_layers,
            "k_pay_layers": k_pay_layers,
            "k_norm_layers": k_norm_layers,
            "n_tokens": int(c_idx_all.shape[1]),
            "meta": meta,
        }
        self._pinned_generation_sig = self._generation_signature()
        return meta

    def release_pinned_host(self) -> None:
        self._pinned_host = None
        self._pinned_generation_sig = None

    def write_segment(
        self,
        *,
        seg_id: str,
        rel_path: str,
        c_kv_idx: np.ndarray,
        c_kv_norm: np.ndarray,
        k_pe_payload: np.ndarray,
        k_pe_norm: np.ndarray | None = None,
        generation_id: int = 1,
        source_sha256: str = "",
        filename: str | None = None,
    ) -> MLASegmentMeta:
        """Write a single `.kvseg` file and append its metadata (call `save_manifest()` after)."""
        raw = serialize_mla_segment(self.geometry, c_kv_idx, c_kv_norm, k_pe_payload, k_pe_norm)
        fname = filename or f"segments/{len(self.segments):03d}_{seg_id}.kvseg"
        fpath = self.image_dir / fname
        _atomic_write_bytes(fpath, raw)
        digest = hashlib.sha256(raw).hexdigest()
        meta = MLASegmentMeta(
            seg_id=seg_id,
            rel_path=rel_path,
            num_tokens=int(c_kv_idx.shape[1]),
            token_start=self.total_tokens,
            filename=fname,
            sha256=digest,
            nbytes=len(raw),
            generation_id=int(generation_id),
            source_sha256=str(source_sha256),
        )
        self.segments.append(meta)
        return meta

    def load_segment_arrays(
        self, seg_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        seg = self.segments[seg_index]
        raw = (self.image_dir / seg.filename).read_bytes()
        return deserialize_mla_segment(self.geometry, raw, seg.num_tokens)

    def swap_segment(
        self,
        seg_index: int,
        *,
        c_kv_idx: np.ndarray,
        c_kv_norm: np.ndarray,
        k_pe_payload: np.ndarray,
        k_pe_norm: np.ndarray | None = None,
        source_sha256: str = "",
        blockjack_guard: BlockJackMACGuard | None = None,
        tenant_id: str | None = None,
    ) -> MLASegmentMeta:
        """Incremental per-file `.kvlayer` swap: replace ONLY `seg_index` without touching others."""
        old = self.segments[seg_index]
        new_gen = int(old.generation_id) + 1
        raw = serialize_mla_segment(self.geometry, c_kv_idx, c_kv_norm, k_pe_payload, k_pe_norm)
        new_fname = f"segments/{seg_index:03d}_{old.seg_id}_g{new_gen}.kvseg"
        _atomic_write_bytes(self.image_dir / new_fname, raw)
        digest = hashlib.sha256(raw).hexdigest()
        updated = MLASegmentMeta(
            seg_id=old.seg_id,
            rel_path=old.rel_path,
            num_tokens=int(c_kv_idx.shape[1]),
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
            ptrs = self._segment_mla_ptr_map(seg_index, updated)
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
    def _segment_mla_ptr_map(seg_index: int, seg: MLASegmentMeta) -> dict[str, int]:
        """Derive deterministic 64-bit `(c_KV, k_pe)` capability addresses from SHA-256."""
        digest_bytes = bytes.fromhex(seg.sha256)
        c_kv_ptr = int.from_bytes(digest_bytes[0:8], "little") | (1 << 42)
        k_pe_ptr = int.from_bytes(digest_bytes[8:16], "little") | (1 << 43)
        return {"c_kv_slab_ptr": c_kv_ptr, "k_pe_slab_ptr": k_pe_ptr}

    def bind_blockjack_guard(
        self,
        guard: BlockJackMACGuard,
        tenant_id: str,
        *,
        live_ptrs: Mapping[int, Mapping[str, int]] | None = None,
    ) -> list[Any]:
        """Bind every segment in this MLA image into `BlockJackMACGuard`'s block table."""
        entries = []
        for idx, seg in enumerate(self.segments):
            ptr_map = (
                live_ptrs[idx]
                if (live_ptrs is not None and idx in live_ptrs)
                else self._segment_mla_ptr_map(idx, seg)
            )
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
                guard.fault_count += 1
                raise BlockJackFaultError(
                    f"Missing BlockJack block-table entry for tenant={tenant_id!r}, block={idx}",
                    fault_class="missing_block_entry",
                    tenant_id=str(tenant_id),
                    slab_id=f"{seg.seg_id}:g{seg.generation_id}",
                )
            ptr_map = (
                live_ptrs[idx]
                if (live_ptrs is not None and idx in live_ptrs)
                else self._segment_mla_ptr_map(idx, seg)
            )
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
# 4. Lazy-Torch GPU MLA Extraction, Minting & Target-Position RoPE Page-In
# ---------------------------------------------------------------------------
def _rotate_half_torch(x: Any) -> Any:
    import torch

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _get_decoder_layers(model: Any) -> Any:
    base = getattr(model, "model", model)
    if hasattr(base, "layers"):
        return base.layers
    raise AttributeError(f"Could not locate decoder layers on {type(model).__name__}")


def _get_mla_rotary_emb(model: Any) -> Any:
    base = getattr(model, "model", model)
    if hasattr(base, "rotary_emb"):
        return base.rotary_emb
    layers = _get_decoder_layers(model)
    if layers and hasattr(layers[0].self_attn, "rotary_emb"):
        return layers[0].self_attn.rotary_emb
    raise AttributeError(f"Could not locate rotary_emb on {type(model).__name__}")


def compute_mla_cos_sin(rotary_emb: Any, x: Any, position_ids: Any) -> tuple[Any, Any]:
    """Compute `(cos, sin)` of shape `[B, 1, S, D]` across both native HF and `trust_remote_code` MLA."""
    # Native HF transformers 4.45+/5.x: rotary_emb(x, position_ids) -> (cos[B,S,D], sin[B,S,D])
    try:
        cos, sin = rotary_emb(x, position_ids)
        if cos.ndim == 3:
            return cos.unsqueeze(1), sin.unsqueeze(1)
        if cos.ndim == 2:
            return cos[position_ids].unsqueeze(1), sin[position_ids].unsqueeze(1)
        return cos, sin
    except TypeError:
        pass
    # Legacy DeepSeek-V2 remote code: rotary_emb(x, seq_len=max_pos) -> (cos[max_pos,D], sin[max_pos,D])
    max_pos = int(position_ids.max().item()) + 1
    cos, sin = rotary_emb(x, seq_len=max_pos)
    return cos[position_ids].unsqueeze(1), sin[position_ids].unsqueeze(1)


def apply_mla_rope_on_page_in(
    k_pe: Any,
    position_ids: Any,
    rotary_emb: Any,
    *,
    interleaved: bool = True,
) -> Any:
    """Apply target-position RoPE to dequantized Pre-RoPE `k_pe` `[B, 1, T, D_rope]` at page-in.

    Supports both:
      - `transformers 5.x` `DeepseekV2RotaryEmbedding`, which returns complex `freqs_cis` `[B, T, D//2]`,
      - `transformers 4.x` / `trust_remote_code`, which returns `(cos, sin)` with interleaved RoPE.
    """
    import torch

    rot_out = None
    try:
        rot_out = rotary_emb(k_pe, position_ids)
    except TypeError:
        rot_out = None

    if isinstance(rot_out, torch.Tensor) and torch.is_complex(rot_out):
        xk_ = torch.view_as_complex(k_pe.float().reshape(*k_pe.shape[:-1], -1, 2))
        freqs_cis = rot_out.unsqueeze(1).to(xk_.device) if rot_out.ndim == 3 else rot_out.to(xk_.device)
        return torch.view_as_real(xk_ * freqs_cis).flatten(3).type_as(k_pe)

    if isinstance(rot_out, tuple) and len(rot_out) == 2:
        cos, sin = rot_out
        if cos.ndim == 3:
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        elif cos.ndim == 2:
            cos, sin = cos[position_ids].unsqueeze(1), sin[position_ids].unsqueeze(1)
    else:
        cos, sin = compute_mla_cos_sin(rotary_emb, k_pe, position_ids)

    x = k_pe
    if interleaved:
        b, h, s, d = x.shape
        x = x.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
    out = (x * cos) + (_rotate_half_torch(x) * sin)
    return out.to(k_pe.dtype)


def extract_mla_latents_pre_rope(
    model: Any,
    input_ids: Any,
    *,
    geometry: MLAGeometry,
    drop_prefix: int = 0,
) -> tuple[list[Any], list[Any]]:
    """Run a single forward pass capturing Pre-RoPE `(c_KV, k_pe)` across all MLA layers.

    Hooks `self_attn.kv_a_proj_with_mqa` on every layer, splits into `(compressed_kv, k_pe)`,
    applies `self_attn.kv_a_layernorm(compressed_kv)` to obtain the exact NoPE latent `c_KV`
    `[T, kv_lora_rank]`, and captures Pre-RoPE `k_pe` `[T, qk_rope_head_dim]`.
    """
    import torch

    layers = _get_decoder_layers(model)
    num_layers = geometry.num_layers
    kv_rank = geometry.kv_lora_rank
    rope_dim = geometry.qk_rope_head_dim

    captured_c_kv: list[Any] = [None] * num_layers
    captured_k_pe: list[Any] = [None] * num_layers
    hooks = []

    def _make_hook(li: int, attn: Any):
        kv_norm = attn.kv_a_layernorm

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            # out: [B, S, kv_lora_rank + qk_rope_head_dim]
            c_raw, k_pe = torch.split(out, [kv_rank, rope_dim], dim=-1)
            c_normed = kv_norm(c_raw)
            captured_c_kv[li] = c_normed[0, drop_prefix:, :].detach()
            captured_k_pe[li] = k_pe[0, drop_prefix:, :].detach()

        return _hook

    for li in range(num_layers):
        attn = layers[li].self_attn
        hooks.append(attn.kv_a_proj_with_mqa.register_forward_hook(_make_hook(li, attn)))

    try:
        with torch.inference_mode():
            model(input_ids=input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    for li in range(num_layers):
        if captured_c_kv[li] is None or captured_k_pe[li] is None:
            raise RuntimeError(f"Failed to capture MLA (c_KV, k_pe) at layer {li}")
    return captured_c_kv, captured_k_pe


def encode_mla_segment_gpu(
    model: Any,
    codec: MLA3BitCodec,
    geometry: MLAGeometry,
    *,
    sink_ids: Sequence[int],
    left_ctx_ids: Sequence[int],
    segment_token_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Mint a single MLA segment on GPU: prefill `[sink + left_ctx + segment]`, drop prefix, 3-bit encode."""
    import torch

    device = next(model.parameters()).device
    prefix = list(sink_ids) + list(left_ctx_ids)
    full_ids = prefix + list(segment_token_ids)
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)

    c_list, kpe_list = extract_mla_latents_pre_rope(
        model,
        inp,
        geometry=geometry,
        drop_prefix=len(prefix),
    )

    L = geometry.num_layers
    T = len(segment_token_ids)
    P_c = geometry.c_kv_packed_bytes
    c_idx_np = np.empty((L, T, P_c), dtype=np.uint8)
    c_norm_np = np.empty((L, T), dtype=np.float16)

    if geometry.k_pe_mode == "3bit":
        P_k = geometry.k_pe_packed_bytes
        k_pay_np = np.empty((L, T, P_k), dtype=np.uint8)
        k_norm_np: np.ndarray | None = np.empty((L, T), dtype=np.float16)
    else:
        k_pay_np = np.empty((L, T, geometry.qk_rope_head_dim), dtype=np.float16)
        k_norm_np = None

    with torch.inference_mode():
        for li in range(L):
            cp, cn = codec.encode_c_kv_torch(c_list[li], layer_idx=li)
            kp, kn = codec.encode_k_pe_torch(kpe_list[li], layer_idx=li)
            c_idx_np[li] = cp.cpu().numpy()
            c_norm_np[li] = cn.cpu().numpy()
            k_pay_np[li] = kp.cpu().numpy()
            if k_norm_np is not None and kn is not None:
                k_norm_np[li] = kn.cpu().numpy()

    return c_idx_np, c_norm_np, k_pay_np, k_norm_np


def mint_mla_kv_image(
    model: Any,
    segment_specs: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    sink_ids: Sequence[int],
    initial_left_ctx_ids: Sequence[int] = (),
    left_ctx_tokens: int = DEFAULT_LEFT_CTX_TOKENS,
    segment_max_tokens: int = DEFAULT_SEGMENT_MAX_TOKENS,
    k_pe_mode: str = DEFAULT_K_PE_MODE,
    base_seed: int = DEFAULT_BASE_SEED,
    model_id: str | None = None,
) -> tuple[MLA3BitImage, dict[str, Any]]:
    """Mint a full SHA-256-pinned 3-bit Pre-RoPE MLA `.kvimage` on GPU."""
    import torch

    geom = MLAGeometry.from_hf_config(model.config, model_id=model_id, k_pe_mode=k_pe_mode)
    codec = MLA3BitCodec.from_geometry(geom, base_seed=base_seed)
    img = MLA3BitImage(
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
        c_idx, c_norm, k_pay, k_norm = encode_mla_segment_gpu(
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
            c_kv_idx=c_idx,
            c_kv_norm=c_norm,
            k_pe_payload=k_pay,
            k_pe_norm=k_norm,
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
        "bytes_per_token_bf16_mla": int(geom.bytes_per_token_bf16_mla),
        "bytes_per_token_bf16_mha": int(geom.bytes_per_token_bf16_mha),
        "compression_vs_bf16_mla": round(geom.compression_vs_bf16_mla, 4),
        "compression_vs_bf16_mha": round(geom.compression_vs_bf16_mha, 4),
    }
    return img, stats


def page_in_mla_kv_to_cache(
    image: MLA3BitImage,
    model: Any,
    *,
    header_kv: Sequence[tuple[Any, Any]] | None = None,
    header_len: int = 0,
    verify_sha256: bool = True,
    verify_once: bool = False,
    use_pinned_host: bool = True,
    blockjack_guard: BlockJackMACGuard | None = None,
    tenant_id: str | None = None,
    codec: MLA3BitCodec | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Page-in 3-bit MLA `.kvimage` into HuggingFace `DynamicCache` with target-position RoPE.

    Pipeline per layer:
      1. Async H2D transfer of compact 3-bit `(c_KV, k_pe)` from pinned host memory.
      2. GPU 3-bit Lloyd-Max + inverse-RHT dequantization of `c_KV` `[T, kv_lora_rank]` and `k_pe` `[T, D_rope]`.
      3. Expand `c_KV` via `self_attn.kv_b_proj(c_KV)` -> `(K_nope [1, H, T, D_nope], V [1, H, T, D_v])`.
      4. Apply target-position interleaved RoPE to `k_pe` `[1, 1, T, D_rope]`, broadcast to `H` heads,
         and concatenate `[K_nope, K_pe]` -> `K [1, H, T, D_nope + D_rope]`.
      5. Prepend `header_kv[li]` (if provided) and mount into `DynamicCache`.
    """
    import torch
    from transformers.cache_utils import DynamicCache

    device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    geom = image.geometry
    cd = codec or MLA3BitCodec.from_geometry(geom, base_seed=image.base_seed)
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
        c_idx_layers = ph["c_idx_layers"]
        c_norm_layers = ph["c_norm_layers"]
        k_pay_layers = ph["k_pay_layers"]
        k_norm_layers = ph["k_norm_layers"]
        total_paged = int(ph["n_tokens"])
        t_io = time.perf_counter()
    else:
        c_idx_parts, c_norm_parts, k_pay_parts, k_norm_parts = [], [], [], []
        for idx in range(len(image.segments)):
            ci, cn, kp, kn = image.load_segment_arrays(idx)
            c_idx_parts.append(ci)
            c_norm_parts.append(cn)
            k_pay_parts.append(kp)
            if kn is not None:
                k_norm_parts.append(kn)
        c_idx_all = np.concatenate(c_idx_parts, axis=1) if len(c_idx_parts) > 1 else c_idx_parts[0]
        c_norm_all = np.concatenate(c_norm_parts, axis=1) if len(c_norm_parts) > 1 else c_norm_parts[0]
        k_pay_all = np.concatenate(k_pay_parts, axis=1) if len(k_pay_parts) > 1 else k_pay_parts[0]
        k_norm_all = (
            (np.concatenate(k_norm_parts, axis=1) if len(k_norm_parts) > 1 else k_norm_parts[0])
            if k_norm_parts
            else None
        )
        total_paged = int(c_idx_all.shape[1])
        t_io = time.perf_counter()

    pos_ids = torch.arange(header_len, header_len + total_paged, device=device, dtype=torch.long).unsqueeze(0)
    layers = _get_decoder_layers(model)
    rotary_emb = _get_mla_rotary_emb(model)
    H = geom.num_attention_heads
    D_nope = geom.qk_nope_head_dim
    D_rope = geom.qk_rope_head_dim
    D_v = geom.v_head_dim

    # transformers 5.x DeepseekV2Attention natively caches compressed (c_KV [B,1,T,512], k_pe_roped [B,1,T,64])
    # and expands via `attn.expand_kv(...)`; legacy 4.x / remote code caches expanded (K [B,H,T,192], V [B,H,T,128]).
    compressed_cache = hasattr(layers[0].self_attn, "expand_kv")

    cache = DynamicCache()

    with torch.inference_mode():
        for li in range(geom.num_layers):
            attn = layers[li].self_attn
            layer_rotary = getattr(attn, "rotary_emb", rotary_emb)

            if used_pinned:
                ci_g = c_idx_layers[li].to(device=device, non_blocking=True)
                cn_g = c_norm_layers[li].to(device=device, non_blocking=True)
                kp_g = k_pay_layers[li].to(device=device, non_blocking=True)
                kn_g = k_norm_layers[li].to(device=device, non_blocking=True) if k_norm_layers is not None else None
            else:
                ci_g = torch.from_numpy(np.ascontiguousarray(c_idx_all[li])).to(device=device, non_blocking=True)
                cn_g = torch.from_numpy(np.ascontiguousarray(c_norm_all[li])).to(device=device, non_blocking=True)
                kp_g = torch.from_numpy(np.ascontiguousarray(k_pay_all[li])).to(device=device, non_blocking=True)
                kn_g = (
                    torch.from_numpy(np.ascontiguousarray(k_norm_all[li])).to(device=device, non_blocking=True)
                    if k_norm_all is not None
                    else None
                )

            c_kv_dec = cd.decode_c_kv_torch(ci_g, cn_g, layer_idx=li, dtype=model_dtype)  # [T, kv_lora_rank]
            k_pe_dec = cd.decode_k_pe_torch(kp_g, kn_g, layer_idx=li, dtype=model_dtype)  # [T, D_rope]

            # Apply target-position RoPE to k_pe [1, 1, T, D_rope]
            k_pe_4d = k_pe_dec.view(1, total_paged, 1, D_rope).transpose(1, 2)  # [1, 1, T, D_rope]
            k_pe_roped = apply_mla_rope_on_page_in(
                k_pe_4d,
                pos_ids,
                layer_rotary,
                interleaved=geom.rope_interleaved,
            )

            if compressed_cache:
                slot0 = c_kv_dec.view(1, 1, total_paged, geom.kv_lora_rank)
                slot1 = k_pe_roped
            else:
                kv_expanded = attn.kv_b_proj(c_kv_dec.unsqueeze(0))
                kv_expanded = kv_expanded.view(1, total_paged, H, D_nope + D_v).transpose(1, 2)
                k_nope, v_states = torch.split(kv_expanded, [D_nope, D_v], dim=-1)
                k_pe_exp = k_pe_roped.expand(1, H, total_paged, D_rope)
                slot0 = torch.cat((k_nope, k_pe_exp), dim=-1)
                slot1 = v_states

            if header_kv is not None:
                h0, h1 = header_kv[li]
                full0 = torch.cat((h0, slot0), dim=2)
                full1 = torch.cat((h1, slot1), dim=2)
            else:
                full0 = slot0
                full1 = slot1
            cache.update(full0, full1, li)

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
        "h2d_dequant_proj_rope_ms": round((t_end - t_io) * 1000.0, 2),
        "total_page_in_ms": round((t_end - t_start) * 1000.0, 2),
        "paged_tokens": total_paged,
        "header_len": int(header_len),
        "total_mounted_tokens": int(header_len + total_paged),
    }
    return cache, telemetry


__all__ = [
    "DEEPSEEK_V2_LITE_FP16KPE_GEOMETRY",
    "DEEPSEEK_V2_LITE_GEOMETRY",
    "DEEPSEEK_V3_FP16KPE_GEOMETRY",
    "DEEPSEEK_V3_GEOMETRY",
    "DEFAULT_BASE_SEED",
    "DEFAULT_K_PE_MODE",
    "DEFAULT_LEFT_CTX_TOKENS",
    "DEFAULT_MLA_WIRE_PROFILE",
    "DEFAULT_SEGMENT_MAX_TOKENS",
    "GLM_5_3_FP16KPE_GEOMETRY",
    "GLM_5_3_GEOMETRY",
    "MLA3BitCodec",
    "MLA3BitImage",
    "MLAGeometry",
    "MLASegmentMeta",
    "MLA_3B_FP16KPE_FCD_KL",
    "MLA_3B_FP16KPE_WIRE_BYTES_PER_LAYER",
    "MLA_KV_CODEC_MODE",
    "MLA_KV_IMAGE_SCHEMA",
    "VALID_K_PE_MODES",
    "apply_mla_rope_on_page_in",
    "compute_mla_cos_sin",
    "deserialize_mla_segment",
    "encode_mla_segment_gpu",
    "extract_mla_latents_pre_rope",
    "fwht_normalized_np",
    "mint_mla_kv_image",
    "pack_3bit_np",
    "page_in_mla_kv_to_cache",
    "serialize_mla_segment",
    "sha256_file",
    "solve_beta_lloyd_max_np",
    "unpack_3bit_np",
]
