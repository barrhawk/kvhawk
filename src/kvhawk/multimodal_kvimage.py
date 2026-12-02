"""KVHawk v1.1.0 Play 3 — Multimodal `.kvimage` Cartridges (2D/M-RoPE Decoupled Vision + Code State).

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
    Uses Python standard library + NumPy ONLY at module import time. NEVER imports `torch`,
    `triton`, `transformers`, or `PIL`. Works seamlessly on CPU and pairs directly with the
    live GPU `Qwen/Qwen2.5-VL-7B-Instruct` harness (`benchmarks/v110/eval_play3_multimodal_kvimage.py`).

Core architecture:
    1. Binary `.kvimage` Cartridge Header (`b"KVMM"`, `MultimodalCartridgeHeader`):
       Content-addressed by `(image_sha256, model_weight_sha)` and authenticated with a
       per-tenant keyed `BLAKE2b-256` BlockJack MAC (`MultimodalBlockJackGuard`) covering the
       header geometry, 3D M-RoPE grid `(t_grid, h_grid, w_grid)`, model weight digest, image
       digest, and packed 3-bit Pre-M-RoPE KV payload.
    2. Decoupled 3D M-RoPE Relocation (`Qwen2.5-VL` compatible, `mrope_section=(16, 24, 24)`):
       Visual KV pages are minted in Pre-M-RoPE space (with `k_proj.bias` and `v_proj.bias`
       centered out before 3-bit Lloyd-Max quantization) along with canonical relative 3D
       coordinates `delta_pos_3d[3, L_vis]` anchored at `t_origin = 0`.
       When paged back into any new turn at target offset `t_offset`:
         - ViT vision encoder is SKIPPED completely (`0.00 ms` vision encode!),
         - `pos_3d_new = delta_pos_3d + t_offset` shifts the temporal/text axis cleanly while
           preserving 100% of relative 2D `(h_i - h_j, w_i - w_j)` spatial patch geometry,
         - `V` planes carry NO M-RoPE and mount with zero rotary compute,
         - Mounted code `.kvimage` blocks remain 100% untouched (`0` code-KV invalidations!).
    3. Exact 3-Bit Packed Storage (`5.12x` vs BF16 for `D = 128`):
       Each `(layer, kv_head, token)` vector of dim `D=128` packs 128 3-bit Lloyd-Max indices
       into `48 bytes` (`128 * 3 // 8`) plus a `2-byte` FP16 RMS scale = `50 bytes`
       vs `256 bytes` in BF16 (`256 / 50 = 5.12x` compression).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .kv_block_guard import BlockJackFaultError

KVMM_MAGIC: bytes = b"KVMM"
KVMM_VERSION: int = 1
KVMM_SCHEMA: str = "kvhawk.multimodal_kvimage/v1"
_KVMM_BJ_DOMAIN: bytes = b"KVMM-BJ256\x00"

# Header bit flags
KVMM_FLAG_PRE_MROPE: int = 1 << 0
KVMM_FLAG_K_BIAS_CENTERED: int = 1 << 1
KVMM_FLAG_V_BIAS_CENTERED: int = 1 << 2
KVMM_FLAG_BLOCKJACK_MAC: int = 1 << 3
KVMM_FLAG_INCLUDE_VISION_DELIMITERS: int = 1 << 4

# Qwen2.5-VL-7B-Instruct architectural defaults
QWEN25_VL_7B_LAYERS: int = 28
QWEN25_VL_7B_KV_HEADS: int = 4
QWEN25_VL_7B_HEAD_DIM: int = 128
QWEN25_VL_7B_MROPE_SECTION: tuple[int, int, int] = (16, 24, 24)
QWEN25_VL_7B_ROPE_THETA: float = 1_000_000.0

# 3-bit optimal Gaussian Lloyd-Max centroids (8 levels) & midpoints
LLOYD_MAX_3BIT_CENTROIDS: np.ndarray = np.array(
    [-2.1519457, -1.3439093, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439093, 2.1519457],
    dtype=np.float32,
)
LLOYD_MAX_3BIT_THRESHOLDS: np.ndarray = 0.5 * (
    LLOYD_MAX_3BIT_CENTROIDS[:-1] + LLOYD_MAX_3BIT_CENTROIDS[1:]
)

# Fixed binary header prefix (64 bytes, little-endian):
#   magic(4s), version(H), flags(H), n_layers(H), n_kv_heads(H), head_dim(H), bits(H),
#   n_visual_tokens(I), t_grid(H), h_grid(H), w_grid(H),
#   mrope_t(H), mrope_h(H), mrope_w(H),
#   rope_theta(d), meta_len(I), payload_len(Q), reserved(Q)
_KVMM_PREFIX_STRUCT = struct.Struct("<4sHHHHHHIHHHHHHdIQQ")
KVMM_PREFIX_SIZE: int = _KVMM_PREFIX_STRUCT.size  # 64 bytes


class MultimodalBlockJackError(BlockJackFaultError):
    """Raised when a `.kvimage` multimodal cartridge fails `BLAKE2b-256` BlockJack verification."""


def sha256_bytes(raw: bytes | bytearray | memoryview) -> str:
    """Compute canonical 64-char hex SHA-256 digest of raw bytes (e.g. image payload)."""
    return hashlib.sha256(raw).hexdigest()


def compute_kv_byte_accounting(
    *,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    n_tokens: int,
    bits: int = 3,
    scale_bytes: int = 2,
) -> dict[str, Any]:
    """Compute exact BF16 vs packed 3-bit KV byte footprint and compression ratio."""
    if head_dim % 8 != 0:
        raise ValueError(f"head_dim must be a multiple of 8 for 3-bit packing, got {head_dim}")
    bf16_per_vec = head_dim * 2
    packed_per_vec = (head_dim * bits) // 8 + scale_bytes
    bf16_bytes_per_token = 2 * n_layers * n_kv_heads * bf16_per_vec
    packed_bytes_per_token = 2 * n_layers * n_kv_heads * packed_per_vec
    bf16_total = bf16_bytes_per_token * n_tokens
    packed_total = packed_bytes_per_token * n_tokens
    ratio = (bf16_total / packed_total) if packed_total > 0 else 0.0
    return {
        "n_layers": int(n_layers),
        "n_kv_heads": int(n_kv_heads),
        "head_dim": int(head_dim),
        "n_tokens": int(n_tokens),
        "bits": int(bits),
        "bf16_bytes_per_token": int(bf16_bytes_per_token),
        "packed_bytes_per_token": int(packed_bytes_per_token),
        "bf16_total_bytes": int(bf16_total),
        "packed_total_bytes": int(packed_total),
        "compression_ratio": float(ratio),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy 3-Bit Lloyd-Max Bit-Packed Quantizer (`ZERO_TORCH_OK`, 5.12x at D=128)
# ---------------------------------------------------------------------------


def pack_3bit_indices(indices: np.ndarray) -> np.ndarray:
    """Pack uint8 3-bit indices `[..., D]` (D % 8 == 0) into `uint8[..., D * 3 // 8]`."""
    idx = np.asarray(indices, dtype=np.uint8)
    d = idx.shape[-1]
    if d % 8 != 0:
        raise ValueError(f"Last dimension must be divisible by 8, got {d}")
    groups = idx.reshape(*idx.shape[:-1], d // 8, 8).astype(np.uint32)
    # 8 x 3-bit values -> 24-bit integer -> 3 bytes little-endian
    packed24 = (
        (groups[..., 0] & 0x7)
        | ((groups[..., 1] & 0x7) << 3)
        | ((groups[..., 2] & 0x7) << 6)
        | ((groups[..., 3] & 0x7) << 9)
        | ((groups[..., 4] & 0x7) << 12)
        | ((groups[..., 5] & 0x7) << 15)
        | ((groups[..., 6] & 0x7) << 18)
        | ((groups[..., 7] & 0x7) << 21)
    )
    out = np.empty((*idx.shape[:-1], d // 8, 3), dtype=np.uint8)
    out[..., 0] = (packed24 & 0xFF).astype(np.uint8)
    out[..., 1] = ((packed24 >> 8) & 0xFF).astype(np.uint8)
    out[..., 2] = ((packed24 >> 16) & 0xFF).astype(np.uint8)
    return out.reshape(*idx.shape[:-1], (d * 3) // 8)


def unpack_3bit_indices(packed: np.ndarray, head_dim: int) -> np.ndarray:
    """Unpack `uint8[..., head_dim * 3 // 8]` back into `uint8[..., head_dim]` in `[0..7]`."""
    if head_dim % 8 != 0:
        raise ValueError(f"head_dim must be divisible by 8, got {head_dim}")
    arr = np.asarray(packed, dtype=np.uint8)
    expected = (head_dim * 3) // 8
    if arr.shape[-1] != expected:
        raise ValueError(f"Expected packed last dim {expected} for head_dim={head_dim}, got {arr.shape[-1]}")
    triples = arr.reshape(*arr.shape[:-1], head_dim // 8, 3).astype(np.uint32)
    packed24 = triples[..., 0] | (triples[..., 1] << 8) | (triples[..., 2] << 16)
    out = np.empty((*arr.shape[:-1], head_dim // 8, 8), dtype=np.uint8)
    for k in range(8):
        out[..., k] = ((packed24 >> (3 * k)) & 0x7).astype(np.uint8)
    return out.reshape(*arr.shape[:-1], head_dim)


def quantize_3bit_kv_np(
    x: np.ndarray,
    *,
    bias: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Center (optional `bias`) and quantize FP32/FP16 KV tensor `[..., D]` into 3-bit Lloyd-Max.

    Returns:
        packed: `uint8[..., D * 3 // 8]` (`48 B` for `D = 128`)
        scales: `float16[..., 1]` (`2 B` per vector -> `50 B` total vs `256 B` BF16 = `5.12x`)
    """
    xf = np.asarray(x, dtype=np.float32)
    if bias is not None:
        xf = xf - np.asarray(bias, dtype=np.float32)
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-12)
    scales_f16 = np.maximum(rms, 1e-6).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    x_norm = xf / scales_f32
    idx = np.digitize(x_norm, LLOYD_MAX_3BIT_THRESHOLDS).astype(np.uint8)
    packed = pack_3bit_indices(idx)
    return packed, scales_f16


def dequantize_3bit_kv_np(
    packed: np.ndarray,
    scales_f16: np.ndarray,
    head_dim: int,
    *,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Dequantize 3-bit Lloyd-Max packed KV `[..., D*3//8]` + `float16[..., 1]` back to FP32."""
    idx = unpack_3bit_indices(packed, head_dim)
    x_hat = LLOYD_MAX_3BIT_CENTROIDS[idx] * np.asarray(scales_f16, dtype=np.float32)
    if bias is not None:
        x_hat = x_hat + np.asarray(bias, dtype=np.float32)
    return x_hat


# ---------------------------------------------------------------------------
# Decoupled 3D M-RoPE Coordinate Engine (Qwen2.5-VL Exact Geometry)
# ---------------------------------------------------------------------------


def build_visual_mrope_deltas(
    t_grid: int,
    h_grid: int,
    w_grid: int,
    *,
    include_vision_delimiters: bool = True,
) -> tuple[np.ndarray, int]:
    """Build canonical relative 3D M-RoPE coordinates `delta_pos_3d[3, L_vis]` anchored at `t_origin=0`.

    Matches `Qwen2_5_VLForConditionalGeneration.get_rope_index` for a still image or video grid:
      - If `include_vision_delimiters=True`:
          * Token 0 (`<|vision_start|>`): `(0, 0, 0)`
          * Visual patch `(ti, hi, wi)`: `(1 + ti, 1 + hi, 1 + wi)` in row-major `(t, h, w)` order
          * Last token (`<|vision_end|>`): `(1 + span, 1 + span, 1 + span)` where `span = max(t_grid, h_grid, w_grid)`
          * Total M-RoPE advance `mrope_span = 2 + max(t_grid, h_grid, w_grid)`
      - If `include_vision_delimiters=False`:
          * Visual patch `(ti, hi, wi)`: `(ti, hi, wi)`
          * Total M-RoPE advance `mrope_span = max(t_grid, h_grid, w_grid)`
    """
    if t_grid <= 0 or h_grid <= 0 or w_grid <= 0:
        raise ValueError(f"Grid dimensions must be positive, got ({t_grid}, {h_grid}, {w_grid})")
    n_patches = int(t_grid * h_grid * w_grid)
    tt, hh, ww = np.meshgrid(
        np.arange(t_grid, dtype=np.int64),
        np.arange(h_grid, dtype=np.int64),
        np.arange(w_grid, dtype=np.int64),
        indexing="ij",
    )
    patch_coords = np.stack([tt.reshape(-1), hh.reshape(-1), ww.reshape(-1)], axis=0)  # [3, n_patches]
    grid_span = max(int(t_grid), int(h_grid), int(w_grid))
    if not include_vision_delimiters:
        return patch_coords, grid_span

    start_tok = np.zeros((3, 1), dtype=np.int64)
    shifted_patches = patch_coords + 1
    end_tok = np.full((3, 1), 1 + grid_span, dtype=np.int64)
    delta_pos_3d = np.concatenate([start_tok, shifted_patches, end_tok], axis=1)
    assert delta_pos_3d.shape == (3, n_patches + 2)
    return delta_pos_3d, int(2 + grid_span)


def relocate_mrope_positions(delta_pos_3d: np.ndarray, t_offset: int) -> np.ndarray:
    """Shift canonical visual 3D M-RoPE deltas to target text/temporal offset `t_offset`.

    Adding `t_offset` uniformly across `(t, h, w)` preserves 100% of pairwise 2D spatial
    patch distances `(h_i - h_j, w_i - w_j)` and temporal distances `t_i - t_j` while placing
    the visual cartridge cleanly after any prefix of length `t_offset`.
    """
    arr = np.asarray(delta_pos_3d, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] != 3:
        raise ValueError(f"delta_pos_3d must have shape [3, L], got {arr.shape}")
    if int(t_offset) < 0:
        raise ValueError(f"t_offset must be non-negative, got {t_offset}")
    return arr + np.int64(t_offset)


def verify_spatial_grid_invariance(delta_pos_3d: np.ndarray, relocated_pos_3d: np.ndarray) -> bool:
    """Verify exact preservation of all relative `(t, h, w)` coordinate deltas after relocation."""
    a = np.asarray(delta_pos_3d, dtype=np.int64)
    b = np.asarray(relocated_pos_3d, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != 3:
        return False
    if a.shape[1] == 0:
        return True
    diff = b - a
    # Every coordinate must shift by the exact same scalar `t_offset`
    return bool(np.all(diff == diff[0, 0]))


def compute_mrope_cos_sin_np(
    position_ids_3d: np.ndarray,
    *,
    head_dim: int = QWEN25_VL_7B_HEAD_DIM,
    rope_theta: float = QWEN25_VL_7B_ROPE_THETA,
    mrope_section: tuple[int, int, int] = QWEN25_VL_7B_MROPE_SECTION,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Qwen2.5-VL M-RoPE `(cos, sin)` arrays `[L, head_dim]` in float32.

    Matches `Qwen2_5_VLRotaryEmbedding` + `apply_multimodal_rotary_pos_emb` in `transformers`:
      1. `inv_freq = 1.0 / (rope_theta ** (arange(0, D, 2) / D))`
      2. For each axis `a in {0(t), 1(h), 2(w)}`: `freqs[a, l, :] = pos[a, l] * inv_freq`
      3. `emb[a] = concat([freqs[a], freqs[a]], dim=-1)` -> `cos_3d, sin_3d` of shape `[3, L, D]`
      4. Split last dim by `mrope_section * 2` (`[16, 24, 24, 16, 24, 24]`) and select axis `i % 3`.
    """
    pos = np.asarray(position_ids_3d, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[0] != 3:
        raise ValueError(f"position_ids_3d must have shape [3, L], got {pos.shape}")
    if sum(mrope_section) * 2 != head_dim:
        raise ValueError(f"2 * sum(mrope_section) must equal head_dim={head_dim}, got {mrope_section}")

    half_d = head_dim // 2
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    # [3, L, half_d]
    freqs = pos[:, :, None] * inv_freq[None, None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)  # [3, L, head_dim]
    cos_3d = np.cos(emb).astype(np.float32)
    sin_3d = np.sin(emb).astype(np.float32)

    sections = list(mrope_section) * 2  # e.g. [16, 24, 24, 16, 24, 24]
    cos_parts: list[np.ndarray] = []
    sin_parts: list[np.ndarray] = []
    offset = 0
    for idx, sec in enumerate(sections):
        axis = idx % 3
        cos_parts.append(cos_3d[axis, :, offset : offset + sec])
        sin_parts.append(sin_3d[axis, :, offset : offset + sec])
        offset += sec
    return np.concatenate(cos_parts, axis=-1), np.concatenate(sin_parts, axis=-1)


def apply_mrope_np(k_pre: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply NeoX half-rotation M-RoPE to `k_pre[..., L, D]` using `cos[L, D], sin[L, D]`."""
    k = np.asarray(k_pre, dtype=np.float32)
    half = k.shape[-1] // 2
    k1 = k[..., :half]
    k2 = k[..., half:]
    k_rot = np.concatenate([-k2, k1], axis=-1)
    return (k * cos) + (k_rot * sin)


# ---------------------------------------------------------------------------
# BlockJack BLAKE2b-256 Cartridge Guard
# ---------------------------------------------------------------------------


class MultimodalBlockJackGuard:
    """Per-tenant keyed `BLAKE2b-256` MAC authenticator for multimodal `.kvimage` cartridges."""

    def __init__(self, tenant_id: str, tenant_key: bytes | None = None) -> None:
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        self.tenant_id = str(tenant_id)
        if tenant_key is None:
            tenant_key = os.urandom(32)
        if not isinstance(tenant_key, (bytes, bytearray)) or not (16 <= len(tenant_key) <= 64):
            raise ValueError("tenant_key must be 16..64 bytes for BLAKE2b-256 keyed MAC")
        self._key = bytes(tenant_key)

    def compute_mac(
        self,
        *,
        cartridge_id: str,
        model_weight_sha: str,
        image_sha256: str,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        n_visual_tokens: int,
        t_grid: int,
        h_grid: int,
        w_grid: int,
        mrope_section: tuple[int, int, int],
        flags: int,
        payload_bytes: bytes | memoryview,
    ) -> str:
        """Compute keyed 256-bit `BLAKE2b-256` MAC binding header geometry + payload."""
        h = hashlib.blake2b(digest_size=32, key=self._key)
        h.update(_KVMM_BJ_DOMAIN)
        h.update(self.tenant_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(cartridge_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(model_weight_sha.encode("ascii"))
        h.update(b"\x00")
        h.update(image_sha256.encode("ascii"))
        h.update(
            struct.pack(
                "<IIIIIIIHHHH",
                int(n_layers),
                int(n_kv_heads),
                int(head_dim),
                int(n_visual_tokens),
                int(t_grid),
                int(h_grid),
                int(w_grid),
                int(mrope_section[0]),
                int(mrope_section[1]),
                int(mrope_section[2]),
                int(flags),
            )
        )
        h.update(payload_bytes)
        return h.hexdigest()

    def verify_mac(
        self,
        expected_mac: str,
        *,
        cartridge_id: str,
        model_weight_sha: str,
        image_sha256: str,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        n_visual_tokens: int,
        t_grid: int,
        h_grid: int,
        w_grid: int,
        mrope_section: tuple[int, int, int],
        flags: int,
        payload_bytes: bytes | memoryview,
    ) -> None:
        """Verify keyed `BLAKE2b-256` MAC in constant time; raise `MultimodalBlockJackError` on mismatch."""
        actual = self.compute_mac(
            cartridge_id=cartridge_id,
            model_weight_sha=model_weight_sha,
            image_sha256=image_sha256,
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            n_visual_tokens=n_visual_tokens,
            t_grid=t_grid,
            h_grid=h_grid,
            w_grid=w_grid,
            mrope_section=mrope_section,
            flags=flags,
            payload_bytes=payload_bytes,
        )
        if not hmac.compare_digest(actual, str(expected_mac)):
            raise MultimodalBlockJackError(
                f"BlockJack BLAKE2b-256 MAC verification failed for cartridge {cartridge_id!r}",
                fault_class="blake2b_mac_mismatch",
                tenant_id=self.tenant_id,
                slab_id=cartridge_id,
            )


# ---------------------------------------------------------------------------
# Binary `KVMM` Header & Cartridge Serialization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultimodalCartridgeHeader:
    """Header & manifest metadata for a `b"KVMM"` multimodal `.kvimage` cartridge."""

    magic: bytes
    version: int
    flags: int
    n_layers: int
    n_kv_heads: int
    head_dim: int
    bits: int
    n_visual_tokens: int
    t_grid: int
    h_grid: int
    w_grid: int
    mrope_section: tuple[int, int, int]
    rope_theta: float
    model_weight_sha: str
    image_sha256: str
    blockjack_mac: str
    cartridge_id: str
    payload_bytes: int
    bf16_equiv_bytes: int
    mrope_span: int
    created_at_unix: float = 0.0

    @property
    def compression_ratio(self) -> float:
        return (self.bf16_equiv_bytes / self.payload_bytes) if self.payload_bytes > 0 else 0.0

    @property
    def is_pre_mrope(self) -> bool:
        return bool(self.flags & KVMM_FLAG_PRE_MROPE)

    @property
    def is_k_bias_centered(self) -> bool:
        return bool(self.flags & KVMM_FLAG_K_BIAS_CENTERED)

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "schema": KVMM_SCHEMA,
            "cartridge_id": self.cartridge_id,
            "model_weight_sha": self.model_weight_sha,
            "image_sha256": self.image_sha256,
            "blockjack_mac": self.blockjack_mac,
            "bf16_equiv_bytes": int(self.bf16_equiv_bytes),
            "mrope_span": int(self.mrope_span),
            "created_at_unix": float(self.created_at_unix),
        }


@dataclass
class MultimodalKVImageCartridge:
    """In-memory / serializable 3-bit Pre-M-RoPE visual `.kvimage` cartridge (`b"KVMM"`)."""

    header: MultimodalCartridgeHeader
    delta_pos_3d: np.ndarray  # int64[3, L_vis]
    k_packed: np.ndarray      # uint8[n_layers, n_kv_heads, L_vis, head_dim * 3 // 8]
    k_scales: np.ndarray      # float16[n_layers, n_kv_heads, L_vis, 1]
    v_packed: np.ndarray      # uint8[n_layers, n_kv_heads, L_vis, head_dim * 3 // 8]
    v_scales: np.ndarray      # float16[n_layers, n_kv_heads, L_vis, 1]

    def payload_bytes(self) -> bytes:
        """Canonical byte serialization of the 3-bit KV arrays + relative 3D M-RoPE deltas."""
        return (
            np.ascontiguousarray(self.delta_pos_3d, dtype=np.int64).tobytes()
            + np.ascontiguousarray(self.k_packed, dtype=np.uint8).tobytes()
            + np.ascontiguousarray(self.k_scales, dtype=np.float16).tobytes()
            + np.ascontiguousarray(self.v_packed, dtype=np.uint8).tobytes()
            + np.ascontiguousarray(self.v_scales, dtype=np.float16).tobytes()
        )

    def kv_only_bytes(self) -> int:
        """Exact resident byte size of the 3-bit K/V arrays (excluding 3D coord metadata)."""
        return int(
            self.k_packed.nbytes + self.k_scales.nbytes + self.v_packed.nbytes + self.v_scales.nbytes
        )

    def to_bytes(self) -> bytes:
        """Serialize full `b"KVMM"` `.kvimage` binary blob (64B prefix + JSON meta + payload)."""
        h = self.header
        meta_bytes = json.dumps(h.to_meta_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        payload = self.payload_bytes()
        prefix = _KVMM_PREFIX_STRUCT.pack(
            KVMM_MAGIC,
            int(h.version),
            int(h.flags),
            int(h.n_layers),
            int(h.n_kv_heads),
            int(h.head_dim),
            int(h.bits),
            int(h.n_visual_tokens),
            int(h.t_grid),
            int(h.h_grid),
            int(h.w_grid),
            int(h.mrope_section[0]),
            int(h.mrope_section[1]),
            int(h.mrope_section[2]),
            float(h.rope_theta),
            len(meta_bytes),
            len(payload),
            0,
        )
        return prefix + meta_bytes + payload

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_bytes())
        return p


def parse_kvmm_header(blob: bytes | bytearray | memoryview) -> tuple[MultimodalCartridgeHeader, int, int]:
    """Parse ONLY the `b"KVMM"` header & metadata without unpacking the 3-bit KV payload."""
    mv = memoryview(blob)
    if len(mv) < KVMM_PREFIX_SIZE:
        raise ValueError(f"Truncated KVMM cartridge: {len(mv)} < {KVMM_PREFIX_SIZE} bytes")
    (
        magic,
        version,
        flags,
        n_layers,
        n_kv_heads,
        head_dim,
        bits,
        n_visual_tokens,
        t_grid,
        h_grid,
        w_grid,
        mrope_t,
        mrope_h,
        mrope_w,
        rope_theta,
        meta_len,
        payload_len,
        _reserved,
    ) = _KVMM_PREFIX_STRUCT.unpack_from(mv, 0)
    if magic != KVMM_MAGIC:
        raise ValueError(f"Invalid KVMM magic {bytes(magic)!r}, expected {KVMM_MAGIC!r}")
    if version != KVMM_VERSION:
        raise ValueError(f"Unsupported KVMM version {version}, expected {KVMM_VERSION}")
    meta_end = KVMM_PREFIX_SIZE + int(meta_len)
    if len(mv) < meta_end + int(payload_len):
        raise ValueError(f"Truncated KVMM payload: len={len(mv)}, need {meta_end + int(payload_len)}")
    meta = json.loads(bytes(mv[KVMM_PREFIX_SIZE:meta_end]).decode("utf-8"))
    hdr = MultimodalCartridgeHeader(
        magic=bytes(magic),
        version=int(version),
        flags=int(flags),
        n_layers=int(n_layers),
        n_kv_heads=int(n_kv_heads),
        head_dim=int(head_dim),
        bits=int(bits),
        n_visual_tokens=int(n_visual_tokens),
        t_grid=int(t_grid),
        h_grid=int(h_grid),
        w_grid=int(w_grid),
        mrope_section=(int(mrope_t), int(mrope_h), int(mrope_w)),
        rope_theta=float(rope_theta),
        model_weight_sha=str(meta["model_weight_sha"]),
        image_sha256=str(meta["image_sha256"]),
        blockjack_mac=str(meta["blockjack_mac"]),
        cartridge_id=str(meta["cartridge_id"]),
        payload_bytes=int(payload_len),
        bf16_equiv_bytes=int(meta["bf16_equiv_bytes"]),
        mrope_span=int(meta["mrope_span"]),
        created_at_unix=float(meta.get("created_at_unix", 0.0)),
    )
    return hdr, meta_end, int(payload_len)


def unpack_multimodal_cartridge(
    blob: bytes | bytearray | memoryview,
    *,
    guard: MultimodalBlockJackGuard | None = None,
    expected_model_weight_sha: str | None = None,
) -> MultimodalKVImageCartridge:
    """Deserialize and authenticate a `b"KVMM"` multimodal `.kvimage` cartridge."""
    mv = memoryview(blob)
    hdr, payload_start, payload_len = parse_kvmm_header(mv)
    payload_mv = mv[payload_start : payload_start + payload_len]

    if expected_model_weight_sha is not None and hdr.model_weight_sha != expected_model_weight_sha:
        raise MultimodalBlockJackError(
            f"Model weight SHA mismatch: cartridge={hdr.model_weight_sha[:12]} != expected={expected_model_weight_sha[:12]}",
            fault_class="model_weight_sha_mismatch",
            slab_id=hdr.cartridge_id,
        )

    if guard is not None:
        guard.verify_mac(
            hdr.blockjack_mac,
            cartridge_id=hdr.cartridge_id,
            model_weight_sha=hdr.model_weight_sha,
            image_sha256=hdr.image_sha256,
            n_layers=hdr.n_layers,
            n_kv_heads=hdr.n_kv_heads,
            head_dim=hdr.head_dim,
            n_visual_tokens=hdr.n_visual_tokens,
            t_grid=hdr.t_grid,
            h_grid=hdr.h_grid,
            w_grid=hdr.w_grid,
            mrope_section=hdr.mrope_section,
            flags=hdr.flags,
            payload_bytes=payload_mv,
        )

    L = hdr.n_layers
    H = hdr.n_kv_heads
    N = hdr.n_visual_tokens
    D = hdr.head_dim
    packed_d = (D * hdr.bits) // 8

    off = 0
    delta_bytes = 3 * N * 8
    delta_pos_3d = np.frombuffer(payload_mv[off : off + delta_bytes], dtype=np.int64).reshape(3, N).copy()
    off += delta_bytes

    kp_bytes = L * H * N * packed_d
    k_packed = np.frombuffer(payload_mv[off : off + kp_bytes], dtype=np.uint8).reshape(L, H, N, packed_d).copy()
    off += kp_bytes

    ks_bytes = L * H * N * 2
    k_scales = np.frombuffer(payload_mv[off : off + ks_bytes], dtype=np.float16).reshape(L, H, N, 1).copy()
    off += ks_bytes

    vp_bytes = L * H * N * packed_d
    v_packed = np.frombuffer(payload_mv[off : off + vp_bytes], dtype=np.uint8).reshape(L, H, N, packed_d).copy()
    off += vp_bytes

    vs_bytes = L * H * N * 2
    v_scales = np.frombuffer(payload_mv[off : off + vs_bytes], dtype=np.float16).reshape(L, H, N, 1).copy()
    off += vs_bytes

    if off != payload_len:
        raise ValueError(f"KVMM payload size mismatch: parsed {off} bytes, header declared {payload_len}")

    return MultimodalKVImageCartridge(
        header=hdr,
        delta_pos_3d=delta_pos_3d,
        k_packed=k_packed,
        k_scales=k_scales,
        v_packed=v_packed,
        v_scales=v_scales,
    )


def mint_multimodal_cartridge(
    *,
    cartridge_id: str,
    image_bytes: bytes,
    model_weight_sha: str,
    k_pre: np.ndarray,  # float32[n_layers, n_kv_heads, L_vis, head_dim]
    v_raw: np.ndarray,  # float32[n_layers, n_kv_heads, L_vis, head_dim]
    t_grid: int,
    h_grid: int,
    w_grid: int,
    guard: MultimodalBlockJackGuard,
    delta_pos_3d: np.ndarray | None = None,
    mrope_span: int | None = None,
    k_biases: np.ndarray | None = None,  # float32[n_layers, n_kv_heads, 1, head_dim]
    v_biases: np.ndarray | None = None,  # float32[n_layers, n_kv_heads, 1, head_dim]
    mrope_section: tuple[int, int, int] = QWEN25_VL_7B_MROPE_SECTION,
    rope_theta: float = QWEN25_VL_7B_ROPE_THETA,
    include_vision_delimiters: bool = True,
) -> MultimodalKVImageCartridge:
    """Mint a 3-bit Pre-M-RoPE visual `.kvimage` cartridge with `BLAKE2b-256` BlockJack MAC."""
    k_arr = np.asarray(k_pre, dtype=np.float32)
    v_arr = np.asarray(v_raw, dtype=np.float32)
    if k_arr.ndim != 4 or k_arr.shape != v_arr.shape:
        raise ValueError(f"k_pre and v_raw must have identical 4D shape [L, H, N, D], got {k_arr.shape} vs {v_arr.shape}")
    n_layers, n_kv_heads, n_vis, head_dim = k_arr.shape

    if delta_pos_3d is None:
        delta_pos_3d, auto_span = build_visual_mrope_deltas(
            t_grid, h_grid, w_grid, include_vision_delimiters=include_vision_delimiters
        )
        if mrope_span is None:
            mrope_span = auto_span
    else:
        delta_pos_3d = np.asarray(delta_pos_3d, dtype=np.int64)
        if mrope_span is None:
            mrope_span = int(np.max(delta_pos_3d)) + 1 if delta_pos_3d.size else 0

    if delta_pos_3d.shape != (3, n_vis):
        raise ValueError(f"delta_pos_3d shape {delta_pos_3d.shape} does not match n_visual_tokens={n_vis}")

    k_packed, k_scales = quantize_3bit_kv_np(k_arr, bias=k_biases)
    v_packed, v_scales = quantize_3bit_kv_np(v_arr, bias=v_biases)

    flags = KVMM_FLAG_PRE_MROPE | KVMM_FLAG_BLOCKJACK_MAC
    if k_biases is not None:
        flags |= KVMM_FLAG_K_BIAS_CENTERED
    if v_biases is not None:
        flags |= KVMM_FLAG_V_BIAS_CENTERED
    if include_vision_delimiters:
        flags |= KVMM_FLAG_INCLUDE_VISION_DELIMITERS

    image_sha = sha256_bytes(image_bytes)
    acct = compute_kv_byte_accounting(
        n_layers=n_layers, n_kv_heads=n_kv_heads, head_dim=head_dim, n_tokens=n_vis
    )

    tmp_payload = (
        np.ascontiguousarray(delta_pos_3d, dtype=np.int64).tobytes()
        + np.ascontiguousarray(k_packed, dtype=np.uint8).tobytes()
        + np.ascontiguousarray(k_scales, dtype=np.float16).tobytes()
        + np.ascontiguousarray(v_packed, dtype=np.uint8).tobytes()
        + np.ascontiguousarray(v_scales, dtype=np.float16).tobytes()
    )
    mac = guard.compute_mac(
        cartridge_id=cartridge_id,
        model_weight_sha=model_weight_sha,
        image_sha256=image_sha,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        n_visual_tokens=n_vis,
        t_grid=t_grid,
        h_grid=h_grid,
        w_grid=w_grid,
        mrope_section=mrope_section,
        flags=flags,
        payload_bytes=tmp_payload,
    )
    hdr = MultimodalCartridgeHeader(
        magic=KVMM_MAGIC,
        version=KVMM_VERSION,
        flags=flags,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        bits=3,
        n_visual_tokens=n_vis,
        t_grid=int(t_grid),
        h_grid=int(h_grid),
        w_grid=int(w_grid),
        mrope_section=tuple(int(x) for x in mrope_section),  # type: ignore[arg-type]
        rope_theta=float(rope_theta),
        model_weight_sha=str(model_weight_sha),
        image_sha256=image_sha,
        blockjack_mac=mac,
        cartridge_id=str(cartridge_id),
        payload_bytes=len(tmp_payload),
        bf16_equiv_bytes=int(acct["bf16_total_bytes"]),
        mrope_span=int(mrope_span),
        created_at_unix=time.time(),
    )
    return MultimodalKVImageCartridge(
        header=hdr,
        delta_pos_3d=delta_pos_3d,
        k_packed=k_packed,
        k_scales=k_scales,
        v_packed=v_packed,
        v_scales=v_scales,
    )


@dataclass
class PagedVisualKVResult:
    """Result of paging a `.kvimage` visual cartridge into a turn at `t_offset` (0.00 ms ViT)."""

    cartridge_id: str
    t_offset: int
    next_text_pos: int
    relocated_pos_3d: np.ndarray  # int64[3, L_vis]
    k_roped: np.ndarray           # float32[n_layers, n_kv_heads, L_vis, head_dim]
    v_restored: np.ndarray        # float32[n_layers, n_kv_heads, L_vis, head_dim]
    vision_encode_ms: float       # ALWAYS 0.0 on cartridge reload!
    mrope_relocate_ms: float
    spatial_invariance_ok: bool


def page_in_multimodal_cartridge(
    cartridge: MultimodalKVImageCartridge,
    *,
    t_offset: int,
    guard: MultimodalBlockJackGuard | None = None,
    expected_model_weight_sha: str | None = None,
    k_biases: np.ndarray | None = None,
    v_biases: np.ndarray | None = None,
) -> PagedVisualKVResult:
    """Page a 3-bit Pre-M-RoPE visual cartridge into target offset `t_offset` with `0.00 ms` ViT encode."""
    t0 = time.perf_counter()
    hdr = cartridge.header
    if expected_model_weight_sha is not None and hdr.model_weight_sha != expected_model_weight_sha:
        raise MultimodalBlockJackError(
            f"Model weight SHA mismatch on page-in: {hdr.model_weight_sha[:12]} != {expected_model_weight_sha[:12]}",
            fault_class="model_weight_sha_mismatch",
            slab_id=hdr.cartridge_id,
        )
    if guard is not None:
        guard.verify_mac(
            hdr.blockjack_mac,
            cartridge_id=hdr.cartridge_id,
            model_weight_sha=hdr.model_weight_sha,
            image_sha256=hdr.image_sha256,
            n_layers=hdr.n_layers,
            n_kv_heads=hdr.n_kv_heads,
            head_dim=hdr.head_dim,
            n_visual_tokens=hdr.n_visual_tokens,
            t_grid=hdr.t_grid,
            h_grid=hdr.h_grid,
            w_grid=hdr.w_grid,
            mrope_section=hdr.mrope_section,
            flags=hdr.flags,
            payload_bytes=cartridge.payload_bytes(),
        )

    relocated_pos = relocate_mrope_positions(cartridge.delta_pos_3d, t_offset)
    spatial_ok = verify_spatial_grid_invariance(cartridge.delta_pos_3d, relocated_pos)
    cos, sin = compute_mrope_cos_sin_np(
        relocated_pos,
        head_dim=hdr.head_dim,
        rope_theta=hdr.rope_theta,
        mrope_section=hdr.mrope_section,
    )  # [L_vis, D]

    # 1. Dequantize Pre-M-RoPE K, restore k_proj.bias, then apply decoupled M-RoPE
    k_pre_hat = dequantize_3bit_kv_np(cartridge.k_packed, cartridge.k_scales, hdr.head_dim, bias=k_biases)
    k_roped = apply_mrope_np(k_pre_hat, cos[None, None, :, :], sin[None, None, :, :])

    # 2. Dequantize RoPE-free V (ZERO rotary compute!)
    v_restored = dequantize_3bit_kv_np(cartridge.v_packed, cartridge.v_scales, hdr.head_dim, bias=v_biases)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PagedVisualKVResult(
        cartridge_id=hdr.cartridge_id,
        t_offset=int(t_offset),
        next_text_pos=int(t_offset) + int(hdr.mrope_span),
        relocated_pos_3d=relocated_pos,
        k_roped=k_roped,
        v_restored=v_restored,
        vision_encode_ms=0.0,
        mrope_relocate_ms=elapsed_ms,
        spatial_invariance_ok=spatial_ok,
    )


# ---------------------------------------------------------------------------
# Content-Addressed Multimodal Store + Isolated Code-KV Page Table
# ---------------------------------------------------------------------------


@dataclass
class MountedCodeBlock:
    """Immutable mounted code `.kvimage` block isolated from visual cartridge swaps."""

    block_id: str
    content_sha256: str
    n_tokens: int
    version: int = 1


class MultimodalKVImageStore:
    """Content-addressed visual `.kvimage` cartridge store with 0 code-KV invalidation on swaps."""

    def __init__(self, *, model_weight_sha: str, guard: MultimodalBlockJackGuard) -> None:
        self.model_weight_sha = str(model_weight_sha)
        self.guard = guard
        # Keyed by (image_sha256, model_weight_sha) -> serialized `b"KVMM"` bytes
        self._visual_store: dict[tuple[str, str], bytes] = {}
        self._code_blocks: dict[str, MountedCodeBlock] = {}
        self.active_visual_key: tuple[str, str] | None = None

        # Telemetry counters
        self.visual_cache_hits: int = 0
        self.visual_cache_misses: int = 0
        self.vision_encoder_skips: int = 0
        self.code_kv_invalidations_on_visual_swap: int = 0
        self.visual_reencodes_on_code_edit: int = 0
        self.tamper_catches: int = 0

    def mount_code_block(self, block_id: str, code_text: str, n_tokens: int) -> MountedCodeBlock:
        sha = sha256_bytes(code_text.encode("utf-8"))
        prev = self._code_blocks.get(block_id)
        ver = (prev.version + 1) if prev is not None else 1
        blk = MountedCodeBlock(block_id=block_id, content_sha256=sha, n_tokens=int(n_tokens), version=ver)
        self._code_blocks[block_id] = blk
        # Editing a code block NEVER invalidates any visual `.kvimage` cartridge!
        return blk

    def total_code_tokens(self) -> int:
        return sum(b.n_tokens for b in self._code_blocks.values())

    def code_block_snapshot(self) -> dict[str, tuple[str, int]]:
        return {k: (v.content_sha256, v.version) for k, v in self._code_blocks.items()}

    def put_visual_cartridge(self, cartridge: MultimodalKVImageCartridge) -> tuple[str, str]:
        if cartridge.header.model_weight_sha != self.model_weight_sha:
            raise MultimodalBlockJackError(
                "Refusing to store cartridge minted for a different model_weight_sha",
                fault_class="model_weight_sha_mismatch",
                tenant_id=self.guard.tenant_id,
                slab_id=cartridge.header.cartridge_id,
            )
        key = (cartridge.header.image_sha256, cartridge.header.model_weight_sha)
        self._visual_store[key] = cartridge.to_bytes()
        return key

    def has_visual(self, image_bytes: bytes) -> bool:
        key = (sha256_bytes(image_bytes), self.model_weight_sha)
        return key in self._visual_store

    def swap_and_page_in_visual(
        self,
        image_bytes: bytes,
        *,
        t_offset: int | None = None,
        k_biases: np.ndarray | None = None,
        v_biases: np.ndarray | None = None,
    ) -> PagedVisualKVResult:
        """Content-addressed lookup -> BlockJack MAC verify -> decoupled M-RoPE page-in (`0.00 ms` ViT)."""
        key = (sha256_bytes(image_bytes), self.model_weight_sha)
        blob = self._visual_store.get(key)
        if blob is None:
            self.visual_cache_misses += 1
            raise KeyError(f"Visual cartridge miss for image_sha256={key[0][:12]}")

        before_code = self.code_block_snapshot()
        try:
            cart = unpack_multimodal_cartridge(
                blob,
                guard=self.guard,
                expected_model_weight_sha=self.model_weight_sha,
            )
        except MultimodalBlockJackError:
            self.tamper_catches += 1
            raise

        self.visual_cache_hits += 1
        self.vision_encoder_skips += 1
        self.active_visual_key = key
        target_offset = self.total_code_tokens() if t_offset is None else int(t_offset)

        res = page_in_multimodal_cartridge(
            cart,
            t_offset=target_offset,
            guard=None,  # already verified above during unpack
            expected_model_weight_sha=self.model_weight_sha,
            k_biases=k_biases,
            v_biases=v_biases,
        )
        after_code = self.code_block_snapshot()
        if before_code != after_code:
            self.code_kv_invalidations_on_visual_swap += 1
        return res

    def inject_tampered_blob(self, image_bytes: bytes, mutated_blob: bytes) -> None:
        """Test helper: replace stored bytes with a bit-flipped/tampered blob."""
        key = (sha256_bytes(image_bytes), self.model_weight_sha)
        self._visual_store[key] = bytes(mutated_blob)
