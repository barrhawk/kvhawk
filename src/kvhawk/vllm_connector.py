"""KVHawk v0.8.4 vLLM v1 Offload Connector (`KVConnectorBase_V1` + `SupportsHMA`).

Implements Spec 1 for:
  - Amazon Ergo (`1.1T`: 48 `SWA-512` + 16 Global NoPE, HMA 2-group allocation)
  - GLM-5.3 (`MLA_DSA`) & DeepSeek-V3 / V2-Lite (`MLA_STD`)
  - Generic Hybrid GQA (`GQA_HYBRID`)

Key architectural guarantees:
  1. **Strict Zero-PyTorch Control Plane:** Importing this module imports ZERO
     `torch`, `triton`, `transformers`, `vllm`, or `sglang` at module level.
     All scheduler-side methods (`bind_kv_cache_manager`, `on_new_request`,
     `get_num_new_matched_tokens`, `update_state_after_alloc`,
     `build_connector_meta`, `request_finished_all_groups`) run purely in
     Python + NumPy.
  2. **HMA SWA-512 Exact Tail Filtering:** On 2-group (Global + SWA) or 3-group
     (+ Draft) allocations, Group 0 Global/MLA blocks are persisted in full,
     Group 1 SWA layers persist strictly the trailing `<= swa_win` (`512`) tokens
     (`0 B` wasted on expired SWA blocks), and Group 2 draft blocks are dropped.
  3. **BlockJack MAC Trail Authentication:** Every logical-to-physical block
     mapping is signed via `BlockJackMACTrail` (SipHash-2-4) + `BlockJackMACGuard`.
     Faulted mappings on `start_load_kv` are caught and reported via
     `get_block_ids_with_load_errors()` without corrupting GPU KV VRAM.
  4. **FlashOffloading `B_0..B_3` Rotating Staging Buffers:** Worker-side GPU
     path allocates 4 rotating staging buffers (`<= 8 MiB` each = `32 MiB` total,
     strictly `< 64 MiB` VRAM) with 64 MiB startup H2D bandwidth calibration and
     `O(1)` `wait_for_layer_load` no-op on SWA layers once the tail is resident.
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .connector_wire import (
    ArchEnum,
    BlockJackMACTrail,
    BlockJackTrailGuard,
    KVImageHeaderV084,
    QuantMode,
    TierFlags,
    read_kvimage_v084,
    write_kvimage_v084,
)
from .mla_kv_paging import MLA3BitCodec, MLAGeometry
from .range_stripe_transfer import CompletionOwnedTransferBank, PhysicalStripeStore
from .ravel_risk_gate import RavelDecision, RavelKVRiskGate, RouteMode

VLLM_CONNECTOR_SCHEMA = "kvhawk.vllm_connector_v1/v084"
DEFAULT_BLOCK_SIZE = 64
DEFAULT_SWA_WIN = 512
NUM_STAGING_BUFFERS = 4
DEFAULT_STAGING_SLOT_BYTES = 8 * 1024 * 1024  # 8 MiB x 4 = 32 MiB (< 64 MiB cap)
H2D_CALIBRATION_BYTES = 64 * 1024 * 1024  # 64 MiB startup H2D calibration

# HMA Group IDs
HMA_GROUP_GLOBAL = 0
HMA_GROUP_SWA = 1
HMA_GROUP_DRAFT = 2


# ---------------------------------------------------------------------------
# Graceful vLLM v1 Base-Class Binding (Zero-PyTorch / Zero-vLLM import)
# ---------------------------------------------------------------------------
# When imported inside a live vLLM v1 worker/scheduler process, `vllm` is
# already in `sys.modules` and `KVConnectorFactory` checks `issubclass(...,
# KVConnectorBase_V1)` and `SupportsHMA`. When imported standalone (e.g. under
# strict `ZERO_TORCH_OK` blockers), `_VLLM_BASE_MOD` is `None` and pure-Python
# shims are used with ZERO torch/vllm imports.
_VLLM_BASE_MOD = sys.modules.get("vllm.distributed.kv_transfer.kv_connector.v1.base")
if _VLLM_BASE_MOD is None and "vllm" in sys.modules:
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1 import base as _VLLM_BASE_MOD  # type: ignore[no-redef]
    except Exception:
        _VLLM_BASE_MOD = None
_USING_REAL_VLLM_BASE = bool(
    _VLLM_BASE_MOD is not None and hasattr(_VLLM_BASE_MOD, "KVConnectorBase_V1")
)

if _USING_REAL_VLLM_BASE:
    KVConnectorRole = _VLLM_BASE_MOD.KVConnectorRole
    KVConnectorMetadata = _VLLM_BASE_MOD.KVConnectorMetadata
    KVConnectorBase_V1 = _VLLM_BASE_MOD.KVConnectorBase_V1
    SupportsHMA = getattr(_VLLM_BASE_MOD, "SupportsHMA", object)
else:
    class KVConnectorRole(str, Enum):
        SCHEDULER = "scheduler"
        WORKER = "worker"

    @dataclass
    class KVConnectorMetadata:
        """Base connector metadata shim matching `vllm.distributed.kv_transfer.kv_connector.v1`."""

    class KVConnectorBase_V1:
        """Zero-PyTorch shim for vLLM v1 `KVConnectorBase_V1`."""

        def __init__(
            self,
            vllm_config: Any = None,
            role: KVConnectorRole = KVConnectorRole.SCHEDULER,
            kv_cache_config: Any = None,
        ) -> None:
            self._vllm_config = vllm_config
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._connector_metadata: KVConnectorMetadata | None = None

        def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
            self._connector_metadata = connector_metadata

        def clear_connector_metadata(self) -> None:
            self._connector_metadata = None

    class SupportsHMA:
        """Zero-PyTorch shim for vLLM v1 `SupportsHMA` (Hybrid Memory Allocator) mixin."""

        def supports_hma(self) -> bool:
            return True


# ---------------------------------------------------------------------------
# Connector Operation & Metadata Records
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BlockLoadOp:
    """Single authenticated block load operation from `.kvimage` -> GPU KV cache."""

    req_id: str
    hma_group_id: int
    logical_blk: int
    phys_blk: int
    seg_idx: int
    byte_offset: int
    byte_len: int
    quant_mode: int
    mac_trail: BlockJackMACTrail


@dataclass(frozen=True)
class BlockSaveOp:
    """Single authenticated block save operation from GPU KV cache -> `.kvimage`."""

    req_id: str
    hma_group_id: int
    logical_blk: int
    phys_blk: int
    token_start: int
    token_end: int
    quant_mode: int
    mac_trail: BlockJackMACTrail


@dataclass(frozen=True)
class PagedBlockLoadOp:
    """Single authenticated paged 3-bit block reload (Host RAM -> GPU paged KV pool)."""

    req_id: str
    logical_blk: int
    phys_blk: int
    block_hash: bytes
    mac_trail: BlockJackMACTrail


@dataclass(frozen=True)
class PagedBlockSaveOp:
    """Single authenticated paged 3-bit block offload (GPU paged KV pool -> Host RAM)."""

    req_id: str
    logical_blk: int
    phys_blk: int
    block_hash: bytes
    mac_trail: BlockJackMACTrail


@dataclass
class KVHawkConnectorMetadata(KVConnectorMetadata):
    """Per-step scheduler -> worker transfer plan."""

    loads: list[BlockLoadOp] = field(default_factory=list)
    saves: list[BlockSaveOp] = field(default_factory=list)
    paged_loads: list[PagedBlockLoadOp] = field(default_factory=list)
    paged_saves: list[PagedBlockSaveOp] = field(default_factory=list)
    preempted_req_ids: list[str] = field(default_factory=list)
    route_decisions: dict[str, RavelDecision] = field(default_factory=dict)
    req_image_paths: dict[str, str] = field(default_factory=dict)


@dataclass
class _TrackedRequest:
    req_id: str
    tenant_id: str
    arch_enum: int
    prompt_token_ids: tuple[int, ...]
    prompt_hash: str
    tail_query: str
    req_epoch: int
    matched_tokens: int = 0
    decision: RavelDecision | None = None
    group_blocks: dict[int, list[int]] = field(default_factory=dict)
    load_ops: list[BlockLoadOp] = field(default_factory=list)
    save_ops: list[BlockSaveOp] = field(default_factory=list)
    block_hashes: list[bytes] = field(default_factory=list)
    hbm_computed_blks: int = 0
    ext_matched_blks: int = 0
    computed_tokens_before_step: int = 0


# ---------------------------------------------------------------------------
# Compact 3-Bit Group-128 Codec (NumPy + Lazy-Torch GPU) for Ergo / GQA
# ---------------------------------------------------------------------------
# 3-bit Lloyd-Max optimal centroids for unit-variance Gaussian (8 levels)
_LM3_CENTROIDS = np.array(
    [-2.151945, -1.343909, -0.756005, -0.245094, 0.245094, 0.756005, 1.343909, 2.151945],
    dtype=np.float32,
)
_LM3_THRESHOLDS = 0.5 * (_LM3_CENTROIDS[:-1] + _LM3_CENTROIDS[1:])
_WHT_CACHE_NP: dict[int, np.ndarray] = {}


def compute_prefix_block_hashes(token_ids: Sequence[int], block_size: int) -> list[bytes]:
    """Compute cumulative 16-byte BLAKE2b prefix hashes for every full block of `token_ids`.

    Any mutation at block `k` deterministically changes hashes for blocks `k, k+1, ...`
    while preserving unchanged prefix blocks `0 .. k-1` (zero stale leaks).
    """
    n_full = len(token_ids) // int(block_size)
    if n_full <= 0:
        return []
    arr = np.asarray(token_ids[: n_full * int(block_size)], dtype=np.int32).reshape(n_full, int(block_size))
    prev = b"\x00" * 16
    hashes: list[bytes] = []
    for i in range(n_full):
        h = hashlib.blake2b(prev, digest_size=16)
        h.update(arr[i].tobytes())
        prev = h.digest()
        hashes.append(prev)
    return hashes


def wht_hadamard_matrix_np(dim: int) -> np.ndarray:
    """Return normalized symmetric orthogonal Walsh-Hadamard matrix `H` (`H @ H = I`) for power-of-2 `dim`."""
    cached = _WHT_CACHE_NP.get(dim)
    if cached is not None:
        return cached
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"WHT dimension must be a power of 2, got {dim}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    h *= np.float32(1.0 / math.sqrt(float(dim)))
    _WHT_CACHE_NP[dim] = h
    return h


def quantize_paged_kv_3bit_wht_np(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize `[..., d]` float array (`d` power-of-2, `d % 8 == 0`) via WHT + 3-bit Lloyd-Max + FP16 RMS.

    Returns `(packed_u8 [..., d*3//8], rms_f16 [..., 1])`.
    Exact wire width for `d=128`: `48 + 2 = 50 B/vec` (`5.12x` compression vs BF16 `256 B/vec`).
    """
    x = np.asarray(tensor, dtype=np.float32)
    orig_prefix = x.shape[:-1]
    d = x.shape[-1]
    flat = x.reshape(-1, d)
    if (d & (d - 1)) == 0:
        flat = flat @ wht_hadamard_matrix_np(d)
    rms = np.sqrt(np.mean(flat * flat, axis=-1, keepdims=True) + 1e-12).astype(np.float16)
    inv_rms = 1.0 / np.maximum(rms.astype(np.float32), 1e-6)
    idx = np.searchsorted(_LM3_THRESHOLDS, flat * inv_rms).astype(np.uint8)
    packed_bytes = pack_3bit_indices_np(idx)
    packed = np.frombuffer(packed_bytes, dtype=np.uint8).reshape(*orig_prefix, (d // 8) * 3).copy()
    return packed, rms.reshape(*orig_prefix, 1)


def dequantize_paged_kv_3bit_wht_np(packed: np.ndarray, rms: np.ndarray, head_dim: int) -> np.ndarray:
    """Dequantize `(packed_u8 [..., d*3//8], rms_f16 [..., 1])` via inverse WHT back to float32 `[..., d]`."""
    orig_prefix = packed.shape[:-1]
    n_vecs = 1
    for s in orig_prefix:
        n_vecs *= s
    idx = unpack_3bit_indices_np(np.ascontiguousarray(packed).tobytes(), (n_vecs, head_dim))
    vals = _LM3_CENTROIDS[idx] * rms.reshape(n_vecs, 1).astype(np.float32)
    if (head_dim & (head_dim - 1)) == 0:
        vals = vals @ wht_hadamard_matrix_np(head_dim)
    return vals.reshape(*orig_prefix, head_dim)


def pack_3bit_indices_np(indices: np.ndarray) -> bytes:
    """Pack uint8 3-bit indices (last dim divisible by 8) into exact 3/8 bytes per element."""
    q = np.asarray(indices, dtype=np.uint8)
    orig = q.shape
    if orig[-1] % 8 != 0:
        raise ValueError(f"Last dim must be divisible by 8, got {orig[-1]}")
    g = q.reshape(-1, 8).astype(np.uint32)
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
    out = np.empty((packed24.shape[0], 3), dtype=np.uint8)
    out[:, 0] = (packed24 & 0xFF).astype(np.uint8)
    out[:, 1] = ((packed24 >> 8) & 0xFF).astype(np.uint8)
    out[:, 2] = ((packed24 >> 16) & 0xFF).astype(np.uint8)
    return out.tobytes()


def unpack_3bit_indices_np(buf: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Unpack exact 3-bit packed bytes back into uint8 indices of `shape`."""
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 3).astype(np.uint32)
    packed24 = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
    g = np.empty((packed24.shape[0], 8), dtype=np.uint8)
    for k in range(8):
        g[:, k] = ((packed24 >> (3 * k)) & 0x7).astype(np.uint8)
    return g.reshape(shape)


def quantize_kv_3bit_g128_np(tensor: np.ndarray) -> bytes:
    """Quantize `[..., d_h]` float array (`d_h % 8 == 0`) to 3-bit Lloyd-Max + FP16 RMS scale.

    Exact wire size per vector of `d_h=128`: `128 * 3 / 8 + 2 = 50` bytes (`800 B/layer/tok`
    for 8 KV heads x K+V, `400 B/layer/tok` for 4 KV heads x K+V).
    """
    x = np.asarray(tensor, dtype=np.float32)
    d = x.shape[-1]
    flat = x.reshape(-1, d)
    rms = np.sqrt(np.mean(flat * flat, axis=-1, keepdims=True) + 1e-12).astype(np.float16)
    inv_rms = 1.0 / np.maximum(rms.astype(np.float32), 1e-6)
    normed = flat * inv_rms
    idx = np.searchsorted(_LM3_THRESHOLDS, normed).astype(np.uint8)
    return pack_3bit_indices_np(idx) + rms.tobytes()


def dequantize_kv_3bit_g128_np(buf: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize 3-bit Lloyd-Max + FP16 RMS scale buffer back to float32 `shape`."""
    d = shape[-1]
    n_vecs = 1
    for s in shape[:-1]:
        n_vecs *= s
    idx_bytes = n_vecs * (d // 8) * 3
    idx = unpack_3bit_indices_np(buf[:idx_bytes], (n_vecs, d))
    rms = np.frombuffer(buf[idx_bytes : idx_bytes + n_vecs * 2], dtype=np.float16).astype(np.float32)
    vals = _LM3_CENTROIDS[idx] * rms[:, None]
    return vals.reshape(shape)


def quantize_mla_layer_v084_np(
    c_kv: np.ndarray,
    k_pe: np.ndarray,
    *,
    quant_mode: int,
    seed: int = 20260501,
) -> bytes:
    """Serialize one MLA layer `(c_kv [T, 512], k_pe [T, 64])` at exact Spec 1 byte widths.

    - `QuantMode.MLA_3B_FULL`: exact `220 B/layer/tok` (`194 B c_KV` + `26 B k_pe`).
    - `QuantMode.MLA_3B_FP16KPE`: exact `324 B/layer/tok` (`194 B c_KV` + `128 B FP16 k_pe` + `2 B FP16 L2 norm/align`).
    - `QuantMode.BF16_FALLBACK`: lossless FP16/BF16 `(512 + 64) * 2 = 1,152 B/layer/tok`.
    """
    c = np.asarray(c_kv, dtype=np.float32)
    k = np.asarray(k_pe, dtype=np.float32)
    t = c.shape[0]
    rank = c.shape[1]
    rope_d = k.shape[1]

    if quant_mode == QuantMode.BF16_FALLBACK:
        return c.astype(np.float16).tobytes() + k.astype(np.float16).tobytes()

    k_pe_mode = "3bit" if quant_mode == QuantMode.MLA_3B_FULL else "fp16"
    geom = MLAGeometry(
        model_id="mla_v084",
        num_layers=1,
        num_attention_heads=16,
        kv_lora_rank=rank,
        qk_nope_head_dim=128,
        qk_rope_head_dim=rope_d,
        v_head_dim=128,
        k_pe_mode=k_pe_mode,
    )
    codec = MLA3BitCodec.from_geometry(geom, base_seed=seed)
    c_idx, c_norm = codec.encode_c_kv_np(c, layer_idx=0)
    c_bytes = c_idx.tobytes() + c_norm.astype(np.float16).tobytes()  # exact 194 B/tok

    if quant_mode == QuantMode.MLA_3B_FULL:
        k_idx, k_norm = codec.encode_k_pe_np(k, layer_idx=0)
        k_bytes = k_idx.tobytes() + k_norm.astype(np.float16).tobytes()  # exact 26 B/tok -> total 220 B/tok
        return c_bytes + k_bytes

    # QuantMode.MLA_3B_FP16KPE: 194 B c_KV + 128 B FP16 k_pe + 2 B FP16 L2 norm (4-byte aligned) = 324 B/tok
    k_fp16 = k.astype(np.float16)
    k_l2 = np.linalg.norm(k, axis=-1).astype(np.float16)
    return c_bytes + k_fp16.tobytes() + k_l2.tobytes()


def dequantize_mla_layer_v084_np(
    buf: bytes | memoryview,
    *,
    num_tokens: int,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    quant_mode: int,
    seed: int = 20260501,
) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize one MLA layer back to float32 `(c_kv [T, rank], k_pe [T, rope_d])`."""
    t = int(num_tokens)
    rank = int(kv_lora_rank)
    rope_d = int(qk_rope_head_dim)

    if quant_mode == QuantMode.BF16_FALLBACK:
        c_len = t * rank * 2
        c = np.frombuffer(buf[:c_len], dtype=np.float16).reshape(t, rank).astype(np.float32)
        k = np.frombuffer(buf[c_len : c_len + t * rope_d * 2], dtype=np.float16).reshape(t, rope_d).astype(np.float32)
        return c, k

    k_pe_mode = "3bit" if quant_mode == QuantMode.MLA_3B_FULL else "fp16"
    geom = MLAGeometry(
        model_id="mla_v084",
        num_layers=1,
        num_attention_heads=16,
        kv_lora_rank=rank,
        qk_nope_head_dim=128,
        qk_rope_head_dim=rope_d,
        v_head_dim=128,
        k_pe_mode=k_pe_mode,
    )
    codec = MLA3BitCodec.from_geometry(geom, base_seed=seed)

    c_packed_w = (rank // 8) * 3
    c_idx_bytes = t * c_packed_w
    c_norm_bytes = t * 2
    c_idx = np.frombuffer(buf[:c_idx_bytes], dtype=np.uint8).reshape(t, c_packed_w)
    c_norm = np.frombuffer(buf[c_idx_bytes : c_idx_bytes + c_norm_bytes], dtype=np.float16)
    c_kv = codec.decode_c_kv_np(c_idx, c_norm, layer_idx=0)
    off = c_idx_bytes + c_norm_bytes

    if quant_mode == QuantMode.MLA_3B_FULL:
        k_packed_w = (rope_d // 8) * 3
        k_idx_bytes = t * k_packed_w
        k_idx = np.frombuffer(buf[off : off + k_idx_bytes], dtype=np.uint8).reshape(t, k_packed_w)
        k_norm = np.frombuffer(buf[off + k_idx_bytes : off + k_idx_bytes + t * 2], dtype=np.float16)
        k_pe = codec.decode_k_pe_np(k_idx, k_norm, layer_idx=0)
        return c_kv, k_pe

    k_fp16_bytes = t * rope_d * 2
    k_pe = np.frombuffer(buf[off : off + k_fp16_bytes], dtype=np.float16).reshape(t, rope_d).astype(np.float32)
    return c_kv, k_pe


# ---------------------------------------------------------------------------
# KVHawkVLLMConnectorV1
# ---------------------------------------------------------------------------
class KVHawkVLLMConnectorV1(KVConnectorBase_V1, SupportsHMA):
    """vLLM v1 `KVConnectorBase_V1` + `SupportsHMA` connector for Ergo & MLA."""

    def __init__(
        self,
        vllm_config: Any = None,
        role: KVConnectorRole = KVConnectorRole.SCHEDULER,
        kv_cache_config: Any = None,
        *,
        store_dir: str | Path | None = None,
        block_size: int = DEFAULT_BLOCK_SIZE,
        swa_win: int = DEFAULT_SWA_WIN,
        arch_enum: int = ArchEnum.ERGO_HYBRID,
        n_global_layers: int = 16,
        n_swa_layers: int = 48,
        siphash_key: bytes | None = None,
        risk_gate: RavelKVRiskGate | None = None,
        staging_slot_bytes: int = DEFAULT_STAGING_SLOT_BYTES,
    ) -> None:
        if _USING_REAL_VLLM_BASE:
            super().__init__(vllm_config, role, kv_cache_config)
        else:
            super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)

        # Pull optional overrides from vLLM KVTransferConfig.kv_connector_extra_config
        extra_cfg: dict[str, Any] = {}
        kv_tc = getattr(vllm_config, "kv_transfer_config", None) if vllm_config is not None else None
        if kv_tc is not None:
            raw_extra = getattr(kv_tc, "kv_connector_extra_config", None)
            if isinstance(raw_extra, Mapping):
                extra_cfg = dict(raw_extra)

        if store_dir is None and "store_dir" in extra_cfg:
            store_dir = extra_cfg["store_dir"]
        # Live vLLM cache_config.block_size is ground truth for the GPU KV pool;
        # only fall back to extra_cfg["block_size"] when vllm_config is absent.
        vllm_bs = None
        if vllm_config is not None and getattr(vllm_config, "cache_config", None) is not None:
            vllm_bs = getattr(vllm_config.cache_config, "block_size", None)
        if vllm_bs is not None:
            block_size = int(vllm_bs)
        elif "block_size" in extra_cfg:
            block_size = int(extra_cfg["block_size"])
        if "arch_enum" in extra_cfg:
            arch_enum = int(extra_cfg["arch_enum"])
        if "n_global_layers" in extra_cfg:
            n_global_layers = int(extra_cfg["n_global_layers"])
        if "n_swa_layers" in extra_cfg:
            n_swa_layers = int(extra_cfg["n_swa_layers"])
        if siphash_key is None:
            if "siphash_key_hex" in extra_cfg and extra_cfg["siphash_key_hex"]:
                siphash_key = bytes.fromhex(str(extra_cfg["siphash_key_hex"]))
            elif kv_tc is not None:
                # Derive shared 16-byte SipHash-2-4 key from vLLM engine_id so
                # Scheduler and Worker connector instances authenticate identically.
                eng_id = str(getattr(kv_tc, "engine_id", "kvhawk-vllm-v1"))
                siphash_key = hashlib.sha256(f"kvhawk-blockjack-v1:{eng_id}".encode("utf-8")).digest()[:16]

        self.store_dir = Path(store_dir) if store_dir is not None else Path("/tmp/kvhawk_v084_store")
        self.block_size = int(block_size)
        self.swa_win = int(swa_win)
        self.arch_enum = int(arch_enum)
        self.n_global_layers = int(n_global_layers)
        self.n_swa_layers = int(n_swa_layers)
        self.paged_offload_enabled = bool(extra_cfg.get("enable_paged_offload", True))
        self.keep_sink_block_bf16 = bool(
            extra_cfg.get("keep_sink_block_bf16", vllm_config is not None or _USING_REAL_VLLM_BASE)
        )

        self.trail_guard = BlockJackTrailGuard(siphash_key=siphash_key)
        self.risk_gate = risk_gate if risk_gate is not None else RavelKVRiskGate()
        self.staging_slot_bytes = int(staging_slot_bytes)

        # Scheduler-side Zero-PyTorch state
        self._kv_cache_manager: Any = None
        self._epoch_counter: int = 0
        self._requests: dict[str, _TrackedRequest] = {}
        self._prefix_index: dict[str, dict[str, Any]] = {}
        self._host_block_index: set[bytes] = set()
        self._preempted_req_ids: list[str] = []
        self._pending_loads: list[BlockLoadOp] = []
        self._pending_saves: list[BlockSaveOp] = []
        self._pending_paged_loads: list[PagedBlockLoadOp] = []
        self._pending_paged_saves: list[PagedBlockSaveOp] = []
        self._finished_sending: set[str] = set()
        self._finished_recving: set[str] = set()

        # Worker-side state (lazy-Torch)
        self._kv_caches: dict[str, Any] = {}
        self._swa_layer_names: set[str] = set()
        self._swa_tail_resident: bool = False
        self._staging_buffers: list[Any] = []
        self._staging_events: dict[str, Any] = {}
        self._layer_ready_events: dict[int | str, Any] = {}
        self._reusable_layer_events: dict[str, Any] = {}
        self._range_transfer_bank: CompletionOwnedTransferBank | None = None
        self._range_stripe_store: PhysicalStripeStore | None = None
        self._cuda_stream: Any = None
        self.staging_vram_bytes: int = 0
        self.h2d_bandwidth_gbps: float = 0.0
        self._block_ids_with_load_errors: set[int] = set()
        self._save_buffers: dict[str, list[tuple[int, int, int, int, bytes]]] = {}
        self._save_trails: dict[str, list[BlockJackMACTrail]] = {}
        self._save_meta: dict[str, dict[str, Any]] = {}

        # Worker-side Paged 3-Bit Host-RAM Pool (lazy-Torch pinned CPU or NumPy)
        self._host_pool_cap: int = int(extra_cfg.get("max_host_blocks", 4096))
        self._host_sink_pool_cap: int = int(extra_cfg.get("max_host_sink_blocks", 64))
        self._host_hash_to_slot: dict[bytes, int] = {}
        self._host_next_slot: int = 0
        self._host_packed: dict[str, Any] = {}
        self._host_rms: dict[str, Any] = {}
        self._host_mu: dict[str, Any] = {}
        self._host_bf16_sinks: dict[str, dict[bytes, Any]] = {}
        self._host_sink_pool: dict[str, dict[str, Any]] = {}
        self._host_layer_meta: dict[str, dict[str, Any]] = {}
        self._gpu_codec_cache: dict[tuple[Any, int, Any], dict[str, Any]] = {}
        # Pre-allocated reusable device & pinned host scratch slabs (zero per-layer alloc churn)
        self._dev_scratch_slabs: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._dev_sink_scratch: dict[tuple[Any, ...], Any] = {}
        self._host_gather_ring: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._host_d2h_staging: dict[str, dict[str, Any]] = {}
        self._deferred_d2h_scatters: list[tuple[str, list[int], int]] = []
        self._save_events: list[Any] = []
        self._reusable_save_events: dict[str, Any] = {}
        self._saved_layers_this_step: set[str] = set()
        self._verified_save_meta_id: int | None = None
        self._verified_save_plan: tuple[list[int], list[int], list[tuple[int, bytes]]] | None = None
        self._telemetry_disk_writes: int = 0
        self._hotpath_alloc_stats: dict[str, int] = {
            "dev_scratch_allocs": 0,
            "dev_scratch_reuses": 0,
            "sink_pool_allocs": 0,
            "sink_pool_reuses": 0,
            "host_gather_allocs": 0,
            "host_gather_reuses": 0,
            "d2h_staging_allocs": 0,
            "d2h_staging_reuses": 0,
        }
        self._telemetry: dict[str, Any] = {
            "total_blocks_saved": 0,
            "unique_blocks_stored": 0,
            "total_blocks_reloaded": 0,
            "num_save_steps": 0,
            "num_load_steps": 0,
            "blockjack_verified_loads": 0,
            "blockjack_faulted_loads": 0,
            "blockjack_verified_saves": 0,
            "blockjack_faulted_saves": 0,
            "host_3bit_bytes_per_block_all_layers": 0,
            "bf16_equiv_bytes_per_block_all_layers": 0,
            "host_3bit_total_bytes": 0,
            "bf16_equiv_total_bytes": 0,
            "compression_ratio": 0.0,
            "save_ms_history": [],
            "load_ms_history": [],
            "num_layers": 0,
            "block_size": self.block_size,
        }

    # ------------------------------------------------------------------
    # Capability Flags (`SupportsHMA` + vLLM v1 contract)
    # ------------------------------------------------------------------
    def supports_hma(self) -> bool:
        return True

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: Any = None) -> Any:
        if "vllm" in sys.modules:
            from vllm.config.kv_transfer import KVCacheAccess

            return KVCacheAccess.IN_PROCESS
        return None

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: Any = None) -> bool:
        return True

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: Any = None) -> str | None:
        return None if "vllm" in sys.modules else "HND"

    def has_connector_metadata(self) -> bool:
        return self._connector_metadata is not None

    def get_finished_count(self) -> int | None:
        return None

    def shutdown(self) -> None:
        self._flush_telemetry()
        return None

    def finish_forward(self, *args: Any, **kwargs: Any) -> None:
        return None

    def bind_gpu_block_pool(self, *args: Any, **kwargs: Any) -> None:
        return None

    def update_connector_output(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set_xfer_handshake_metadata(self, *args: Any, **kwargs: Any) -> None:
        return None

    def get_handshake_metadata(self) -> Any:
        return None

    def get_kv_connector_stats(self) -> Any:
        return None

    def take_events(self) -> list[Any]:
        return []

    def has_pending_block_frees(self) -> bool:
        return False

    def has_pending_push_work(self) -> bool:
        return False

    def reset_cache(self) -> bool:
        return True

    @property
    def role(self) -> Any:
        return self._role

    def get_mem_pool_context(self) -> Any:
        return None

    def build_connector_worker_meta(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def build_kv_connector_stats(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def build_prom_metrics(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def get_external_cache_hit_sources(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}

    def get_kv_connector_kv_cache_events(self, *args: Any, **kwargs: Any) -> list[Any]:
        return []

    def get_loaded_kv_cache_group_ids(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def get_transfer_results(
        self,
        finished_req_ids: set[str] | Sequence[str] = (),
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        from types import SimpleNamespace

        done_send, done_recv = self.get_finished(finished_req_ids)
        bad_blocks = self.get_block_ids_with_load_errors()
        return SimpleNamespace(
            finished_sending=done_send or None,
            finished_recving=done_recv or None,
            failed_sending=None,
            failed_recving=None,
            invalid_block_ids=bad_blocks or None,
            kv_connector_stats=None,
        )

    def may_load_async(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def register_finished_partial_tail(self, *args: Any, **kwargs: Any) -> None:
        return None

    def requires_kv_delivery(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def reset_capture_state(self, *args: Any, **kwargs: Any) -> None:
        return None

    def restore_kv_caches(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set_host_xfer_buffer_ops(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set_xfer_handshake_metadata_pp_aware(self, *args: Any, **kwargs: Any) -> None:
        return None

    def supports_divergent_local_hybrid_hits(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def supports_lookahead_block_hashes(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def supports_sleep_mode(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def unregister_kv_caches(self, *args: Any, **kwargs: Any) -> None:
        return None

    # ------------------------------------------------------------------
    # Scheduler-Side Control Plane (STRICTLY ZERO-PYTORCH)
    # ------------------------------------------------------------------
    def bind_kv_cache_manager(self, kv_cache_manager: Any) -> None:
        """Bind vLLM v1 `KVCacheManager` (or duck-typed scheduler allocator)."""
        self._kv_cache_manager = kv_cache_manager

    @staticmethod
    def _hash_tokens(token_ids: Sequence[int]) -> str:
        h = hashlib.sha256()
        if token_ids:
            h.update(np.asarray(token_ids, dtype=np.int32).tobytes())
        return h.hexdigest()

    def register_stored_prefix(
        self,
        prompt_token_ids: Sequence[int],
        *,
        image_path: str | Path,
        total_tokens: int,
        swa_tail_tokens: int = DEFAULT_SWA_WIN,
    ) -> str:
        """Register an existing `.kvimage` v0.8.4 file in the scheduler's prefix index."""
        ph = self._hash_tokens(prompt_token_ids)
        self._prefix_index[ph] = {
            "image_path": str(image_path),
            "total_tokens": int(total_tokens),
            "swa_tail_tokens": int(min(total_tokens, swa_tail_tokens)),
        }
        return ph

    def on_new_request(
        self,
        request_id: Any,
        prompt_token_ids: Sequence[int] | None = None,
        *,
        prompt_text: str = "",
        tenant_id: str = "default",
        arch_enum: int | None = None,
    ) -> str:
        """Register a newly arrived request on the scheduler side (Zero-PyTorch)."""
        if not isinstance(request_id, str):
            req_obj = request_id
            req_id_str = str(getattr(req_obj, "request_id", req_obj))
            if prompt_token_ids is None:
                prompt_token_ids = getattr(req_obj, "prompt_token_ids", ()) or ()
            if not prompt_text:
                prompt_text = str(getattr(req_obj, "prompt", "") or "")
        else:
            req_id_str = request_id
            if prompt_token_ids is None:
                prompt_token_ids = ()

        self._epoch_counter += 1
        toks = tuple(int(t) for t in prompt_token_ids)
        ph = self._hash_tokens(toks)
        blk_hashes = compute_prefix_block_hashes(toks, self.block_size) if (self.paged_offload_enabled and toks) else []
        self._requests[req_id_str] = _TrackedRequest(
            req_id=req_id_str,
            tenant_id=str(tenant_id),
            arch_enum=self.arch_enum if arch_enum is None else int(arch_enum),
            prompt_token_ids=toks,
            prompt_hash=ph,
            tail_query=prompt_text[-512:] if prompt_text else "",
            req_epoch=self._epoch_counter,
            block_hashes=blk_hashes,
        )
        return ph

    def get_num_new_matched_tokens(
        self,
        request: Any,
        num_computed_tokens: int,
        *,
        historical_fcd: float = 0.05,
    ) -> tuple[int, bool]:
        """Query external `.kvimage` or paged 3-bit host-RAM hit length and run `RavelKVRiskGate`."""
        req_id = request if isinstance(request, str) else getattr(request, "request_id", str(request))
        tracked = self._requests.get(req_id)
        if tracked is None:
            toks = getattr(request, "prompt_token_ids", ())
            text = getattr(request, "prompt", "")
            self.on_new_request(req_id, toks, prompt_text=text)
            tracked = self._requests[req_id]

        total_tok = len(tracked.prompt_token_ids)
        hit = self._prefix_index.get(tracked.prompt_hash)
        load_async = False
        tracked.hbm_computed_blks = int(num_computed_tokens) // self.block_size
        tracked.ext_matched_blks = 0

        if hit is not None:
            matched = max(0, min(int(hit["total_tokens"]), total_tok) - int(num_computed_tokens))
            swa_tail = int(hit.get("swa_tail_tokens", min(total_tok, self.swa_win)))
            load_async = bool(matched > 0)
        elif self.paged_offload_enabled and tracked.block_hashes and self._host_block_index:
            # Contiguous prefix match in persistent 3-bit host-RAM block index.
            # Leave at least 1 uncomputed prompt token so vLLM runs final-token prefill logits.
            start_blk = tracked.hbm_computed_blks
            max_total_blks = max(0, (total_tok - 1) // self.block_size)
            max_total_blks = min(max_total_blks, len(tracked.block_hashes))
            hit_blks = 0
            for blk_idx in range(start_blk, max_total_blks):
                if tracked.block_hashes[blk_idx] in self._host_block_index:
                    hit_blks += 1
                else:
                    break
            tracked.ext_matched_blks = hit_blks
            matched = hit_blks * self.block_size
            swa_tail = min(total_tok, self.swa_win)
            # Layer-pipelined synchronous load during the scheduled step's forward pass
            # (`start_load_kv` + `wait_for_layer_load`) avoids an extra async scheduling bubble.
            load_async = False
        else:
            matched = 0
            swa_tail = min(total_tok, self.swa_win)

        decision = self.risk_gate.route(
            prompt_tokens=max(total_tok, 1),
            matched_tokens=matched + int(num_computed_tokens),
            tail_query=tracked.tail_query,
            arch_enum=tracked.arch_enum,
            historical_fcd=historical_fcd,
            swa_tail_tokens=swa_tail,
            swa_win=self.swa_win,
        )
        tracked.matched_tokens = matched
        tracked.decision = decision
        return matched, load_async

    def _tail_swa_block_count(self, total_tokens: int) -> int:
        if self.swa_win <= 0 or total_tokens <= 0:
            return 0
        eff = min(int(total_tokens), self.swa_win)
        return int(math.ceil(eff / float(self.block_size)))

    @staticmethod
    def _normalize_group_blocks(blocks: Any) -> dict[int, list[int]]:
        """Normalize HMA block allocation into `{group_id: [phys_blk, ...]}`."""
        if isinstance(blocks, Mapping):
            return {int(g): [int(b) for b in seq] for g, seq in blocks.items()}
        if hasattr(blocks, "get_block_ids"):
            raw = blocks.get_block_ids()
            return {int(g): [int(b) for b in seq] for g, seq in enumerate(raw)}
        if isinstance(blocks, (list, tuple)) and blocks and isinstance(blocks[0], (list, tuple)):
            return {int(g): [int(b) for b in seq] for g, seq in enumerate(blocks)}
        return {HMA_GROUP_GLOBAL: [int(b) for b in blocks]}

    def update_state_after_alloc(
        self,
        request: Any,
        blocks: Any,
        num_external_tokens: int,
    ) -> list[BlockLoadOp]:
        """Record HMA Group 0 (Global/MLA) + trailing `<= 512`-tok Group 1 (SWA) blocks & sign MACs."""
        req_id = request if isinstance(request, str) else getattr(request, "request_id", str(request))
        tracked = self._requests.get(req_id)
        if tracked is None:
            toks = getattr(request, "prompt_token_ids", ())
            text = getattr(request, "prompt", "")
            self.on_new_request(req_id, toks, prompt_text=text)
            tracked = self._requests[req_id]
        grp_map = self._normalize_group_blocks(blocks)
        tracked.group_blocks = grp_map

        quant_mode = (
            int(tracked.decision.quant_mode)
            if tracked.decision is not None
            else int(QuantMode.THREE_BIT_G128)
        )
        ops: list[BlockLoadOp] = []
        g0 = grp_map.get(HMA_GROUP_GLOBAL, [])

        if num_external_tokens > 0 and self.paged_offload_enabled and tracked.ext_matched_blks > 0:
            # Paged 3-bit host-RAM reload: map matched logical blocks -> freshly allocated GPU phys_blks
            start_blk = tracked.hbm_computed_blks
            end_blk = min(
                len(g0),
                len(tracked.block_hashes),
                start_blk + tracked.ext_matched_blks,
            )
            for lblk in range(start_blk, end_blk):
                pblk = g0[lblk]
                trail = self.trail_guard.sign_entry(
                    tenant_id=tracked.tenant_id,
                    req_epoch=tracked.req_epoch,
                    hma_group_id=HMA_GROUP_GLOBAL,
                    logical_blk=lblk,
                    phys_blk=pblk,
                    flags=int(TierFlags.GLOBAL),
                )
                self._pending_paged_loads.append(
                    PagedBlockLoadOp(
                        req_id=req_id,
                        logical_blk=lblk,
                        phys_blk=pblk,
                        block_hash=tracked.block_hashes[lblk],
                        mac_trail=trail,
                    )
                )
            tracked.computed_tokens_before_step = end_blk * self.block_size
        else:
            tracked.computed_tokens_before_step = tracked.hbm_computed_blks * self.block_size

        if num_external_tokens > 0:
            # Group 0: Global / MLA blocks (full prefix) — legacy `.kvimage` compatibility
            n_g0_ext = min(len(g0), int(math.ceil(num_external_tokens / float(self.block_size))))
            for lblk in range(n_g0_ext):
                pblk = g0[lblk]
                trail = self.trail_guard.sign_entry(
                    tenant_id=tracked.tenant_id,
                    req_epoch=tracked.req_epoch,
                    hma_group_id=HMA_GROUP_GLOBAL,
                    logical_blk=lblk,
                    phys_blk=pblk,
                    flags=int(TierFlags.GLOBAL),
                )
                ops.append(
                    BlockLoadOp(
                        req_id=req_id,
                        hma_group_id=HMA_GROUP_GLOBAL,
                        logical_blk=lblk,
                        phys_blk=pblk,
                        seg_idx=0,
                        byte_offset=0,
                        byte_len=0,
                        quant_mode=quant_mode,
                        mac_trail=trail,
                    )
                )

            # Group 1: SWA blocks — strictly trailing `<= swa_win` (512 tok) tail
            g1 = grp_map.get(HMA_GROUP_SWA, [])
            if g1:
                n_tail = min(len(g1), self._tail_swa_block_count(num_external_tokens))
                start_idx = len(g1) - n_tail
                for lblk in range(start_idx, len(g1)):
                    pblk = g1[lblk]
                    trail = self.trail_guard.sign_entry(
                        tenant_id=tracked.tenant_id,
                        req_epoch=tracked.req_epoch,
                        hma_group_id=HMA_GROUP_SWA,
                        logical_blk=lblk,
                        phys_blk=pblk,
                        flags=int(TierFlags.LOCAL),
                    )
                    ops.append(
                        BlockLoadOp(
                            req_id=req_id,
                            hma_group_id=HMA_GROUP_SWA,
                            logical_blk=lblk,
                            phys_blk=pblk,
                            seg_idx=0,
                            byte_offset=0,
                            byte_len=0,
                            quant_mode=quant_mode,
                            mac_trail=trail,
                        )
                    )

        tracked.load_ops = ops
        if not (self.paged_offload_enabled and tracked.ext_matched_blks > 0):
            self._pending_loads.extend(ops)
        return ops

    def request_finished_all_groups(
        self,
        request: Any,
        block_ids_by_group: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
        *,
        total_tokens: int | None = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Persist Group 0 (Global/MLA) + trailing `<= 512`-tok Group 1 (SWA tail); drop expired SWA & Group 2 draft."""
        req_id = request if isinstance(request, str) else getattr(request, "request_id", str(request))
        if _USING_REAL_VLLM_BASE and self.paged_offload_enabled:
            # All full prompt blocks were already offloaded during prefill (`save_kv_layer` / `wait_for_save`).
            # Return `delay_free=False` so vLLM frees GPU HBM blocks immediately.
            self._requests.pop(req_id, None)
            return False, None
        tracked = self._requests.get(req_id)
        if tracked is None:
            self.on_new_request(req_id, ())
            tracked = self._requests[req_id]

        grp_map = self._normalize_group_blocks(block_ids_by_group)
        g0 = grp_map.get(HMA_GROUP_GLOBAL, [])
        g1 = grp_map.get(HMA_GROUP_SWA, [])
        g2_draft = grp_map.get(HMA_GROUP_DRAFT, [])

        n_tokens = (
            int(total_tokens)
            if total_tokens is not None
            else (len(tracked.prompt_token_ids) or len(g0) * self.block_size)
        )
        quant_mode = (
            int(tracked.decision.quant_mode)
            if tracked.decision is not None
            else int(QuantMode.THREE_BIT_G128)
        )

        save_ops: list[BlockSaveOp] = []
        # Group 0: ALL global / MLA blocks
        for lblk, pblk in enumerate(g0):
            tok_s = lblk * self.block_size
            tok_e = min(n_tokens, tok_s + self.block_size)
            trail = self.trail_guard.sign_entry(
                tenant_id=tracked.tenant_id,
                req_epoch=tracked.req_epoch,
                hma_group_id=HMA_GROUP_GLOBAL,
                logical_blk=lblk,
                phys_blk=pblk,
                flags=int(TierFlags.GLOBAL),
            )
            save_ops.append(
                BlockSaveOp(
                    req_id=req_id,
                    hma_group_id=HMA_GROUP_GLOBAL,
                    logical_blk=lblk,
                    phys_blk=pblk,
                    token_start=tok_s,
                    token_end=tok_e,
                    quant_mode=quant_mode,
                    mac_trail=trail,
                )
            )

        # Group 1: STRICTLY trailing `<= swa_win` (512 tok) SWA blocks; 0 B wasted on expired blocks
        n_tail_swa = min(len(g1), self._tail_swa_block_count(n_tokens))
        expired_swa = max(0, len(g1) - n_tail_swa)
        swa_start_blk = len(g1) - n_tail_swa
        for lblk in range(swa_start_blk, len(g1)):
            pblk = g1[lblk]
            tok_s = lblk * self.block_size
            tok_e = min(n_tokens, tok_s + self.block_size)
            trail = self.trail_guard.sign_entry(
                tenant_id=tracked.tenant_id,
                req_epoch=tracked.req_epoch,
                hma_group_id=HMA_GROUP_SWA,
                logical_blk=lblk,
                phys_blk=pblk,
                flags=int(TierFlags.LOCAL),
            )
            save_ops.append(
                BlockSaveOp(
                    req_id=req_id,
                    hma_group_id=HMA_GROUP_SWA,
                    logical_blk=lblk,
                    phys_blk=pblk,
                    token_start=tok_s,
                    token_end=tok_e,
                    quant_mode=quant_mode,
                    mac_trail=trail,
                )
            )

        # Group 2 draft blocks are explicitly dropped (0 BlockSaveOps emitted)
        tracked.save_ops = save_ops
        self._pending_saves.extend(save_ops)

        stats = {
            "req_id": req_id,
            "total_tokens": n_tokens,
            "saved_global_blocks": len(g0),
            "saved_swa_tail_blocks": n_tail_swa,
            "dropped_expired_swa_blocks": expired_swa,
            "dropped_draft_blocks": len(g2_draft),
            "wasted_expired_swa_bytes": 0,
            "swa_tail_tokens": min(n_tokens, self.swa_win) if g1 else 0,
        }
        return bool(save_ops), stats

    def request_finished(
        self,
        request: Any,
        block_ids: list[int] | Sequence[Sequence[int]] | Mapping[int, Sequence[int]],
    ) -> tuple[bool, dict[str, Any] | None]:
        """vLLM v1 scheduler hook on request completion (Zero-PyTorch).

        In paged offload mode inside live vLLM, all full prompt blocks were
        already offloaded layer-by-layer during prefill (`save_kv_layer`), so
        we simply release request tracking state and return `(False, None)` so
        vLLM frees GPU blocks immediately without stalling.
        """
        req_id = request if isinstance(request, str) else getattr(request, "request_id", str(request))
        if not (_USING_REAL_VLLM_BASE and self.paged_offload_enabled):
            self.request_finished_all_groups(request, block_ids)
        self._requests.pop(req_id, None)
        return False, None

    def _sync_blocks_from_scheduler_output(self, scheduler_output: Any) -> None:
        """Update tracked physical block lists from vLLM V1 `SchedulerOutput` (handles chunked prefill)."""
        # 1. Newly scheduled requests
        new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None) or ()
        for nr in new_reqs:
            rid = str(getattr(nr, "req_id", getattr(nr, "request_id", "")))
            tracked = self._requests.get(rid)
            if tracked is None:
                toks = getattr(nr, "prompt_token_ids", ()) or ()
                self.on_new_request(rid, toks)
                tracked = self._requests[rid]
            blk_ids = getattr(nr, "block_ids", None)
            if blk_ids is not None:
                grp_map = self._normalize_group_blocks(blk_ids)
                if grp_map.get(HMA_GROUP_GLOBAL):
                    tracked.group_blocks = grp_map

        # 2. Cached (continuing / chunked prefill) requests
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is None:
            return
        if hasattr(cached, "req_ids"):
            c_req_ids = getattr(cached, "req_ids", ()) or ()
            c_new_blks = getattr(cached, "new_block_ids", ()) or ()
            for idx, rid in enumerate(c_req_ids):
                tracked = self._requests.get(str(rid))
                if tracked is None or idx >= len(c_new_blks):
                    continue
                nb = c_new_blks[idx]
                if nb is None:
                    continue
                nb_map = self._normalize_group_blocks(nb)
                for g_id, b_list in nb_map.items():
                    if b_list:
                        tracked.group_blocks.setdefault(g_id, []).extend(b_list)
        elif isinstance(cached, Sequence):
            for cr in cached:
                rid = str(getattr(cr, "req_id", getattr(cr, "request_id", "")))
                tracked = self._requests.get(rid)
                if tracked is None:
                    continue
                nb = getattr(cr, "new_block_ids", None)
                if nb is None:
                    continue
                nb_map = self._normalize_group_blocks(nb)
                for g_id, b_list in nb_map.items():
                    if b_list:
                        tracked.group_blocks.setdefault(g_id, []).extend(b_list)

    def build_connector_meta(self, scheduler_output: Any = None) -> KVHawkConnectorMetadata:
        """Assemble per-step `KVHawkConnectorMetadata` and clear pending scheduler queues."""
        if scheduler_output is not None and self.paged_offload_enabled:
            self._sync_blocks_from_scheduler_output(scheduler_output)
            num_sched_map = getattr(scheduler_output, "num_scheduled_tokens", None)
            if isinstance(num_sched_map, Mapping):
                for req_id, n_sched_raw in num_sched_map.items():
                    tracked = self._requests.get(str(req_id))
                    if tracked is None or not tracked.block_hashes:
                        continue
                    n_sched = int(n_sched_raw)
                    if n_sched <= 0:
                        continue
                    prev_toks = tracked.computed_tokens_before_step
                    new_toks = prev_toks + n_sched
                    start_blk = prev_toks // self.block_size
                    end_blk = min(len(tracked.block_hashes), new_toks // self.block_size)
                    g0 = tracked.group_blocks.get(HMA_GROUP_GLOBAL, [])
                    for lblk in range(start_blk, end_blk):
                        if lblk >= len(g0):
                            break
                        bhash = tracked.block_hashes[lblk]
                        if bhash in self._host_block_index:
                            continue
                        pblk = g0[lblk]
                        trail = self.trail_guard.sign_entry(
                            tenant_id=tracked.tenant_id,
                            req_epoch=tracked.req_epoch,
                            hma_group_id=HMA_GROUP_GLOBAL,
                            logical_blk=lblk,
                            phys_blk=pblk,
                            flags=int(TierFlags.GLOBAL),
                        )
                        self._pending_paged_saves.append(
                            PagedBlockSaveOp(
                                req_id=tracked.req_id,
                                logical_blk=lblk,
                                phys_blk=pblk,
                                block_hash=bhash,
                                mac_trail=trail,
                            )
                        )
                        self._host_block_index.add(bhash)
                    tracked.computed_tokens_before_step = new_toks

        req_paths: dict[str, str] = {}
        decisions: dict[str, RavelDecision] = {}
        for req_id, tracked in self._requests.items():
            if tracked.decision is not None:
                decisions[req_id] = tracked.decision
            hit = self._prefix_index.get(tracked.prompt_hash)
            if hit is not None:
                req_paths[req_id] = str(hit["image_path"])

        meta = KVHawkConnectorMetadata(
            loads=list(self._pending_loads),
            saves=list(self._pending_saves),
            paged_loads=list(self._pending_paged_loads),
            paged_saves=list(self._pending_paged_saves),
            preempted_req_ids=list(self._preempted_req_ids),
            route_decisions=decisions,
            req_image_paths=req_paths,
        )
        self._pending_loads.clear()
        self._pending_saves.clear()
        self._pending_paged_loads.clear()
        self._pending_paged_saves.clear()
        self._preempted_req_ids.clear()
        self.bind_connector_metadata(meta)
        return meta

    # ------------------------------------------------------------------
    # Worker-Side Data Plane (Lazy-Torch + FlashOffloading B_0..B_3)
    # ------------------------------------------------------------------
    def register_kv_caches(
        self,
        kv_caches: Mapping[str, Any],
        *,
        swa_layer_names: Sequence[str] = (),
        run_h2d_calibration: bool = True,
    ) -> dict[str, Any]:
        """Register GPU/CPU KV caches, allocate `B_0..B_3` staging buffers (`< 64 MiB`), and calibrate H2D."""
        self._kv_caches = dict(kv_caches)
        self._swa_layer_names = set(swa_layer_names)
        self._staging_buffers = []
        self._staging_events = {}
        self._layer_ready_events = {}
        self._reusable_layer_events = {}
        self._reusable_save_events = {}

        # Detect if any cache tensor is a CUDA torch.Tensor (lazy import)
        use_cuda = False
        device = None
        for v in self._kv_caches.values():
            cand = v[0] if isinstance(v, (tuple, list)) else v
            if hasattr(cand, "is_cuda") and bool(cand.is_cuda):
                use_cuda = True
                device = cand.device
                break

        self._range_transfer_bank = CompletionOwnedTransferBank(
            num_slots=NUM_STAGING_BUFFERS,
            slot_bytes=self.staging_slot_bytes,
            device=device,
            use_cuda=use_cuda,
        )
        # Share the CompletionOwnedTransferBank device slots as B_0..B_3 (strictly < 64 MiB VRAM, zero duplicate alloc)
        self._staging_buffers = [s.device_buf for s in self._range_transfer_bank.slots]
        self.staging_vram_bytes = self._range_transfer_bank.total_device_vram_bytes

        if use_cuda:
            import torch

            self._cuda_stream = torch.cuda.Stream(device=device)
            for lname in self._kv_caches:
                self._reusable_layer_events[lname] = torch.cuda.Event()
                self._reusable_save_events[lname] = torch.cuda.Event()

            if run_h2d_calibration:
                host_buf = torch.empty(H2D_CALIBRATION_BYTES, dtype=torch.uint8, pin_memory=True)
                dev_buf = torch.empty(H2D_CALIBRATION_BYTES, dtype=torch.uint8, device=device)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                dev_buf.copy_(host_buf, non_blocking=True)
                torch.cuda.synchronize(device)
                dt = max(time.perf_counter() - t0, 1e-9)
                self.h2d_bandwidth_gbps = (H2D_CALIBRATION_BYTES / 1e9) / dt
                del host_buf, dev_buf
        else:
            if run_h2d_calibration:
                src = np.zeros(min(H2D_CALIBRATION_BYTES, 8 * 1024 * 1024), dtype=np.uint8)
                dst = np.empty_like(src)
                t0 = time.perf_counter()
                np.copyto(dst, src)
                dt = max(time.perf_counter() - t0, 1e-9)
                self.h2d_bandwidth_gbps = (src.nbytes / 1e9) / dt

        return {
            "num_layers": len(self._kv_caches),
            "num_swa_layers": len(self._swa_layer_names),
            "num_staging_buffers": NUM_STAGING_BUFFERS,
            "staging_vram_bytes": self.staging_vram_bytes,
            "staging_vram_mib": self.staging_vram_bytes / (1024.0 * 1024.0),
            "h2d_bandwidth_gbps": self.h2d_bandwidth_gbps,
            "cuda_active": use_cuda,
            "range_bank_slots": self._range_transfer_bank.num_slots,
        }

    def handle_preemptions(self, preempted_req_ids: Sequence[str] | KVConnectorMetadata) -> None:
        """Record preempted requests and cancel any pending staging events."""
        if hasattr(preempted_req_ids, "preempted_req_ids"):
            preempted_req_ids = getattr(preempted_req_ids, "preempted_req_ids", ()) or ()
        for rid in preempted_req_ids:
            self._preempted_req_ids.append(str(rid))
            self._save_buffers.pop(str(rid), None)
            self._save_trails.pop(str(rid), None)

    # ------------------------------------------------------------------
    # Worker-Side Paged 3-Bit Host-RAM Pool & Lazy-Torch GPU Codec
    # ------------------------------------------------------------------
    @staticmethod
    def _contiguous_runs(slots: list[int]) -> list[tuple[int, int, int]]:
        """Split integer slot list into `(src_start, src_end_excl, dst_offset)` contiguous runs."""
        if not slots:
            return []
        runs: list[tuple[int, int, int]] = []
        r_start = slots[0]
        r_prev = slots[0]
        dst_off = 0
        for i in range(1, len(slots)):
            cur = slots[i]
            if cur == r_prev + 1:
                r_prev = cur
            else:
                runs.append((r_start, r_prev + 1, dst_off))
                dst_off += (r_prev + 1) - r_start
                r_start = cur
                r_prev = cur
        runs.append((r_start, r_prev + 1, dst_off))
        return runs

    def _get_gpu_codec(self, device: Any, head_dim: int, dtype: Any) -> dict[str, Any]:
        key = (str(device), int(head_dim), str(dtype))
        cached = self._gpu_codec_cache.get(key)
        if cached is not None:
            return cached
        import torch

        h_np = wht_hadamard_matrix_np(head_dim) if (head_dim & (head_dim - 1)) == 0 else None
        cached = {
            "h_mat": None if h_np is None else torch.from_numpy(h_np).to(device=device, dtype=dtype),
            "centroids": torch.from_numpy(_LM3_CENTROIDS).to(device=device, dtype=torch.float32),
            "thresholds": torch.from_numpy(_LM3_THRESHOLDS).to(device=device, dtype=torch.float32),
            "shifts": torch.tensor([0, 3, 6, 9, 12, 15, 18, 21], device=device, dtype=torch.int32),
        }
        self._gpu_codec_cache[key] = cached
        return cached

    def _quantize_paged_kv_3bit_gpu(
        self,
        kv_blocks: Any,
        *,
        block_dim: int = 1,
        vecs_per_block: int,
        head_dim: int,
        token_dim_in_x: int | None = None,
    ) -> tuple[Any, Any, Any | None]:
        """Quantize GPU KV blocks to `(packed_u8 [N, V, head_dim*3//8], rms_f16 [N, V, 1], mu_f16 | None)`.

        When `token_dim_in_x` is set, subtracts the per-block per-channel mean `mu` along the
        token axis before WHT + 3-bit Lloyd-Max so large model-specific K/V bias offsets
        (e.g. Qwen2.5 Layer-0 `k_proj.bias`) do not saturate the 3-bit dynamic range.
        """
        import torch

        x = kv_blocks.transpose(0, 1).contiguous() if block_dim == 1 else kv_blocks.contiguous()
        n_blks = int(x.shape[0])
        packed_dim = (head_dim // 8) * 3

        mu_out = None
        if token_dim_in_x is not None and 0 < token_dim_in_x < x.ndim:
            mu_f32 = x.float().mean(dim=token_dim_in_x, keepdim=True)
            mu_out = mu_f32.to(torch.float16)
            x = (x.float() - mu_out.float()).to(x.dtype)

        codec = self._get_gpu_codec(x.device, head_dim, x.dtype)
        flat = x.reshape(-1, head_dim)
        if codec["h_mat"] is not None:
            rot = torch.matmul(flat, codec["h_mat"]).float()
        else:
            rot = flat.float()

        rms = torch.sqrt(torch.mean(rot * rot, dim=-1, keepdim=True) + 1e-12).to(torch.float16)
        inv_rms = torch.reciprocal(torch.clamp(rms.float(), min=1e-6))
        idx = torch.bucketize(rot * inv_rms, codec["thresholds"])

        g = idx.view(-1, head_dim // 8, 8).to(torch.int32)
        packed24 = (
            g[..., 0]
            | (g[..., 1] << 3)
            | (g[..., 2] << 6)
            | (g[..., 3] << 9)
            | (g[..., 4] << 12)
            | (g[..., 5] << 15)
            | (g[..., 6] << 18)
            | (g[..., 7] << 21)
        )
        b0 = (packed24 & 0xFF).to(torch.uint8)
        b1 = ((packed24 >> 8) & 0xFF).to(torch.uint8)
        b2 = ((packed24 >> 16) & 0xFF).to(torch.uint8)
        packed = torch.stack((b0, b1, b2), dim=-1).reshape(n_blks, vecs_per_block, packed_dim)
        rms_out = rms.reshape(n_blks, vecs_per_block, 1)
        return packed, rms_out, mu_out

    def _dequantize_paged_kv_3bit_gpu(
        self,
        packed_u8: Any,
        rms_f16: Any,
        *,
        head_dim: int,
        rest_shape: tuple[int, ...],
        dtype: Any,
        block_dim: int = 1,
        mu_f16: Any | None = None,
    ) -> Any:
        """Dequantize GPU `(packed_u8, rms_f16, mu_f16)` back to exact `kv_layer` block shape."""
        import torch

        n_blks = int(packed_u8.shape[0])
        codec = self._get_gpu_codec(packed_u8.device, head_dim, dtype)
        p = packed_u8.view(-1, head_dim // 8, 3).to(torch.int32)
        packed24 = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
        idx = ((packed24.unsqueeze(-1) >> codec["shifts"]) & 0x7).reshape(-1, head_dim)
        vals = codec["centroids"][idx] * rms_f16.reshape(-1, 1).float()
        vals_t = vals.to(dtype)
        if codec["h_mat"] is not None:
            vals_t = torch.matmul(vals_t, codec["h_mat"])
        out = vals_t.reshape(n_blks, *rest_shape)
        if mu_f16 is not None:
            out = (out.float() + mu_f16.float()).to(dtype)
        return out.transpose(0, 1).contiguous() if block_dim == 1 else out.contiguous()

    def _ensure_host_pool(self, layer_name: str, kv_layer: Any, needed_slots: int) -> dict[str, Any]:
        """Lazily allocate or grow the per-layer 3-bit host-RAM pool (layout-agnostic across LBNHC, NHD, HND)."""
        is_torch = hasattr(kv_layer, "is_cuda") or (
            isinstance(kv_layer, (tuple, list)) and kv_layer and hasattr(kv_layer[0], "is_cuda")
        )
        if isinstance(kv_layer, (tuple, list)) and len(kv_layer) == 2:
            shape = tuple(int(s) for s in kv_layer[0].shape)
            block_dim = 0
            rest_shape = (2, *shape[1:])
            last_dim = int(shape[-1])
            elem_bytes = int(kv_layer[0].element_size()) if is_torch else int(kv_layer[0].dtype.itemsize)
        else:
            shape = tuple(int(s) for s in kv_layer.shape)
            # `[2, num_blocks, ...]` has block_dim=1; vLLM 0.34.0 `LBNHC` `[num_blocks, N, H, 2*D]` has block_dim=0
            if shape[0] == 2 and shape[1] != 2:
                block_dim = 1
                rest_shape = (shape[0], *shape[2:])
            else:
                block_dim = 0
                rest_shape = shape[1:]
            last_dim = int(shape[-1])
            elem_bytes = int(kv_layer.element_size()) if is_torch else int(kv_layer.dtype.itemsize)

        # In vLLM 0.34.0 LBNHC, last_dim = 2 * head_dim (e.g. 256 = K_128 || V_128);
        # split into 128-dim K and V vectors so WHT never mixes K and V.
        head_dim = last_dim // 2 if (last_dim >= 256 and (last_dim // 2) % 8 == 0 and block_dim == 0 and len(rest_shape) == 3) else last_dim
        total_elems_per_block = int(math.prod(rest_shape))
        vecs_per_block = total_elems_per_block // head_dim
        packed_dim = (head_dim // 8) * 3
        meta = self._host_layer_meta.get(layer_name)

        # Detect token axis inside `x = [N, *rest_shape]` for per-block channel mean-centering
        token_dim_in_x: int | None = None
        mu_rest_shape: tuple[int, ...] | None = None
        mu_bytes_per_block = 0
        if is_torch and self.block_size in rest_shape:
            t_idx = rest_shape.index(self.block_size)
            token_dim_in_x = 1 + t_idx
            mu_rest_shape = tuple(1 if i == t_idx else s for i, s in enumerate(rest_shape))
            mu_bytes_per_block = int(math.prod(mu_rest_shape)) * 2  # fp16

        if meta is None:
            cap = max(self._host_pool_cap, needed_slots)
            if is_torch:
                import torch

                use_pin = bool(torch.cuda.is_available())
                self._host_packed[layer_name] = torch.empty(
                    (cap, vecs_per_block, packed_dim), dtype=torch.uint8, pin_memory=use_pin
                )
                self._host_rms[layer_name] = torch.empty(
                    (cap, vecs_per_block, 1), dtype=torch.float16, pin_memory=use_pin
                )
                if mu_rest_shape is not None:
                    self._host_mu[layer_name] = torch.empty(
                        (cap, *mu_rest_shape), dtype=torch.float16, pin_memory=use_pin
                    )
            else:
                self._host_packed[layer_name] = np.empty((cap, vecs_per_block, packed_dim), dtype=np.uint8)
                self._host_rms[layer_name] = np.empty((cap, vecs_per_block, 1), dtype=np.float16)
            meta = {
                "cap": cap,
                "block_dim": block_dim,
                "rest_shape": rest_shape,
                "token_dim_in_x": token_dim_in_x,
                "mu_rest_shape": mu_rest_shape,
                "vecs_per_block": vecs_per_block,
                "head_dim": head_dim,
                "packed_dim": packed_dim,
                "elem_bytes": elem_bytes,
                "bytes_per_block_3bit": vecs_per_block * (packed_dim + 2) + mu_bytes_per_block,
                "bytes_per_block_bf16": total_elems_per_block * elem_bytes,
                "is_torch": is_torch,
            }
            self._host_layer_meta[layer_name] = meta
        elif needed_slots > meta["cap"]:
            new_cap = max(meta["cap"] * 2, needed_slots)
            old_p = self._host_packed[layer_name]
            old_r = self._host_rms[layer_name]
            if is_torch:
                import torch

                use_pin = bool(torch.cuda.is_available())
                new_p = torch.empty((new_cap, vecs_per_block, packed_dim), dtype=torch.uint8, pin_memory=use_pin)
                new_r = torch.empty((new_cap, vecs_per_block, 1), dtype=torch.float16, pin_memory=use_pin)
                new_p[: meta["cap"]].copy_(old_p)
                new_r[: meta["cap"]].copy_(old_r)
                if layer_name in self._host_mu and mu_rest_shape is not None:
                    old_m = self._host_mu[layer_name]
                    new_m = torch.empty((new_cap, *mu_rest_shape), dtype=torch.float16, pin_memory=use_pin)
                    new_m[: meta["cap"]].copy_(old_m)
                    self._host_mu[layer_name] = new_m
            else:
                new_p = np.empty((new_cap, vecs_per_block, packed_dim), dtype=np.uint8)
                new_r = np.empty((new_cap, vecs_per_block, 1), dtype=np.float16)
                new_p[: meta["cap"]] = old_p
                new_r[: meta["cap"]] = old_r
            self._host_packed[layer_name] = new_p
            self._host_rms[layer_name] = new_r
            meta["cap"] = new_cap

        return meta

    def _refresh_telemetry_in_memory(self) -> None:
        """Update derived worker-side telemetry counters strictly in memory (zero disk I/O)."""
        n_layers = len(self._host_layer_meta)
        if n_layers > 0:
            per_blk_3b = sum(m["bytes_per_block_3bit"] for m in self._host_layer_meta.values())
            per_blk_bf16 = sum(m["bytes_per_block_bf16"] for m in self._host_layer_meta.values())
            n_uniq_3b = len(self._host_hash_to_slot)
            n_uniq_sink = len(next(iter(self._host_bf16_sinks.values()), {}))
            total_host_bytes = n_uniq_3b * per_blk_3b + n_uniq_sink * per_blk_bf16
            total_bf16_bytes = (n_uniq_3b + n_uniq_sink) * per_blk_bf16
            first_meta = next(iter(self._host_layer_meta.values()))
            self._telemetry["num_layers"] = n_layers
            self._telemetry["kv_layer_rest_shape"] = list(first_meta["rest_shape"])
            self._telemetry["kv_layer_block_dim"] = int(first_meta["block_dim"])
            self._telemetry["kv_layer_head_dim"] = int(first_meta["head_dim"])
            self._telemetry["unique_blocks_stored"] = n_uniq_3b + n_uniq_sink
            self._telemetry["unique_3bit_blocks_stored"] = n_uniq_3b
            self._telemetry["unique_bf16_sink_blocks_stored"] = n_uniq_sink
            self._telemetry["host_3bit_bytes_per_block_all_layers"] = per_blk_3b
            self._telemetry["bf16_equiv_bytes_per_block_all_layers"] = per_blk_bf16
            self._telemetry["host_3bit_total_bytes"] = total_host_bytes
            self._telemetry["bf16_equiv_total_bytes"] = total_bf16_bytes
            self._telemetry["compression_ratio"] = round(total_bf16_bytes / max(1, total_host_bytes), 4)

    def _flush_telemetry(self) -> None:
        """Persist worker-side 3-bit paged offload/reload telemetry to `store_dir/connector_telemetry.json`.

        Called ONLY on explicit `flush_telemetry()` or `shutdown()` — NEVER on serving hot paths.
        """
        if self._role != KVConnectorRole.WORKER and not self._host_layer_meta:
            return
        try:
            import json

            self._refresh_telemetry_in_memory()
            self.store_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = self.store_dir / ".connector_telemetry.json.tmp"
            out_path = self.store_dir / "connector_telemetry.json"
            tmp_path.write_text(json.dumps(self._telemetry, indent=2), encoding="utf-8")
            tmp_path.replace(out_path)
            self._telemetry_disk_writes += 1
        except Exception:
            pass

    def flush_telemetry(self) -> None:
        """Explicitly persist in-memory telemetry to disk (off the serving hot path)."""
        self._flush_telemetry()

    def get_paged_offload_telemetry(self) -> dict[str, Any]:
        """Return live worker-side 3-bit paged offload/reload telemetry snapshot (in-memory, zero disk I/O)."""
        self._refresh_telemetry_in_memory()
        snap = dict(self._telemetry)
        snap["telemetry_disk_writes"] = self._telemetry_disk_writes
        snap["hotpath_alloc_stats"] = dict(self._hotpath_alloc_stats)
        return snap

    def _get_dev_scratch_slab(
        self,
        dev: Any,
        n_blks: int,
        vecs_per_block: int,
        packed_dim: int,
        mu_rest_shape: tuple[int, ...] | None,
    ) -> tuple[Any, Any, Any | None]:
        """Return reusable GPU scratch slabs `(p_dev, r_dev, m_dev)` sliced to `n_blks` (zero per-layer alloc)."""
        import torch

        key = (str(dev), int(vecs_per_block), int(packed_dim), mu_rest_shape)
        entry = self._dev_scratch_slabs.get(key)
        if entry is None or entry["cap"] < n_blks:
            cap = max(n_blks, 64 if entry is None else entry["cap"] * 2)
            p_slab = torch.empty((cap, vecs_per_block, packed_dim), dtype=torch.uint8, device=dev)
            r_slab = torch.empty((cap, vecs_per_block, 1), dtype=torch.float16, device=dev)
            m_slab = (
                torch.empty((cap, *mu_rest_shape), dtype=torch.float16, device=dev)
                if mu_rest_shape is not None
                else None
            )
            entry = {"cap": cap, "p": p_slab, "r": r_slab, "m": m_slab}
            self._dev_scratch_slabs[key] = entry
            self._hotpath_alloc_stats["dev_scratch_allocs"] += 1
        else:
            self._hotpath_alloc_stats["dev_scratch_reuses"] += 1
        return (
            entry["p"][:n_blks],
            entry["r"][:n_blks],
            None if entry["m"] is None else entry["m"][:n_blks],
        )

    def _get_dev_sink_scratch(self, dev: Any, shape: tuple[int, ...], dtype: Any) -> Any:
        """Return reusable GPU scratch tensor for lossless BF16 sink block reload."""
        import torch

        key = (str(dev), tuple(shape), str(dtype))
        buf = self._dev_sink_scratch.get(key)
        if buf is None:
            buf = torch.empty(shape, dtype=dtype, device=dev)
            self._dev_sink_scratch[key] = buf
            self._hotpath_alloc_stats["dev_scratch_allocs"] += 1
        else:
            self._hotpath_alloc_stats["dev_scratch_reuses"] += 1
        return buf

    def _acquire_host_gather_slot(
        self,
        n_blks: int,
        vecs_per_block: int,
        packed_dim: int,
        mu_rest_shape: tuple[int, ...] | None,
    ) -> dict[str, Any]:
        """Acquire a completion-owned pinned host gather slot for scattered (`len(runs) > 16`) loads."""
        import torch

        key = (int(vecs_per_block), int(packed_dim), mu_rest_shape)
        ring = self._host_gather_ring.get(key)
        if ring is None or ring["cap"] < n_blks:
            cap = max(n_blks, 64 if ring is None else ring["cap"] * 2)
            use_pin = bool(torch.cuda.is_available())
            slots = []
            for _ in range(NUM_STAGING_BUFFERS):
                slots.append(
                    {
                        "p": torch.empty((cap, vecs_per_block, packed_dim), dtype=torch.uint8, pin_memory=use_pin),
                        "r": torch.empty((cap, vecs_per_block, 1), dtype=torch.float16, pin_memory=use_pin),
                        "m": (
                            torch.empty((cap, *mu_rest_shape), dtype=torch.float16, pin_memory=use_pin)
                            if mu_rest_shape is not None
                            else None
                        ),
                        "event": torch.cuda.Event() if use_pin else None,
                        "in_flight": False,
                    }
                )
            ring = {"cap": cap, "slots": slots, "next": 0}
            self._host_gather_ring[key] = ring
            self._hotpath_alloc_stats["host_gather_allocs"] += 1
        else:
            self._hotpath_alloc_stats["host_gather_reuses"] += 1

        slot = ring["slots"][ring["next"]]
        ring["next"] = (ring["next"] + 1) % len(ring["slots"])
        if slot["in_flight"] and slot["event"] is not None:
            slot["event"].synchronize()
            slot["in_flight"] = False
        return slot

    def _alloc_host_sink_slot(self, layer_name: str, shape: tuple[int, ...], dtype: Any) -> Any:
        """Allocate one sink-block view from a pre-allocated pinned host slab (zero per-sink cudaHostAlloc)."""
        import torch

        pool = self._host_sink_pool.get(layer_name)
        if pool is None:
            cap = max(1, self._host_sink_pool_cap)
            use_pin = bool(torch.cuda.is_available())
            slab = torch.empty((cap, *shape), dtype=dtype, pin_memory=use_pin)
            pool = {"slab": slab, "next": 0, "cap": cap}
            self._host_sink_pool[layer_name] = pool
            self._hotpath_alloc_stats["sink_pool_allocs"] += 1
        elif pool["next"] >= pool["cap"]:
            new_cap = pool["cap"] * 2
            use_pin = bool(torch.cuda.is_available())
            new_slab = torch.empty((new_cap, *shape), dtype=dtype, pin_memory=use_pin)
            new_slab[: pool["cap"]].copy_(pool["slab"])
            pool["slab"] = new_slab
            pool["cap"] = new_cap
            self._hotpath_alloc_stats["sink_pool_allocs"] += 1
        else:
            self._hotpath_alloc_stats["sink_pool_reuses"] += 1

        idx = pool["next"]
        pool["next"] = idx + 1
        return pool["slab"][idx]

    def _get_host_d2h_staging(
        self,
        layer_name: str,
        n_blks: int,
        vecs_per_block: int,
        packed_dim: int,
        mu_rest_shape: tuple[int, ...] | None,
    ) -> dict[str, Any]:
        """Return per-layer pre-allocated pinned host D2H staging slab for heavily scattered saves."""
        import torch

        entry = self._host_d2h_staging.get(layer_name)
        if entry is None or entry["cap"] < n_blks:
            cap = max(n_blks, 64 if entry is None else entry["cap"] * 2)
            use_pin = bool(torch.cuda.is_available())
            entry = {
                "cap": cap,
                "p": torch.empty((cap, vecs_per_block, packed_dim), dtype=torch.uint8, pin_memory=use_pin),
                "r": torch.empty((cap, vecs_per_block, 1), dtype=torch.float16, pin_memory=use_pin),
                "m": (
                    torch.empty((cap, *mu_rest_shape), dtype=torch.float16, pin_memory=use_pin)
                    if mu_rest_shape is not None
                    else None
                ),
            }
            self._host_d2h_staging[layer_name] = entry
            self._hotpath_alloc_stats["d2h_staging_allocs"] += 1
        else:
            self._hotpath_alloc_stats["d2h_staging_reuses"] += 1
        return entry

    def _start_paged_load_kv(self, paged_loads: list[PagedBlockLoadOp]) -> tuple[int, int, int]:
        """Verify BlockJack MACs and launch async layer-pipelined H2D + GPU 3-bit dequant into `_kv_caches`.

        Hot-path guarantees (v1.2.0 hardened):
          - Per-layer CUDA events (`_layer_ready_events`) with NO blanket stream barrier so Layer 0
            starts compute immediately while Layers 1..N continue overlapping H2D + dequant.
          - Reusable pre-allocated GPU scratch slabs (`p_dev`/`r_dev`/`m_dev`/`sink_dev`) — ZERO
            per-layer `torch.empty` churn.
          - Completion-owned pinned host gather ring for scattered (`len(runs) > 16`) loads — ZERO
            unpinned CPU `index_select` fallback.
          - Strictly in-memory telemetry — ZERO synchronous disk writes in the serving hot path.
        """
        t0 = time.perf_counter()
        verified_host_slots: list[int] = []
        verified_gpu_blks: list[int] = []
        verified_sink_loads: list[tuple[int, bytes]] = []
        faulted = 0

        first_sinks = next(iter(self._host_bf16_sinks.values()), {})
        for op in paged_loads:
            if not self.trail_guard.verify_entry(op.mac_trail, raise_on_fault=False):
                self._block_ids_with_load_errors.add(int(op.phys_blk))
                faulted += 1
                continue
            if op.block_hash in first_sinks:
                verified_sink_loads.append((int(op.phys_blk), op.block_hash))
                continue
            h_slot = self._host_hash_to_slot.get(op.block_hash)
            if h_slot is None:
                continue
            verified_host_slots.append(h_slot)
            verified_gpu_blks.append(int(op.phys_blk))

        total_verified = len(verified_host_slots) + len(verified_sink_loads)
        self._telemetry["blockjack_verified_loads"] += total_verified
        self._telemetry["blockjack_faulted_loads"] += faulted

        if total_verified == 0 or not self._kv_caches:
            return total_verified, faulted, 0

        runs = self._contiguous_runs(verified_host_slots)
        n_blks = len(verified_host_slots)
        loaded_layers = 0

        # Detect CUDA vs NumPy/CPU path
        first_kv = next(iter(self._kv_caches.values()))
        first_t = first_kv[0] if isinstance(first_kv, (tuple, list)) else first_kv
        is_cuda = bool(hasattr(first_t, "is_cuda") and first_t.is_cuda)

        if is_cuda:
            import torch

            dev = first_t.device
            if self._cuda_stream is None:
                self._cuda_stream = torch.cuda.Stream(device=dev)
            cur_stream = torch.cuda.current_stream(dev)
            # Ensure previous step's KV writes complete before overwriting recycled blocks
            self._cuda_stream.wait_stream(cur_stream)
            use_runs = len(runs) <= 16
            cpu_idx_t = None if (use_runs or n_blks == 0) else torch.tensor(verified_host_slots, dtype=torch.long)
            with torch.cuda.stream(self._cuda_stream):
                gpu_idx_t = torch.tensor(verified_gpu_blks, dtype=torch.long, device=dev) if n_blks > 0 else None
                sink_pblk_ts = [
                    torch.tensor([pblk], dtype=torch.long, device=dev) for pblk, _ in verified_sink_loads
                ]

            for layer_idx, (layer_name, kv_layer) in enumerate(self._kv_caches.items()):
                meta_l = self._host_layer_meta.get(layer_name)
                if meta_l is None:
                    continue
                blk_dim = int(meta_l.get("block_dim", 1))
                with torch.cuda.stream(self._cuda_stream):
                    # 1. Reload lossless BF16 attention-sink block(s) (logical block 0) via reusable GPU scratch
                    layer_sinks = self._host_bf16_sinks.get(layer_name)
                    if verified_sink_loads and layer_sinks:
                        for (pblk, bhash), p_t in zip(verified_sink_loads, sink_pblk_ts):
                            s_cpu = layer_sinks.get(bhash)
                            if s_cpu is None:
                                continue
                            s_dev = self._get_dev_sink_scratch(dev, tuple(s_cpu.shape), s_cpu.dtype)
                            s_dev.copy_(s_cpu, non_blocking=True)
                            if isinstance(kv_layer, (tuple, list)) and len(kv_layer) == 2:
                                kv_layer[0].index_copy_(0, p_t, s_dev[:, 0])
                                kv_layer[1].index_copy_(0, p_t, s_dev[:, 1])
                            else:
                                kv_layer.index_copy_(blk_dim, p_t, s_dev)

                    # 2. Reload 3-bit WHT+Lloyd-Max paged blocks (blocks 1..N-1) via reusable device slabs
                    if n_blks > 0 and layer_name in self._host_packed and gpu_idx_t is not None:
                        h_packed = self._host_packed[layer_name]
                        h_rms = self._host_rms[layer_name]
                        h_mu = self._host_mu.get(layer_name)
                        dst_dtype = kv_layer[0].dtype if isinstance(kv_layer, (tuple, list)) else kv_layer.dtype
                        mu_shape = meta_l.get("mu_rest_shape") if h_mu is not None else None

                        p_dev, r_dev, m_dev = self._get_dev_scratch_slab(
                            dev, n_blks, meta_l["vecs_per_block"], meta_l["packed_dim"], mu_shape
                        )
                        if use_runs:
                            for r0, r1, d0 in runs:
                                d1 = d0 + (r1 - r0)
                                p_dev[d0:d1].copy_(h_packed[r0:r1], non_blocking=True)
                                r_dev[d0:d1].copy_(h_rms[r0:r1], non_blocking=True)
                                if m_dev is not None and h_mu is not None:
                                    m_dev[d0:d1].copy_(h_mu[r0:r1], non_blocking=True)
                        else:
                            # Scattered (> 16 runs): gather into completion-owned pinned host ring (ZERO unpinned alloc)
                            g_slot = self._acquire_host_gather_slot(
                                n_blks, meta_l["vecs_per_block"], meta_l["packed_dim"], mu_shape
                            )
                            torch.index_select(h_packed, 0, cpu_idx_t, out=g_slot["p"][:n_blks])
                            torch.index_select(h_rms, 0, cpu_idx_t, out=g_slot["r"][:n_blks])
                            p_dev.copy_(g_slot["p"][:n_blks], non_blocking=True)
                            r_dev.copy_(g_slot["r"][:n_blks], non_blocking=True)
                            if m_dev is not None and h_mu is not None and g_slot["m"] is not None:
                                torch.index_select(h_mu, 0, cpu_idx_t, out=g_slot["m"][:n_blks])
                                m_dev.copy_(g_slot["m"][:n_blks], non_blocking=True)
                            if g_slot["event"] is not None:
                                g_slot["event"].record(self._cuda_stream)
                                g_slot["in_flight"] = True

                        deq = self._dequantize_paged_kv_3bit_gpu(
                            p_dev,
                            r_dev,
                            head_dim=meta_l["head_dim"],
                            rest_shape=meta_l["rest_shape"],
                            dtype=dst_dtype,
                            block_dim=blk_dim,
                            mu_f16=m_dev,
                        )
                        if isinstance(kv_layer, (tuple, list)) and len(kv_layer) == 2:
                            kv_layer[0].index_copy_(0, gpu_idx_t, deq[:, 0])
                            kv_layer[1].index_copy_(0, gpu_idx_t, deq[:, 1])
                        else:
                            kv_layer.index_copy_(blk_dim, gpu_idx_t, deq)

                    ev = self._reusable_layer_events.get(layer_name)
                    if ev is None:
                        ev = torch.cuda.Event()
                        self._reusable_layer_events[layer_name] = ev
                    ev.record(self._cuda_stream)
                    self._staging_events[layer_name] = ev
                    self._layer_ready_events[layer_idx] = ev
                    self._layer_ready_events[layer_name] = ev
                    loaded_layers += 1
            # NO blanket `cur_stream.wait_stream(self._cuda_stream)` here!
            # Each layer syncs strictly on its own event in `wait_for_layer_load(layer_name)`
            # so Layer 0 begins compute immediately while Layers 1..N DMA/dequant overlap.
        else:
            # Pure NumPy / CPU path (strict ZERO_TORCH_OK compatible)
            h_idx_np = np.asarray(verified_host_slots, dtype=np.int64)
            g_idx_np = np.asarray(verified_gpu_blks, dtype=np.int64)
            for layer_idx, (layer_name, kv_layer) in enumerate(self._kv_caches.items()):
                if layer_name not in self._host_packed:
                    continue
                meta_l = self._host_layer_meta[layer_name]
                blk_dim = int(meta_l.get("block_dim", 1))
                p_sel = self._host_packed[layer_name][h_idx_np]
                r_sel = self._host_rms[layer_name][h_idx_np]
                deq_np = dequantize_paged_kv_3bit_wht_np(p_sel, r_sel, meta_l["head_dim"])
                deq_np = deq_np.reshape(n_blks, *meta_l["rest_shape"])
                if isinstance(kv_layer, (tuple, list)) and len(kv_layer) == 2:
                    kv_layer[0][g_idx_np] = deq_np[:, 0].astype(kv_layer[0].dtype, copy=False)
                    kv_layer[1][g_idx_np] = deq_np[:, 1].astype(kv_layer[1].dtype, copy=False)
                elif blk_dim == 0:
                    kv_layer[g_idx_np] = deq_np.astype(kv_layer.dtype, copy=False)
                else:
                    kv_layer[:, g_idx_np] = deq_np.swapaxes(0, 1).astype(kv_layer.dtype, copy=False)
                self._layer_ready_events[layer_idx] = True
                self._layer_ready_events[layer_name] = True
                loaded_layers += 1

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._telemetry["total_blocks_reloaded"] += total_verified
        self._telemetry["num_load_steps"] += 1
        self._telemetry["load_ms_history"].append(round(dt_ms, 3))
        return total_verified, faulted, loaded_layers

    def start_load_kv(
        self,
        forward_context: Any = None,
        *,
        image_path: str | Path | None = None,
        layer_shapes: Mapping[int, tuple[int, ...]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Verify BlockJack MACs on every `BlockLoadOp` / `PagedBlockLoadOp` and stream verified pages."""
        meta = self._connector_metadata
        if meta is None or not hasattr(meta, "loads"):
            return {"verified_ops": 0, "faulted_ops": 0, "loaded_pages": 0}

        # Paged 3-bit host-RAM reload path (live vLLM V1 eviction recovery)
        paged_loads = getattr(meta, "paged_loads", None)
        if paged_loads:
            v_cnt, f_cnt, l_cnt = self._start_paged_load_kv(paged_loads)
            if not meta.loads:
                return {"verified_ops": v_cnt, "faulted_ops": f_cnt, "loaded_pages": l_cnt}

        verified_ops: list[BlockLoadOp] = []
        faulted_ops = 0
        for op in meta.loads:
            if not self.trail_guard.verify_entry(op.mac_trail, raise_on_fault=False):
                self._block_ids_with_load_errors.add(int(op.phys_blk))
                faulted_ops += 1
            else:
                verified_ops.append(op)

        if faulted_ops > 0 and not verified_ops:
            return {"verified_ops": 0, "faulted_ops": faulted_ops, "loaded_pages": 0}

        # Resolve `.kvimage` path
        resolved_path = Path(image_path) if image_path is not None else None
        if resolved_path is None and meta.req_image_paths:
            resolved_path = Path(next(iter(meta.req_image_paths.values())))

        loaded_pages = 0
        if resolved_path is not None and resolved_path.exists():
            hdr, entries, file_trails, payloads, _dsa = read_kvimage_v084(
                resolved_path, siphash_key=self.trail_guard.siphash_key, verify_crc=True
            )
            # Also verify file-embedded MAC trails if present
            if file_trails:
                _, bad_phys = self.trail_guard.verify_trails(file_trails)
                for p in bad_phys:
                    self._block_ids_with_load_errors.add(int(p))
                    faulted_ops += 1

            # Stream verified layer payloads through completion-owned transfer bank slots
            for idx, (entry, payload) in enumerate(zip(entries, payloads)):
                layer_name = f"layer_{entry.layer_id}"
                target = self._kv_caches.get(layer_name)
                if target is None:
                    loaded_pages += 1
                    continue

                is_swa = bool(entry.tier_flags & TierFlags.LOCAL)
                self._stage_and_load_layer(
                    layer_name=layer_name,
                    layer_idx=idx,
                    target=target,
                    payload=payload,
                    quant_mode=hdr.quant_mode,
                    total_tokens=hdr.swa_tail_tokens if is_swa else hdr.total_tokens,
                    is_swa=is_swa,
                    shape_hint=None if layer_shapes is None else layer_shapes.get(entry.layer_id),
                )
                loaded_pages += 1

            self._swa_tail_resident = True
            for op in verified_ops:
                self._finished_recving.add(op.req_id)

        return {
            "verified_ops": len(verified_ops),
            "faulted_ops": faulted_ops,
            "loaded_pages": loaded_pages,
        }

    def _dequantize_kv_3bit_g128_gpu(
        self,
        staged_u8: Any,
        shape: tuple[int, ...],
        out_dtype: Any,
    ) -> Any:
        """Dequantize 3-bit Lloyd-Max + FP16 RMS directly from a staged GPU uint8 buffer."""
        import torch

        d = int(shape[-1])
        n_vecs = int(math.prod(shape[:-1]))
        idx_bytes = n_vecs * (d // 8) * 3
        codec = self._get_gpu_codec(staged_u8.device, d, out_dtype)

        p = staged_u8[:idx_bytes].view(n_vecs, d // 8, 3).to(torch.int32)
        packed24 = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
        idx = ((packed24.unsqueeze(-1) >> codec["shifts"]) & 0x7).reshape(n_vecs, d)
        rms = staged_u8[idx_bytes : idx_bytes + n_vecs * 2].view(torch.float16).reshape(n_vecs, 1).float()
        vals = codec["centroids"][idx] * rms
        return vals.to(out_dtype).reshape(shape)

    def _stage_and_load_layer(
        self,
        *,
        layer_name: str,
        target: Any,
        payload: bytes,
        slot_idx: int | None = None,
        layer_idx: int | None = None,
        quant_mode: int,
        total_tokens: int,
        is_swa: bool,
        shape_hint: tuple[int, ...] | None,
    ) -> None:
        """Copy packed payload into a completion-owned transfer bank slot and consume it directly into `target`.

        Eliminates both the modulo slot overwrite race and unpinned `bytearray` dead-copy staging:
          - Every slot is acquired via `CompletionOwnedTransferBank.acquire_slot()`, which waits
            on that slot's completion event before reuse.
          - On CUDA, `slot.host_buf` (pinned) -> async H2D -> `slot.device_buf` is consumed directly
            on GPU to dequantize into `target`, and `slot.event` is re-recorded after consumption
            so no subsequent layer can overwrite `slot.device_buf` while GPU dequant is still reading it.
        """
        is_torch_target = hasattr(target, "is_cuda") or (
            isinstance(target, (tuple, list)) and target and hasattr(target[0], "is_cuda")
        )
        nbytes = len(payload)
        use_cuda = False
        dev = None
        if is_torch_target:
            k_dst, v_dst = target if isinstance(target, (tuple, list)) else (target, None)
            dev = k_dst.device
            use_cuda = bool(k_dst.is_cuda)

        # Ensure CompletionOwnedTransferBank exists and has sufficient slot capacity
        bank = self._range_transfer_bank
        if bank is None or bank.use_cuda != use_cuda or bank.slot_bytes < nbytes:
            slot_cap = max(self.staging_slot_bytes, nbytes)
            bank = CompletionOwnedTransferBank(
                num_slots=NUM_STAGING_BUFFERS,
                slot_bytes=slot_cap,
                device=dev,
                use_cuda=use_cuda,
            )
            self._range_transfer_bank = bank
            self._staging_buffers = [s.device_buf for s in bank.slots]
            self.staging_vram_bytes = bank.total_device_vram_bytes

        # 1. Acquire completion-owned slot (waits on slot.event if still in-flight -> ZERO overwrite race)
        slot = bank.acquire_slot(owner_tag=layer_name)
        slot.copy_from_host_bytes(payload)
        bank.submit_h2d(slot, nbytes=nbytes)

        if is_torch_target:
            import torch

            k_dst, v_dst = target if isinstance(target, (tuple, list)) else (target, None)
            if use_cuda:
                if self._cuda_stream is None:
                    self._cuda_stream = torch.cuda.Stream(device=dev)
                bank.wait_slot_on_stream(slot, self._cuda_stream)
                staged_dev = slot.device_buf[:nbytes]

                with torch.cuda.stream(self._cuda_stream):
                    if v_dst is not None:
                        k_shape = shape_hint if shape_hint is not None else tuple(k_dst.shape)
                        half = nbytes // 2
                        if quant_mode == QuantMode.BF16_FALLBACK:
                            k_deq = staged_dev[:half].view(torch.float16).reshape(k_shape).to(k_dst.dtype)
                            v_deq = staged_dev[half:].view(torch.float16).reshape(k_shape).to(v_dst.dtype)
                        else:
                            k_deq = self._dequantize_kv_3bit_g128_gpu(staged_dev[:half], k_shape, k_dst.dtype)
                            v_deq = self._dequantize_kv_3bit_g128_gpu(staged_dev[half:], k_shape, v_dst.dtype)
                        k_dst.copy_(k_deq, non_blocking=True)
                        v_dst.copy_(v_deq, non_blocking=True)
                    else:
                        if quant_mode == QuantMode.BF16_FALLBACK:
                            t_tok = int(total_tokens)
                            rank = int(k_dst.shape[-1]) - 64 if int(k_dst.shape[-1]) > 64 else int(k_dst.shape[-1])
                            rope_d = int(k_dst.shape[-1]) - rank
                            c_len = t_tok * rank * 2
                            c_t = staged_dev[:c_len].view(torch.float16).reshape(t_tok, rank).to(k_dst.dtype)
                            kpe_t = staged_dev[c_len : c_len + t_tok * rope_d * 2].view(torch.float16).reshape(t_tok, rope_d).to(k_dst.dtype)
                            k_dst.copy_(torch.cat([c_t, kpe_t], dim=-1), non_blocking=True)
                        else:
                            # MLA 3-bit codebook decode from pinned host buffer, then stage back via slot
                            c_np, kpe_np = dequantize_mla_layer_v084_np(
                                memoryview(slot._host_np_view[:nbytes]),
                                num_tokens=total_tokens,
                                quant_mode=quant_mode,
                            )
                            cat = np.ascontiguousarray(np.concatenate([c_np, kpe_np], axis=-1), dtype=np.float16)
                            k_dst.copy_(torch.from_numpy(cat).to(device=dev, dtype=k_dst.dtype, non_blocking=True))

                    # Re-record slot.event AFTER GPU consumption so acquire_slot() never overwrites
                    # slot.device_buf while dequant is still reading it!
                    slot.event.record(self._cuda_stream)
                    ev = self._reusable_layer_events.get(layer_name)
                    if ev is None:
                        ev = torch.cuda.Event()
                        self._reusable_layer_events[layer_name] = ev
                    ev.record(self._cuda_stream)
                    self._staging_events[layer_name] = ev
                    self._layer_ready_events[layer_name] = ev
                    if layer_idx is not None:
                        self._layer_ready_events[layer_idx] = ev
            else:
                # CPU torch.Tensor target: consume directly from staged slot.device_buf
                staged_mv = memoryview(slot.device_buf[:nbytes])
                if v_dst is not None:
                    k_shape = shape_hint if shape_hint is not None else tuple(k_dst.shape)
                    half = nbytes // 2
                    if quant_mode == QuantMode.BF16_FALLBACK:
                        k_np = np.frombuffer(staged_mv[:half], dtype=np.float16).reshape(k_shape)
                        v_np = np.frombuffer(staged_mv[half:], dtype=np.float16).reshape(k_shape)
                    else:
                        k_np = dequantize_kv_3bit_g128_np(staged_mv[:half], k_shape)
                        v_np = dequantize_kv_3bit_g128_np(staged_mv[half:], k_shape)
                    k_dst.copy_(torch.from_numpy(np.ascontiguousarray(k_np)).to(dtype=k_dst.dtype))
                    v_dst.copy_(torch.from_numpy(np.ascontiguousarray(v_np)).to(dtype=v_dst.dtype))
                else:
                    c_np, kpe_np = dequantize_mla_layer_v084_np(
                        staged_mv, num_tokens=total_tokens, quant_mode=quant_mode
                    )
                    cat = np.concatenate([c_np, kpe_np], axis=-1)
                    k_dst.copy_(torch.from_numpy(np.ascontiguousarray(cat)).to(dtype=k_dst.dtype))
                bank.release_slot(slot)
        else:
            # Pure NumPy / CPU target: consume directly from staged slot.device_buf (ZERO dead-copy)
            staged_mv = memoryview(slot.device_buf[:nbytes])
            if isinstance(target, (tuple, list)) and len(target) == 2:
                k_dst, v_dst = target
                half = nbytes // 2
                if quant_mode == QuantMode.BF16_FALLBACK:
                    k_np = np.frombuffer(staged_mv[:half], dtype=np.float16).reshape(k_dst.shape)
                    v_np = np.frombuffer(staged_mv[half:], dtype=np.float16).reshape(v_dst.shape)
                else:
                    k_np = dequantize_kv_3bit_g128_np(staged_mv[:half], k_dst.shape)
                    v_np = dequantize_kv_3bit_g128_np(staged_mv[half:], v_dst.shape)
                np.copyto(k_dst, k_np.astype(k_dst.dtype, copy=False))
                np.copyto(v_dst, v_np.astype(v_dst.dtype, copy=False))
            bank.release_slot(slot)

    def wait_for_layer_load(self, layer_name: str | int) -> bool:
        """Wait strictly for `layer_name`'s per-layer CUDA event (`O(1)` no-op on resident SWA layers)."""
        if isinstance(layer_name, str) and layer_name in self._swa_layer_names and self._swa_tail_resident:
            return True
        ev = self._layer_ready_events.pop(layer_name, None)
        if isinstance(layer_name, str):
            ev_s = self._staging_events.pop(layer_name, None)
            if ev is None:
                ev = ev_s
        if ev is not None and not isinstance(ev, bool):
            if self._cuda_stream is not None:
                import torch

                torch.cuda.current_stream(self._cuda_stream.device).wait_event(ev)
            else:
                ev.synchronize()
        return True

    def _prepare_paged_save_plan(self, meta: KVHawkConnectorMetadata) -> tuple[list[int], list[int], list[tuple[int, bytes]]]:
        """Verify BlockJack MACs and assign deterministic host slots once per step across all layers."""
        meta_id = id(meta)
        if self._verified_save_meta_id == meta_id and self._verified_save_plan is not None:
            return self._verified_save_plan

        gpu_blks: list[int] = []
        host_slots: list[int] = []
        sink_ops: list[tuple[int, bytes]] = []
        faulted = 0
        for op in meta.paged_saves:
            if not self.trail_guard.verify_entry(op.mac_trail, raise_on_fault=False):
                self._block_ids_with_load_errors.add(int(op.phys_blk))
                faulted += 1
                continue
            if self.keep_sink_block_bf16 and int(op.logical_blk) == 0:
                sink_ops.append((int(op.phys_blk), op.block_hash))
                continue
            slot = self._host_hash_to_slot.get(op.block_hash)
            if slot is None:
                slot = self._host_next_slot
                self._host_next_slot += 1
                self._host_hash_to_slot[op.block_hash] = slot
            gpu_blks.append(int(op.phys_blk))
            host_slots.append(slot)

        self._telemetry["blockjack_verified_saves"] += len(gpu_blks) + len(sink_ops)
        self._telemetry["blockjack_faulted_saves"] += faulted
        self._verified_save_meta_id = meta_id
        self._verified_save_plan = (gpu_blks, host_slots, sink_ops)
        self._save_step_t0 = time.perf_counter()
        return gpu_blks, host_slots, sink_ops

    def _save_paged_kv_layer(self, layer_name: str, kv_layer: Any, meta: KVHawkConnectorMetadata) -> int:
        """Quantize newly computed paged blocks to 3-bit WHT+Lloyd-Max (keeping sink block 0 lossless BF16)."""
        gpu_blks, host_slots, sink_ops = self._prepare_paged_save_plan(meta)
        if not gpu_blks and not sink_ops:
            return 0

        meta_l = self._ensure_host_pool(layer_name, kv_layer, max(1, self._host_next_slot))
        h_packed = self._host_packed[layer_name]
        h_rms = self._host_rms[layer_name]
        runs = self._contiguous_runs(host_slots)
        n_blks = len(gpu_blks)
        blk_dim = int(meta_l.get("block_dim", 1))

        first_t = kv_layer[0] if isinstance(kv_layer, (tuple, list)) else kv_layer
        is_cuda = bool(hasattr(first_t, "is_cuda") and first_t.is_cuda)

        if is_cuda:
            import torch

            dev = first_t.device
            if self._cuda_stream is None:
                self._cuda_stream = torch.cuda.Stream(device=dev)
            cur_stream = torch.cuda.current_stream(dev)
            # Wait for FlashAttention-2 on default stream to finish writing K/V to `kv_layer`
            self._cuda_stream.wait_stream(cur_stream)

            with torch.cuda.stream(self._cuda_stream):
                # 1. Save lossless BF16 attention-sink block(s) (logical block 0) via pooled pinned sink slab
                if sink_ops:
                    layer_sinks = self._host_bf16_sinks.setdefault(layer_name, {})
                    for pblk, bhash in sink_ops:
                        if bhash in layer_sinks:
                            continue
                        p_t = torch.tensor([pblk], dtype=torch.long, device=dev)
                        if isinstance(kv_layer, (tuple, list)) and len(kv_layer) == 2:
                            s_gpu = torch.stack(
                                (kv_layer[0].index_select(0, p_t), kv_layer[1].index_select(0, p_t)), dim=1
                            )
                        else:
                            s_gpu = kv_layer.index_select(blk_dim, p_t)
                        # Pooled pinned sink slab -> ZERO hot-path cudaHostAlloc per sink block!
                        s_cpu = self._alloc_host_sink_slot(layer_name, tuple(s_gpu.shape), s_gpu.dtype)
                        s_cpu.copy_(s_gpu, non_blocking=True)
                        layer_sinks[bhash] = s_cpu

                # 2. Quantize & async D2H offload 3-bit WHT+Lloyd-Max blocks (blocks 1..N-1)
                if n_blks > 0:
                    gpu_idx_t = torch.tensor(gpu_blks, dtype=torch.long, device=dev)
                    tok_dim_x = meta_l.get("token_dim_in_x")
                    h_mu = self._host_mu.get(layer_name)
                    if isinstance(kv_layer, (tuple, list)) and len(kv_layer) == 2:
                        kv_sel = torch.stack(
                            (kv_layer[0].index_select(0, gpu_idx_t), kv_layer[1].index_select(0, gpu_idx_t)), dim=1
                        )
                        packed_gpu, rms_gpu, mu_gpu = self._quantize_paged_kv_3bit_gpu(
                            kv_sel,
                            block_dim=0,
                            vecs_per_block=meta_l["vecs_per_block"],
                            head_dim=meta_l["head_dim"],
                            token_dim_in_x=tok_dim_x,
                        )
                    else:
                        kv_sel = kv_layer.index_select(blk_dim, gpu_idx_t)
                        packed_gpu, rms_gpu, mu_gpu = self._quantize_paged_kv_3bit_gpu(
                            kv_sel,
                            block_dim=blk_dim,
                            vecs_per_block=meta_l["vecs_per_block"],
                            head_dim=meta_l["head_dim"],
                            token_dim_in_x=tok_dim_x,
                        )

                    # ZERO synchronous `non_blocking=False` D2H stalls!
                    if len(runs) <= 64:
                        for r0, r1, d0 in runs:
                            d1 = d0 + (r1 - r0)
                            h_packed[r0:r1].copy_(packed_gpu[d0:d1], non_blocking=True)
                            h_rms[r0:r1].copy_(rms_gpu[d0:d1], non_blocking=True)
                            if h_mu is not None and mu_gpu is not None:
                                h_mu[r0:r1].copy_(mu_gpu[d0:d1], non_blocking=True)
                    else:
                        # Heavily fragmented (> 64 runs): 1 async D2H into pooled pinned slab + deferred scatter
                        mu_shape = meta_l.get("mu_rest_shape") if (h_mu is not None and mu_gpu is not None) else None
                        d2h_buf = self._get_host_d2h_staging(
                            layer_name, n_blks, meta_l["vecs_per_block"], meta_l["packed_dim"], mu_shape
                        )
                        d2h_buf["p"][:n_blks].copy_(packed_gpu, non_blocking=True)
                        d2h_buf["r"][:n_blks].copy_(rms_gpu, non_blocking=True)
                        if d2h_buf["m"] is not None and mu_gpu is not None:
                            d2h_buf["m"][:n_blks].copy_(mu_gpu, non_blocking=True)
                        self._deferred_d2h_scatters.append((layer_name, list(host_slots), n_blks))

                ev = self._reusable_save_events.get(layer_name)
                if ev is None:
                    ev = torch.cuda.Event()
                    self._reusable_save_events[layer_name] = ev
                ev.record(self._cuda_stream)
                self._save_events.append(ev)
        else:
            # Pure NumPy / CPU path (strict ZERO_TORCH_OK compatible)
            if n_blks > 0:
                g_idx_np = np.asarray(gpu_blks, dtype=np.int64)
                h_idx_np = np.asarray(host_slots, dtype=np.int64)
                if isinstance(kv_layer, (tuple, list)) and len(kv_layer) == 2:
                    x_np = np.stack((kv_layer[0][g_idx_np], kv_layer[1][g_idx_np]), axis=1)
                elif blk_dim == 0:
                    x_np = kv_layer[g_idx_np]
                else:
                    x_np = np.swapaxes(kv_layer[:, g_idx_np], 0, 1)
                x_np = x_np.reshape(n_blks, meta_l["vecs_per_block"], meta_l["head_dim"])
                packed_np, rms_np = quantize_paged_kv_3bit_wht_np(x_np)
                h_packed[h_idx_np] = packed_np
                h_rms[h_idx_np] = rms_np

        return n_blks * meta_l["bytes_per_block_3bit"] + len(sink_ops) * meta_l["bytes_per_block_bf16"]

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: Any,
        attn_metadata: Any = None,
        *,
        req_id: str = "default",
        layer_id: int = 0,
        is_swa: bool = False,
        quant_mode: int = QuantMode.THREE_BIT_G128,
        total_tokens: int = 0,
        **kwargs: Any,
    ) -> int:
        """Quantize and offload one layer's newly computed paged KV blocks (or legacy `.kvimage` buffer)."""
        meta = self._connector_metadata
        if isinstance(meta, KVHawkConnectorMetadata) and meta.paged_saves and req_id == "default":
            if layer_name in self._saved_layers_this_step:
                return 0
            self._saved_layers_this_step.add(layer_name)
            return self._save_paged_kv_layer(layer_name, kv_layer, meta)

        # Inside real vLLM v1 forward loops (e.g. decode steps with 0 new prompt blocks),
        # short-circuit in O(1) so decode maintains full FlashAttention-2 throughput.
        if _USING_REAL_VLLM_BASE and attn_metadata is not None and req_id == "default":
            return 0
        if req_id not in self._save_buffers:
            self._save_buffers[req_id] = []
            self._save_trails[req_id] = []
            self._save_meta[req_id] = {
                "quant_mode": int(quant_mode),
                "total_tokens": int(total_tokens),
                "swa_tail_tokens": 0,
                "n_global_layers": 0,
                "n_swa_layers": 0,
            }

        def _to_np(x: Any) -> np.ndarray:
            if hasattr(x, "detach"):
                return x.detach().float().cpu().numpy()
            return np.asarray(x, dtype=np.float32)

        tier = TierFlags.LOCAL if is_swa else TierFlags.GLOBAL
        if quant_mode == QuantMode.MLA_3B_FP16KPE:
            tier |= TierFlags.FP16_KPE
        elif quant_mode == QuantMode.BF16_FALLBACK:
            tier |= TierFlags.BF16_FALLBACK

        if isinstance(kv_layer, (tuple, list)) and len(kv_layer) == 2:
            k_np = _to_np(kv_layer[0])
            v_np = _to_np(kv_layer[1])
            # For SWA layers, strictly slice to trailing `<= swa_win` tokens (HND: [H, N, D])
            if is_swa and k_np.ndim >= 2 and k_np.shape[-2] > self.swa_win:
                k_np = k_np[..., -self.swa_win :, :]
                v_np = v_np[..., -self.swa_win :, :]
            seq_n = int(k_np.shape[-2]) if k_np.ndim >= 2 else int(total_tokens)
            if quant_mode == QuantMode.BF16_FALLBACK:
                payload = k_np.astype(np.float16).tobytes() + v_np.astype(np.float16).tobytes()
            else:
                payload = quantize_kv_3bit_g128_np(k_np) + quantize_kv_3bit_g128_np(v_np)
        elif isinstance(kv_layer, Mapping) and "c_kv" in kv_layer and "k_pe" in kv_layer:
            c_np = _to_np(kv_layer["c_kv"])
            kpe_np = _to_np(kv_layer["k_pe"])
            seq_n = int(c_np.shape[0])
            payload = quantize_mla_layer_v084_np(c_np, kpe_np, quant_mode=quant_mode)
        else:
            arr = _to_np(kv_layer)
            seq_n = int(arr.shape[0])
            payload = quantize_kv_3bit_g128_np(arr)

        self._save_buffers[req_id].append((int(layer_id), 0, int(tier), 0, payload))
        if is_swa:
            self._save_meta[req_id]["n_swa_layers"] += 1
            self._save_meta[req_id]["swa_tail_tokens"] = min(seq_n, self.swa_win)
        else:
            self._save_meta[req_id]["n_global_layers"] += 1
            if total_tokens <= 0:
                self._save_meta[req_id]["total_tokens"] = max(self._save_meta[req_id]["total_tokens"], seq_n)
        return len(payload)

    def clear_connector_metadata(self) -> None:
        self._saved_layers_this_step.clear()
        self._verified_save_meta_id = None
        self._verified_save_plan = None
        super().clear_connector_metadata()

    def wait_for_save(self, *, out_dir: str | Path | None = None) -> dict[str, str]:
        """Synchronize async 3-bit paged D2H offload and flush any staged legacy `.kvimage` buffers."""
        meta = self._connector_metadata
        if isinstance(meta, KVHawkConnectorMetadata) and meta.paged_saves and self._kv_caches:
            # Offload any layers not already saved per-layer by `save_kv_layer`
            # (handles vLLM 0.34.0 `ActiveKVConnector.post_forward` save lifecycle).
            for lname, kv_layer in self._kv_caches.items():
                if lname not in self._saved_layers_this_step:
                    self._saved_layers_this_step.add(lname)
                    self._save_paged_kv_layer(lname, kv_layer, meta)

        if self._verified_save_plan is not None:
            if self._save_events:
                self._save_events[-1].synchronize()
                self._save_events.clear()
            if self._deferred_d2h_scatters:
                import torch

                for lname, h_slots, n_b in self._deferred_d2h_scatters:
                    d2h_buf = self._host_d2h_staging.get(lname)
                    if d2h_buf is None:
                        continue
                    slot_t = torch.tensor(h_slots, dtype=torch.long)
                    self._host_packed[lname].index_copy_(0, slot_t, d2h_buf["p"][:n_b])
                    self._host_rms[lname].index_copy_(0, slot_t, d2h_buf["r"][:n_b])
                    if lname in self._host_mu and d2h_buf["m"] is not None:
                        self._host_mu[lname].index_copy_(0, slot_t, d2h_buf["m"][:n_b])
                self._deferred_d2h_scatters.clear()
            n_saved = len(self._verified_save_plan[0]) + len(self._verified_save_plan[2])
            t0 = getattr(self, "_save_step_t0", None)
            dt_ms = (time.perf_counter() - t0) * 1000.0 if t0 is not None else 0.0
            self._telemetry["total_blocks_saved"] += n_saved
            self._telemetry["num_save_steps"] += 1
            self._telemetry["save_ms_history"].append(round(dt_ms, 3))
            self._verified_save_meta_id = None
            self._verified_save_plan = None
            self._saved_layers_this_step.clear()
            # Keep telemetry strictly in memory during serving (ZERO sync disk JSON write in hot path).

        if not self._save_buffers:
            return {}

        target_dir = Path(out_dir) if out_dir is not None else self.store_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, str] = {}

        meta = self._connector_metadata
        save_trails_by_req: dict[str, list[BlockJackMACTrail]] = {}
        if isinstance(meta, KVHawkConnectorMetadata):
            for op in meta.saves:
                save_trails_by_req.setdefault(op.req_id, []).append(op.mac_trail)

        for req_id, pages in list(self._save_buffers.items()):
            info = self._save_meta[req_id]
            trails = save_trails_by_req.get(req_id, [])
            hdr = KVImageHeaderV084(
                arch_enum=self.arch_enum,
                quant_mode=info["quant_mode"],
                n_global_layers=info["n_global_layers"],
                n_swa_layers=info["n_swa_layers"],
                swa_win=self.swa_win,
                total_tokens=info["total_tokens"],
                swa_tail_tokens=info["swa_tail_tokens"],
            )
            out_path = target_dir / f"{req_id}.kvimage"
            write_kvimage_v084(
                out_path,
                header=hdr,
                pages=pages,
                mac_trails=trails,
                siphash_key=self.trail_guard.siphash_key,
            )
            written[req_id] = str(out_path)
            self._finished_sending.add(req_id)

            tracked = self._requests.get(req_id)
            if tracked is not None:
                self._prefix_index[tracked.prompt_hash] = {
                    "image_path": str(out_path),
                    "total_tokens": info["total_tokens"],
                    "swa_tail_tokens": info["swa_tail_tokens"],
                }

        self._save_buffers.clear()
        self._save_trails.clear()
        self._save_meta.clear()
        return written

    def get_finished(self, finished_req_ids: set[str] | Sequence[str]) -> tuple[set[str], set[str]]:
        """Return `(finished_sending, finished_recving)` and drain the sets."""
        req_set = set(finished_req_ids)
        done_send = self._finished_sending & req_set if req_set else set(self._finished_sending)
        done_recv = self._finished_recving & req_set if req_set else set(self._finished_recving)
        self._finished_sending -= done_send
        self._finished_recving -= done_recv
        return done_send, done_recv

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return physical block IDs rejected by BlockJack MAC or CRC32C verification."""
        return set(self._block_ids_with_load_errors)
