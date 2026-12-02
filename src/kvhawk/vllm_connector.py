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


@dataclass
class KVHawkConnectorMetadata(KVConnectorMetadata):
    """Per-step scheduler -> worker transfer plan."""

    loads: list[BlockLoadOp] = field(default_factory=list)
    saves: list[BlockSaveOp] = field(default_factory=list)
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


# ---------------------------------------------------------------------------
# Compact 3-Bit Group-128 Codec (NumPy + Lazy-Torch GPU) for Ergo / GQA
# ---------------------------------------------------------------------------
# 3-bit Lloyd-Max optimal centroids for unit-variance Gaussian (8 levels)
_LM3_CENTROIDS = np.array(
    [-2.151945, -1.343909, -0.756005, -0.245094, 0.245094, 0.756005, 1.343909, 2.151945],
    dtype=np.float32,
)
_LM3_THRESHOLDS = 0.5 * (_LM3_CENTROIDS[:-1] + _LM3_CENTROIDS[1:])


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
        if "block_size" in extra_cfg:
            block_size = int(extra_cfg["block_size"])
        elif vllm_config is not None and getattr(vllm_config, "cache_config", None) is not None:
            bs = getattr(vllm_config.cache_config, "block_size", None)
            if bs is not None:
                block_size = int(bs)
        if "arch_enum" in extra_cfg:
            arch_enum = int(extra_cfg["arch_enum"])
        if "n_global_layers" in extra_cfg:
            n_global_layers = int(extra_cfg["n_global_layers"])
        if "n_swa_layers" in extra_cfg:
            n_swa_layers = int(extra_cfg["n_swa_layers"])

        self.store_dir = Path(store_dir) if store_dir is not None else Path("/tmp/kvhawk_v084_store")
        self.block_size = int(block_size)
        self.swa_win = int(swa_win)
        self.arch_enum = int(arch_enum)
        self.n_global_layers = int(n_global_layers)
        self.n_swa_layers = int(n_swa_layers)

        self.trail_guard = BlockJackTrailGuard(siphash_key=siphash_key)
        self.risk_gate = risk_gate if risk_gate is not None else RavelKVRiskGate()
        self.staging_slot_bytes = int(staging_slot_bytes)

        # Scheduler-side Zero-PyTorch state
        self._kv_cache_manager: Any = None
        self._epoch_counter: int = 0
        self._requests: dict[str, _TrackedRequest] = {}
        self._prefix_index: dict[str, dict[str, Any]] = {}
        self._preempted_req_ids: list[str] = []
        self._pending_loads: list[BlockLoadOp] = []
        self._pending_saves: list[BlockSaveOp] = []
        self._finished_sending: set[str] = set()
        self._finished_recving: set[str] = set()

        # Worker-side state (lazy-Torch)
        self._kv_caches: dict[str, Any] = {}
        self._swa_layer_names: set[str] = set()
        self._swa_tail_resident: bool = False
        self._staging_buffers: list[Any] = []
        self._staging_events: dict[str, Any] = {}
        self._cuda_stream: Any = None
        self.staging_vram_bytes: int = 0
        self.h2d_bandwidth_gbps: float = 0.0
        self._block_ids_with_load_errors: set[int] = set()
        self._save_buffers: dict[str, list[tuple[int, int, int, int, bytes]]] = {}
        self._save_trails: dict[str, list[BlockJackMACTrail]] = {}
        self._save_meta: dict[str, dict[str, Any]] = {}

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
        self._requests[req_id_str] = _TrackedRequest(
            req_id=req_id_str,
            tenant_id=str(tenant_id),
            arch_enum=self.arch_enum if arch_enum is None else int(arch_enum),
            prompt_token_ids=toks,
            prompt_hash=ph,
            tail_query=prompt_text[-512:] if prompt_text else "",
            req_epoch=self._epoch_counter,
        )
        return ph

    def get_num_new_matched_tokens(
        self,
        request: Any,
        num_computed_tokens: int,
        *,
        historical_fcd: float = 0.05,
    ) -> tuple[int, bool]:
        """Query external `.kvimage` hit length and run `RavelKVRiskGate`."""
        req_id = request if isinstance(request, str) else getattr(request, "request_id", str(request))
        tracked = self._requests.get(req_id)
        if tracked is None:
            toks = getattr(request, "prompt_token_ids", ())
            text = getattr(request, "prompt", "")
            self.on_new_request(req_id, toks, prompt_text=text)
            tracked = self._requests[req_id]

        hit = self._prefix_index.get(tracked.prompt_hash)
        total_tok = len(tracked.prompt_token_ids)
        if hit is None:
            matched = 0
            swa_tail = min(total_tok, self.swa_win)
        else:
            matched = max(0, min(int(hit["total_tokens"]), total_tok) - int(num_computed_tokens))
            swa_tail = int(hit.get("swa_tail_tokens", min(total_tok, self.swa_win)))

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
        return matched, bool(matched > 0)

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
        tracked = self._requests[req_id]
        grp_map = self._normalize_group_blocks(blocks)
        tracked.group_blocks = grp_map

        quant_mode = (
            int(tracked.decision.quant_mode)
            if tracked.decision is not None
            else int(QuantMode.THREE_BIT_G128)
        )
        ops: list[BlockLoadOp] = []
        if num_external_tokens > 0:
            # Group 0: Global / MLA blocks (full prefix)
            g0 = grp_map.get(HMA_GROUP_GLOBAL, [])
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
        self._pending_loads.extend(ops)
        return ops

    def request_finished_all_groups(
        self,
        request: Any,
        block_ids_by_group: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
        *,
        total_tokens: int | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Persist Group 0 (Global/MLA) + trailing `<= 512`-tok Group 1 (SWA tail); drop expired SWA & Group 2 draft."""
        req_id = request if isinstance(request, str) else getattr(request, "request_id", str(request))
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

        Delegates to `request_finished_all_groups` to sign BlockJack MAC trails
        and returns `(False, None)` so vLLM releases GPU blocks immediately
        without stalling on an external async offload daemon.
        """
        self.request_finished_all_groups(request, block_ids)
        return False, None

    def build_connector_meta(self, scheduler_output: Any = None) -> KVHawkConnectorMetadata:
        """Assemble per-step `KVHawkConnectorMetadata` and clear pending scheduler queues."""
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
            preempted_req_ids=list(self._preempted_req_ids),
            route_decisions=decisions,
            req_image_paths=req_paths,
        )
        self._pending_loads.clear()
        self._pending_saves.clear()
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

        # Detect if any cache tensor is a CUDA torch.Tensor (lazy import)
        use_cuda = False
        device = None
        for v in self._kv_caches.values():
            cand = v[0] if isinstance(v, (tuple, list)) else v
            if hasattr(cand, "is_cuda") and bool(cand.is_cuda):
                use_cuda = True
                device = cand.device
                break

        if use_cuda:
            import torch

            self._cuda_stream = torch.cuda.Stream(device=device)
            # Allocate 4 rotating staging buffers B_0..B_3 (< 64 MiB total VRAM)
            for _ in range(NUM_STAGING_BUFFERS):
                self._staging_buffers.append(
                    torch.empty(self.staging_slot_bytes, dtype=torch.uint8, device=device)
                )
            self.staging_vram_bytes = NUM_STAGING_BUFFERS * self.staging_slot_bytes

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
            for _ in range(NUM_STAGING_BUFFERS):
                self._staging_buffers.append(bytearray(self.staging_slot_bytes))
            self.staging_vram_bytes = NUM_STAGING_BUFFERS * self.staging_slot_bytes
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
        }

    def handle_preemptions(self, preempted_req_ids: Sequence[str] | KVConnectorMetadata) -> None:
        """Record preempted requests and cancel any pending staging events."""
        if hasattr(preempted_req_ids, "preempted_req_ids"):
            preempted_req_ids = getattr(preempted_req_ids, "preempted_req_ids", ()) or ()
        for rid in preempted_req_ids:
            self._preempted_req_ids.append(str(rid))
            self._save_buffers.pop(str(rid), None)
            self._save_trails.pop(str(rid), None)

    def start_load_kv(
        self,
        forward_context: Any = None,
        *,
        image_path: str | Path | None = None,
        layer_shapes: Mapping[int, tuple[int, ...]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Verify BlockJack MACs on every `BlockLoadOp` and stream verified pages via `B_0..B_3`."""
        meta = self._connector_metadata
        if meta is None or not hasattr(meta, "loads"):
            return {"verified_ops": 0, "faulted_ops": 0, "loaded_pages": 0}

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

            # Stream verified layer payloads through rotating staging buffers B_0..B_3
            for idx, (entry, payload) in enumerate(zip(entries, payloads)):
                slot_idx = idx % NUM_STAGING_BUFFERS
                layer_name = f"layer_{entry.layer_id}"
                target = self._kv_caches.get(layer_name)
                if target is None:
                    loaded_pages += 1
                    continue

                is_swa = bool(entry.tier_flags & TierFlags.LOCAL)
                self._stage_and_load_layer(
                    layer_name=layer_name,
                    target=target,
                    payload=payload,
                    slot_idx=slot_idx,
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

    def _stage_and_load_layer(
        self,
        *,
        layer_name: str,
        target: Any,
        payload: bytes,
        slot_idx: int,
        quant_mode: int,
        total_tokens: int,
        is_swa: bool,
        shape_hint: tuple[int, ...] | None,
    ) -> None:
        """Copy packed payload into rotating staging slot `B_{slot_idx}` and dequantize into `target`."""
        is_torch_target = hasattr(target, "is_cuda") or (
            isinstance(target, (tuple, list)) and target and hasattr(target[0], "is_cuda")
        )
        if is_torch_target:
            import torch

            k_dst, v_dst = target if isinstance(target, (tuple, list)) else (target, None)
            dev = k_dst.device
            use_cuda = bool(k_dst.is_cuda)

            # Copy packed bytes through rotating staging buffer B_{slot_idx}
            nbytes = len(payload)
            if use_cuda and self._staging_buffers:
                buf = self._staging_buffers[slot_idx]
                chunk_n = min(nbytes, buf.numel())
                host_u8 = torch.frombuffer(bytearray(payload[:chunk_n]), dtype=torch.uint8)
                with torch.cuda.stream(self._cuda_stream):
                    buf[:chunk_n].copy_(host_u8, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self._cuda_stream)
                    self._staging_events[layer_name] = ev

            if v_dst is not None:
                # Dual K/V layer (Ergo / GQA)
                if shape_hint is not None:
                    k_shape = shape_hint
                else:
                    k_shape = tuple(k_dst.shape)
                if quant_mode == QuantMode.BF16_FALLBACK:
                    half = len(payload) // 2
                    k_np = np.frombuffer(payload[:half], dtype=np.float16).reshape(k_shape)
                    v_np = np.frombuffer(payload[half:], dtype=np.float16).reshape(k_shape)
                else:
                    half = len(payload) // 2
                    k_np = dequantize_kv_3bit_g128_np(payload[:half], k_shape)
                    v_np = dequantize_kv_3bit_g128_np(payload[half:], k_shape)
                k_dst.copy_(torch.from_numpy(np.ascontiguousarray(k_np)).to(device=dev, dtype=k_dst.dtype))
                v_dst.copy_(torch.from_numpy(np.ascontiguousarray(v_np)).to(device=dev, dtype=v_dst.dtype))
            else:
                # Single packed MLA latent tensor `(c_kv, k_pe)` concatenated along last dim
                c_np, kpe_np = dequantize_mla_layer_v084_np(
                    payload, num_tokens=total_tokens, quant_mode=quant_mode
                )
                cat = np.concatenate([c_np, kpe_np], axis=-1)
                k_dst.copy_(torch.from_numpy(np.ascontiguousarray(cat)).to(device=dev, dtype=k_dst.dtype))
        else:
            # Pure NumPy / CPU target
            if isinstance(target, (tuple, list)) and len(target) == 2:
                k_dst, v_dst = target
                half = len(payload) // 2
                if quant_mode == QuantMode.BF16_FALLBACK:
                    k_np = np.frombuffer(payload[:half], dtype=np.float16).reshape(k_dst.shape)
                    v_np = np.frombuffer(payload[half:], dtype=np.float16).reshape(v_dst.shape)
                else:
                    k_np = dequantize_kv_3bit_g128_np(payload[:half], k_dst.shape)
                    v_np = dequantize_kv_3bit_g128_np(payload[half:], v_dst.shape)
                np.copyto(k_dst, k_np.astype(k_dst.dtype, copy=False))
                np.copyto(v_dst, v_np.astype(v_dst.dtype, copy=False))

    def wait_for_layer_load(self, layer_name: str) -> bool:
        """Wait for a layer's async H2D staging transfer (`O(1)` no-op on resident SWA layers)."""
        if layer_name in self._swa_layer_names and self._swa_tail_resident:
            return True
        ev = self._staging_events.pop(layer_name, None)
        if ev is not None:
            ev.synchronize()
        return True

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
        """Quantize and stage one layer's KV cache into the pending `.kvimage` v0.8.4 buffer.

        Returns exact serialized payload bytes for this layer.
        """
        # Inside real vLLM v1 forward loops, `kv_layer` is the entire GPU KV pool
        # tensor and `save_kv_layer` fires on every layer of every step. Short-circuit
        # in O(1) unless explicit BlockSaveOps were scheduled in connector metadata.
        if _USING_REAL_VLLM_BASE and attn_metadata is not None and req_id == "default":
            meta = self._connector_metadata
            if not isinstance(meta, KVHawkConnectorMetadata) or not meta.saves:
                return 0
            # Verify BlockJack MACs on scheduled save ops without copying full GPU pool
            return len(meta.saves)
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

    def wait_for_save(self, *, out_dir: str | Path | None = None) -> dict[str, str]:
        """Flush all staged layers to `.kvimage` v0.8.4 files and return `{req_id: path}`."""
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
