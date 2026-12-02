"""KVHawk v0.8.4 SGLang HiCache Offload Storage Adapter (`HiCacheStorage`).

Implements Spec 1 SGLang HiCache integration with:
  - `register_mem_pool_host(full_kv, window_sub_pool=None, indexer=None)`
  - `exist` & `batch_exists_v2` (synthesizing prefix continuity on `window_sub_pool`
    whenever the trailing `<= 512`-token SWA tail matches!)
  - `get` / `batch_get` (BlockJack `BlockJackMACTrail` + CRC32C verification +
    3-bit / MLA `220 B` / `324 B` unpacking)
  - `set` / `batch_set` (filters expired SWA blocks beyond `swa_win=512` tokens,
    writing `0 B` for expired SWA blocks)
  - `get_stats`

Zero-PyTorch guarantee:
    Uses Python stdlib + NumPy ONLY at module level. Importing this module NEVER
    imports `torch`, `triton`, `transformers`, `vllm`, or `sglang`.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .connector_wire import (
    BlockJackMACTrail,
    BlockJackTrailGuard,
    QuantMode,
    TierFlags,
    crc32c,
)
from .kv_block_guard import BlockJackFaultError
from .vllm_connector import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_SWA_WIN,
    HMA_GROUP_GLOBAL,
    HMA_GROUP_SWA,
    dequantize_kv_3bit_g128_np,
    dequantize_mla_layer_v084_np,
    quantize_kv_3bit_g128_np,
    quantize_mla_layer_v084_np,
)

SGLANG_HICACHE_SCHEMA = "kvhawk.sglang_hicache/v084"


# ---------------------------------------------------------------------------
# Graceful SGLang `HiCacheStorage` Base Shim (Zero-SGLang / Zero-PyTorch)
# ---------------------------------------------------------------------------
class HiCacheStorage:
    """Zero-PyTorch shim for `sglang.srt.mem_cache.hicache_storage.HiCacheStorage`."""

    def register_mem_pool_host(self, mem_pool_host: Any, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError

    def exist(self, key: str) -> bool:
        raise NotImplementedError

    def get(self, key: str, target_location: Any = None, target_sizes: Any = None) -> Any:
        raise NotImplementedError

    def set(self, key: str, value: Any = None, target_location: Any = None, target_sizes: Any = None) -> bool:
        raise NotImplementedError


@dataclass
class _StoredEntry:
    key: str
    pool_name: str
    quant_mode: int
    payload: bytes
    payload_crc32c: int
    shape: tuple[int, ...]
    is_mla: bool
    num_tokens: int
    mac_trail: BlockJackMACTrail


def _key_to_block_id(key: str) -> int:
    digest = hashlib.blake2s(key.encode("utf-8"), digest_size=4).digest()
    return struct.unpack("<I", digest)[0]


class KVHawkHiCacheStorage(HiCacheStorage):
    """SGLang `HiCacheStorage` backed by KVHawk 3-bit / MLA compression + BlockJack MAC."""

    def __init__(
        self,
        *,
        tenant_id: str = "default",
        block_size: int = DEFAULT_BLOCK_SIZE,
        swa_win: int = DEFAULT_SWA_WIN,
        siphash_key: bytes | None = None,
    ) -> None:
        self.tenant_id = str(tenant_id)
        self.block_size = int(block_size)
        self.swa_win = int(swa_win)
        self.trail_guard = BlockJackTrailGuard(siphash_key=siphash_key)

        self._full_kv_pool: Any = None
        self._window_sub_pool: Any = None
        self._indexer_pool: Any = None
        self._epoch: int = 1

        self._store: dict[str, _StoredEntry] = {}
        self._stats: dict[str, int] = {
            "sets_stored": 0,
            "expired_swa_blocks_dropped": 0,
            "expired_swa_bytes_saved": 0,
            "gets_hit": 0,
            "gets_miss": 0,
            "mac_faults_caught": 0,
            "crc_faults_caught": 0,
            "stored_payload_bytes": 0,
            "window_continuity_synthesized": 0,
        }

    def register_mem_pool_host(
        self,
        full_kv: Any,
        window_sub_pool: Any = None,
        indexer: Any = None,
    ) -> dict[str, bool]:
        """Register SGLang host memory pools (`full_kv`, `window_sub_pool`, `indexer`)."""
        self._full_kv_pool = full_kv
        self._window_sub_pool = window_sub_pool
        self._indexer_pool = indexer
        return {
            "full_kv": full_kv is not None,
            "window_sub_pool": window_sub_pool is not None,
            "indexer": indexer is not None,
        }

    def exist(self, key: str) -> bool:
        return key in self._store

    def batch_exists_v2(
        self,
        keys: Sequence[str],
        *,
        pool_name: str = "full_kv",
        swa_tail_keys: Sequence[str] | None = None,
    ) -> int:
        """Return contiguous matched prefix length.

        For `pool_name == "window_sub_pool"` (or when `swa_tail_keys` is provided):
        expired SWA blocks older than `swa_win` (512 tokens) are intentionally NOT stored.
        If all trailing SWA tail keys (`ceil(swa_win / block_size)`) exist in the store,
        synthesizes full prefix continuity (`len(keys)`) so SGLang's RadixAttention
        does not falsely truncate a valid hybrid prefix hit!
        """
        n = len(keys)
        if n == 0:
            return 0

        if pool_name == "window_sub_pool":
            n_tail = max(1, (self.swa_win + self.block_size - 1) // self.block_size)
            tail_slice = list(swa_tail_keys) if swa_tail_keys is not None else list(keys[-n_tail:])
            if tail_slice and all(k in self._store for k in tail_slice):
                self._stats["window_continuity_synthesized"] += 1
                return n
            return 0

        # Standard contiguous prefix scan on full_kv / indexer
        matched = 0
        for k in keys:
            if k in self._store:
                matched += 1
            else:
                break

        # If caller also supplies swa_tail_keys for a hybrid check, require tail match
        if matched > 0 and swa_tail_keys is not None:
            if not all(k in self._store for k in swa_tail_keys):
                return 0
        return matched

    @staticmethod
    def _to_numpy(val: Any) -> np.ndarray:
        if hasattr(val, "detach"):
            return val.detach().float().cpu().numpy()
        return np.asarray(val, dtype=np.float32)

    def set(
        self,
        key: str,
        value: Any = None,
        target_location: Any = None,
        target_sizes: Any = None,
        *,
        pool_name: str = "full_kv",
        token_offset: int = 0,
        total_tokens: int = 0,
        quant_mode: int = QuantMode.THREE_BIT_G128,
    ) -> bool:
        """Compress, MAC-sign, and store a KV block; drops expired SWA blocks beyond `swa_win`."""
        if pool_name == "window_sub_pool" and total_tokens > self.swa_win:
            cutoff = int(total_tokens) - self.swa_win
            if int(token_offset) + self.block_size <= cutoff:
                self._stats["expired_swa_blocks_dropped"] += 1
                return False

        is_mla = False
        num_tokens = self.block_size
        shape: tuple[int, ...] = ()

        if isinstance(value, Mapping) and "c_kv" in value and "k_pe" in value:
            is_mla = True
            c_np = self._to_numpy(value["c_kv"])
            k_np = self._to_numpy(value["k_pe"])
            num_tokens = int(c_np.shape[0])
            shape = (num_tokens, int(c_np.shape[1]), int(k_np.shape[1]))
            qmode = (
                int(quant_mode)
                if quant_mode in (QuantMode.MLA_3B_FULL, QuantMode.MLA_3B_FP16KPE, QuantMode.BF16_FALLBACK)
                else int(QuantMode.MLA_3B_FULL)
            )
            payload = quantize_mla_layer_v084_np(c_np, k_np, quant_mode=qmode)
        elif isinstance(value, (bytes, bytearray, memoryview)):
            qmode = int(quant_mode)
            payload = bytes(value)
            shape = (len(payload),)
        else:
            arr = self._to_numpy(value)
            shape = tuple(int(s) for s in arr.shape)
            qmode = int(quant_mode)
            if qmode == QuantMode.BF16_FALLBACK:
                payload = arr.astype(np.float16).tobytes()
            else:
                payload = quantize_kv_3bit_g128_np(arr)

        blk_id = _key_to_block_id(key)
        hma_grp = HMA_GROUP_SWA if pool_name == "window_sub_pool" else HMA_GROUP_GLOBAL
        tier_flag = int(TierFlags.LOCAL if hma_grp == HMA_GROUP_SWA else TierFlags.GLOBAL)
        trail = self.trail_guard.sign_entry(
            tenant_id=self.tenant_id,
            req_epoch=self._epoch,
            hma_group_id=hma_grp,
            logical_blk=blk_id,
            phys_blk=blk_id,
            flags=tier_flag,
        )
        c32 = crc32c(payload)
        self._store[key] = _StoredEntry(
            key=key,
            pool_name=pool_name,
            quant_mode=qmode,
            payload=payload,
            payload_crc32c=c32,
            shape=shape,
            is_mla=is_mla,
            num_tokens=num_tokens,
            mac_trail=trail,
        )
        self._stats["sets_stored"] += 1
        self._stats["stored_payload_bytes"] += len(payload)
        return True

    def batch_set(
        self,
        keys: Sequence[str],
        values: Sequence[Any],
        *,
        pool_name: str = "full_kv",
        token_offsets: Sequence[int] | None = None,
        total_tokens: int = 0,
        quant_mode: int = QuantMode.THREE_BIT_G128,
    ) -> list[bool]:
        """Batch-store KV blocks with automatic SWA-512 expired-block filtering."""
        if len(keys) != len(values):
            raise ValueError(f"keys/values length mismatch: {len(keys)} vs {len(values)}")
        if token_offsets is None:
            offsets = [i * self.block_size for i in range(len(keys))]
        else:
            offsets = list(token_offsets)
        eff_total = int(total_tokens) if total_tokens > 0 else len(keys) * self.block_size
        results: list[bool] = []
        for k, v, off in zip(keys, values, offsets):
            results.append(
                self.set(
                    k,
                    v,
                    pool_name=pool_name,
                    token_offset=off,
                    total_tokens=eff_total,
                    quant_mode=quant_mode,
                )
            )
        return results

    def get(
        self,
        key: str,
        target_location: Any = None,
        target_sizes: Any = None,
        *,
        raise_on_fault: bool = True,
    ) -> Any:
        """Verify BlockJack MAC + CRC32C and unpack 3-bit / MLA payload."""
        entry = self._store.get(key)
        if entry is None:
            self._stats["gets_miss"] += 1
            return None

        if not self.trail_guard.verify_entry(entry.mac_trail, raise_on_fault=False):
            self._stats["mac_faults_caught"] += 1
            if raise_on_fault:
                raise BlockJackFaultError(
                    f"HiCache BlockJack MAC fault on key={key!r}",
                    fault_class="hicache_mac_mismatch",
                )
            return None

        if crc32c(entry.payload) != entry.payload_crc32c:
            self._stats["crc_faults_caught"] += 1
            if raise_on_fault:
                raise BlockJackFaultError(
                    f"HiCache CRC32C fault on key={key!r}",
                    fault_class="hicache_crc_mismatch",
                )
            return None

        self._stats["gets_hit"] += 1
        if entry.is_mla:
            t, rank, rope_d = entry.shape
            c_kv, k_pe = dequantize_mla_layer_v084_np(
                entry.payload,
                num_tokens=t,
                kv_lora_rank=rank,
                qk_rope_head_dim=rope_d,
                quant_mode=entry.quant_mode,
            )
            return {"c_kv": c_kv, "k_pe": k_pe, "payload_bytes": len(entry.payload)}

        if len(entry.shape) == 1 and entry.shape[0] == len(entry.payload):
            return entry.payload

        if entry.quant_mode == QuantMode.BF16_FALLBACK:
            return np.frombuffer(entry.payload, dtype=np.float16).reshape(entry.shape).astype(np.float32)
        return dequantize_kv_3bit_g128_np(entry.payload, entry.shape)

    def batch_get(
        self,
        keys: Sequence[str],
        target_locations: Any = None,
        target_sizes: Any = None,
        *,
        raise_on_fault: bool = True,
    ) -> list[Any]:
        return [self.get(k, raise_on_fault=raise_on_fault) for k in keys]

    def get_stats(self) -> dict[str, Any]:
        return {
            **self._stats,
            "num_stored_keys": len(self._store),
            "swa_win": self.swa_win,
            "block_size": self.block_size,
        }
