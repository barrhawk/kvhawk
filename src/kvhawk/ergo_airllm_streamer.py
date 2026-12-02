"""Pure-Python/NumPy helpers for single-GPU AirLLM-style shard streaming of Amazon-FMR/Ergo (1.1T MoE).

Strictly ``ZERO_TORCH_OK``: imports only Python stdlib and NumPy.
Provides:
  - Verified ``Amazon-FMR/Ergo`` architectural constants (64 layers: 1 dense + 63 MoE;
    48 SWA-512 RoPE + 16 Global NoPE; 256 MXFP4 routed experts, top-8 + 1 shared).
  - Exact OCP MXFP4 (E2M1 low/high nibble + block-32 E8M0 scale) NumPy reference dequantizer.
  - KVHawk 3-bit Centered Global NoPE KV (g=128, 4 FP16/BF16 sinks, zero RoPE) NumPy reference.
  - Double-buffered ``ShardPrefetcher`` (``queue.Queue(maxsize=1)``) with immediate disk cleanup.
  - Active-expert DMA bandwidth & PCIe Gen4/Gen5 tok/s projection helpers.
"""

from __future__ import annotations

import os
import queue
import threading
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Sequence

import numpy as np

# Exact OCP MXFP4 E2M1 4-bit lookup table (sign bit = bit 3, exponent = bits 2..1, mantissa = bit 0)
MXFP4_E2M1_LUT: tuple[float, ...] = (
    +0.0,
    +0.5,
    +1.0,
    +1.5,
    +2.0,
    +3.0,
    +4.0,
    +6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


@dataclass(frozen=True)
class Ergo1TConfig:
    """Verified Amazon-FMR/Ergo 1.1T architecture specification (from HuggingFace config.json)."""

    repo_id: str = "Amazon-FMR/Ergo"
    vocab_size: int = 262_144
    hidden_size: int = 8_192
    num_hidden_layers: int = 64
    num_dense_blocks: int = 1
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    first_dense_intermediate_size: int = 32_768
    moe_intermediate_size: int = 4_096
    shared_intermediate_size: int = 8_192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 2.8284271247461903  # sqrt(8)
    local_attention_window: int = 512
    global_attention_every_n_layers: int = 4
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-12
    num_shards: int = 65

    def is_global_layer(self, layer_idx: int) -> bool:
        """Every 4th layer (1-indexed: 3, 7, 11, ..., 63) is Global NoPE full attention."""
        return (int(layer_idx) + 1) % self.global_attention_every_n_layers == 0

    def is_dense_layer(self, layer_idx: int) -> bool:
        """Layer 0 is dense MLP; layers 1..63 are 256-expert MoE."""
        return int(layer_idx) < self.num_dense_blocks

    def shard_filename(self, shard_idx_1based: int) -> str:
        """Return 1-based safetensors shard filename (1=embed/head, 2..65=layers 0..63)."""
        if not (1 <= int(shard_idx_1based) <= self.num_shards):
            raise ValueError(f"shard_idx_1based must be in [1, {self.num_shards}], got {shard_idx_1based}")
        return f"model-{int(shard_idx_1based):05d}-of-{self.num_shards:05d}.safetensors"

    def layer_to_shard(self, layer_idx: int) -> int:
        """Map layer_idx in [0, 63] to 1-based shard index [2, 65]."""
        if not (0 <= int(layer_idx) < self.num_hidden_layers):
            raise ValueError(f"layer_idx must be in [0, {self.num_hidden_layers - 1}], got {layer_idx}")
        return int(layer_idx) + 2

    def global_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if self.is_global_layer(i))

    def single_routed_expert_mxfp4_bytes(self) -> int:
        """Exact packed MXFP4 + E8M0 scale + output-norm bytes for 1 routed expert."""
        # up_proj: [4096, 4096] U8 + up_proj_scale: [4096, 256] U8
        up_bytes = self.moe_intermediate_size * (self.hidden_size // 2)
        up_scale_bytes = self.moe_intermediate_size * (self.hidden_size // 32)
        # down_proj: [8192, 2048] U8 + down_proj_scale: [8192, 128] U8
        down_bytes = self.hidden_size * (self.moe_intermediate_size // 2)
        down_scale_bytes = self.hidden_size * (self.moe_intermediate_size // 32)
        # expert_output_norm.scale: [8192] FP32
        norm_bytes = self.hidden_size * 4
        return up_bytes + up_scale_bytes + down_bytes + down_scale_bytes + norm_bytes


ERGO_1T_CONFIG = Ergo1TConfig()


def dequantize_mxfp4_np(blocks_u8: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """Reference NumPy OCP MXFP4 dequantizer matching HuggingFace transformers ``mxfp4.py``.

    Args:
        blocks_u8: ``uint8`` array of shape ``(..., out_dim, in_dim // 2)`` where each byte
            packs two E2M1 nibbles: low nibble (``& 0x0F``) at even indices ``0::2`` and
            high nibble (``>> 4``) at odd indices ``1::2``.
        scales_u8: ``uint8`` E8M0 exponent array of shape ``(..., out_dim, in_dim // 32)``,
            representing ``2 ** (int(scale) - 127)`` per 32-element block (16 bytes).

    Returns:
        ``float32`` array of shape ``(..., out_dim, in_dim)``.
    """
    blk = np.asarray(blocks_u8, dtype=np.uint8)
    scl = np.asarray(scales_u8, dtype=np.uint8)
    if blk.shape[:-1] != scl.shape[:-1]:
        raise ValueError(f"Prefix shape mismatch: blocks={blk.shape}, scales={scl.shape}")
    in_half = blk.shape[-1]
    n_groups = scl.shape[-1]
    if in_half != n_groups * 16:
        raise ValueError(
            f"Expected blocks last dim ({in_half}) == scales last dim ({n_groups}) * 16"
        )

    lut = np.asarray(MXFP4_E2M1_LUT, dtype=np.float32)
    blk_g = blk.reshape(*blk.shape[:-1], n_groups, 16)
    lo = lut[blk_g & 0x0F]
    hi = lut[blk_g >> 4]

    out = np.empty((*blk.shape[:-1], n_groups, 32), dtype=np.float32)
    out[..., 0::2] = lo
    out[..., 1::2] = hi

    exponents = scl.astype(np.int32) - 127
    scaled = np.ldexp(out, exponents[..., None])
    return scaled.reshape(*blk.shape[:-1], in_half * 2)


def quantize_dequantize_centered_3bit_np(
    x: np.ndarray,
    *,
    num_sinks: int = 4,
    group_size: int = 128,
) -> np.ndarray:
    """Reference NumPy KVHawk 3-bit Centered Global NoPE KV fake-quantizer.

    Operates on K or V of shape ``(B, H_kv, S, D)`` with zero RoPE rotation:
      - Keeps tokens ``0..num_sinks-1`` in exact unquantized precision.
      - For tokens ``num_sinks..S-1``:
          1. Subtracts per-head per-channel mean ``mu`` across the non-sink sequence
             (removes static DC bias in Global NoPE keys/values).
          2. Applies per-group (``group_size=128``) asymmetric 3-bit uniform quantization
             with 8 levels ``{0..7}``, then restores ``mu``.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, H, S, D), got shape {arr.shape}")
    b, h, s, d = arr.shape
    if d % group_size != 0:
        raise ValueError(f"head_dim ({d}) must be divisible by group_size ({group_size})")
    if s <= num_sinks:
        return arr.copy()

    out = arr.copy()
    body = arr[:, :, num_sinks:, :]  # (B, H, S_body, D)
    mu = body.mean(axis=2, keepdims=True)  # (B, H, 1, D)
    centered = body - mu

    n_groups = d // group_size
    cg = centered.reshape(b, h, s - num_sinks, n_groups, group_size)
    lo = cg.min(axis=-1, keepdims=True)
    hi = cg.max(axis=-1, keepdims=True)
    scale = np.maximum(hi - lo, 1e-8) / 7.0
    q = np.clip(np.rint((cg - lo) / scale), 0.0, 7.0)
    deq = (q * scale + lo).reshape(b, h, s - num_sinks, d) + mu
    out[:, :, num_sinks:, :] = deq
    return out


def global_nope_kv_bytes_per_token(
    cfg: Ergo1TConfig = ERGO_1T_CONFIG,
    *,
    group_size: int = 128,
) -> dict[str, float]:
    """Compute exact BF16 vs KVHawk 3-bit Global NoPE KV bytes/token across the 16 Global layers."""
    n_global = len(cfg.global_layer_indices())
    n_heads = cfg.num_key_value_heads
    d = cfg.head_dim
    # BF16: K + V = 2 tensors * n_heads * d * 2 bytes
    bf16_per_layer = 2 * n_heads * d * 2
    # 3-bit packed: (d * 3 / 8) bytes + 2 FP16 params (lo, scale) per group of g=128
    groups_per_head = d // group_size
    q3_per_vec = (d * 3) // 8 + groups_per_head * 4
    q3_per_layer = 2 * n_heads * q3_per_vec
    return {
        "num_global_layers": n_global,
        "bf16_bytes_per_token_per_layer": bf16_per_layer,
        "kvhawk_3bit_bytes_per_token_per_layer": q3_per_layer,
        "bf16_bytes_per_token_all_global": bf16_per_layer * n_global,
        "kvhawk_3bit_bytes_per_token_all_global": q3_per_layer * n_global,
        "compression_ratio": round(bf16_per_layer / float(q3_per_layer), 4),
    }


def project_expert_dma_bandwidth(
    mean_unique_experts_b1: float,
    mean_unique_experts_b8: float,
    cfg: Ergo1TConfig = ERGO_1T_CONFIG,
    full_shard_gib: float = 9.04,
) -> dict[str, float]:
    """Project single-GPU PCIe Gen4 (25 GB/s) and Gen5 (50 GB/s) tok/s from active-expert DMA."""
    expert_bytes = cfg.single_routed_expert_mxfp4_bytes()
    n_moe_layers = cfg.num_hidden_layers - cfg.num_dense_blocks
    full_shard_bytes = int(full_shard_gib * (1024**3))

    b1_bytes_per_layer = float(mean_unique_experts_b1) * expert_bytes
    b8_bytes_per_layer = float(mean_unique_experts_b8) * expert_bytes

    b1_total_gb = (b1_bytes_per_layer * n_moe_layers) / 1e9
    b8_total_gb = (b8_bytes_per_layer * n_moe_layers) / 1e9

    return {
        "single_expert_mxfp4_bytes": expert_bytes,
        "single_expert_mxfp4_mib": round(expert_bytes / (1024**2), 3),
        "full_shard_gib": full_shard_gib,
        "b1_dma_bytes_per_layer": int(round(b1_bytes_per_layer)),
        "b1_dma_mib_per_layer": round(b1_bytes_per_layer / (1024**2), 2),
        "b1_vs_full_shard_reduction": round(full_shard_bytes / max(b1_bytes_per_layer, 1.0), 2),
        "b1_total_63_moe_layers_gb": round(b1_total_gb, 3),
        "b1_pcie_gen4_25gbs_tok_s": round(25.0 / max(b1_total_gb, 1e-9), 3),
        "b1_pcie_gen5_50gbs_tok_s": round(50.0 / max(b1_total_gb, 1e-9), 3),
        "b8_dma_bytes_per_layer": int(round(b8_bytes_per_layer)),
        "b8_dma_mib_per_layer": round(b8_bytes_per_layer / (1024**2), 2),
        "b8_vs_full_shard_reduction": round(full_shard_bytes / max(b8_bytes_per_layer, 1.0), 2),
        "b8_total_63_moe_layers_gb": round(b8_total_gb, 3),
        "b8_pcie_gen4_25gbs_tok_s": round((8.0 * 25.0) / max(b8_total_gb, 1e-9), 3),
        "b8_pcie_gen5_50gbs_tok_s": round((8.0 * 50.0) / max(b8_total_gb, 1e-9), 3),
    }


class ShardPrefetcher:
    """Double-buffered 1-shard background prefetcher with immediate cleanup on release.

    Guarantees at most ``maxsize + 1`` (2) shards exist on local disk at any moment:
    the shard currently executing on GPU and the next shard being prefetched.
    """

    def __init__(
        self,
        shard_ids: Sequence[int],
        download_fn: Callable[[int], str],
        *,
        prefetch_depth: int = 1,
        delete_on_release: bool = True,
    ) -> None:
        self._shard_ids = list(shard_ids)
        self._download_fn = download_fn
        self._delete_on_release = bool(delete_on_release)
        self._q: queue.Queue[tuple[int, str] | BaseException | None] = queue.Queue(
            maxsize=max(1, int(prefetch_depth))
        )
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.downloaded_count: int = 0
        self.deleted_count: int = 0

    def _worker(self) -> None:
        try:
            for sid in self._shard_ids:
                if self._stop.is_set():
                    break
                path = self._download_fn(sid)
                self.downloaded_count += 1
                if self._stop.is_set():
                    self._safe_remove(path)
                    break
                self._q.put((sid, path))
            self._q.put(None)
        except BaseException as exc:  # pragma: no cover - surfaced to consumer
            self._q.put(exc)

    def _safe_remove(self, path: str) -> None:
        if not self._delete_on_release:
            return
        try:
            if path and os.path.exists(path):
                os.remove(path)
                self.deleted_count += 1
        except OSError:
            pass

    def __iter__(self) -> Iterator[tuple[int, str]]:
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                sid, path = item
                try:
                    yield sid, path
                finally:
                    self._safe_remove(path)
        finally:
            self._stop.set()
            # Drain any prefetched item left in queue so it is deleted too
            while True:
                try:
                    leftover = self._q.get_nowait()
                except queue.Empty:
                    break
                if isinstance(leftover, tuple):
                    self._safe_remove(leftover[1])
            if self._thread is not None:
                self._thread.join(timeout=5.0)
