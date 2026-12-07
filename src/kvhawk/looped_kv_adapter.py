"""KVHawk v1.1.0 — Native Looped Transformer KV Adapter (`Inkling-2-Mini` / Archetype #5).

Pure-Python / NumPy (`ZERO_TORCH_OK`) geometry, 3-bit per-channel mean-centered
Lloyd-Max quantization (`g=128`, 4 FP16 sinks), cross-loop drift auditing,
`B=16` CoW `.kvskill` HBM accounting, and `LOCKS-SVD` rank-4 inter-loop
meta-KV page-in planning for native looped transformers such as
`thinkingmachines/Inkling-2-Mini` (24 physical layers, middle 12 layers
`6..17` looped `num_passes=3` times -> 48 virtual KV cache layers: 8 global
full-attention + 40 sliding-window `W=1024`, NoPE + learned relative bias,
short-conv K/V projections, L2-clipped Q/K, weightless value RMSNorm).

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
  Importing `kvhawk.looped_kv_adapter` NEVER imports `torch`, `triton`, or `transformers`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Any

import numpy as np

from kvhawk.decode_time_retrieval import LOCKSSVDIndex, PageScore


# ---------------------------------------------------------------------------
# 1. Exact Looped Transformer KV Geometry (Inkling-2-Mini & General Looped)
# ---------------------------------------------------------------------------

DEFAULT_SCONV_KERNEL_SIZE: int = 4
DEFAULT_SCONV_TAIL_STATES: int = DEFAULT_SCONV_KERNEL_SIZE - 1  # k - 1 = 3 boundary states


@dataclass(frozen=True, order=True)
class LoopedPageKey:
    """Canonical `(pass_id, layer_id, slot_index)` page address for looped transformers.

    Backward-compatible with standard single-pass models (`pass_id = 0`).
    For `Inkling-2-Mini` (24 physical layers -> 48 virtual KV caches):
      - `pass_id = 0`: physical layers `0..23` (`cache_idx 0..23`, preamble + loop Pass 1 + epilogue)
      - `pass_id = 1`: physical layers `6..17` (`cache_idx 24..35`, loop Pass 2)
      - `pass_id = 2`: physical layers `6..17` (`cache_idx 36..47`, loop Pass 3)
    """

    pass_id: int = 0
    layer_id: int = 0
    slot_index: int = 0

    @property
    def pass_layer(self) -> tuple[int, int]:
        return (self.pass_id, self.layer_id)


INKLING2_MINI_DEFAULT_CONFIG: dict[str, Any] = {
    "model_type": "inkling2_loop_text",
    "hidden_size": 2304,
    "num_hidden_layers": 24,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "swa_head_dim": 128,
    "swa_num_attention_heads": 24,
    "swa_num_key_value_heads": 8,
    "sliding_window_size": 1024,
    "local_layer_ids": [
        0, 1, 2, 3, 4,
        6, 7, 8, 9, 10,
        12, 13, 14, 15, 16,
        18, 19, 20, 21, 22,
    ],
    "d_rel": 16,
    "rel_extent": 1024,
    "sconv_kernel_size": 4,
    "qk_l2_clip_threshold": 22.627416997969522,
    "use_value_norm_no_gamma": True,
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "loop_config": {
        "core_start": 6,
        "core_end": 18,
        "num_passes": 3,
        "gate_rank": 64,
        "is_varloop": False,
    },
}


@dataclass(frozen=True)
class VirtualKVLayerSpec:
    """Descriptor for a single virtual KV cache slot in a looped transformer."""

    cache_idx: int
    physical_layer_idx: int
    segment: str  # "preamble" | "loop_core" | "epilogue"
    loop_pass: int  # 0 for preamble/epilogue; 1..num_passes for loop_core
    is_sliding: bool
    sliding_window: int | None
    cache_offset: int
    num_kv_heads: int
    head_dim: int


@dataclass(frozen=True)
class LoopedKVGeometry:
    """Complete KV cache geometry of a native looped transformer."""

    model_id: str
    hidden_size: int
    num_physical_layers: int
    core_start: int
    core_end: int
    num_passes: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    swa_num_key_value_heads: int
    swa_head_dim: int
    sliding_window_size: int
    local_layer_ids: tuple[int, ...]
    sconv_kernel_size: int = 4
    d_rel: int = 16
    rel_extent: int = 1024
    qk_l2_clip_threshold: float = 22.627416997969522
    use_value_norm_no_gamma: bool = True
    is_nope: bool = True
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8

    @classmethod
    def from_hf_config(
        cls,
        config: dict[str, Any],
        model_id: str = "thinkingmachines/Inkling-2-Mini",
    ) -> "LoopedKVGeometry":
        tc = config.get("text_config", config)
        lc = tc.get("loop_config", {})
        core_start = int(lc.get("core_start", tc.get("loop_layer_index_start", 6)))
        core_end = int(lc.get("core_end", tc.get("loop_layer_index_end", 18)))
        num_passes = int(lc.get("num_passes", tc.get("loop_num_passes", 3)))
        local_ids = tuple(int(x) for x in tc.get("local_layer_ids", []))
        return cls(
            model_id=model_id,
            hidden_size=int(tc["hidden_size"]),
            num_physical_layers=int(tc["num_hidden_layers"]),
            core_start=core_start,
            core_end=core_end,
            num_passes=num_passes,
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            swa_num_key_value_heads=int(tc.get("swa_num_key_value_heads", tc["num_key_value_heads"])),
            swa_head_dim=int(tc.get("swa_head_dim", tc["head_dim"])),
            sliding_window_size=int(tc.get("sliding_window_size", 1024)),
            local_layer_ids=local_ids,
            sconv_kernel_size=int(tc.get("sconv_kernel_size", 4)),
            d_rel=int(tc.get("d_rel", 16)),
            rel_extent=int(tc.get("rel_extent", 1024)),
            qk_l2_clip_threshold=float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
            use_value_norm_no_gamma=bool(tc.get("use_value_norm_no_gamma", True)),
            is_nope=True,
            n_routed_experts=int(tc.get("n_routed_experts", 128)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
        )

    @property
    def num_core_layers(self) -> int:
        return self.core_end - self.core_start

    @property
    def num_virtual_layers(self) -> int:
        return self.num_physical_layers + (self.num_passes - 1) * self.num_core_layers

    def virtual_layers(self) -> list[VirtualKVLayerSpec]:
        """Return exact HF `DynamicCache` layer layout (indices `0 .. num_virtual_layers-1`).

        Matches `Inkling2LoopTextModel.forward`:
          - `0 .. core_start-1`: preamble
          - `core_start .. core_end-1`: loop core Pass 1 (`cache_offset=0`)
          - `core_end .. num_physical_layers-1`: epilogue
          - `num_physical_layers + (p-2)*num_core_layers .. +num_core_layers-1`:
            loop core Pass `p` (`p = 2 .. num_passes`)
        """
        local_set = set(self.local_layer_ids)
        specs: list[VirtualKVLayerSpec] = []

        for phys in range(self.num_physical_layers):
            is_sliding = phys in local_set
            if phys < self.core_start:
                seg, lp = "preamble", 0
            elif phys < self.core_end:
                seg, lp = "loop_core", 1
            else:
                seg, lp = "epilogue", 0
            specs.append(
                VirtualKVLayerSpec(
                    cache_idx=phys,
                    physical_layer_idx=phys,
                    segment=seg,
                    loop_pass=lp,
                    is_sliding=is_sliding,
                    sliding_window=self.sliding_window_size if is_sliding else None,
                    cache_offset=0,
                    num_kv_heads=self.swa_num_key_value_heads if is_sliding else self.num_key_value_heads,
                    head_dim=self.swa_head_dim if is_sliding else self.head_dim,
                )
            )

        for p in range(2, self.num_passes + 1):
            cache_offset = self.num_physical_layers + (p - 2) * self.num_core_layers - self.core_start
            for phys in range(self.core_start, self.core_end):
                is_sliding = phys in local_set
                specs.append(
                    VirtualKVLayerSpec(
                        cache_idx=phys + cache_offset,
                        physical_layer_idx=phys,
                        segment="loop_core",
                        loop_pass=p,
                        is_sliding=is_sliding,
                        sliding_window=self.sliding_window_size if is_sliding else None,
                        cache_offset=cache_offset,
                        num_kv_heads=self.swa_num_key_value_heads if is_sliding else self.num_key_value_heads,
                        head_dim=self.swa_head_dim if is_sliding else self.head_dim,
                    )
                )
        return specs

    def full_attention_cache_indices(self) -> list[int]:
        return [s.cache_idx for s in self.virtual_layers() if not s.is_sliding]

    def sliding_attention_cache_indices(self) -> list[int]:
        return [s.cache_idx for s in self.virtual_layers() if s.is_sliding]

    def pass_cache_indices(self, pass_num: int) -> list[int]:
        if not (1 <= pass_num <= self.num_passes):
            raise ValueError(f"pass_num must be in [1, {self.num_passes}], got {pass_num}")
        return [s.cache_idx for s in self.virtual_layers() if s.segment == "loop_core" and s.loop_pass == pass_num]

    def core_physical_to_pass_cache_map(self) -> dict[int, list[int]]:
        """Map each looped physical layer `phys` -> `[cache_idx_pass1, cache_idx_pass2, ...]`."""
        out: dict[int, list[int]] = {p: [] for p in range(self.core_start, self.core_end)}
        for s in self.virtual_layers():
            if s.segment == "loop_core":
                out[s.physical_layer_idx].append(s.cache_idx)
        return out

    def post_pass1_cache_indices(self) -> list[int]:
        """Cache indices executed AFTER Loop Pass 1 finishes (Passes 2..R + Epilogue).

        These are the exact KV slots that can consume a newly paged-in `.kvimage`
        block triggered between Pass 1 and Pass 2 without re-running Preamble or Pass 1.
        """
        out: list[int] = []
        for s in self.virtual_layers():
            if (s.segment == "loop_core" and s.loop_pass >= 2) or s.segment == "epilogue":
                out.append(s.cache_idx)
        return out

    @property
    def sconv_tail_states(self) -> int:
        """Number of causal short-conv boundary states (`k - 1 = 3` for `sconv_kernel_size = 4`)."""
        return max(0, int(self.sconv_kernel_size) - 1)

    def pass_layer_to_cache_idx(self, pass_id: int, layer_id: int) -> int:
        """Map canonical `(pass_id, layer_id)` to exact HF `DynamicCache` virtual layer index.

        `pass_id = 0` covers all physical layers `0..num_physical_layers-1` (preamble, loop
        Pass 1, and epilogue). `pass_id in 1..num_passes-1` covers `core_start..core_end-1`.
        """
        if pass_id == 0:
            if not (0 <= layer_id < self.num_physical_layers):
                raise ValueError(
                    f"layer_id {layer_id} out of range [0, {self.num_physical_layers - 1}] for pass_id=0"
                )
            return int(layer_id)
        if not (1 <= pass_id < self.num_passes):
            raise ValueError(f"pass_id {pass_id} out of range [0, {self.num_passes - 1}]")
        if not (self.core_start <= layer_id < self.core_end):
            raise ValueError(
                f"layer_id {layer_id} out of looped core [{self.core_start}, {self.core_end - 1}] "
                f"for pass_id={pass_id}"
            )
        return self.num_physical_layers + (pass_id - 1) * self.num_core_layers + (layer_id - self.core_start)

    def cache_idx_to_pass_layer(self, cache_idx: int) -> tuple[int, int]:
        """Inverse of `pass_layer_to_cache_idx`: map virtual `cache_idx` -> `(pass_id, layer_id)`."""
        if not (0 <= cache_idx < self.num_virtual_layers):
            raise ValueError(f"cache_idx {cache_idx} out of range [0, {self.num_virtual_layers - 1}]")
        if cache_idx < self.num_physical_layers:
            return (0, int(cache_idx))
        rem = cache_idx - self.num_physical_layers
        pass_id = 1 + (rem // self.num_core_layers)
        layer_id = self.core_start + (rem % self.num_core_layers)
        return (int(pass_id), int(layer_id))

    def all_pass_layer_keys(self) -> list[tuple[int, int]]:
        """Return all `num_virtual_layers` unique `(pass_id, layer_id)` keys in `cache_idx` order."""
        return [self.cache_idx_to_pass_layer(i) for i in range(self.num_virtual_layers)]

    def make_looped_page_key(self, pass_id: int, layer_id: int, slot_index: int = 0) -> LoopedPageKey:
        """Validate `(pass_id, layer_id)` against geometry and return `LoopedPageKey`."""
        self.pass_layer_to_cache_idx(pass_id, layer_id)
        return LoopedPageKey(pass_id=int(pass_id), layer_id=int(layer_id), slot_index=int(slot_index))

    def effective_seq_len_for_layer(self, spec: VirtualKVLayerSpec, seq_len: int) -> int:
        if spec.is_sliding and spec.sliding_window is not None:
            return min(seq_len, spec.sliding_window)
        return seq_len

    def bf16_kv_bytes(self, seq_len: int, batch_size: int = 1) -> int:
        """Exact BF16 KV cache byte footprint across all virtual layers."""
        total = 0
        for s in self.virtual_layers():
            eff_n = self.effective_seq_len_for_layer(s, seq_len)
            # 2 tensors (K and V) * 2 bytes (BF16) * H_kv * D * eff_n
            total += batch_size * 2 * 2 * s.num_kv_heads * s.head_dim * eff_n
        return total

    def kvhawk_3bit_layer_bytes(
        self,
        num_kv_heads: int,
        head_dim: int,
        seq_len: int,
        group_size: int = 128,
        n_sinks: int = 4,
    ) -> int:
        """Exact byte cost for ONE virtual layer's K+V in KVHawk 3-bit mean-centered Lloyd-Max."""
        if seq_len <= 0:
            return 0
        sinks = min(seq_len, n_sinks)
        body = max(0, seq_len - sinks)
        # Sinks in FP16: K + V
        sink_bytes = 2 * 2 * num_kv_heads * head_dim * sinks
        if body == 0:
            return sink_bytes
        # Per-channel FP16 mean for K and V: 2 tensors * 2 bytes * H_kv * D
        mean_bytes = 2 * 2 * num_kv_heads * head_dim
        # 3-bit packed indices: ceil(body * H_kv * D * 3 / 8) per tensor, 2 tensors
        elems_per_tensor = body * num_kv_heads * head_dim
        packed_bytes = 2 * ((elems_per_tensor * 3 + 7) // 8)
        # Per-group FP16 scale (group along head_dim or token-group of size group_size)
        # When group_size == head_dim (128), 1 FP16 scale per (head, token) per tensor.
        n_groups = math.ceil(elems_per_tensor / max(1, group_size))
        scale_bytes = 2 * 2 * n_groups
        return sink_bytes + mean_bytes + packed_bytes + scale_bytes

    def kvhawk_3bit_kv_bytes(
        self,
        seq_len: int,
        group_size: int = 128,
        n_sinks: int = 4,
        batch_size: int = 1,
        cow_shared_base: bool = False,
        private_suffix_len: int = 0,
    ) -> int:
        """Exact KVHawk 3-bit HBM footprint across all 48 virtual layers.

        When `cow_shared_base=True`:
          - Shared base (`seq_len` tokens) is stored ONCE in 3-bit across all 48 virtual layers.
          - Each of `batch_size` slots stores ONLY its private suffix (`private_suffix_len` tokens)
            in BF16 (live suffix pool).
        """
        specs = self.virtual_layers()
        if not cow_shared_base:
            per_slot = sum(
                self.kvhawk_3bit_layer_bytes(
                    s.num_kv_heads,
                    s.head_dim,
                    self.effective_seq_len_for_layer(s, seq_len),
                    group_size=group_size,
                    n_sinks=n_sinks,
                )
                for s in specs
            )
            return batch_size * per_slot

        shared_base_bytes = sum(
            self.kvhawk_3bit_layer_bytes(
                s.num_kv_heads,
                s.head_dim,
                self.effective_seq_len_for_layer(s, seq_len),
                group_size=group_size,
                n_sinks=n_sinks,
            )
            for s in specs
        )
        private_bytes = 0
        if private_suffix_len > 0:
            for s in specs:
                eff_priv = self.effective_seq_len_for_layer(s, private_suffix_len)
                private_bytes += batch_size * 2 * 2 * s.num_kv_heads * s.head_dim * eff_priv
        return shared_base_bytes + private_bytes


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Per-Channel Mean-Centered 3-Bit Lloyd-Max Codec (g=128)
# ---------------------------------------------------------------------------

def solve_gaussian_lloyd_max_3bit(n_iters: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 8-level optimal Lloyd-Max centroids & thresholds for N(0, 1)."""
    # High-resolution Gauss-grid quadrature on [-6, 6]
    xs = np.linspace(-6.0, 6.0, 24001, dtype=np.float64)
    pdf = np.exp(-0.5 * xs * xs) / math.sqrt(2.0 * math.pi)
    centroids = np.array([-2.15, -1.34, -0.76, -0.25, 0.25, 0.76, 1.34, 2.15], dtype=np.float64)
    for _ in range(n_iters):
        thresholds = 0.5 * (centroids[:-1] + centroids[1:])
        edges = np.concatenate(([-np.inf], thresholds, [np.inf]))
        new_c = np.empty_like(centroids)
        for k in range(8):
            mask = (xs >= edges[k]) & (xs < edges[k + 1])
            w = pdf[mask]
            denom = float(w.sum())
            new_c[k] = float((xs[mask] * w).sum() / denom) if denom > 0 else centroids[k]
        if np.max(np.abs(new_c - centroids)) < 1e-9:
            centroids = new_c
            break
        centroids = new_c
    thresholds = 0.5 * (centroids[:-1] + centroids[1:])
    return centroids.astype(np.float32), thresholds.astype(np.float32)


LLOYD_MAX_3BIT_CENTROIDS, LLOYD_MAX_3BIT_THRESHOLDS = solve_gaussian_lloyd_max_3bit()


@dataclass
class QuantizedKV3BitTensor:
    """Packed 3-bit per-channel mean-centered Lloyd-Max KV tensor (`ZERO_TORCH_OK`)."""

    shape: tuple[int, int, int]  # (H_kv, N, D)
    group_size: int
    n_sinks: int
    sinks_fp16: np.ndarray  # (H_kv, n_sinks_eff, D) float16
    channel_mean_fp16: np.ndarray  # (H_kv, 1, D) float16
    scales_fp16: np.ndarray  # (H_kv, N_body, n_groups_per_tok) float16
    packed_bytes: bytes  # exact 3-bit bitstream for body indices

    @property
    def total_bytes(self) -> int:
        return (
            self.sinks_fp16.nbytes
            + self.channel_mean_fp16.nbytes
            + self.scales_fp16.nbytes
            + len(self.packed_bytes)
        )

    def sha256(self) -> str:
        h = hashlib.sha256()
        h.update(self.sinks_fp16.tobytes())
        h.update(self.channel_mean_fp16.tobytes())
        h.update(self.scales_fp16.tobytes())
        h.update(self.packed_bytes)
        return h.hexdigest()


def pack_3bit_indices_np(indices: np.ndarray) -> bytes:
    """Pack uint8 array of values in [0, 7] into a tight 3-bit bitstream (8 values -> 3 bytes)."""
    flat = np.asarray(indices, dtype=np.uint8).reshape(-1) & 0x7
    n = flat.size
    pad = (-n) % 8
    if pad:
        flat = np.concatenate((flat, np.zeros(pad, dtype=np.uint8)))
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
    b0 = (packed24 & 0xFF).astype(np.uint8)
    b1 = ((packed24 >> 8) & 0xFF).astype(np.uint8)
    b2 = ((packed24 >> 16) & 0xFF).astype(np.uint8)
    out = np.stack((b0, b1, b2), axis=-1).reshape(-1)
    return out.tobytes()


def unpack_3bit_indices_np(packed: bytes, count: int) -> np.ndarray:
    """Unpack tight 3-bit bitstream back into `count` uint8 values in [0, 7]."""
    if count == 0:
        return np.empty(0, dtype=np.uint8)
    raw = np.frombuffer(packed, dtype=np.uint8).reshape(-1, 3).astype(np.uint32)
    packed24 = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
    vals = np.stack(
        [
            (packed24 >> (3 * k)) & 0x7
            for k in range(8)
        ],
        axis=-1,
    ).reshape(-1)
    return vals[:count].astype(np.uint8)


def quantize_kv_3bit_meancentered_np(
    x: np.ndarray,
    *,
    group_size: int = 128,
    n_sinks: int = 4,
    centroids: np.ndarray = LLOYD_MAX_3BIT_CENTROIDS,
    thresholds: np.ndarray = LLOYD_MAX_3BIT_THRESHOLDS,
) -> QuantizedKV3BitTensor:
    """Quantize `(H_kv, N, D)` float KV tensor using per-channel mean-centered 3-bit Lloyd-Max."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (H_kv, N, D), got shape {arr.shape}")
    H, N, D = arr.shape
    if D % group_size != 0:
        raise ValueError(f"head_dim {D} must be divisible by group_size {group_size}")

    sinks_eff = min(N, n_sinks)
    sinks_fp16 = arr[:, :sinks_eff, :].astype(np.float16)
    body = arr[:, sinks_eff:, :]
    N_body = body.shape[1]

    if N_body == 0:
        return QuantizedKV3BitTensor(
            shape=(H, N, D),
            group_size=group_size,
            n_sinks=n_sinks,
            sinks_fp16=sinks_fp16,
            channel_mean_fp16=np.zeros((H, 1, D), dtype=np.float16),
            scales_fp16=np.zeros((H, 0, D // group_size), dtype=np.float16),
            packed_bytes=b"",
        )

    ch_mean = body.mean(axis=1, keepdims=True)  # (H, 1, D)
    ch_mean_fp16 = ch_mean.astype(np.float16)
    centered = body - ch_mean_fp16.astype(np.float32)

    n_groups = D // group_size
    grouped = centered.reshape(H, N_body, n_groups, group_size)
    # RMS std per group (optimal for Gaussian Lloyd-Max codebook)
    scales = np.sqrt(np.mean(grouped * grouped, axis=-1, keepdims=True) + 1e-12)
    scales_fp16 = scales.squeeze(-1).astype(np.float16)
    scales_eff = np.maximum(scales_fp16.astype(np.float32), 1e-6)[..., None]

    normed = grouped / scales_eff
    idx = np.searchsorted(thresholds, normed).astype(np.uint8)
    packed = pack_3bit_indices_np(idx)

    return QuantizedKV3BitTensor(
        shape=(H, N, D),
        group_size=group_size,
        n_sinks=n_sinks,
        sinks_fp16=sinks_fp16,
        channel_mean_fp16=ch_mean_fp16,
        scales_fp16=scales_fp16,
        packed_bytes=packed,
    )


def dequantize_kv_3bit_meancentered_np(
    q: QuantizedKV3BitTensor,
    *,
    centroids: np.ndarray = LLOYD_MAX_3BIT_CENTROIDS,
) -> np.ndarray:
    """Reconstruct `(H_kv, N, D)` float32 tensor from `QuantizedKV3BitTensor`."""
    H, N, D = q.shape
    sinks_eff = q.sinks_fp16.shape[1]
    N_body = N - sinks_eff
    out = np.empty((H, N, D), dtype=np.float32)
    if sinks_eff > 0:
        out[:, :sinks_eff, :] = q.sinks_fp16.astype(np.float32)
    if N_body > 0:
        n_groups = D // q.group_size
        idx = unpack_3bit_indices_np(q.packed_bytes, H * N_body * D).reshape(
            H, N_body, n_groups, q.group_size
        )
        vals = centroids[idx] * q.scales_fp16.astype(np.float32)[..., None]
        body = vals.reshape(H, N_body, D) + q.channel_mean_fp16.astype(np.float32)
        out[:, sinks_eff:, :] = body
    return out


# ---------------------------------------------------------------------------
# 3. Looped-Core K/V Outlier & Cross-Loop Drift Metrics (ZERO_TORCH_OK)
# ---------------------------------------------------------------------------

def compute_tensor_outlier_metrics_np(x: np.ndarray, n_sinks: int = 4) -> dict[str, float]:
    """Audit max_abs, excess kurtosis, channel bias ratio, and sink/body L2 ratio."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (H, N, D), got {arr.shape}")
    H, N, D = arr.shape
    flat = arr.reshape(-1)
    mean = float(flat.mean())
    var = float(np.mean((flat - mean) ** 2))
    kurtosis = float(np.mean((flat - mean) ** 4) / (var * var + 1e-12)) if var > 1e-12 else 0.0
    max_abs = float(np.max(np.abs(flat))) if flat.size else 0.0

    # Channel bias: max(|channel_mean|) / median(channel_std) over (H, D) channels
    ch_mean = np.abs(arr.mean(axis=1))  # (H, D)
    ch_std = arr.std(axis=1)  # (H, D)
    med_std = float(np.median(ch_std)) + 1e-8
    channel_bias_ratio = float(np.max(ch_mean) / med_std)

    # Sink vs body L2 norm ratio
    sinks_eff = min(N, n_sinks)
    if N > sinks_eff and sinks_eff > 0:
        sink_l2 = float(np.linalg.norm(arr[:, :sinks_eff, :], axis=-1).mean())
        body_l2 = float(np.linalg.norm(arr[:, sinks_eff:, :], axis=-1).mean()) + 1e-8
        sink_body_l2_ratio = sink_l2 / body_l2
    else:
        sink_body_l2_ratio = 1.0

    return {
        "max_abs": round(max_abs, 4),
        "kurtosis": round(kurtosis, 4),
        "channel_bias_ratio": round(channel_bias_ratio, 4),
        "sink_body_l2_ratio": round(sink_body_l2_ratio, 4),
    }


def compute_cross_loop_drift_np(x_pass1: np.ndarray, x_pass_r: np.ndarray) -> dict[str, float]:
    """Compute token-wise cosine similarity and relative L2 drift between Pass 1 and Pass r."""
    a = np.asarray(x_pass1, dtype=np.float32)
    b = np.asarray(x_pass_r, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    dot = np.sum(a * b, axis=-1)
    na = np.linalg.norm(a, axis=-1) + 1e-8
    nb = np.linalg.norm(b, axis=-1) + 1e-8
    cos = dot / (na * nb)
    rel_l2 = float(np.linalg.norm(b - a) / (np.linalg.norm(a) + 1e-8))
    return {
        "mean_cosine": round(float(cos.mean()), 6),
        "min_cosine": round(float(cos.min()), 6),
        "rel_l2_drift": round(rel_l2, 6),
    }


# ---------------------------------------------------------------------------
# 4. Inter-Loop Meta-KV Page-In Planner (LOCKS-SVD Rank-4 between Pass 1 & 2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InterLoopPageInPlan:
    """Execution plan for paging a missing `.kvimage` block mid-loop (between Pass 1 and Pass 2)."""

    selected_pages: list[PageScore]
    target_cache_indices: list[int]
    skipped_prefix_virtual_layers: int
    total_virtual_layers: int
    prefill_layer_compute_saved_pct: float
    query_latency_ms: float
    page_in_triggered: bool
    entropy_nats: float | None = None


class InterLoopPageInPlanner:
    """Coordinates `LOCKS-SVD` (rank-4 Int8) page selection between Pass 1 and Pass 2.

    In a native looped transformer (`Inkling-2-Mini`), Pass 1 (`layers 6..17`,
    `cache[6..17]`) produces intermediate hidden states and message residuals
    BEFORE Pass 2 (`cache[24..35]`), Pass 3 (`cache[36..47]`), and Epilogue
    (`cache[18..23]`) execute. This planner indexes `.kvimage` pages using
    `LOCKSSVDIndex` (rank-4 Int8) and emits an `InterLoopPageInPlan` specifying
    which missing pages to mount into `post_pass1_cache_indices()` mid-forward.
    """

    def __init__(
        self,
        geometry: LoopedKVGeometry,
        *,
        rank: int = 4,
        entropy_threshold_nats: float = 0.0,
    ) -> None:
        self.geometry = geometry
        self.index = LOCKSSVDIndex(rank=rank)
        self.entropy_threshold_nats = float(entropy_threshold_nats)

    def register_page(
        self,
        page_id: str,
        pass1_vectors: np.ndarray,
        *,
        file_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Index a `.kvimage` page using its Pass-1 K/hidden vectors `(N_tok, D)`."""
        self.index.add_page(
            page_id=page_id,
            file_path=file_path or page_id,
            vectors=pass1_vectors,
            metadata=metadata or {},
        )

    def plan_inter_loop_mount(
        self,
        pass1_query_vectors: np.ndarray,
        *,
        top_k: int = 1,
        entropy_nats: float | None = None,
        agg: str = "top2_mean",
    ) -> InterLoopPageInPlan:
        """Select missing `.kvimage` page(s) between Pass 1 and Pass 2."""
        triggered = True
        if entropy_nats is not None and entropy_nats < self.entropy_threshold_nats:
            triggered = False

        if not triggered or len(self.index) == 0:
            scores: list[PageScore] = []
            lat_ms = 0.0
        else:
            scores, lat_ms = self.index.query(pass1_query_vectors, top_k=top_k, agg=agg)

        target_indices = self.geometry.post_pass1_cache_indices() if triggered and scores else []
        # Preamble (6) + Pass 1 (12) = 18 of 48 virtual layers already completed
        skipped = self.geometry.core_start + self.geometry.num_core_layers
        total_v = self.geometry.num_virtual_layers
        saved_pct = round(100.0 * skipped / max(1, total_v), 2)

        return InterLoopPageInPlan(
            selected_pages=scores,
            target_cache_indices=target_indices,
            skipped_prefix_virtual_layers=skipped,
            total_virtual_layers=total_v,
            prefill_layer_compute_saved_pct=saved_pct,
            query_latency_ms=round(lat_ms, 4),
            page_in_triggered=bool(triggered and scores),
            entropy_nats=entropy_nats,
        )
