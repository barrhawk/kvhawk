"""KVHawk v1.2.0 — SpecStream (KVH-249): Overlapped PCIe `.kvimage` Chunk Streaming
+ Multi-Query Online-LSE Speculative Verification.

Eliminates host-to-device (H2D) `.kvimage` mount latency by overlapping pinned-memory
PCIe 3-bit KV chunk streaming on a dedicated CUDA DMA stream directly behind
multi-query online log-sum-exp (LSE) speculative draft verification (`gamma` draft
tokens verified simultaneously per chunk).

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
    Top-level imports use Python standard library + NumPy ONLY. `torch` and `triton`
    are NEVER imported at module load.

Core Components:
    1. `SpecStreamConfig` & `SpecStreamChunkSchedule`:
       - Double-buffered (ping-pong) pinned-memory `.kvimage` H2D chunk planner.
       - Enforces strict slot disjointness during concurrent DMA + compute, causal
         event synchronization (DMA-done before compute; compute-done before slot
         overwrite), and exact 3-bit vs BF16 byte accounting.
    2. Multi-Query Online-LSE Partial-Attention Merge (`OnlineLSEState`,
       `online_lse_chunk_update`, `merge_lse_states`, `verify_speculative_chunks_numpy`):
       - Numerically stable FlashDecoding / Milakov-Gimelshein online softmax merge
         for `Q_len = gamma + 1` speculative queries across streamed KV chunks +
         causal draft self-attention.
       - Bit-exact TurboQuant 3-bit Lloyd-Max + Walsh-Hadamard `.kvimage` chunk
         packer/unpacker (pure NumPy) with unquantized attention-sink preservation.
    3. `OverlapTelemetry`:
       - Computes exact H2D latency hidden (`ms` and `%`), PCIe bandwidth utilization
         (`GB/s`), speculative acceptance rate (`alpha`), mean tokens/step, and
         effective TTFT / throughput speedups over serialized mount + decode.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

SPECSTREAM_DMA_SCHEMA: str = "kvhawk.specstream_dma/v1"

# Optimal 3-bit (8-level) Lloyd-Max centroids for unit Gaussian N(0, 1)
# applied after orthogonal Walsh-Hadamard rotation (KVHawk TurboQuant 3-bit).
TURBOQUANT_3BIT_CENTROIDS: tuple[float, ...] = (
    -2.1519,
    -1.3439,
    -0.7560,
    -0.2451,
    0.2451,
    0.7560,
    1.3439,
    2.1519,
)
_TURBOQUANT_3BIT_CENTROIDS_F32 = np.asarray(TURBOQUANT_3BIT_CENTROIDS, dtype=np.float32)
# Decision boundaries = midpoints between adjacent centroids
_TURBOQUANT_3BIT_BOUNDS_F32 = 0.5 * (
    _TURBOQUANT_3BIT_CENTROIDS_F32[:-1] + _TURBOQUANT_3BIT_CENTROIDS_F32[1:]
)


@dataclass(frozen=True)
class SpecStreamConfig:
    """Configuration for double-buffered `.kvimage` PCIe DMA + speculative verification."""

    num_layers: int = 28
    num_q_heads: int = 28
    num_kv_heads: int = 4
    head_dim: int = 128
    seq_len: int = 8192
    chunk_tokens: int = 1024
    gamma: int = 6
    num_buffers: int = 2
    bits: int = 3
    sink_tokens: int = 4
    pcie_bandwidth_gbps: float = 16.0
    use_hadamard_lloyd_max: bool = True

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.num_q_heads < 1 or self.num_kv_heads < 1:
            raise ValueError("num_q_heads and num_kv_heads must be >= 1")
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})"
            )
        if self.head_dim < 8 or self.head_dim % 8 != 0:
            raise ValueError(f"head_dim must be a multiple of 8 >= 8, got {self.head_dim}")
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {self.seq_len}")
        if self.chunk_tokens < 1:
            raise ValueError(f"chunk_tokens must be >= 1, got {self.chunk_tokens}")
        if self.gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {self.gamma}")
        if self.num_buffers < 2:
            raise ValueError(
                f"num_buffers must be >= 2 for double-buffered overlap, got {self.num_buffers}"
            )
        if self.bits not in (2, 3, 4):
            raise ValueError(f"bits must be in (2, 3, 4), got {self.bits}")
        if self.sink_tokens < 0:
            raise ValueError(f"sink_tokens must be >= 0, got {self.sink_tokens}")
        if self.pcie_bandwidth_gbps <= 0.0:
            raise ValueError(
                f"pcie_bandwidth_gbps must be > 0, got {self.pcie_bandwidth_gbps}"
            )

    @property
    def gqa_group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def num_chunks(self) -> int:
        return math.ceil(self.seq_len / self.chunk_tokens)

    @property
    def bytes_per_vector_bf16(self) -> int:
        return self.head_dim * 2

    @property
    def bytes_per_vector_packed(self) -> int:
        # Packed quantized indices (head_dim * bits // 8) + 2 bytes FP16 L2 norm
        return (self.head_dim * self.bits) // 8 + 2

    @property
    def bytes_per_token_bf16_per_layer(self) -> int:
        # K and V tensors, each (num_kv_heads, head_dim) in BF16 (2 bytes)
        return 2 * self.num_kv_heads * self.bytes_per_vector_bf16

    @property
    def bytes_per_token_packed_per_layer(self) -> int:
        # K and V tensors, each (num_kv_heads, packed_bytes_per_vector)
        return 2 * self.num_kv_heads * self.bytes_per_vector_packed

    @property
    def bytes_per_token_bf16(self) -> int:
        return self.num_layers * self.bytes_per_token_bf16_per_layer

    @property
    def bytes_per_token_packed(self) -> int:
        return self.num_layers * self.bytes_per_token_packed_per_layer

    @property
    def total_bf16_bytes(self) -> int:
        return self.seq_len * self.bytes_per_token_bf16

    @property
    def total_packed_bytes(self) -> int:
        effective_sinks = min(self.sink_tokens, self.seq_len)
        quant_tokens = self.seq_len - effective_sinks
        return (
            effective_sinks * self.bytes_per_token_bf16
            + quant_tokens * self.bytes_per_token_packed
        )

    @property
    def compression_ratio(self) -> float:
        return self.total_bf16_bytes / max(1, self.total_packed_bytes)


@dataclass(frozen=True)
class KVChunkDescriptor:
    """Metadata for a single pinned-memory `.kvimage` chunk in the DMA ring."""

    chunk_idx: int
    token_start: int
    token_end: int
    num_tokens: int
    buffer_slot: int
    packed_bytes_per_layer: int
    packed_bytes_total: int
    bf16_bytes_per_layer: int
    bf16_bytes_total: int
    sink_count: int
    dma_stream_id: int = 1
    compute_stream_id: int = 0

    @property
    def has_sink_tokens(self) -> bool:
        return self.sink_count > 0


@dataclass(frozen=True)
class PipelineStageOp:
    """Single stage in the double-buffered DMA + multi-query verification pipeline."""

    step_idx: int
    prefetch_chunk_idx: int | None
    prefetch_slot: int | None
    compute_chunk_idx: int | None
    compute_slot: int | None
    wait_dma_event_for_chunk: int | None
    wait_compute_event_for_slot: int | None

    @property
    def is_overlapped(self) -> bool:
        return self.prefetch_chunk_idx is not None and self.compute_chunk_idx is not None


class SpecStreamChunkSchedule:
    """Double-buffered `.kvimage` PCIe H2D planner + multi-query online-LSE schedule.

    Schedules pinned-memory 3-bit `.kvimage` chunks onto a dedicated DMA stream
    (`dma_stream_id=1`) ping-ponging across `num_buffers` GPU staging slots while
    the compute stream (`compute_stream_id=0`) verifies `gamma` speculative draft
    tokens simultaneously via online log-sum-exp partial attention.
    """

    def __init__(self, config: SpecStreamConfig) -> None:
        self.config = config
        self.chunks: tuple[KVChunkDescriptor, ...] = self._build_chunks()
        self.stages: tuple[PipelineStageOp, ...] = self._build_stages()

    @classmethod
    def from_config(cls, config: SpecStreamConfig) -> SpecStreamChunkSchedule:
        return cls(config)

    def _build_chunks(self) -> tuple[KVChunkDescriptor, ...]:
        cfg = self.config
        descriptors: list[KVChunkDescriptor] = []
        remaining_sinks = min(cfg.sink_tokens, cfg.seq_len)
        for idx in range(cfg.num_chunks):
            t_start = idx * cfg.chunk_tokens
            t_end = min(cfg.seq_len, t_start + cfg.chunk_tokens)
            n_tok = t_end - t_start
            sinks_here = min(remaining_sinks, n_tok)
            remaining_sinks -= sinks_here
            quant_here = n_tok - sinks_here

            packed_layer = (
                sinks_here * cfg.bytes_per_token_bf16_per_layer
                + quant_here * cfg.bytes_per_token_packed_per_layer
            )
            bf16_layer = n_tok * cfg.bytes_per_token_bf16_per_layer
            descriptors.append(
                KVChunkDescriptor(
                    chunk_idx=idx,
                    token_start=t_start,
                    token_end=t_end,
                    num_tokens=n_tok,
                    buffer_slot=idx % cfg.num_buffers,
                    packed_bytes_per_layer=packed_layer,
                    packed_bytes_total=packed_layer * cfg.num_layers,
                    bf16_bytes_per_layer=bf16_layer,
                    bf16_bytes_total=bf16_layer * cfg.num_layers,
                    sink_count=sinks_here,
                    dma_stream_id=1,
                    compute_stream_id=0,
                )
            )
        return tuple(descriptors)

    def _build_stages(self) -> tuple[PipelineStageOp, ...]:
        """Build 2-stage (prefetch / compute) double-buffered pipeline stages.

        Step 0 (prologue):   prefetch chunk 0 -> slot 0 (no compute yet)
        Step k (1..N-1):     compute chunk k-1 from slot (k-1)%B  ||  prefetch chunk k -> slot k%B
        Step N (epilogue):   compute chunk N-1 from slot (N-1)%B  (no prefetch)
        """
        n_chunks = len(self.chunks)
        n_buf = self.config.num_buffers
        ops: list[PipelineStageOp] = []
        # Total steps = n_chunks + 1 (prologue + steady-state overlapped + epilogue)
        for step in range(n_chunks + 1):
            prefetch_idx: int | None = step if step < n_chunks else None
            compute_idx: int | None = (step - 1) if step > 0 else None

            prefetch_slot = (
                self.chunks[prefetch_idx].buffer_slot if prefetch_idx is not None else None
            )
            compute_slot = (
                self.chunks[compute_idx].buffer_slot if compute_idx is not None else None
            )

            # Compute must wait for DMA completion of compute_idx
            wait_dma = compute_idx

            # DMA must wait for previous compute on prefetch_slot to finish before overwriting
            wait_compute_slot: int | None = None
            if prefetch_idx is not None and prefetch_idx >= n_buf:
                wait_compute_slot = prefetch_slot

            ops.append(
                PipelineStageOp(
                    step_idx=step,
                    prefetch_chunk_idx=prefetch_idx,
                    prefetch_slot=prefetch_slot,
                    compute_chunk_idx=compute_idx,
                    compute_slot=compute_slot,
                    wait_dma_event_for_chunk=wait_dma,
                    wait_compute_event_for_slot=wait_compute_slot,
                )
            )
        return tuple(ops)

    def layer_chunk_schedule(self) -> list[tuple[int, int, int]]:
        """Flatten `(layer_idx, chunk_idx, buffer_slot)` for fine-grained layer-by-layer DMA."""
        n_buf = self.config.num_buffers
        flat: list[tuple[int, int, int]] = []
        flat_idx = 0
        for layer_idx in range(self.config.num_layers):
            for chunk in self.chunks:
                flat.append((layer_idx, chunk.chunk_idx, flat_idx % n_buf))
                flat_idx += 1
        return flat

    @property
    def num_overlapped_stages(self) -> int:
        return sum(1 for st in self.stages if st.is_overlapped)

    @property
    def staging_vram_bytes_per_layer(self) -> int:
        """Peak GPU staging buffer footprint per layer (`num_buffers` chunks)."""
        max_chunk_packed = max(c.packed_bytes_per_layer for c in self.chunks)
        return self.config.num_buffers * max_chunk_packed

    @property
    def staging_vram_bytes_all_layers(self) -> int:
        max_chunk_packed = max(c.packed_bytes_total for c in self.chunks)
        return self.config.num_buffers * max_chunk_packed

    def verify_invariants(self, strict: bool = True) -> dict[str, Any]:
        """Audit all double-buffer and coverage invariants."""
        cfg = self.config
        errors: list[str] = []

        # 1. Contiguous sequence coverage [0, seq_len)
        cursor = 0
        total_packed = 0
        total_bf16 = 0
        for c in self.chunks:
            if c.token_start != cursor:
                errors.append(
                    f"chunk {c.chunk_idx} starts at {c.token_start}, expected {cursor}"
                )
            if c.token_end - c.token_start != c.num_tokens or c.num_tokens <= 0:
                errors.append(f"chunk {c.chunk_idx} has invalid token range")
            cursor = c.token_end
            total_packed += c.packed_bytes_total
            total_bf16 += c.bf16_bytes_total
        if cursor != cfg.seq_len:
            errors.append(f"chunks cover {cursor} tokens, expected {cfg.seq_len}")
        if total_packed != cfg.total_packed_bytes:
            errors.append(
                f"packed bytes mismatch: {total_packed} != {cfg.total_packed_bytes}"
            )
        if total_bf16 != cfg.total_bf16_bytes:
            errors.append(f"bf16 bytes mismatch: {total_bf16} != {cfg.total_bf16_bytes}")

        # 2. Double-buffer slot disjointness & causal ordering
        prefetch_step: dict[int, int] = {}
        compute_step: dict[int, int] = {}
        for st in self.stages:
            if st.is_overlapped and st.prefetch_slot == st.compute_slot:
                errors.append(
                    f"step {st.step_idx}: slot collision on buffer {st.prefetch_slot}"
                )
            if st.prefetch_chunk_idx is not None:
                if st.prefetch_chunk_idx in prefetch_step:
                    errors.append(f"chunk {st.prefetch_chunk_idx} prefetched twice")
                prefetch_step[st.prefetch_chunk_idx] = st.step_idx
                if (
                    st.prefetch_chunk_idx >= cfg.num_buffers
                    and st.wait_compute_event_for_slot != st.prefetch_slot
                ):
                    errors.append(
                        f"step {st.step_idx}: missing compute-done wait before "
                        f"overwriting slot {st.prefetch_slot}"
                    )
            if st.compute_chunk_idx is not None:
                if st.compute_chunk_idx in compute_step:
                    errors.append(f"chunk {st.compute_chunk_idx} computed twice")
                compute_step[st.compute_chunk_idx] = st.step_idx
                if st.wait_dma_event_for_chunk != st.compute_chunk_idx:
                    errors.append(
                        f"step {st.step_idx}: compute missing DMA wait for chunk "
                        f"{st.compute_chunk_idx}"
                    )

        for c in self.chunks:
            if c.chunk_idx not in prefetch_step or c.chunk_idx not in compute_step:
                errors.append(f"chunk {c.chunk_idx} missing from pipeline schedule")
            elif prefetch_step[c.chunk_idx] >= compute_step[c.chunk_idx]:
                errors.append(
                    f"chunk {c.chunk_idx} computed at step {compute_step[c.chunk_idx]} "
                    f"before prefetch at step {prefetch_step[c.chunk_idx]}"
                )

        ok = len(errors) == 0
        if strict and not ok:
            raise AssertionError("SpecStreamChunkSchedule invariant violation: " + "; ".join(errors))
        return {
            "ok": ok,
            "num_chunks": len(self.chunks),
            "num_stages": len(self.stages),
            "num_overlapped_stages": self.num_overlapped_stages,
            "total_packed_bytes": total_packed,
            "total_bf16_bytes": total_bf16,
            "compression_ratio": cfg.compression_ratio,
            "errors": errors,
        }

    def estimate_overlap_ceiling(
        self, chunk_h2d_ms: float, chunk_compute_ms: float
    ) -> dict[str, float]:
        """Analytical steady-state ceiling for double-buffered DMA + compute overlap."""
        n = len(self.chunks)
        if n == 0:
            return {
                "serialized_ms": 0.0,
                "overlapped_ms": 0.0,
                "hidden_ms": 0.0,
                "hidden_pct": 0.0,
                "speedup": 1.0,
            }
        total_h2d = n * chunk_h2d_ms
        total_compute = n * chunk_compute_ms
        serialized_ms = total_h2d + total_compute
        # Prologue (1 H2D) + (n - 1) overlapped stages + Epilogue (1 compute)
        overlapped_ms = (
            chunk_h2d_ms
            + (n - 1) * max(chunk_h2d_ms, chunk_compute_ms)
            + chunk_compute_ms
        )
        hidden_ms = max(0.0, min(total_h2d, serialized_ms - overlapped_ms))
        hidden_pct = (100.0 * hidden_ms / total_h2d) if total_h2d > 0.0 else 0.0
        speedup = serialized_ms / max(1e-9, overlapped_ms)
        return {
            "serialized_ms": serialized_ms,
            "overlapped_ms": overlapped_ms,
            "hidden_ms": hidden_ms,
            "hidden_pct": hidden_pct,
            "speedup": speedup,
        }


# =============================================================================
# Multi-Query Online Log-Sum-Exp (LSE) Partial-Attention Merge (Pure NumPy)
# =============================================================================


@dataclass
class OnlineLSEState:
    """Running FlashDecoding / online-softmax accumulator for multi-query attention.

    Shapes:
        acc_out: (H_q, Q_len, D) — unnormalized weighted value sum `sum_j exp(s_j - m) * V_j`
        m:       (H_q, Q_len)    — running maximum attention logit per (head, query)
        l:       (H_q, Q_len)    — running denominator `sum_j exp(s_j - m)`
    """

    acc_out: np.ndarray
    m: np.ndarray
    l: np.ndarray
    tokens_merged: int = 0

    @classmethod
    def empty(
        cls,
        num_q_heads: int,
        query_len: int,
        head_dim: int,
        dtype: Any = np.float64,
    ) -> OnlineLSEState:
        return cls(
            acc_out=np.zeros((num_q_heads, query_len, head_dim), dtype=dtype),
            m=np.full((num_q_heads, query_len), -np.inf, dtype=dtype),
            l=np.zeros((num_q_heads, query_len), dtype=dtype),
            tokens_merged=0,
        )

    def finalize(self) -> np.ndarray:
        """Return normalized attention output of shape (H_q, Q_len, D)."""
        safe_l = np.where(self.l > 0.0, self.l, 1.0)
        return self.acc_out / safe_l[..., None]

    def logsumexp(self) -> np.ndarray:
        """Return exact log-sum-exp `m + log(l)` of shape (H_q, Q_len)."""
        with np.errstate(divide="ignore"):
            return self.m + np.log(self.l)


def _expand_kv_heads_numpy(kv: np.ndarray, num_q_heads: int) -> np.ndarray:
    """Expand GQA KV tensor (H_kv, L, D) -> (H_q, L, D)."""
    h_kv = kv.shape[0]
    if h_kv == num_q_heads:
        return kv
    if num_q_heads % h_kv != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) not divisible by h_kv ({h_kv})")
    return np.repeat(kv, num_q_heads // h_kv, axis=0)


def online_lse_chunk_update(
    state: OnlineLSEState,
    q: np.ndarray,
    k_chunk: np.ndarray,
    v_chunk: np.ndarray,
    *,
    scale: float | None = None,
    causal_mask: np.ndarray | None = None,
) -> OnlineLSEState:
    """Update `OnlineLSEState` with a single streamed KV chunk for `Q_len` queries.

    Args:
        state: Existing running `OnlineLSEState`.
        q: Multi-query tensor of shape `(H_q, Q_len, D)` (e.g., `Q_len = gamma + 1`).
        k_chunk: Chunk keys of shape `(H_kv, L_c, D)`.
        v_chunk: Chunk values of shape `(H_kv, L_c, D)`.
        scale: Softmax scaling factor (defaults to `1 / sqrt(D)`).
        causal_mask: Optional boolean array `(Q_len, L_c)` where `True` = attend,
            `False` = masked (`-inf`).

    Returns:
        Updated `OnlineLSEState` (numerically stable even when rows are fully masked).
    """
    if q.ndim != 3 or k_chunk.ndim != 3 or v_chunk.ndim != 3:
        raise ValueError("q, k_chunk, v_chunk must all be 3D tensors (H, L, D)")
    h_q, q_len, head_dim = q.shape
    l_c = k_chunk.shape[1]
    if l_c == 0:
        return state
    if k_chunk.shape != v_chunk.shape or k_chunk.shape[2] != head_dim:
        raise ValueError(
            f"Incompatible shapes: q={q.shape}, k_chunk={k_chunk.shape}, v_chunk={v_chunk.shape}"
        )

    work_dtype = state.acc_out.dtype
    q_w = q.astype(work_dtype, copy=False)
    k_w = _expand_kv_heads_numpy(k_chunk.astype(work_dtype, copy=False), h_q)
    v_w = _expand_kv_heads_numpy(v_chunk.astype(work_dtype, copy=False), h_q)

    inv_sqrt_d = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    # Scores: (H_q, Q_len, L_c)
    scores = np.matmul(q_w, np.swapaxes(k_w, -1, -2)) * inv_sqrt_d

    if causal_mask is not None:
        mask_arr = np.asarray(causal_mask, dtype=bool)
        if mask_arr.shape != (q_len, l_c):
            raise ValueError(
                f"causal_mask shape {mask_arr.shape} != expected {(q_len, l_c)}"
            )
        scores = np.where(mask_arr[None, :, :], scores, -np.inf)

    # Chunk-local max and unnormalized exp-weights
    m_c = np.max(scores, axis=-1)  # (H_q, Q_len)
    has_valid_c = np.isfinite(m_c)
    safe_m_c = np.where(has_valid_c, m_c, 0.0)
    p_c = np.where(
        has_valid_c[:, :, None],
        np.exp(scores - safe_m_c[:, :, None]),
        0.0,
    )
    l_c_sum = np.sum(p_c, axis=-1)  # (H_q, Q_len)
    o_c = np.matmul(p_c, v_w)  # (H_q, Q_len, D)

    chunk_state = OnlineLSEState(
        acc_out=o_c,
        m=m_c,
        l=l_c_sum,
        tokens_merged=l_c,
    )
    return merge_lse_states(state, chunk_state)


def merge_lse_states(
    state_a: OnlineLSEState, state_b: OnlineLSEState
) -> OnlineLSEState:
    """Associative, numerically stable merge of two `OnlineLSEState` accumulators."""
    m_new = np.maximum(state_a.m, state_b.m)
    valid_a = np.isfinite(state_a.m)
    valid_b = np.isfinite(state_b.m)
    safe_m_new = np.where(np.isfinite(m_new), m_new, 0.0)

    alpha = np.where(valid_a, np.exp(np.where(valid_a, state_a.m - safe_m_new, -np.inf)), 0.0)
    beta = np.where(valid_b, np.exp(np.where(valid_b, state_b.m - safe_m_new, -np.inf)), 0.0)

    l_new = state_a.l * alpha + state_b.l * beta
    acc_new = state_a.acc_out * alpha[..., None] + state_b.acc_out * beta[..., None]
    return OnlineLSEState(
        acc_out=acc_new,
        m=m_new,
        l=l_new,
        tokens_merged=state_a.tokens_merged + state_b.tokens_merged,
    )


def verify_speculative_chunks_numpy(
    q: np.ndarray,
    k_chunks: Sequence[np.ndarray],
    v_chunks: Sequence[np.ndarray],
    *,
    k_draft: np.ndarray | None = None,
    v_draft: np.ndarray | None = None,
    scale: float | None = None,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, OnlineLSEState]:
    """Stream prefix KV chunks + optional causal draft KV through online-LSE attention."""
    if len(k_chunks) != len(v_chunks):
        raise ValueError("k_chunks and v_chunks must have identical length")
    h_q, q_len, head_dim = q.shape
    state = OnlineLSEState.empty(h_q, q_len, head_dim, dtype=dtype)
    for k_c, v_c in zip(k_chunks, v_chunks):
        state = online_lse_chunk_update(state, q, k_c, v_c, scale=scale)
    if k_draft is not None and v_draft is not None:
        draft_len = k_draft.shape[1]
        if draft_len != q_len:
            raise ValueError(
                f"k_draft length ({draft_len}) must match q_len ({q_len}) for causal self-attention"
            )
        causal_mask = np.tril(np.ones((q_len, draft_len), dtype=bool))
        state = online_lse_chunk_update(
            state, q, k_draft, v_draft, scale=scale, causal_mask=causal_mask
        )
    return state.finalize(), state


def full_sequence_attention_reference_numpy(
    q: np.ndarray,
    k_prefix: np.ndarray,
    v_prefix: np.ndarray,
    *,
    k_draft: np.ndarray | None = None,
    v_draft: np.ndarray | None = None,
    scale: float | None = None,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Monolithic full-sequence reference multi-query attention (for equivalence tests)."""
    h_q, q_len, head_dim = q.shape
    if k_draft is not None and v_draft is not None:
        k_full = np.concatenate([k_prefix, k_draft], axis=1)
        v_full = np.concatenate([v_prefix, v_draft], axis=1)
        prefix_len = k_prefix.shape[1]
        draft_len = k_draft.shape[1]
        mask = np.concatenate(
            [
                np.ones((q_len, prefix_len), dtype=bool),
                np.tril(np.ones((q_len, draft_len), dtype=bool)),
            ],
            axis=1,
        )
    else:
        k_full = k_prefix
        v_full = v_prefix
        mask = None

    q_w = q.astype(dtype, copy=False)
    k_w = _expand_kv_heads_numpy(k_full.astype(dtype, copy=False), h_q)
    v_w = _expand_kv_heads_numpy(v_full.astype(dtype, copy=False), h_q)
    inv_sqrt_d = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    scores = np.matmul(q_w, np.swapaxes(k_w, -1, -2)) * inv_sqrt_d
    if mask is not None:
        scores = np.where(mask[None, :, :], scores, -np.inf)
    m = np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores - m)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.matmul(probs, v_w)


# =============================================================================
# TurboQuant 3-Bit `.kvimage` Chunk Packing (Pure NumPy, ZERO_TORCH_OK)
# =============================================================================


def walsh_hadamard_1d_numpy(x: np.ndarray) -> np.ndarray:
    """Orthonormal Fast Walsh-Hadamard Transform along the last axis (power-of-2 D)."""
    d = x.shape[-1]
    if d == 0 or (d & (d - 1)) != 0:
        raise ValueError(f"Last dimension must be a power of 2 for FWHT, got {d}")
    out = x.astype(np.float32, copy=True)
    h = 1
    while h < d:
        reshaped = out.reshape(*out.shape[:-1], d // (2 * h), 2, h)
        a = reshaped[..., 0, :].copy()
        b = reshaped[..., 1, :].copy()
        reshaped[..., 0, :] = a + b
        reshaped[..., 1, :] = a - b
        h *= 2
    out *= 1.0 / math.sqrt(d)
    return out


def pack_3bit_indices(indices: np.ndarray) -> np.ndarray:
    """Bit-pack uint8 indices in [0, 7] (8 indices -> 3 bytes, exact 3 bits/elem)."""
    arr = np.asarray(indices, dtype=np.uint8)
    if arr.shape[-1] % 8 != 0:
        raise ValueError(f"Last dim must be a multiple of 8, got {arr.shape[-1]}")
    g = arr.reshape(*arr.shape[:-1], arr.shape[-1] // 8, 8)
    b0 = (g[..., 0] & 0x07) | ((g[..., 1] & 0x07) << 3) | ((g[..., 2] & 0x03) << 6)
    b1 = (
        ((g[..., 2] >> 2) & 0x01)
        | ((g[..., 3] & 0x07) << 1)
        | ((g[..., 4] & 0x07) << 4)
        | ((g[..., 5] & 0x01) << 7)
    )
    b2 = ((g[..., 5] >> 1) & 0x03) | ((g[..., 6] & 0x07) << 2) | ((g[..., 7] & 0x07) << 5)
    packed = np.stack([b0, b1, b2], axis=-1).astype(np.uint8)
    return packed.reshape(*arr.shape[:-1], (arr.shape[-1] // 8) * 3)


def unpack_3bit_indices(packed: np.ndarray, head_dim: int) -> np.ndarray:
    """Unpack 3-bit packed uint8 bytes back into uint8 indices in [0, 7]."""
    if head_dim % 8 != 0:
        raise ValueError(f"head_dim must be a multiple of 8, got {head_dim}")
    arr = np.asarray(packed, dtype=np.uint8)
    g = arr.reshape(*arr.shape[:-1], head_dim // 8, 3)
    b0, b1, b2 = g[..., 0], g[..., 1], g[..., 2]
    i0 = b0 & 0x07
    i1 = (b0 >> 3) & 0x07
    i2 = ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)
    i3 = (b1 >> 1) & 0x07
    i4 = (b1 >> 4) & 0x07
    i5 = ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)
    i6 = (b2 >> 2) & 0x07
    i7 = (b2 >> 5) & 0x07
    unpacked = np.stack([i0, i1, i2, i3, i4, i5, i6, i7], axis=-1).astype(np.uint8)
    return unpacked.reshape(*arr.shape[:-1], head_dim)


@dataclass(frozen=True)
class PackedTurboQuant3BitChunk:
    """Bit-packed 3-bit TurboQuant `.kvimage` chunk with optional FP16 sink tokens."""

    packed_indices: np.ndarray  # uint8, shape (H_kv, L_quant, D * 3 // 8)
    norms_fp16: np.ndarray  # float16, shape (H_kv, L_quant)
    sink_fp16: np.ndarray | None  # float16, shape (H_kv, L_sink, D) or None
    head_dim: int

    @property
    def nbytes(self) -> int:
        total = int(self.packed_indices.nbytes + self.norms_fp16.nbytes)
        if self.sink_fp16 is not None:
            total += int(self.sink_fp16.nbytes)
        return total


def quantize_turboquant_3bit_chunk(
    tensor: np.ndarray, *, sink_tokens: int = 0
) -> PackedTurboQuant3BitChunk:
    """Quantize `(H_kv, L_c, D)` KV chunk via orthogonal FWHT + 3-bit Lloyd-Max."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D tensor (H_kv, L_c, D), got {tensor.shape}")
    h_kv, l_c, head_dim = tensor.shape
    sinks = min(max(0, sink_tokens), l_c)
    sink_fp16 = tensor[:, :sinks, :].astype(np.float16) if sinks > 0 else None
    rest = tensor[:, sinks:, :].astype(np.float32)

    if rest.shape[1] == 0:
        return PackedTurboQuant3BitChunk(
            packed_indices=np.empty((h_kv, 0, (head_dim * 3) // 8), dtype=np.uint8),
            norms_fp16=np.empty((h_kv, 0), dtype=np.float16),
            sink_fp16=sink_fp16,
            head_dim=head_dim,
        )

    # Rotate along head_dim -> coordinates ~ N(0, ||x||^2 / D)
    rot = walsh_hadamard_1d_numpy(rest)
    rms = np.sqrt(np.mean(rot * rot, axis=-1) + 1e-12)  # (H_kv, L_quant)
    normed = rot / rms[..., None]
    indices = np.digitize(normed, _TURBOQUANT_3BIT_BOUNDS_F32).astype(np.uint8)
    packed = pack_3bit_indices(indices)
    return PackedTurboQuant3BitChunk(
        packed_indices=packed,
        norms_fp16=rms.astype(np.float16),
        sink_fp16=sink_fp16,
        head_dim=head_dim,
    )


def dequantize_turboquant_3bit_chunk(chunk: PackedTurboQuant3BitChunk) -> np.ndarray:
    """Dequantize `PackedTurboQuant3BitChunk` back to float32 `(H_kv, L_c, D)`."""
    parts: list[np.ndarray] = []
    if chunk.sink_fp16 is not None and chunk.sink_fp16.shape[1] > 0:
        parts.append(chunk.sink_fp16.astype(np.float32))
    if chunk.packed_indices.shape[1] > 0:
        indices = unpack_3bit_indices(chunk.packed_indices, chunk.head_dim)
        rot_q = _TURBOQUANT_3BIT_CENTROIDS_F32[indices] * chunk.norms_fp16.astype(np.float32)[..., None]
        # FWHT is self-inverse (orthogonal & symmetric)
        deq = walsh_hadamard_1d_numpy(rot_q)
        parts.append(deq)
    if not parts:
        return np.empty((chunk.packed_indices.shape[0], 0, chunk.head_dim), dtype=np.float32)
    return np.concatenate(parts, axis=1)


# =============================================================================
# Lossless Greedy Speculative Verification Helper
# =============================================================================


def verify_greedy_speculative_tokens(
    draft_tokens: Sequence[int],
    target_logits: np.ndarray,
) -> tuple[list[int], int]:
    """Lossless greedy speculative verification over `gamma` draft tokens.

    Args:
        draft_tokens: Proposed draft token IDs of length `gamma`.
        target_logits: Target model logits of shape `(gamma + 1, vocab_size)` where
            `target_logits[k]` is the target distribution predicting `draft_tokens[k]`,
            and `target_logits[gamma]` is the bonus token distribution if all `gamma`
            draft tokens match.

    Returns:
        `(emitted_tokens, num_draft_accepted)` where `len(emitted_tokens) == num_draft_accepted + 1`.
    """
    gamma = len(draft_tokens)
    if target_logits.ndim != 2 or target_logits.shape[0] != gamma + 1:
        raise ValueError(
            f"target_logits shape {target_logits.shape} must be ({gamma + 1}, vocab_size)"
        )
    target_preds = np.argmax(target_logits, axis=-1).tolist()
    emitted: list[int] = []
    accepted = 0
    for k in range(gamma):
        if int(target_preds[k]) == int(draft_tokens[k]):
            emitted.append(int(draft_tokens[k]))
            accepted += 1
        else:
            emitted.append(int(target_preds[k]))
            return emitted, accepted
    # All gamma draft tokens matched -> emit bonus token from position gamma
    emitted.append(int(target_preds[gamma]))
    return emitted, accepted


# =============================================================================
# OverlapTelemetry: Exact H2D Hidden %, PCIe BW, Spec Acceptance & Speedups
# =============================================================================


@dataclass
class OverlapTelemetry:
    """Exact telemetry calculator for SpecStream DMA overlap + speculative decoding."""

    total_bytes_3bit: int
    total_bytes_bf16: int
    h2d_serialized_bf16_ms: float
    h2d_serialized_3bit_ms: float
    h2d_dma_total_ms: float
    compute_total_ms: float
    overlapped_wall_ms: float
    arm1_ttft_ms: float
    arm2_ttft_ms: float
    arm3_ttft_ms: float
    arm1_tok_s: float
    arm2_tok_s: float
    arm3_tok_s: float
    draft_tokens_proposed: int
    draft_tokens_accepted: int
    spec_rounds: int
    gamma: int = 6
    seq_len: int = 8192
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def compression_ratio(self) -> float:
        return self.total_bytes_bf16 / max(1, self.total_bytes_3bit)

    @property
    def h2d_latency_hidden_ms(self) -> float:
        raw_hidden = (self.h2d_dma_total_ms + self.compute_total_ms) - self.overlapped_wall_ms
        return max(0.0, min(self.h2d_dma_total_ms, raw_hidden))

    @property
    def h2d_latency_hidden_pct(self) -> float:
        if self.h2d_dma_total_ms <= 0.0:
            return 0.0
        return 100.0 * self.h2d_latency_hidden_ms / self.h2d_dma_total_ms

    @property
    def pcie_bw_3bit_gbps(self) -> float:
        if self.h2d_dma_total_ms <= 0.0:
            return 0.0
        return (self.total_bytes_3bit / 1e9) / (self.h2d_dma_total_ms / 1e3)

    @property
    def pcie_bw_bf16_gbps(self) -> float:
        if self.h2d_serialized_bf16_ms <= 0.0:
            return 0.0
        return (self.total_bytes_bf16 / 1e9) / (self.h2d_serialized_bf16_ms / 1e3)

    @property
    def spec_acceptance_rate(self) -> float:
        if self.draft_tokens_proposed <= 0:
            return 0.0
        return self.draft_tokens_accepted / self.draft_tokens_proposed

    @property
    def mean_tokens_per_step(self) -> float:
        if self.spec_rounds <= 0:
            return 0.0
        return (self.draft_tokens_accepted + self.spec_rounds) / self.spec_rounds

    @property
    def ttft_speedup_vs_arm1(self) -> float:
        return self.arm1_ttft_ms / max(1e-9, self.arm3_ttft_ms)

    @property
    def ttft_speedup_vs_arm2(self) -> float:
        return self.arm2_ttft_ms / max(1e-9, self.arm3_ttft_ms)

    @property
    def throughput_gain_vs_arm1_pct(self) -> float:
        if self.arm1_tok_s <= 0.0:
            return 0.0
        return 100.0 * (self.arm3_tok_s - self.arm1_tok_s) / self.arm1_tok_s

    @property
    def throughput_gain_vs_arm2_pct(self) -> float:
        if self.arm2_tok_s <= 0.0:
            return 0.0
        return 100.0 * (self.arm3_tok_s - self.arm2_tok_s) / self.arm2_tok_s

    @property
    def throughput_speedup_vs_arm1(self) -> float:
        return self.arm3_tok_s / max(1e-9, self.arm1_tok_s)

    @property
    def throughput_speedup_vs_arm2(self) -> float:
        return self.arm3_tok_s / max(1e-9, self.arm2_tok_s)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SPECSTREAM_DMA_SCHEMA,
            "seq_len": self.seq_len,
            "gamma": self.gamma,
            "total_bytes_3bit": self.total_bytes_3bit,
            "total_bytes_bf16": self.total_bytes_bf16,
            "compression_ratio": round(self.compression_ratio, 4),
            "h2d_serialized_bf16_ms": round(self.h2d_serialized_bf16_ms, 4),
            "h2d_serialized_3bit_ms": round(self.h2d_serialized_3bit_ms, 4),
            "h2d_dma_total_ms": round(self.h2d_dma_total_ms, 4),
            "compute_total_ms": round(self.compute_total_ms, 4),
            "overlapped_wall_ms": round(self.overlapped_wall_ms, 4),
            "h2d_latency_hidden_ms": round(self.h2d_latency_hidden_ms, 4),
            "h2d_latency_hidden_pct": round(self.h2d_latency_hidden_pct, 2),
            "pcie_bw_3bit_gbps": round(self.pcie_bw_3bit_gbps, 3),
            "pcie_bw_bf16_gbps": round(self.pcie_bw_bf16_gbps, 3),
            "arm1_ttft_ms": round(self.arm1_ttft_ms, 3),
            "arm2_ttft_ms": round(self.arm2_ttft_ms, 3),
            "arm3_ttft_ms": round(self.arm3_ttft_ms, 3),
            "ttft_speedup_vs_arm1": round(self.ttft_speedup_vs_arm1, 3),
            "ttft_speedup_vs_arm2": round(self.ttft_speedup_vs_arm2, 3),
            "arm1_tok_s": round(self.arm1_tok_s, 3),
            "arm2_tok_s": round(self.arm2_tok_s, 3),
            "arm3_tok_s": round(self.arm3_tok_s, 3),
            "throughput_gain_vs_arm1_pct": round(self.throughput_gain_vs_arm1_pct, 2),
            "throughput_gain_vs_arm2_pct": round(self.throughput_gain_vs_arm2_pct, 2),
            "throughput_speedup_vs_arm1": round(self.throughput_speedup_vs_arm1, 3),
            "throughput_speedup_vs_arm2": round(self.throughput_speedup_vs_arm2, 3),
            "draft_tokens_proposed": self.draft_tokens_proposed,
            "draft_tokens_accepted": self.draft_tokens_accepted,
            "spec_rounds": self.spec_rounds,
            "spec_acceptance_rate": round(self.spec_acceptance_rate, 4),
            "mean_tokens_per_step": round(self.mean_tokens_per_step, 3),
            "extra": dict(self.extra),
        }
