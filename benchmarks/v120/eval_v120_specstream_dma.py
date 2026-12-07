"""KVHawk v1.2.0 — Live GPU Benchmark for SpecStream (KVH-249):
Overlapped PCIe `.kvimage` Chunk Streaming + Multi-Query Online-LSE Speculative Verification.

Evaluates 3 arms on live Colab GPU (L4 / A100 / G4, ZERO Modal) with a real
draft + target model pair (`Qwen/Qwen2.5-Coder-0.5B-Instruct` -> `Qwen/Qwen2.5-Coder-7B-Instruct`)
over real 8K and 16K pinned-memory 3-bit `.kvimage` chunks streamed over PCIe:

    Arm 1: Serialized Full BF16 H2D transfer + autoregressive target decode (baseline)
    Arm 2: Serialized 3-bit `.kvimage` H2D mount + autoregressive target decode (KVHawk v1.0.0)
    Arm 3: SpecStream Overlapped Double-Buffered 3-Bit `.kvimage` Async DMA (`torch.cuda.Stream`,
           pre-allocated zero-malloc ping-pong staging buffers + coalesced byte-slab transfers)
           + Multi-Query Online-LSE Speculative Verification (`gamma = 4, 6, 8`)

Usage:
    PYTHONPATH=src python3 benchmarks/v120/eval_v120_specstream_dma.py \
        --output-json /tmp/v120_specstream_dma_report.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

# Allow running standalone (e.g. from /tmp) or from repo root
_PARENTS = Path(__file__).resolve().parents
if len(_PARENTS) > 2:
    _REPO_SRC = _PARENTS[2] / "src"
    if _REPO_SRC.exists() and str(_REPO_SRC) not in sys.path:
        sys.path.insert(0, str(_REPO_SRC))

from kvhawk.specstream_dma import (  # noqa: E402
    SPECSTREAM_DMA_SCHEMA,
    TURBOQUANT_3BIT_CENTROIDS,
    OverlapTelemetry,
    SpecStreamChunkSchedule,
    SpecStreamConfig,
    verify_greedy_speculative_tokens,
)


# =============================================================================
# GPU TurboQuant 3-Bit Walsh-Hadamard + Coalesced Byte-Slab Pack/Unpack
# =============================================================================


def build_hadamard_matrix_torch(dim: int, device: torch.device, seed: int = 249) -> torch.Tensor:
    """Build orthonormal randomized Walsh-Hadamard matrix `diag(s) @ H` (R @ R.T == I).

    Applying a deterministic ±1 Rademacher sign flip before FWHT eliminates DC-channel
    concentration on Post-RoPE Qwen2.5 keys so rotated coordinates follow N(0, 1).
    """
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(dim)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = (torch.randint(0, 2, (dim,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
    # Forward: x @ R where R = diag(signs) @ H; Inverse: y @ R.T
    return (signs.unsqueeze(1) * h).contiguous()


def pack_3bit_torch(indices: torch.Tensor) -> torch.Tensor:
    """Bit-pack uint8 indices in [0, 7] (8 values -> 3 bytes, exact 3 bits/elem)."""
    g = indices.view(*indices.shape[:-1], indices.shape[-1] // 8, 8)
    b0 = (g[..., 0] & 7) | ((g[..., 1] & 7) << 3) | ((g[..., 2] & 3) << 6)
    b1 = (
        ((g[..., 2] >> 2) & 1)
        | ((g[..., 3] & 7) << 1)
        | ((g[..., 4] & 7) << 4)
        | ((g[..., 5] & 1) << 7)
    )
    b2 = ((g[..., 5] >> 1) & 3) | ((g[..., 6] & 7) << 2) | ((g[..., 7] & 7) << 5)
    return torch.stack((b0, b1, b2), dim=-1).reshape(*indices.shape[:-1], (indices.shape[-1] // 8) * 3)


def unpack_3bit_torch(packed: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Unpack 3-bit uint8 payload back to uint8 indices in [0, 7]."""
    g = packed.view(*packed.shape[:-1], head_dim // 8, 3)
    b0, b1, b2 = g[..., 0], g[..., 1], g[..., 2]
    i0 = b0 & 7
    i1 = (b0 >> 3) & 7
    i2 = ((b0 >> 6) & 3) | ((b1 & 1) << 2)
    i3 = (b1 >> 1) & 7
    i4 = (b1 >> 4) & 7
    i5 = ((b1 >> 7) & 1) | ((b2 & 3) << 1)
    i6 = (b2 >> 2) & 7
    i7 = (b2 >> 5) & 7
    return torch.stack((i0, i1, i2, i3, i4, i5, i6, i7), dim=-1).reshape(*packed.shape[:-1], head_dim)


class CoalescedPinnedKVChunk:
    """Single contiguous pinned-memory `uint8` slab for ONE `(layer, chunk)` (both K and V).

    Packing K_packed, V_packed, K_norms, V_norms, and optional BF16 sinks into ONE
    contiguous pinned byte buffer guarantees a SINGLE `cudaMemcpyAsync` per chunk
    into a pre-allocated GPU ping-pong buffer (ZERO `cudaMalloc`, ZERO allocator lock).
    """

    def __init__(
        self,
        pinned_bytes: torch.Tensor,
        h_kv: int,
        num_tokens: int,
        sink_count: int,
        head_dim: int,
    ) -> None:
        self.pinned_bytes = pinned_bytes  # 1D uint8 pinned host tensor
        self.h_kv = h_kv
        self.num_tokens = num_tokens
        self.sink_count = sink_count
        self.head_dim = head_dim
        self.quant_tokens = num_tokens - sink_count

        packed_d = (head_dim * 3) // 8
        self.kv_packed_nbytes = 2 * h_kv * self.quant_tokens * packed_d
        self.kv_norms_nbytes = 2 * h_kv * self.quant_tokens * 2  # fp16
        self.kv_sink_nbytes = 2 * h_kv * sink_count * head_dim * 2  # bf16

    @property
    def nbytes(self) -> int:
        return int(self.pinned_bytes.numel())


def quantize_kv_chunk_to_coalesced_pinned(
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    bounds: torch.Tensor,
    h_mat_f32: torch.Tensor,
    sink_tokens: int = 0,
) -> CoalescedPinnedKVChunk:
    """Quantize `(H_kv, L_c, D)` K/V chunk on GPU into a single pinned `uint8` byte slab."""
    h_kv, l_c, head_dim = k_bf16.shape
    sinks = min(sink_tokens, l_c)
    kv_cat = torch.stack([k_bf16, v_bf16], dim=0)  # (2, H_kv, L_c, D)

    parts_bytes: list[torch.Tensor] = []
    rest = kv_cat[:, :, sinks:, :]
    if rest.shape[2] > 0:
        rot = torch.matmul(rest.float(), h_mat_f32)
        rms = torch.sqrt(torch.mean(rot * rot, dim=-1) + 1e-12)
        idx = torch.bucketize(rot / rms.unsqueeze(-1), bounds).to(torch.uint8)
        packed = pack_3bit_torch(idx).contiguous()
        norms = rms.to(torch.float16).contiguous()
        parts_bytes.append(packed.view(-1).cpu())
        parts_bytes.append(norms.view(torch.uint8).view(-1).cpu())
    if sinks > 0:
        sink_t = kv_cat[:, :, :sinks, :].contiguous()
        parts_bytes.append(sink_t.view(torch.uint8).view(-1).cpu())

    flat_cpu = torch.cat(parts_bytes, dim=0).contiguous()
    pinned = torch.empty_like(flat_cpu, pin_memory=True)
    pinned.copy_(flat_cpu)
    return CoalescedPinnedKVChunk(pinned, h_kv, l_c, sinks, head_dim)


def dequantize_coalesced_gpu_slab(
    gpu_slab: torch.Tensor,
    meta: CoalescedPinnedKVChunk,
    centroids_bf16: torch.Tensor,
    h_mat_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize a GPU `uint8` byte slab directly to `(K_bf16, V_bf16)` of shape `(H_kv, L_c, D)`."""
    h_kv = meta.h_kv
    head_dim = meta.head_dim
    q_tok = meta.quant_tokens
    sinks = meta.sink_count
    packed_d = (head_dim * 3) // 8

    off = 0
    kv_parts: list[torch.Tensor] = []
    if q_tok > 0:
        p_bytes = gpu_slab[off : off + meta.kv_packed_nbytes].view(2, h_kv, q_tok, packed_d)
        off += meta.kv_packed_nbytes
        n_bytes = gpu_slab[off : off + meta.kv_norms_nbytes].view(torch.float16).view(2, h_kv, q_tok)
        off += meta.kv_norms_nbytes

        idx = unpack_3bit_torch(p_bytes, head_dim).long()
        rot_q = centroids_bf16[idx] * n_bytes.to(torch.bfloat16).unsqueeze(-1)
        deq = torch.matmul(rot_q, h_mat_bf16)  # Single Tensor Core GEMM for both K and V!
    else:
        deq = None

    if sinks > 0:
        s_t = gpu_slab[off : off + meta.kv_sink_nbytes].view(torch.bfloat16).view(2, h_kv, sinks, head_dim)
        kv_parts.append(s_t)
    if deq is not None:
        kv_parts.append(deq)

    kv_out = kv_parts[0] if len(kv_parts) == 1 else torch.cat(kv_parts, dim=2)
    return kv_out[0], kv_out[1]


# =============================================================================
# Zero-Copy GQA Multi-Query Online-LSE Accumulator (PyTorch GPU)
# =============================================================================


class GPUOnlineLSEAccumulator:
    """Zero-copy GQA FlashDecoding online-LSE accumulator for `Q_len = gamma + 1` queries."""

    def __init__(self, h_kv: int, gqa_g: int, q_len: int, head_dim: int, device: torch.device) -> None:
        self.h_kv = h_kv
        self.gqa_g = gqa_g
        self.acc_out = torch.zeros((h_kv, gqa_g, q_len, head_dim), dtype=torch.float32, device=device)
        self.m = torch.full((h_kv, gqa_g, q_len), float("-inf"), dtype=torch.float32, device=device)
        self.l = torch.zeros((h_kv, gqa_g, q_len), dtype=torch.float32, device=device)

    def update(
        self,
        q_grouped_bf16: torch.Tensor,  # (H_kv, G, Q_len, D) bf16
        k_chunk: torch.Tensor,  # (H_kv, L_c, D) bf16
        v_chunk: torch.Tensor,  # (H_kv, L_c, D) bf16
        scale: float,
        causal_mask: torch.Tensor | None = None,
    ) -> None:
        """Zero-copy GQA chunk update using BF16 Tensor Core matmul + FP32 LSE reduction."""
        # BF16 Tensor Core GEMM -> half HBM traffic, 10x faster on Ada/Ampere/Blackwell
        scores = torch.matmul(q_grouped_bf16, k_chunk.transpose(-1, -2).unsqueeze(1)).float() * scale
        if causal_mask is not None:
            scores = scores.masked_fill(
                ~causal_mask.view(1, 1, causal_mask.shape[0], causal_mask.shape[1]), float("-inf")
            )

        m_c = scores.max(dim=-1).values
        p_c = torch.exp(scores - m_c.unsqueeze(-1))
        l_c = p_c.sum(dim=-1)
        o_c = torch.matmul(p_c.to(v_chunk.dtype), v_chunk.unsqueeze(1)).float()

        m_new = torch.maximum(self.m, m_c)
        alpha = torch.exp(self.m - m_new)
        beta = torch.exp(m_c - m_new)
        self.l = self.l * alpha + l_c * beta
        self.acc_out = self.acc_out * alpha.unsqueeze(-1) + o_c * beta.unsqueeze(-1)
        self.m = m_new

    def finalize(self, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        out = (self.acc_out / self.l.unsqueeze(-1)).to(out_dtype)
        return out.view(self.h_kv * self.gqa_g, out.shape[2], out.shape[3])


# =============================================================================
# Pre-Allocated Static KV Cache (Zero torch.cat, Native GQA SDPA)
# =============================================================================


class StaticGPUKVCache:
    """Pre-allocated static `(L, H_kv, max_seq_len, D)` KV cache with O(1) slice rewind."""

    def __init__(
        self,
        num_layers: int,
        h_kv: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.k_bufs = [
            torch.empty((h_kv, max_seq_len, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.v_bufs = [
            torch.empty((h_kv, max_seq_len, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.cur_len = 0

    def load_prefix(self, kv_list: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        s = kv_list[0][0].shape[1]
        for l_idx, (k, v) in enumerate(kv_list):
            self.k_bufs[l_idx][:, :s, :].copy_(k, non_blocking=False)
            self.v_bufs[l_idx][:, :s, :].copy_(v, non_blocking=False)
        self.cur_len = s

    def truncate(self, new_len: int) -> None:
        self.cur_len = new_len


@torch.no_grad()
def qwen2_forward_static_kv(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,  # (1, Q_len)
    kv_cache: StaticGPUKVCache,
) -> torch.Tensor:
    """Fast Qwen2 forward pass over `StaticGPUKVCache` using native GQA SDPA (zero cat/repeat)."""
    device = input_ids.device
    cfg = model.config
    num_layers = cfg.num_hidden_layers
    h_q = cfg.num_attention_heads
    h_kv = cfg.num_key_value_heads
    head_dim = cfg.hidden_size // h_q
    q_len = input_ids.shape[1]
    start_pos = kv_cache.cur_len
    end_pos = start_pos + q_len

    hidden_states = model.model.embed_tokens(input_ids)
    position_ids = torch.arange(start_pos, end_pos, dtype=torch.long, device=device).unsqueeze(0)
    cos, sin = model.model.rotary_emb(hidden_states, position_ids)

    mask = None
    if q_len > 1:
        mask = torch.ones((q_len, end_pos), dtype=torch.bool, device=device)
        mask[:, start_pos:] = torch.tril(torch.ones((q_len, q_len), dtype=torch.bool, device=device))

    for l_idx in range(num_layers):
        layer = model.model.layers[l_idx]
        attn = layer.self_attn

        residual = hidden_states
        normed = layer.input_layernorm(hidden_states)

        q = attn.q_proj(normed).view(1, q_len, h_q, head_dim).transpose(1, 2)
        k_new = attn.k_proj(normed).view(1, q_len, h_kv, head_dim).transpose(1, 2)
        v_new = attn.v_proj(normed).view(1, q_len, h_kv, head_dim).transpose(1, 2)
        q, k_new = apply_rotary_pos_emb(q, k_new, cos, sin)

        kv_cache.k_bufs[l_idx][:, start_pos:end_pos, :].copy_(k_new[0])
        kv_cache.v_bufs[l_idx][:, start_pos:end_pos, :].copy_(v_new[0])

        k_view = kv_cache.k_bufs[l_idx][:, :end_pos, :].unsqueeze(0)
        v_view = kv_cache.v_bufs[l_idx][:, :end_pos, :].unsqueeze(0)

        attn_out = F.scaled_dot_product_attention(
            q, k_view, v_view, attn_mask=mask, is_causal=False, enable_gqa=True
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, q_len, h_q * head_dim)
        hidden_states = residual + attn.o_proj(attn_out)

        residual = hidden_states
        hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

    kv_cache.cur_len = end_pos
    hidden_states = model.model.norm(hidden_states)
    return model.lm_head(hidden_states)


# =============================================================================
# Overlapped Double-Buffered DMA + Multi-Query Online-LSE Forward Pass
# =============================================================================


@torch.no_grad()
def qwen2_forward_overlapped_dma_online_lse(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,  # (1, Q_len)
    start_pos: int,
    pinned_chunks: list[list[CoalescedPinnedKVChunk]],  # [L][C]
    chunk_spans: list[tuple[int, int]],  # [(t_start, t_end), ...]
    centroids_bf16: torch.Tensor,
    h_mat_bf16: torch.Tensor,
    staging_bufs: list[torch.Tensor],  # 2 pre-allocated GPU uint8 buffers
    dma_stream: torch.cuda.Stream,
    compute_stream: torch.cuda.Stream,
    dma_done_events: list[torch.cuda.Event],  # 2 reusable ping-pong events
    compute_done_events: list[torch.cuda.Event],  # 2 reusable ping-pong events
    resident_kv: StaticGPUKVCache,
    pre_staged_gpu_slabs: list[list[torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, float]:
    """Double-buffered zero-malloc async H2D DMA overlapped with multi-query online-LSE verify."""
    device = input_ids.device
    cfg = model.config
    num_layers = cfg.num_hidden_layers
    num_chunks = len(pinned_chunks[0])
    h_q = cfg.num_attention_heads
    h_kv = cfg.num_key_value_heads
    gqa_g = h_q // h_kv
    head_dim = cfg.hidden_size // h_q
    q_len = input_ids.shape[1]
    scale = 1.0 / math.sqrt(head_dim)
    use_dma = pre_staged_gpu_slabs is None

    flat_slabs = [(l_idx, c_idx) for l_idx in range(num_layers) for c_idx in range(num_chunks)]
    total_slabs = len(flat_slabs)

    n_slots = len(staging_bufs)
    lookahead = min(n_slots - 1, total_slabs - 1)
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    ev_start.record(compute_stream)
    if use_dma:
        dma_stream.wait_stream(compute_stream)
        with torch.cuda.stream(dma_stream):
            for k in range(lookahead + 1):
                lk, ck = flat_slabs[k]
                srck = pinned_chunks[lk][ck].pinned_bytes
                staging_bufs[k % n_slots][: srck.numel()].copy_(srck, non_blocking=True)
                dma_done_events[k % n_slots].record(dma_stream)

    # Embedding + RoPE on compute_stream (overlaps with slab 0 DMA)
    hidden_states = model.model.embed_tokens(input_ids)
    position_ids = torch.arange(start_pos, start_pos + q_len, dtype=torch.long, device=device).unsqueeze(0)
    cos, sin = model.model.rotary_emb(hidden_states, position_ids)
    causal_draft_mask = torch.tril(torch.ones((q_len, q_len), dtype=torch.bool, device=device))

    flat_idx = 0
    for l_idx in range(num_layers):
        layer = model.model.layers[l_idx]
        attn = layer.self_attn

        residual = hidden_states
        normed = layer.input_layernorm(hidden_states)

        q = attn.q_proj(normed).view(1, q_len, h_q, head_dim).transpose(1, 2)
        k_new = attn.k_proj(normed).view(1, q_len, h_kv, head_dim).transpose(1, 2)
        v_new = attn.v_proj(normed).view(1, q_len, h_kv, head_dim).transpose(1, 2)
        q, k_new = apply_rotary_pos_emb(q, k_new, cos, sin)

        q_grouped = q[0].view(h_kv, gqa_g, q_len, head_dim)
        k_new_3d = k_new[0]
        v_new_3d = v_new[0]

        acc = GPUOnlineLSEAccumulator(h_kv, gqa_g, q_len, head_dim, device)

        for c_idx in range(num_chunks):
            curr_slot = flat_idx % n_slots
            prefetch_idx = flat_idx + lookahead + 1
            meta = pinned_chunks[l_idx][c_idx]

            if use_dma:
                # Wait for current slab DMA, dequantize, record slot free
                compute_stream.wait_event(dma_done_events[curr_slot])
                slab_view = staging_bufs[curr_slot][: meta.nbytes]
                k_c, v_c = dequantize_coalesced_gpu_slab(
                    slab_view, meta, centroids_bf16, h_mat_bf16
                )
                compute_done_events[curr_slot].record(compute_stream)

                # Immediately launch lookahead slab async DMA into freed ring slot
                if prefetch_idx < total_slabs:
                    p_slot = prefetch_idx % n_slots
                    with torch.cuda.stream(dma_stream):
                        dma_stream.wait_event(compute_done_events[p_slot])
                        nl, nc = flat_slabs[prefetch_idx]
                        src_n = pinned_chunks[nl][nc].pinned_bytes
                        staging_bufs[p_slot][: src_n.numel()].copy_(src_n, non_blocking=True)
                        dma_done_events[p_slot].record(dma_stream)
            else:
                slab_view = pre_staged_gpu_slabs[l_idx][c_idx]
                k_c, v_c = dequantize_coalesced_gpu_slab(
                    slab_view, meta, centroids_bf16, h_mat_bf16
                )

            t_start, t_end = chunk_spans[c_idx]
            resident_kv.k_bufs[l_idx][:, t_start:t_end, :].copy_(k_c)
            resident_kv.v_bufs[l_idx][:, t_start:t_end, :].copy_(v_c)

            acc.update(q_grouped, k_c, v_c, scale=scale)
            flat_idx += 1

        # Deposit new draft KV + merge causal draft self-attention
        resident_kv.k_bufs[l_idx][:, start_pos : start_pos + q_len, :].copy_(k_new_3d)
        resident_kv.v_bufs[l_idx][:, start_pos : start_pos + q_len, :].copy_(v_new_3d)
        acc.update(q_grouped, k_new_3d, v_new_3d, scale=scale, causal_mask=causal_draft_mask)

        attn_out = acc.finalize(out_dtype=hidden_states.dtype)
        attn_out = attn_out.transpose(0, 1).contiguous().view(1, q_len, h_q * head_dim)
        hidden_states = residual + attn.o_proj(attn_out)

        residual = hidden_states
        hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

    resident_kv.cur_len = start_pos + q_len
    hidden_states = model.model.norm(hidden_states)
    logits = model.lm_head(hidden_states)

    ev_end.record(compute_stream)
    torch.cuda.synchronize()
    return logits, ev_start.elapsed_time(ev_end)


# =============================================================================
# Realistic 8K–16K Code Context Generator + Chunked Prefill
# =============================================================================


def build_code_context_and_prompt(
    tokenizer: Any, target_seq_len: int, prompt_variant: int = 0
) -> tuple[torch.Tensor, list[int]]:
    """Construct an in-distribution ChatML code context of exact length `target_seq_len`."""
    modules = [
        '''# Module {i}: KVHawk DMA Ring Scheduler & Speculative Page Table
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

@dataclass
class PageDescriptor_{i}:
    page_id: int
    layer_idx: int
    chunk_idx: int
    slot_id: int
    packed_bytes: int
    checksum_crc32: int

class DoubleBufferRing_{i}:
    """Ping-pong DMA ring buffer for overlapped PCIe chunk streaming."""
    def __init__(self, num_slots: int = 2, chunk_tokens: int = 1024):
        self.num_slots = num_slots
        self.chunk_tokens = chunk_tokens
        self.active_slot = 0
        self.pending_events: Dict[int, int] = {{}}
        self.completed_chunks: List[int] = []

    def schedule_prefetch(self, chunk_idx: int) -> Tuple[int, Optional[int]]:
        slot = chunk_idx % self.num_slots
        wait_slot = slot if chunk_idx >= self.num_slots else None
        self.pending_events[chunk_idx] = slot
        return slot, wait_slot

    def mark_compute_done(self, chunk_idx: int) -> int:
        slot = self.pending_events.pop(chunk_idx, chunk_idx % self.num_slots)
        self.completed_chunks.append(chunk_idx)
        return slot
''',
        '''# Module {i}: Online Log-Sum-Exp Multi-Query Attention Reducer
import math

def online_lse_merge_{i}(m_a: float, l_a: float, o_a: float, m_b: float, l_b: float, o_b: float):
    m_new = max(m_a, m_b)
    alpha = math.exp(m_a - m_new)
    beta = math.exp(m_b - m_new)
    l_new = l_a * alpha + l_b * beta
    o_new = o_a * alpha + o_b * beta
    return m_new, l_new, o_new

def verify_speculative_window_{i}(draft_ids: list, target_ids: list) -> tuple:
    accepted = []
    for d_tok, t_tok in zip(draft_ids, target_ids):
        if d_tok == t_tok:
            accepted.append(d_tok)
        else:
            accepted.append(t_tok)
            return accepted, len(accepted) - 1
    accepted.append(target_ids[len(draft_ids)])
    return accepted, len(draft_ids)
''',
    ]
    tasks = [
        (
            "\n\nBased on the repository snapshot above, implement a clean Python class "
            "`SpecStreamVerifier` with `__init__(self, ring, chunk_tokens)`, `schedule_chunk(self, chunk_idx)`, "
            "and `compute_bandwidth_gbps(self, total_bytes, elapsed_ms)` methods. Output only Python code."
        ),
        (
            "\n\nBased on the repository snapshot above, implement a clean Python function "
            "`test_double_buffer_ring_invariants()` that creates `DoubleBufferRing_0(num_slots=2)`, "
            "verifies `schedule_prefetch` slot parity, and asserts `verify_speculative_window_1` returns "
            "the exact accepted count and bonus token. Output only Python code."
        ),
    ]

    # Build ChatML header + footer token IDs so exact total length == target_seq_len
    placeholder = "<<<CODE_SNAPSHOT>>>"
    msgs = [
        {"role": "system", "content": "You are an expert Python systems engineer."},
        {"role": "user", "content": f"Repository snapshot:\n```python\n{placeholder}\n```{tasks[prompt_variant % len(tasks)]}"},
    ]
    template_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    head_str, tail_str = template_str.split(placeholder, 1)
    head_ids = tokenizer.encode(head_str, add_special_tokens=False)
    tail_ids = tokenizer.encode(tail_str, add_special_tokens=False)

    needed_mid = target_seq_len - len(head_ids) - len(tail_ids)
    assert needed_mid > 0

    chunks_text = ["# KVHawk v1.2.0 SpecStream Codebase Snapshot\n"]
    idx = 0
    while True:
        chunks_text.append(modules[idx % len(modules)].format(i=idx))
        idx += 1
        if idx % 8 == 0:
            mid_ids = tokenizer.encode("".join(chunks_text), add_special_tokens=False)
            if len(mid_ids) >= needed_mid:
                break
    mid_ids = tokenizer.encode("".join(chunks_text), add_special_tokens=False)[:needed_mid]
    full_ids = head_ids + mid_ids + tail_ids
    assert len(full_ids) == target_seq_len
    return torch.tensor([full_ids], dtype=torch.long), full_ids


@torch.no_grad()
def chunked_prefill_kv(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    prefill_chunk: int = 2048,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    device = next(model.parameters()).device
    seq_len = input_ids.shape[1]
    cache = DynamicCache()
    last_logits = None
    for start in range(0, seq_len, prefill_chunk):
        end = min(seq_len, start + prefill_chunk)
        out = model(
            input_ids=input_ids[:, start:end].to(device),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        last_logits = out.logits[:, -1:, :]
    kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []
    if hasattr(cache, "layers"):
        for layer_cache in cache.layers:
            kv_list.append((layer_cache.keys[0].contiguous(), layer_cache.values[0].contiguous()))
    elif hasattr(cache, "key_cache"):
        for l_idx in range(len(cache.key_cache)):
            kv_list.append((cache.key_cache[l_idx][0].contiguous(), cache.value_cache[l_idx][0].contiguous()))
    else:
        for l_idx in range(len(cache)):
            k_l, v_l = cache[l_idx]
            kv_list.append((k_l[0].contiguous(), v_l[0].contiguous()))
    del cache
    torch.cuda.empty_cache()
    return kv_list, last_logits


# =============================================================================
# Arm Runners
# =============================================================================


@torch.no_grad()
def run_arm1_bf16_serialized(
    target_model: AutoModelForCausalLM,
    first_token_id: int,
    seq_len: int,
    pinned_bf16_kv: list[tuple[torch.Tensor, torch.Tensor]],
    target_kv_cache: StaticGPUKVCache,
    gen_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Arm 1: Serialized Full BF16 H2D transfer + autoregressive target decode."""
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev2 = torch.cuda.Event(enable_timing=True)
    ev3 = torch.cuda.Event(enable_timing=True)

    # 1. Serialized full BF16 H2D mount into pre-allocated static KV cache
    ev0.record()
    for l_idx, (k_p, v_p) in enumerate(pinned_bf16_kv):
        target_kv_cache.k_bufs[l_idx][:, :seq_len, :].copy_(k_p, non_blocking=False)
        target_kv_cache.v_bufs[l_idx][:, :seq_len, :].copy_(v_p, non_blocking=False)
    target_kv_cache.cur_len = seq_len
    ev1.record()

    # 2. First autoregressive step
    generated = [first_token_id]
    cur_tok = torch.tensor([[first_token_id]], dtype=torch.long, device=device)
    logits = qwen2_forward_static_kv(target_model, cur_tok, target_kv_cache)
    next_id = int(torch.argmax(logits[0, -1]).item())
    generated.append(next_id)
    ev2.record()

    # 3. Steady-state autoregressive decode
    for _ in range(gen_tokens - 1):
        cur_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits = qwen2_forward_static_kv(target_model, cur_tok, target_kv_cache)
        next_id = int(torch.argmax(logits[0, -1]).item())
        generated.append(next_id)
    ev3.record()
    torch.cuda.synchronize()

    h2d_bf16_ms = ev0.elapsed_time(ev1)
    ttft_ms = ev0.elapsed_time(ev2)
    decode_ms = ev2.elapsed_time(ev3)
    return {
        "h2d_bf16_ms": h2d_bf16_ms,
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "tok_s": (gen_tokens - 1) / (decode_ms / 1e3),
        "tokens": generated,
    }


@torch.no_grad()
def run_arm2_3bit_serialized(
    target_model: AutoModelForCausalLM,
    first_token_id: int,
    seq_len: int,
    pinned_chunks: list[list[CoalescedPinnedKVChunk]],
    chunk_spans: list[tuple[int, int]],
    centroids_bf16: torch.Tensor,
    h_mat_bf16: torch.Tensor,
    staging_buf: torch.Tensor,
    target_kv_cache: StaticGPUKVCache,
    gen_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Arm 2: Serialized 3-bit `.kvimage` H2D mount + autoregressive target decode (KVHawk v1.0.0)."""
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev_h2d = torch.cuda.Event(enable_timing=True)
    ev_deq = torch.cuda.Event(enable_timing=True)
    ev_ttft = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    # 1. Serialized 3-bit H2D transfer (measure pure H2D + dequant serialized)
    ev0.record()
    gpu_slabs: list[list[torch.Tensor]] = []
    for layer_chunks in pinned_chunks:
        row = []
        for c in layer_chunks:
            buf = torch.empty((c.nbytes,), dtype=torch.uint8, device=device)
            buf.copy_(c.pinned_bytes, non_blocking=False)
            row.append(buf)
        gpu_slabs.append(row)
    ev_h2d.record()

    # 2. Serialized 3-bit dequantize into static KV cache
    for l_idx, layer_chunks in enumerate(pinned_chunks):
        for c_idx, meta in enumerate(layer_chunks):
            k_c, v_c = dequantize_coalesced_gpu_slab(
                gpu_slabs[l_idx][c_idx], meta, centroids_bf16, h_mat_bf16
            )
            t_start, t_end = chunk_spans[c_idx]
            target_kv_cache.k_bufs[l_idx][:, t_start:t_end, :].copy_(k_c)
            target_kv_cache.v_bufs[l_idx][:, t_start:t_end, :].copy_(v_c)
    del gpu_slabs
    target_kv_cache.cur_len = seq_len
    ev_deq.record()

    # 3. First autoregressive step
    generated = [first_token_id]
    cur_tok = torch.tensor([[first_token_id]], dtype=torch.long, device=device)
    logits = qwen2_forward_static_kv(target_model, cur_tok, target_kv_cache)
    next_id = int(torch.argmax(logits[0, -1]).item())
    generated.append(next_id)
    ev_ttft.record()

    # 4. Steady-state autoregressive decode
    for _ in range(gen_tokens - 1):
        cur_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits = qwen2_forward_static_kv(target_model, cur_tok, target_kv_cache)
        next_id = int(torch.argmax(logits[0, -1]).item())
        generated.append(next_id)
    ev_end.record()
    torch.cuda.synchronize()

    return {
        "h2d_3bit_ms": ev0.elapsed_time(ev_h2d),
        "unpack_3bit_ms": ev_h2d.elapsed_time(ev_deq),
        "ttft_ms": ev0.elapsed_time(ev_ttft),
        "decode_ms": ev_ttft.elapsed_time(ev_end),
        "tok_s": (gen_tokens - 1) / (ev_ttft.elapsed_time(ev_end) / 1e3),
        "tokens": generated,
    }


@torch.no_grad()
def draft_propose_gamma_tokens(
    draft_model: AutoModelForCausalLM,
    anchor_token_id: int,
    draft_kv_cache: StaticGPUKVCache,
    gamma: int,
    device: torch.device,
) -> list[int]:
    """Generate `gamma` greedy draft tokens into `draft_kv_cache`."""
    cur_tok = anchor_token_id
    draft_ids: list[int] = []
    for _ in range(gamma):
        t = torch.tensor([[cur_tok]], dtype=torch.long, device=device)
        logits = qwen2_forward_static_kv(draft_model, t, draft_kv_cache)
        cur_tok = int(torch.argmax(logits[0, -1]).item())
        draft_ids.append(cur_tok)
    return draft_ids


@torch.no_grad()
def measure_isolated_dma_and_compute_ms(
    target_model: AutoModelForCausalLM,
    verify_ids: torch.Tensor,
    start_pos: int,
    pinned_chunks: list[list[CoalescedPinnedKVChunk]],
    chunk_spans: list[tuple[int, int]],
    centroids_bf16: torch.Tensor,
    h_mat_bf16: torch.Tensor,
    staging_bufs: list[torch.Tensor],
    dma_stream: torch.cuda.Stream,
    compute_stream: torch.cuda.Stream,
    dma_done_events: list[torch.cuda.Event],
    compute_done_events: list[torch.cuda.Event],
    target_kv_cache: StaticGPUKVCache,
    device: torch.device,
) -> tuple[float, float]:
    """Measure pure isolated 3-bit DMA H2D ms & pure isolated compute ms (apples-to-apples)."""
    # 1. Pure isolated H2D DMA into pre-allocated staging buffer
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for layer_chunks in pinned_chunks:
        for c in layer_chunks:
            staging_bufs[0][: c.nbytes].copy_(c.pinned_bytes, non_blocking=True)
    ev1.record()
    torch.cuda.synchronize()
    pure_dma_ms = ev0.elapsed_time(ev1)

    # Stage all slabs on GPU once so pure compute has zero H2D
    gpu_slabs = [
        [c.pinned_bytes.to(device, non_blocking=False) for c in layer_chunks]
        for layer_chunks in pinned_chunks
    ]
    torch.cuda.synchronize()

    # 2. Pure isolated compute using the EXACT SAME function with pre_staged_gpu_slabs
    _, pure_compute_ms = qwen2_forward_overlapped_dma_online_lse(
        target_model,
        verify_ids,
        start_pos=start_pos,
        pinned_chunks=pinned_chunks,
        chunk_spans=chunk_spans,
        centroids_bf16=centroids_bf16,
        h_mat_bf16=h_mat_bf16,
        staging_bufs=staging_bufs,
        dma_stream=dma_stream,
        compute_stream=compute_stream,
        dma_done_events=dma_done_events,
        compute_done_events=compute_done_events,
        resident_kv=target_kv_cache,
        pre_staged_gpu_slabs=gpu_slabs,
    )

    del gpu_slabs
    torch.cuda.empty_cache()
    return pure_dma_ms, pure_compute_ms


@torch.no_grad()
def run_arm3_specstream_overlapped(
    target_model: AutoModelForCausalLM,
    draft_model: AutoModelForCausalLM,
    first_token_id: int,
    seq_len: int,
    pinned_chunks: list[list[CoalescedPinnedKVChunk]],
    chunk_spans: list[tuple[int, int]],
    draft_kv_cache: StaticGPUKVCache,
    target_kv_cache: StaticGPUKVCache,
    centroids_bf16: torch.Tensor,
    h_mat_bf16: torch.Tensor,
    staging_bufs: list[torch.Tensor],
    dma_stream: torch.cuda.Stream,
    dma_done_events: list[torch.cuda.Event],
    compute_done_events: list[torch.cuda.Event],
    gamma: int,
    gen_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Arm 3: SpecStream Overlapped Double-Buffered 3-Bit Async DMA + Multi-Query Spec Verify."""
    compute_stream = torch.cuda.current_stream(device=device)

    draft_kv_cache.truncate(seq_len)
    target_kv_cache.truncate(0)

    torch.cuda.synchronize()
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_draft0 = torch.cuda.Event(enable_timing=True)
    ev_ttft = torch.cuda.Event(enable_timing=True)
    ev_steady_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    # ---- ROUND 0: Draft gamma tokens -> Overlapped DMA + Multi-Query Online-LSE Verify ----
    ev_start.record(compute_stream)
    draft_ids_0 = draft_propose_gamma_tokens(
        draft_model, first_token_id, draft_kv_cache, gamma, device
    )
    ev_draft0.record(compute_stream)

    verify_ids_0 = torch.tensor([[first_token_id] + draft_ids_0], dtype=torch.long, device=device)
    logits_0, overlapped_target_wall_ms = qwen2_forward_overlapped_dma_online_lse(
        target_model,
        verify_ids_0,
        start_pos=seq_len,
        pinned_chunks=pinned_chunks,
        chunk_spans=chunk_spans,
        centroids_bf16=centroids_bf16,
        h_mat_bf16=h_mat_bf16,
        staging_bufs=staging_bufs,
        dma_stream=dma_stream,
        compute_stream=compute_stream,
        dma_done_events=dma_done_events,
        compute_done_events=compute_done_events,
        resident_kv=target_kv_cache,
    )
    emitted_0, acc_0 = verify_greedy_speculative_tokens(
        draft_ids_0, logits_0[0].float().cpu().numpy()
    )
    ev_ttft.record(compute_stream)
    torch.cuda.synchronize()

    draft0_ms = ev_start.elapsed_time(ev_draft0)
    ttft_burst_ms = ev_start.elapsed_time(ev_ttft)

    generated: list[int] = [first_token_id] + emitted_0
    keep_len = seq_len + acc_0 + 1
    target_kv_cache.truncate(keep_len)
    if acc_0 < gamma:
        draft_kv_cache.truncate(keep_len)
    else:
        d_last = torch.tensor([[draft_ids_0[-1]]], dtype=torch.long, device=device)
        _ = qwen2_forward_static_kv(draft_model, d_last, draft_kv_cache)

    total_proposed = gamma
    total_accepted = acc_0
    spec_rounds = 1

    # ---- STEADY-STATE SPECULATIVE DECODE ROUNDS ----
    ev_steady_start.record(compute_stream)
    steady_tokens_generated = 0
    target_total_tokens = gen_tokens + 1

    while len(generated) < target_total_tokens:
        anchor_tok = generated[-1]
        cur_pos = target_kv_cache.cur_len
        draft_ids = draft_propose_gamma_tokens(
            draft_model, anchor_tok, draft_kv_cache, gamma, device
        )
        verify_ids = torch.tensor([[anchor_tok] + draft_ids], dtype=torch.long, device=device)
        logits = qwen2_forward_static_kv(target_model, verify_ids, target_kv_cache)
        emitted, acc = verify_greedy_speculative_tokens(
            draft_ids, logits[0].float().cpu().numpy()
        )
        total_proposed += gamma
        total_accepted += acc
        spec_rounds += 1

        remaining = target_total_tokens - len(generated)
        if len(emitted) > remaining:
            generated.extend(emitted[:remaining])
            steady_tokens_generated += remaining
            break

        generated.extend(emitted)
        steady_tokens_generated += len(emitted)
        new_keep = cur_pos + acc + 1
        target_kv_cache.truncate(new_keep)
        if acc < gamma:
            draft_kv_cache.truncate(new_keep)
        else:
            d_last = torch.tensor([[draft_ids[-1]]], dtype=torch.long, device=device)
            _ = qwen2_forward_static_kv(draft_model, d_last, draft_kv_cache)

    ev_end.record(compute_stream)
    torch.cuda.synchronize()
    steady_decode_ms = ev_steady_start.elapsed_time(ev_end)
    tok_s = steady_tokens_generated / max(1e-6, steady_decode_ms / 1e3)

    # Measure isolated pure DMA and pure compute for exact H2D hidden % accounting
    pure_dma_ms, pure_compute_ms = measure_isolated_dma_and_compute_ms(
        target_model,
        verify_ids_0,
        seq_len,
        pinned_chunks,
        chunk_spans,
        centroids_bf16,
        h_mat_bf16,
        staging_bufs,
        dma_stream,
        compute_stream,
        dma_done_events,
        compute_done_events,
        target_kv_cache,
        device,
    )

    return {
        "draft0_ms": draft0_ms,
        "overlapped_target_wall_ms": overlapped_target_wall_ms,
        "ttft_burst_ms": ttft_burst_ms,
        "first_round_tokens_emitted": len(emitted_0),
        "first_round_draft_accepted": acc_0,
        "pure_dma_ms": pure_dma_ms,
        "pure_compute_ms": pure_compute_ms,
        "steady_decode_ms": steady_decode_ms,
        "steady_tokens_generated": steady_tokens_generated,
        "tok_s": tok_s,
        "draft_tokens_proposed": total_proposed,
        "draft_tokens_accepted": total_accepted,
        "spec_rounds": spec_rounds,
        "tokens": generated,
    }


# =============================================================================
# Main Evaluation Driver
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--seq-lens", default="8192,16384")
    parser.add_argument("--gammas", default="4,6,8")
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--num-prompts", type=int, default=2)
    parser.add_argument("--output-json", default="/tmp/v120_specstream_dma_report.json")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    gpu_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    print(f"[SpecStream] GPU: {gpu_name} ({gpu_vram_gb:.1f} GiB), PyTorch {torch.__version__}", flush=True)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    print(f"[SpecStream] Loading target {args.target_model} (BF16)...", flush=True)
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()

    print(f"[SpecStream] Loading draft {args.draft_model} (BF16)...", flush=True)
    draft_model = AutoModelForCausalLM.from_pretrained(
        args.draft_model, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()

    t_cfg = target_model.config
    d_cfg = draft_model.config
    num_layers = t_cfg.num_hidden_layers
    h_q = t_cfg.num_attention_heads
    h_kv = t_cfg.num_key_value_heads
    head_dim = t_cfg.hidden_size // h_q

    centroids_f32 = torch.tensor(TURBOQUANT_3BIT_CENTROIDS, dtype=torch.float32, device=device)
    centroids_bf16 = centroids_f32.to(torch.bfloat16)
    bounds_f32 = 0.5 * (centroids_f32[:-1] + centroids_f32[1:])
    h_mat_f32 = build_hadamard_matrix_torch(head_dim, device)
    # Inverse of R = diag(s) @ H is R.T
    h_mat_bf16 = h_mat_f32.t().contiguous().to(torch.bfloat16)

    dma_stream = torch.cuda.Stream(device=device)
    n_ring_slots = 4
    dma_done_events = [torch.cuda.Event(enable_timing=False) for _ in range(n_ring_slots)]
    compute_done_events = [torch.cuda.Event(enable_timing=False) for _ in range(n_ring_slots)]

    seq_lens = [int(x) for x in args.seq_lens.split(",")]
    gammas = [int(x) for x in args.gammas.split(",")]
    results_by_config: list[dict[str, Any]] = []

    for seq_len in seq_lens:
        # 2 chunks per layer (4096 tok/chunk @ 8K, 8192 tok/chunk @ 16K) -> 56 coalesced PCIe slabs
        chunk_tokens = seq_len // 2
        spec_cfg = SpecStreamConfig(
            num_layers=num_layers,
            num_q_heads=h_q,
            num_kv_heads=h_kv,
            head_dim=head_dim,
            seq_len=seq_len,
            chunk_tokens=chunk_tokens,
            gamma=gammas[0],
            num_buffers=2,
            bits=3,
            sink_tokens=4,
        )
        sched = SpecStreamChunkSchedule.from_config(spec_cfg)
        sched_audit = sched.verify_invariants(strict=True)
        chunk_spans = [(c.token_start, c.token_end) for c in sched.chunks]

        print(
            f"\n=== Context S={seq_len} (chunks={spec_cfg.num_chunks}x{chunk_tokens}, "
            f"BF16={spec_cfg.total_bf16_bytes/1e6:.1f} MB, 3-bit={spec_cfg.total_packed_bytes/1e6:.1f} MB, "
            f"ratio={spec_cfg.compression_ratio:.2f}x) ===",
            flush=True,
        )

        # Pre-allocate static target & draft KV caches for this context length
        max_len = seq_len + args.gen_tokens + max(gammas) + 16
        target_kv_cache = StaticGPUKVCache(num_layers, h_kv, max_len, head_dim, torch.bfloat16, device)
        draft_kv_cache = StaticGPUKVCache(
            d_cfg.num_hidden_layers,
            d_cfg.num_key_value_heads,
            max_len,
            d_cfg.hidden_size // d_cfg.num_attention_heads,
            torch.bfloat16,
            device,
        )

        gamma_list_here = gammas if seq_len == seq_lens[0] else [6]
        prompt_runs: list[dict[str, Any]] = []

        for p_idx in range(args.num_prompts):
            input_ids, _ = build_code_context_and_prompt(tokenizer, seq_len, prompt_variant=p_idx)
            target_kv_gpu, last_logits = chunked_prefill_kv(target_model, input_ids, prefill_chunk=2048)
            first_token_id = int(torch.argmax(last_logits[0, -1]).item())
            draft_kv_gpu, _ = chunked_prefill_kv(draft_model, input_ids, prefill_chunk=2048)
            draft_kv_cache.load_prefix(draft_kv_gpu)
            del draft_kv_gpu

            # Pinned host BF16 KV (Arm 1)
            pinned_bf16_kv = [
                (k.contiguous().cpu().pin_memory(), v.contiguous().cpu().pin_memory())
                for k, v in target_kv_gpu
            ]
            total_bytes_bf16 = sum(
                k.numel() * k.element_size() + v.numel() * v.element_size()
                for k, v in pinned_bf16_kv
            )

            # Pinned host coalesced 3-bit TurboQuant `.kvimage` chunks (Arm 2 & Arm 3)
            pinned_chunks: list[list[CoalescedPinnedKVChunk]] = []
            max_chunk_bytes = 0
            for l_idx in range(num_layers):
                k_l, v_l = target_kv_gpu[l_idx]
                layer_chunks = []
                for c_desc in sched.chunks:
                    k_sl = k_l[:, c_desc.token_start : c_desc.token_end, :]
                    v_sl = v_l[:, c_desc.token_start : c_desc.token_end, :]
                    chk = quantize_kv_chunk_to_coalesced_pinned(
                        k_sl, v_sl, bounds_f32, h_mat_f32, sink_tokens=c_desc.sink_count
                    )
                    max_chunk_bytes = max(max_chunk_bytes, chk.nbytes)
                    layer_chunks.append(chk)
                pinned_chunks.append(layer_chunks)
            total_bytes_3bit = sum(c.nbytes for lc in pinned_chunks for c in lc)

            # Pre-allocate 4 GPU ring DMA staging buffers (ZERO malloc during DMA!)
            staging_bufs = [
                torch.empty((max_chunk_bytes,), dtype=torch.uint8, device=device)
                for _ in range(n_ring_slots)
            ]

            del target_kv_gpu
            torch.cuda.empty_cache()

            # Warmup all 3 arms once on prompt 0 to prime cuBLAS, SDPA, and CUDA DMA stream
            if p_idx == 0:
                _ = run_arm1_bf16_serialized(
                    target_model, first_token_id, seq_len, pinned_bf16_kv, target_kv_cache, 4, device
                )
                _ = run_arm2_3bit_serialized(
                    target_model,
                    first_token_id,
                    seq_len,
                    pinned_chunks,
                    chunk_spans,
                    centroids_bf16,
                    h_mat_bf16,
                    staging_bufs[0],
                    target_kv_cache,
                    4,
                    device,
                )
                _ = run_arm3_specstream_overlapped(
                    target_model,
                    draft_model,
                    first_token_id,
                    seq_len,
                    pinned_chunks,
                    chunk_spans,
                    draft_kv_cache,
                    target_kv_cache,
                    centroids_bf16,
                    h_mat_bf16,
                    staging_bufs,
                    dma_stream,
                    dma_done_events,
                    compute_done_events,
                    4,
                    8,
                    device,
                )

            arm1 = run_arm1_bf16_serialized(
                target_model, first_token_id, seq_len, pinned_bf16_kv, target_kv_cache, args.gen_tokens, device
            )
            arm2 = run_arm2_3bit_serialized(
                target_model,
                first_token_id,
                seq_len,
                pinned_chunks,
                chunk_spans,
                centroids_bf16,
                h_mat_bf16,
                staging_bufs[0],
                target_kv_cache,
                args.gen_tokens,
                device,
            )
            arm2_vs_arm1 = sum(1 for a, b in zip(arm1["tokens"], arm2["tokens"]) if a == b) / len(arm1["tokens"])

            arm3_by_gamma: dict[int, dict[str, Any]] = {}
            for gamma in gamma_list_here:
                a3 = run_arm3_specstream_overlapped(
                    target_model,
                    draft_model,
                    first_token_id,
                    seq_len,
                    pinned_chunks,
                    chunk_spans,
                    draft_kv_cache,
                    target_kv_cache,
                    centroids_bf16,
                    h_mat_bf16,
                    staging_bufs,
                    dma_stream,
                    dma_done_events,
                    compute_done_events,
                    gamma,
                    args.gen_tokens,
                    device,
                )
                exact_vs_arm2 = a3["tokens"] == arm2["tokens"]
                match_vs_arm2 = sum(1 for a, b in zip(a3["tokens"], arm2["tokens"]) if a == b) / len(arm2["tokens"])
                match_vs_arm1 = sum(1 for a, b in zip(a3["tokens"], arm1["tokens"]) if a == b) / len(arm1["tokens"])

                tel = OverlapTelemetry(
                    total_bytes_3bit=total_bytes_3bit,
                    total_bytes_bf16=total_bytes_bf16,
                    h2d_serialized_bf16_ms=arm1["h2d_bf16_ms"],
                    h2d_serialized_3bit_ms=arm2["h2d_3bit_ms"],
                    h2d_dma_total_ms=a3["pure_dma_ms"],
                    compute_total_ms=a3["pure_compute_ms"],
                    overlapped_wall_ms=a3["overlapped_target_wall_ms"],
                    arm1_ttft_ms=arm1["ttft_ms"],
                    arm2_ttft_ms=arm2["ttft_ms"],
                    arm3_ttft_ms=a3["ttft_burst_ms"],
                    arm1_tok_s=arm1["tok_s"],
                    arm2_tok_s=arm2["tok_s"],
                    arm3_tok_s=a3["tok_s"],
                    draft_tokens_proposed=a3["draft_tokens_proposed"],
                    draft_tokens_accepted=a3["draft_tokens_accepted"],
                    spec_rounds=a3["spec_rounds"],
                    gamma=gamma,
                    seq_len=seq_len,
                    extra={
                        "prompt_idx": p_idx,
                        "arm2_unpack_3bit_ms": round(arm2["unpack_3bit_ms"], 3),
                        "arm3_draft0_ms": round(a3["draft0_ms"], 3),
                        "arm3_first_round_tokens_emitted": a3["first_round_tokens_emitted"],
                        "arm3_effective_ttft_per_tok_ms": round(
                            a3["ttft_burst_ms"] / max(1, a3["first_round_tokens_emitted"]), 3
                        ),
                        "arm3_exact_greedy_parity_vs_arm2": exact_vs_arm2,
                        "arm3_token_match_rate_vs_arm2": round(match_vs_arm2, 4),
                        "arm3_token_match_rate_vs_arm1_bf16": round(match_vs_arm1, 4),
                        "arm2_token_match_rate_vs_arm1_bf16": round(arm2_vs_arm1, 4),
                    },
                )
                arm3_by_gamma[gamma] = tel.to_dict()
                print(
                    f"  [S={seq_len} p={p_idx} gamma={gamma}] "
                    f"H2D_hidden={tel.h2d_latency_hidden_pct:.1f}% "
                    f"(DMA={a3['pure_dma_ms']:.2f}ms, Comp={a3['pure_compute_ms']:.2f}ms, Wall={a3['overlapped_target_wall_ms']:.2f}ms) | "
                    f"TTFT: A1={arm1['ttft_ms']:.1f}ms A2={arm2['ttft_ms']:.1f}ms A3={a3['ttft_burst_ms']:.1f}ms "
                    f"(eff/tok={a3['ttft_burst_ms']/max(1,a3['first_round_tokens_emitted']):.1f}ms, burst={a3['first_round_tokens_emitted']}tok) | "
                    f"tok/s: A1={arm1['tok_s']:.1f} A2={arm2['tok_s']:.1f} A3={a3['tok_s']:.1f} "
                    f"({tel.throughput_gain_vs_arm1_pct:+.1f}% vs A1, alpha={tel.spec_acceptance_rate:.3f}, "
                    f"matchA2={match_vs_arm2:.3f}, matchA1={match_vs_arm1:.3f})",
                    flush=True,
                )

            prompt_runs.append(
                {
                    "prompt_idx": p_idx,
                    "arm1_preview": tokenizer.decode(arm1["tokens"][:32]),
                    "arm2_preview": tokenizer.decode(arm2["tokens"][:32]),
                    "arm3_by_gamma": arm3_by_gamma,
                }
            )
            del pinned_bf16_kv, pinned_chunks, staging_bufs
            gc.collect()
            torch.cuda.empty_cache()

        del target_kv_cache, draft_kv_cache
        gc.collect()
        torch.cuda.empty_cache()

        aggregated_by_gamma: dict[str, dict[str, Any]] = {}
        for gamma in gamma_list_here:
            runs_g = [pr["arm3_by_gamma"][gamma] for pr in prompt_runs]
            keys_to_avg = [
                "h2d_serialized_bf16_ms",
                "h2d_serialized_3bit_ms",
                "h2d_dma_total_ms",
                "compute_total_ms",
                "overlapped_wall_ms",
                "h2d_latency_hidden_ms",
                "h2d_latency_hidden_pct",
                "pcie_bw_3bit_gbps",
                "pcie_bw_bf16_gbps",
                "arm1_ttft_ms",
                "arm2_ttft_ms",
                "arm3_ttft_ms",
                "ttft_speedup_vs_arm1",
                "ttft_speedup_vs_arm2",
                "arm1_tok_s",
                "arm2_tok_s",
                "arm3_tok_s",
                "throughput_gain_vs_arm1_pct",
                "throughput_gain_vs_arm2_pct",
                "spec_acceptance_rate",
                "mean_tokens_per_step",
            ]
            agg = {k: round(float(np.mean([r[k] for r in runs_g])), 3) for k in keys_to_avg}
            agg["total_bytes_3bit"] = runs_g[0]["total_bytes_3bit"]
            agg["total_bytes_bf16"] = runs_g[0]["total_bytes_bf16"]
            agg["compression_ratio"] = runs_g[0]["compression_ratio"]
            agg["arm3_exact_greedy_parity_vs_arm2_all"] = all(
                r["extra"]["arm3_exact_greedy_parity_vs_arm2"] for r in runs_g
            )
            agg["arm3_mean_token_match_vs_arm2"] = round(
                float(np.mean([r["extra"]["arm3_token_match_rate_vs_arm2"] for r in runs_g])), 4
            )
            agg["arm3_mean_token_match_vs_arm1_bf16"] = round(
                float(np.mean([r["extra"]["arm3_token_match_rate_vs_arm1_bf16"] for r in runs_g])), 4
            )
            agg["arm3_mean_effective_ttft_per_tok_ms"] = round(
                float(np.mean([r["extra"]["arm3_effective_ttft_per_tok_ms"] for r in runs_g])), 3
            )
            agg["arm3_mean_first_round_tokens"] = round(
                float(np.mean([r["extra"]["arm3_first_round_tokens_emitted"] for r in runs_g])), 2
            )
            agg["arm2_mean_unpack_3bit_ms"] = round(
                float(np.mean([r["extra"]["arm2_unpack_3bit_ms"] for r in runs_g])), 3
            )
            agg["arm3_mean_draft0_ms"] = round(
                float(np.mean([r["extra"]["arm3_draft0_ms"] for r in runs_g])), 3
            )
            aggregated_by_gamma[str(gamma)] = agg

        results_by_config.append(
            {
                "seq_len": seq_len,
                "chunk_tokens": chunk_tokens,
                "schedule_audit": sched_audit,
                "aggregated_by_gamma": aggregated_by_gamma,
                "prompt_runs": prompt_runs,
            }
        )

    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    elapsed_s = time.time() - t0
    report = {
        "schema": SPECSTREAM_DMA_SCHEMA,
        "gpu_name": gpu_name,
        "gpu_vram_gib": round(gpu_vram_gb, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "torch_version": torch.__version__,
        "target_model": args.target_model,
        "draft_model": args.draft_model,
        "gen_tokens": args.gen_tokens,
        "num_prompts": args.num_prompts,
        "elapsed_seconds": round(elapsed_s, 1),
        "results": results_by_config,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SpecStream] DONE in {elapsed_s:.1f}s! Peak VRAM={peak_vram_gib:.2f} GiB. Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
