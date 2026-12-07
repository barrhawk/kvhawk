#!/usr/bin/env python3
"""KVHawk v1.2.1 Live GPU Benchmark:
`SpecStream` `CUDAGraph` Draft Stepping + Overlapped Async DMA + Live Wired `KVH-027` Target Verification.

Compares 4 arms on real `Qwen/Qwen2.5-Coder-0.5B-Instruct` (draft) -> `Qwen/Qwen2.5-Coder-7B-Instruct` (target)
at `8K` (`8,192`) and `16K` (`16,384`) ChatML code contexts on Google Colab GPU (L4 / A100 / G4, ZERO Modal):

  - Arm 1: Autoregressive Target `7B` Native BF16 SDPA (baseline `tok/s`, `ms/tok`, KV VRAM)
  - Arm 2: Old Eager `SpecStream` (`08c9b24`, eager 24-layer Python `0.5B` draft + target verify)
  - Arm 3: Target `7B` Live Wired `KVH-027` 4-Bit Autoregressive (`e8fb813` baseline)
  - Arm 4: NEW `SpecStream` `CUDAGraph` Draft (`CUDAGraphDraftRunner`) + Overlapped Async DMA
           (`PinnedKVH027Image`) + Live Wired `KVH-027` Multi-Query Target Verification (`gamma=4, 6`)

Usage:
    PYTHONPATH=src python3 benchmarks/v121/eval_v121_specstream_cudagraph.py \
        --output-json /tmp/v121_specstream_cudagraph_report.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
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

_PARENTS = Path(__file__).resolve().parents
if len(_PARENTS) > 2:
    _REPO_SRC = _PARENTS[2] / "src"
    if _REPO_SRC.exists() and str(_REPO_SRC) not in sys.path:
        sys.path.insert(0, str(_REPO_SRC))

from kvhawk.live_kvh027_attention import (  # noqa: E402
    KVH027AttentionConfig,
    KVH027DynamicCache,
    KVH027LayerKVBuffer,
    patch_hf_model_kvh027,
    unpatch_hf_model_kvh027,
)
from kvhawk.specstream_cudagraph import (  # noqa: E402
    SPECSTREAM_CUDAGRAPH_SCHEMA,
    CUDAGraphDraftRunner,
    PinnedKVH027Image,
    SpecStreamKVH027Config,
    SpecStreamKVH027Engine,
    kvh027_multi_query_verify_attention,
    speculative_step_state_transition,
)


# =============================================================================
# Realistic Code Context Builder (Matches v1.2.0 `eval_v120_specstream_dma.py`)
# =============================================================================


def build_code_context_and_prompt(
    tokenizer: Any,
    target_seq_len: int,
    prompt_variant: int = 0,
) -> list[int]:
    """Construct a realistic ChatML Python repository context of exact length `target_seq_len`."""
    blocks: list[str] = []
    for i in range(420):
        blocks.append(
            f"class PageDescriptor_{i}:\n"
            f"    \"\"\"Immutable KV page descriptor for block {i}.\"\"\"\n"
            f"    __slots__ = ('page_id', 'layer_idx', 'token_start', 'token_count', 'bits')\n"
            f"    def __init__(self, page_id: int, layer_idx: int, token_start: int, token_count: int = 16, bits: int = 4):\n"
            f"        self.page_id = page_id\n"
            f"        self.layer_idx = layer_idx\n"
            f"        self.token_start = token_start\n"
            f"        self.token_count = token_count\n"
            f"        self.bits = bits\n\n"
            f"class DoubleBufferRing_{i}:\n"
            f"    \"\"\"Ping-pong PCIe staging ring for layer group {i}.\"\"\"\n"
            f"    def __init__(self, num_slots: int = 2, chunk_tokens: int = 1024):\n"
            f"        if num_slots < 2:\n"
            f"            raise ValueError('num_slots must be >= 2')\n"
            f"        self.num_slots = num_slots\n"
            f"        self.chunk_tokens = chunk_tokens\n"
            f"        self.in_flight = {{}}\n"
            f"    def schedule_prefetch(self, chunk_idx: int) -> tuple[int, int | None]:\n"
            f"        slot = chunk_idx % self.num_slots\n"
            f"        prev = self.in_flight.get(slot)\n"
            f"        self.in_flight[slot] = chunk_idx\n"
            f"        return slot, prev\n\n"
        )

    if prompt_variant == 0:
        question = (
            "\n\nBased on the repository snapshot above, implement a clean Python class "
            "`SpecStreamRingScheduler` with methods `prefetch_next(chunk_idx: int) -> int`, "
            "`wait_slot(slot: int) -> bool`, and `verify_window(draft_ids: list[int], target_ids: list[int]) -> tuple[list[int], int]` "
            "using standard Python type hints. Output only valid Python code."
        )
    else:
        question = (
            "\n\nWrite a concise pytest unit test function `test_double_buffer_ring_invariants()` "
            "that verifies `DoubleBufferRing_0` slot disjointness across 8 sequential chunks and "
            "raises `ValueError` when `num_slots < 2`. Output only valid Python code."
        )

    prefix_hdr = (
        "<|im_start|>system\nYou are an expert systems engineer writing clean, bug-free Python.<|im_end|>\n"
        "<|im_start|>user\nHere is the KVHawk repository snapshot:\n```python\n"
    )
    suffix = f"```\n{question}<|im_end|>\n<|im_start|>assistant\n```python\n"

    hdr_ids = tokenizer.encode(prefix_hdr, add_special_tokens=False)
    suf_ids = tokenizer.encode(suffix, add_special_tokens=False)
    budget = target_seq_len - len(hdr_ids) - len(suf_ids)
    assert budget > 128, f"target_seq_len={target_seq_len} too small"

    body_ids: list[int] = []
    for blk in blocks:
        toks = tokenizer.encode(blk, add_special_tokens=False)
        if len(body_ids) + len(toks) >= budget:
            body_ids.extend(toks[: budget - len(body_ids)])
            break
        body_ids.extend(toks)
    while len(body_ids) < budget:
        body_ids.extend(body_ids[: budget - len(body_ids)])

    full_ids = hdr_ids + body_ids[:budget] + suf_ids
    assert len(full_ids) == target_seq_len
    return full_ids


@torch.no_grad()
def chunked_prefill_to_cpu_kv(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    chunk_size: int = 2048,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int]:
    """Chunked prefill returning CPU `(k, v)` pairs per layer + greedy first token id."""
    cache = DynamicCache()
    seq_len = int(input_ids.shape[1])
    last_logits = None
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        out = model(input_ids=input_ids[:, start:end], past_key_values=cache, use_cache=True)
        last_logits = out.logits[:, -1, :]
    first_tok = int(torch.argmax(last_logits, dim=-1).item())

    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        kv_cpu = [(k.detach().cpu(), v.detach().cpu()) for k, v in zip(cache.key_cache, cache.value_cache)]
    else:
        kv_cpu = [(ly.keys.detach().cpu(), ly.values.detach().cpu()) for ly in cache.layers]
    del cache
    gc.collect()
    torch.cuda.empty_cache()
    return kv_cpu, first_tok


def _build_dynamic_cache_from_cpu(
    kv_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> DynamicCache:
    cache = DynamicCache()
    for li, (k, v) in enumerate(kv_cpu):
        cache.update(k.to(device=device, non_blocking=False), v.to(device=device, non_blocking=False), li)
    return cache


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


# =============================================================================
# Eager Static KV Helper (for Arm 2: Old Eager SpecStream `08c9b24` Baseline)
# =============================================================================


class EagerStaticGPUKVCache:
    """Minimal pre-allocated static BF16 KV cache for eager Python Arm 2 baseline."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.k = [torch.empty((1, num_kv_heads, max_seq_len, head_dim), dtype=dtype, device=device) for _ in range(num_layers)]
        self.v = [torch.empty((1, num_kv_heads, max_seq_len, head_dim), dtype=dtype, device=device) for _ in range(num_layers)]
        self.cur_len = 0

    def load_cpu_prefix(self, kv_cpu: list[tuple[torch.Tensor, torch.Tensor]], device: torch.device) -> None:
        s = int(kv_cpu[0][0].shape[2])
        for i, (k, v) in enumerate(kv_cpu):
            self.k[i][:, :, :s, :].copy_(k.to(device=device))
            self.v[i][:, :, :s, :].copy_(v.to(device=device))
        self.cur_len = s

    def truncate(self, new_len: int) -> None:
        self.cur_len = int(new_len)


@torch.no_grad()
def eager_qwen2_forward_static_kv(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    kv_cache: EagerStaticGPUKVCache,
) -> torch.Tensor:
    """Eager 24L/28L Python forward pass (reproduces `08c9b24` Arm 2 eager draft & verify overhead)."""
    device = input_ids.device
    q_len = int(input_ids.shape[1])
    start = kv_cache.cur_len
    end = start + q_len
    position_ids = torch.arange(start, end, dtype=torch.long, device=device).unsqueeze(0)

    hidden = model.model.embed_tokens(input_ids)
    cos, sin = model.model.rotary_emb(hidden, position_ids)

    cfg = model.config
    h_q = int(cfg.num_attention_heads)
    h_kv = int(cfg.num_key_value_heads)
    d = int(getattr(cfg, "head_dim", cfg.hidden_size // h_q))

    attn_mask = None
    if q_len > 1:
        attn_mask = torch.zeros((1, 1, q_len, end), dtype=hidden.dtype, device=device)
        upper = torch.triu(torch.ones((q_len, q_len), dtype=torch.bool, device=device), diagonal=1)
        attn_mask[:, :, :, start:end].masked_fill_(upper.unsqueeze(0).unsqueeze(0), torch.finfo(hidden.dtype).min)

    for i, layer in enumerate(model.model.layers):
        residual = hidden
        normed = layer.input_layernorm(hidden)
        attn = layer.self_attn
        q = attn.q_proj(normed).view(1, q_len, h_q, d).transpose(1, 2)
        k = attn.k_proj(normed).view(1, q_len, h_kv, d).transpose(1, 2)
        v = attn.v_proj(normed).view(1, q_len, h_kv, d).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        kv_cache.k[i][:, :, start:end, :].copy_(k)
        kv_cache.v[i][:, :, start:end, :].copy_(v)

        attn_out = F.scaled_dot_product_attention(
            q,
            kv_cache.k[i][:, :, :end, :],
            kv_cache.v[i][:, :, :end, :],
            attn_mask=attn_mask,
            enable_gqa=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, q_len, -1)
        hidden = residual + attn.o_proj(attn_out)
        residual = hidden
        hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))

    kv_cache.cur_len = end
    return model.lm_head(model.model.norm(hidden))


# =============================================================================
# Verification Sanity Checks (Parity of Multi-Query KVH-027 + CUDAGraph Draft)
# =============================================================================


@torch.no_grad()
def verify_gpu_correctness(
    draft_model: AutoModelForCausalLM,
    draft_runner: CUDAGraphDraftRunner,
    draft_kv_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    first_tok: int,
    device: torch.device,
) -> dict[str, Any]:
    """Verify:
      1. `kvh027_multi_query_verify_attention` matches dequantized causal attention (cosine > 0.9999).
      2. `CUDAGraphDraftRunner` matches eager `0.5B` draft tokens 100% exactly over 8 steps.
    """
    # 1. Multi-query KVH-027 vs dequantized BF16 reference
    torch.manual_seed(121)
    b, h_q, h_kv, s_pref, q_len, d = 1, 28, 4, 2048, 5, 128
    q = torch.randn((b, h_q, q_len, d), device=device, dtype=torch.bfloat16) * 0.25
    k_pref = torch.randn((b, h_kv, s_pref, d), device=device, dtype=torch.bfloat16) * 0.25
    v_pref = torch.randn((b, h_kv, s_pref, d), device=device, dtype=torch.bfloat16) * 0.25
    k_new = torch.randn((b, h_kv, q_len, d), device=device, dtype=torch.bfloat16) * 0.25
    v_new = torch.randn((b, h_kv, q_len, d), device=device, dtype=torch.bfloat16) * 0.25

    buf = KVH027LayerKVBuffer(
        batch_size=b, num_kv_heads=h_kv, head_dim=d, max_seq_len=s_pref + 32, bits=4,
        use_hadamard=False, device=device, use_torch=True,
    )
    buf.ingest_bf16(k_pref, v_pref)
    out_kvh = kvh027_multi_query_verify_attention(q, k_new, v_new, buf, scale=1.0 / math.sqrt(d))

    # Reference using exact dequantized prefix + causal tail
    kd, vd = buf.dequantize_bf16(out_dtype=torch.bfloat16)
    k_full = torch.cat([kd, k_new], dim=2)
    v_full = torch.cat([vd, v_new], dim=2)
    mask = torch.zeros((1, 1, q_len, s_pref + q_len), dtype=torch.bfloat16, device=device)
    upper = torch.triu(torch.ones((q_len, q_len), dtype=torch.bool, device=device), diagonal=1)
    mask[:, :, :, s_pref:].masked_fill_(upper.unsqueeze(0).unsqueeze(0), torch.finfo(torch.bfloat16).min)
    out_ref = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, enable_gqa=True)
    mq_cos = _cosine(out_kvh, out_ref)

    # 2. CUDAGraphDraftRunner vs Eager 0.5B exact token parity
    seq_len = int(draft_kv_cpu[0][0].shape[2])
    draft_runner.load_prefix_kv(draft_kv_cpu)
    cg_toks = draft_runner.propose_gamma(first_tok, 6)

    dcfg = draft_model.config
    eager_cache = EagerStaticGPUKVCache(
        int(dcfg.num_hidden_layers),
        int(dcfg.num_key_value_heads),
        seq_len + 32,
        int(getattr(dcfg, "head_dim", dcfg.hidden_size // dcfg.num_attention_heads)),
        torch.bfloat16,
        device,
    )
    eager_cache.load_cpu_prefix(draft_kv_cpu, device)
    eager_toks: list[int] = []
    cur = first_tok
    for _ in range(6):
        t = torch.tensor([[cur]], dtype=torch.long, device=device)
        lg = eager_qwen2_forward_static_kv(draft_model, t, eager_cache)
        cur = int(torch.argmax(lg[0, -1]).item())
        eager_toks.append(cur)

    del buf, eager_cache
    gc.collect()
    torch.cuda.empty_cache()

    matches = sum(1 for a, b in zip(cg_toks, eager_toks) if a == b)
    return {
        "kvh027_multi_query_cosine_vs_deq_ref": round(mq_cos, 6),
        "draft_cudagraph_tokens": cg_toks,
        "draft_eager_tokens": eager_toks,
        "draft_exact_match": f"{matches}/6",
        "draft_exact_match_pct": round(100.0 * matches / 6.0, 1),
    }


# =============================================================================
# 4 Benchmark Arms
# =============================================================================


@torch.no_grad()
def run_arm1_bf16_ar(
    target_model: AutoModelForCausalLM,
    target_kv_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    first_tok: int,
    gen_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Arm 1: Autoregressive Target 7B Native BF16 SDPA."""
    cache = _build_dynamic_cache_from_cpu(target_kv_cpu, device)
    seq_len = int(target_kv_cpu[0][0].shape[2])
    kv_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in target_kv_cpu)

    # Warmup 2 steps on separate throwaway tokens? No, measure steps 2..gen_tokens for steady state
    tokens = [first_tok]
    cur = torch.tensor([[first_tok]], dtype=torch.long, device=device)
    step_ms: list[float] = []

    torch.cuda.synchronize(device)
    ev_steady_s = torch.cuda.Event(enable_timing=True)
    ev_steady_e = torch.cuda.Event(enable_timing=True)
    for step in range(gen_tokens):
        if step == 2:
            ev_steady_s.record()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        out = target_model(input_ids=cur, past_key_values=cache, use_cache=True)
        nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        ev1.record()
        torch.cuda.synchronize(device)
        tok_id = int(nxt.item())
        tokens.append(tok_id)
        if step >= 2:
            step_ms.append(float(ev0.elapsed_time(ev1)))
        cur = nxt
    ev_steady_e.record()
    torch.cuda.synchronize(device)

    steady_ms = float(ev_steady_s.elapsed_time(ev_steady_e))
    steady_toks = gen_tokens - 2
    del cache
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": "arm1_bf16_sdpa_ar",
        "seq_len": seq_len,
        "decode_ms_per_tok_p50": round(statistics.median(step_ms), 3),
        "steady_tok_s": round(steady_toks / max(1e-6, steady_ms / 1e3), 2),
        "resident_kv_mib": round(kv_bytes / (1024 * 1024), 2),
        "tokens": tokens,
    }


@torch.no_grad()
def run_arm2_eager_specstream(
    target_model: AutoModelForCausalLM,
    draft_model: AutoModelForCausalLM,
    target_kv_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    draft_kv_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    first_tok: int,
    gamma: int,
    gen_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Arm 2: Old Eager SpecStream (`08c9b24` baseline — eager 24L Python 0.5B draft + static target verify)."""
    seq_len = int(target_kv_cpu[0][0].shape[2])
    max_cap = seq_len + gen_tokens + 64
    tcfg = target_model.config
    dcfg = draft_model.config

    target_cache = EagerStaticGPUKVCache(
        int(tcfg.num_hidden_layers), int(tcfg.num_key_value_heads), max_cap,
        int(getattr(tcfg, "head_dim", tcfg.hidden_size // tcfg.num_attention_heads)),
        torch.bfloat16, device,
    )
    draft_cache = EagerStaticGPUKVCache(
        int(dcfg.num_hidden_layers), int(dcfg.num_key_value_heads), max_cap,
        int(getattr(dcfg, "head_dim", dcfg.hidden_size // dcfg.num_attention_heads)),
        torch.bfloat16, device,
    )
    target_cache.load_cpu_prefix(target_kv_cpu, device)
    draft_cache.load_cpu_prefix(draft_kv_cpu, device)

    def _eager_draft_gamma(anchor: int) -> list[int]:
        cur = anchor
        ids: list[int] = []
        for _ in range(gamma):
            t = torch.tensor([[cur]], dtype=torch.long, device=device)
            lg = eager_qwen2_forward_static_kv(draft_model, t, draft_cache)
            cur = int(torch.argmax(lg[0, -1]).item())
            ids.append(cur)
        return ids

    generated = [first_tok]
    target_total = gen_tokens + 1
    draft_round_ms_list: list[float] = []
    verify_round_ms_list: list[float] = []
    total_proposed = 0
    total_accepted = 0
    rounds = 0

    torch.cuda.synchronize(device)
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    ev_s.record()

    while len(generated) < target_total:
        anchor = generated[-1]
        cur_pos = target_cache.cur_len
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev2 = torch.cuda.Event(enable_timing=True)

        ev0.record()
        draft_ids = _eager_draft_gamma(anchor)
        ev1.record()

        v_ids = torch.tensor([[anchor] + draft_ids], dtype=torch.long, device=device)
        logits = eager_qwen2_forward_static_kv(target_model, v_ids, target_cache)
        ev2.record()
        torch.cuda.synchronize(device)

        draft_round_ms_list.append(float(ev0.elapsed_time(ev1)))
        verify_round_ms_list.append(float(ev1.elapsed_time(ev2)))

        tr = speculative_step_state_transition(
            prefix_len=cur_pos,
            draft_ids=draft_ids,
            target_argmax_ids=torch.argmax(logits[0], dim=-1).cpu().tolist(),
        )
        total_proposed += gamma
        total_accepted += tr["n_accepted"]
        rounds += 1

        emitted = tr["emitted"]
        rem = target_total - len(generated)
        if len(emitted) > rem:
            generated.extend(emitted[:rem])
            break
        generated.extend(emitted)
        target_cache.truncate(tr["target_new_len"])
        if tr["draft_needs_bonus_catchup"]:
            _ = eager_qwen2_forward_static_kv(
                draft_model, torch.tensor([[draft_ids[-1]]], dtype=torch.long, device=device), draft_cache
            )
        else:
            draft_cache.truncate(tr["draft_truncate_len"])

    ev_e.record()
    torch.cuda.synchronize(device)
    total_ms = float(ev_s.elapsed_time(ev_e))

    del target_cache, draft_cache
    gc.collect()
    torch.cuda.empty_cache()

    mean_draft_round = sum(draft_round_ms_list) / max(1, len(draft_round_ms_list))
    mean_verify = sum(verify_round_ms_list) / max(1, len(verify_round_ms_list))
    return {
        "arm": f"arm2_eager_specstream_g{gamma}",
        "seq_len": seq_len,
        "gamma": gamma,
        "draft_step_ms": round(mean_draft_round / float(gamma), 3),
        "draft_round_ms": round(mean_draft_round, 3),
        "target_verify_ms": round(mean_verify, 3),
        "steady_tok_s": round(gen_tokens / max(1e-6, total_ms / 1e3), 2),
        "acceptance_rate_alpha": round(total_accepted / max(1, total_proposed), 4),
        "mean_tokens_per_step": round((total_accepted + rounds) / max(1, rounds), 3),
        "spec_rounds": rounds,
        "tokens": generated,
    }


@torch.no_grad()
def run_arm3_live_kvh027_ar(
    target_model: AutoModelForCausalLM,
    target_kv_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    first_tok: int,
    gen_tokens: int,
    bits: int,
    device: torch.device,
) -> dict[str, Any]:
    """Arm 3: Target 7B Live Wired KVH-027 Autoregressive (`e8fb813` baseline)."""
    seq_len = int(target_kv_cpu[0][0].shape[2])
    cfg_k = KVH027AttentionConfig(
        bits=bits,
        use_hadamard=False,
        min_decode_seq_len=128,
        max_seq_len=seq_len + gen_tokens + 64,
    )
    patch_hf_model_kvh027(target_model, config=cfg_k)
    k_cache = KVH027DynamicCache(config=cfg_k)
    for li, (k, v) in enumerate(target_kv_cpu):
        k_dev = k.to(device=device)
        v_dev = v.to(device=device)
        buf = k_cache._get_or_create_layer(li, k_dev)
        buf.ingest_bf16(k_dev, v_dev)
        del k_dev, v_dev
    torch.cuda.synchronize(device)

    tokens = [first_tok]
    cur = torch.tensor([[first_tok]], dtype=torch.long, device=device)
    step_ms: list[float] = []

    ev_steady_s = torch.cuda.Event(enable_timing=True)
    ev_steady_e = torch.cuda.Event(enable_timing=True)
    for step in range(gen_tokens):
        if step == 2:
            ev_steady_s.record()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        out = target_model(input_ids=cur, past_key_values=k_cache, use_cache=True)
        nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        ev1.record()
        torch.cuda.synchronize(device)
        tok_id = int(nxt.item())
        tokens.append(tok_id)
        if step >= 2:
            step_ms.append(float(ev0.elapsed_time(ev1)))
        cur = nxt
    ev_steady_e.record()
    torch.cuda.synchronize(device)

    unpatch_hf_model_kvh027(target_model)
    steady_ms = float(ev_steady_s.elapsed_time(ev_steady_e))
    steady_toks = gen_tokens - 2
    res_bytes = k_cache.total_active_bytes()
    comp = k_cache.compression_ratio()
    dispatches = k_cache.stats["kvh027_decode_dispatches"]
    del k_cache
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": f"arm3_live_kvh027_{bits}bit_ar",
        "seq_len": seq_len,
        "bits": bits,
        "decode_ms_per_tok_p50": round(statistics.median(step_ms), 3),
        "steady_tok_s": round(steady_toks / max(1e-6, steady_ms / 1e3), 2),
        "resident_kv_mib": round(res_bytes / (1024 * 1024), 2),
        "compression_ratio": round(comp, 2),
        "kvh027_decode_dispatches": dispatches,
        "tokens": tokens,
    }


@torch.no_grad()
def run_arm4_specstream_cudagraph_kvh027(
    target_model: AutoModelForCausalLM,
    draft_runner: CUDAGraphDraftRunner,
    pinned_image: PinnedKVH027Image,
    draft_kv_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    first_tok: int,
    gamma: int,
    bits: int,
    gen_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    """Arm 4: NEW SpecStream CUDAGraph Draft + Overlapped DMA + Live Wired KVH-027 Target Verify."""
    seq_len = pinned_image.seq_len
    draft_runner.load_prefix_kv(draft_kv_cpu)

    eng_cfg = SpecStreamKVH027Config(
        gamma=gamma,
        bits=bits,
        use_hadamard=False,
        max_seq_len=seq_len + gen_tokens + 64,
        prefetch_depth=2,
    )
    engine = SpecStreamKVH027Engine(target_model, draft_runner, config=eng_cfg, device=device)

    # Warmup Triton kernel compilation for this (seq_len, gamma) on a throwaway 1-step verify
    warm_cache = engine.allocate_target_cache(max_seq_len=seq_len + gen_tokens + 64)
    _ = engine.measure_isolated_dma_ms(pinned_image, warm_cache)
    warm_ids = torch.tensor([[first_tok] * (gamma + 1)], dtype=torch.long, device=device)
    prev_impl = engine._patch_target()
    try:
        _ = engine.target_verify_forward(warm_ids, warm_cache, pinned_image=None)
    finally:
        engine._unpatch_target(prev_impl)
    torch.cuda.synchronize(device)
    del warm_cache
    gc.collect()
    torch.cuda.empty_cache()

    # Timed end-to-end generation
    draft_runner.load_prefix_kv(draft_kv_cpu)
    tokens, telem = engine.generate(
        first_token_id=first_tok,
        pinned_image=pinned_image,
        gen_tokens=gen_tokens,
        gamma=gamma,
    )
    out = telem.to_dict()
    out["arm"] = f"arm4_specstream_cudagraph_kvh027_{bits}bit_g{gamma}"
    out["tokens"] = tokens
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    return out


def _token_match_pct(a: list[int], b: list[int]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return round(100.0 * sum(1 for x, y in zip(a[:n], b[:n]) if x == y) / n, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[8192, 16384])
    parser.add_argument("--gammas", type=int, nargs="+", default=[4, 6])
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--bits", type=int, default=4)
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"=== KVHawk v1.2.1 SpecStream CUDAGraph + Live KVH-027 Benchmark on {gpu_name} ({total_vram_gib:.2f} GiB) ===", flush=True)

    draft_id = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    target_id = "Qwen/Qwen2.5-Coder-7B-Instruct"

    print(f"[Load] Tokenizer & Draft ({draft_id}) + Target ({target_id}) in BF16...", flush=True)
    tok = AutoTokenizer.from_pretrained(target_id)
    draft_model = AutoModelForCausalLM.from_pretrained(
        draft_id, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa",
    ).eval()
    target_model = AutoModelForCausalLM.from_pretrained(
        target_id, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa",
    ).eval()

    max_s = max(args.seq_lens) + args.gen_tokens + 128
    print(f"[CUDAGraph] Initializing & capturing CUDAGraphDraftRunner (max_seq_len={max_s})...", flush=True)
    draft_runner = CUDAGraphDraftRunner(
        draft_model, max_seq_len=max_s, max_gamma=max(args.gammas) + 2, warmup_steps=3, device=device,
    )
    draft_runner.capture(sample_pos=min(1024, max_s - 4))
    print(f"[CUDAGraph] Captured successfully! Static draft KV = {draft_runner.graph_config.total_static_kv_bytes / (1024**2):.2f} MiB", flush=True)

    results_by_seq: dict[str, Any] = {}
    parity_checks: dict[str, Any] | None = None

    for seq_len in args.seq_lens:
        print(f"\n================ CONTEXT S = {seq_len} ================", flush=True)
        prompt_ids = build_code_context_and_prompt(tok, seq_len, prompt_variant=0)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        print(f"[Prefill] Target 7B & Draft 0.5B chunked prefill ({seq_len} tokens)...", flush=True)
        target_kv_cpu, first_tok = chunked_prefill_to_cpu_kv(target_model, input_ids, chunk_size=2048)
        draft_kv_cpu, _ = chunked_prefill_to_cpu_kv(draft_model, input_ids, chunk_size=2048)

        if parity_checks is None:
            print("[Verify] Checking KVH-027 multi-query cosine & CUDAGraph draft exact parity...", flush=True)
            parity_checks = verify_gpu_correctness(draft_model, draft_runner, draft_kv_cpu, first_tok, device)
            print(f"[Verify] {parity_checks}", flush=True)

        # Build pinned native KVH-027 host slabs once for this seq_len
        cfg_pack = KVH027AttentionConfig(
            bits=args.bits, use_hadamard=False, min_decode_seq_len=128, max_seq_len=seq_len + 32,
        )
        tmp_kvh = KVH027DynamicCache(config=cfg_pack)
        for li, (k, v) in enumerate(target_kv_cpu):
            k_dev, v_dev = k.to(device=device), v.to(device=device)
            buf = tmp_kvh._get_or_create_layer(li, k_dev)
            buf.ingest_bf16(k_dev, v_dev)
            del k_dev, v_dev
        pinned_image = PinnedKVH027Image.from_kvh027_cache(tmp_kvh)
        del tmp_kvh
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[PinnedKVH027] Packed {pinned_image.total_packed_bytes / 1e6:.2f} MB "
            f"(vs {pinned_image.total_bf16_equiv_bytes / 1e6:.2f} MB BF16 = "
            f"{pinned_image.total_bf16_equiv_bytes / pinned_image.total_packed_bytes:.2f}x)",
            flush=True,
        )

        # Arm 1: Native BF16 SDPA AR
        print(f"[Arm 1] Running Target 7B Native BF16 SDPA AR (S={seq_len})...", flush=True)
        a1 = run_arm1_bf16_ar(target_model, target_kv_cpu, first_tok, args.gen_tokens, device)
        print(f"  -> Arm 1: {a1['steady_tok_s']} tok/s ({a1['decode_ms_per_tok_p50']} ms/tok), KV={a1['resident_kv_mib']} MiB", flush=True)

        # Arm 2: Old Eager SpecStream (`08c9b24`, gamma=4)
        print(f"[Arm 2] Running Old Eager SpecStream (gamma=4, S={seq_len})...", flush=True)
        a2 = run_arm2_eager_specstream(
            target_model, draft_model, target_kv_cpu, draft_kv_cpu, first_tok, 4, args.gen_tokens, device,
        )
        print(
            f"  -> Arm 2: {a2['steady_tok_s']} tok/s, eager draft={a2['draft_step_ms']} ms/tok, "
            f"alpha={a2['acceptance_rate_alpha']}, tok/step={a2['mean_tokens_per_step']}",
            flush=True,
        )

        # Arm 3: Target 7B Live Wired KVH-027 AR (`e8fb813`)
        print(f"[Arm 3] Running Target 7B Live Wired KVH-027 {args.bits}-bit AR (S={seq_len})...", flush=True)
        a3 = run_arm3_live_kvh027_ar(target_model, target_kv_cpu, first_tok, args.gen_tokens, args.bits, device)
        a3["greedy_match_vs_arm1_pct"] = _token_match_pct(a3["tokens"], a1["tokens"])
        print(
            f"  -> Arm 3: {a3['steady_tok_s']} tok/s ({a3['decode_ms_per_tok_p50']} ms/tok), "
            f"KV={a3['resident_kv_mib']} MiB ({a3['compression_ratio']}x), match_vs_A1={a3['greedy_match_vs_arm1_pct']}%",
            flush=True,
        )

        # Arm 4: NEW SpecStream CUDAGraph + Overlapped DMA + Live KVH-027 Verify (gamma=4, 6)
        arm4_results: dict[str, Any] = {}
        for g in args.gammas:
            print(f"[Arm 4] Running NEW SpecStream CUDAGraph + DMA + Live KVH-027 (gamma={g}, S={seq_len})...", flush=True)
            a4 = run_arm4_specstream_cudagraph_kvh027(
                target_model, draft_runner, pinned_image, draft_kv_cpu, first_tok, g, args.bits, args.gen_tokens, device,
            )
            a4["speedup_vs_arm1_bf16_ar"] = round(a4["steady_tok_s"] / max(1e-6, a1["steady_tok_s"]), 2)
            a4["speedup_vs_arm2_eager_spec"] = round(a4["steady_tok_s"] / max(1e-6, a2["steady_tok_s"]), 2)
            a4["speedup_vs_arm3_kvh027_ar"] = round(a4["steady_tok_s"] / max(1e-6, a3["steady_tok_s"]), 2)
            a4["draft_speedup_vs_arm2_measured"] = round(a2["draft_step_ms"] / max(1e-6, a4["draft_step_ms"]), 2)
            a4["greedy_match_vs_arm3_kvh027_pct"] = _token_match_pct(a4["tokens"], a3["tokens"])
            a4["greedy_match_vs_arm1_bf16_pct"] = _token_match_pct(a4["tokens"], a1["tokens"])
            a4["decoded_preview"] = tok.decode(a4["tokens"][:32], skip_special_tokens=True)
            print(
                f"  -> Arm 4 (g={g}): {a4['steady_tok_s']} tok/s "
                f"({a4['speedup_vs_arm1_bf16_ar']}x vs A1, {a4['speedup_vs_arm2_eager_spec']}x vs A2, {a4['speedup_vs_arm3_kvh027_ar']}x vs A3) | "
                f"draft={a4['draft_step_ms']} ms/tok ({a4['draft_speedup_vs_arm2_measured']}x vs eager) | "
                f"verify={a4['target_verify_ms']} ms | H2D hidden={a4['h2d_hidden_pct']}% ({a4['pcie_bw_gbps']} GB/s) | "
                f"alpha={a4['acceptance_rate_alpha']} ({a4['mean_tokens_per_step']} tok/step) | "
                f"parity vs A3={a4['greedy_match_vs_arm3_kvh027_pct']}%",
                flush=True,
            )
            # Strip raw token lists from JSON bloat after parity calc, keep previews
            a4_clean = {k: v for k, v in a4.items() if k != "tokens"}
            arm4_results[f"gamma_{g}"] = a4_clean

        a1_clean = {k: v for k, v in a1.items() if k != "tokens"}
        a1_clean["decoded_preview"] = tok.decode(a1["tokens"][:32], skip_special_tokens=True)
        a2_clean = {k: v for k, v in a2.items() if k != "tokens"}
        a3_clean = {k: v for k, v in a3.items() if k != "tokens"}
        a3_clean["decoded_preview"] = tok.decode(a3["tokens"][:32], skip_special_tokens=True)

        results_by_seq[str(seq_len)] = {
            "arm1_bf16_sdpa_ar": a1_clean,
            "arm2_eager_specstream": a2_clean,
            "arm3_live_kvh027_ar": a3_clean,
            "arm4_specstream_cudagraph_kvh027": arm4_results,
        }

        del target_kv_cpu, draft_kv_cpu, pinned_image
        gc.collect()
        torch.cuda.empty_cache()

    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    report = {
        "schema": SPECSTREAM_CUDAGRAPH_SCHEMA,
        "gpu_name": gpu_name,
        "total_vram_gib": round(total_vram_gib, 2),
        "peak_vram_allocated_gib": round(peak_vram_gib, 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "draft_model": draft_id,
        "target_model": target_id,
        "bits": args.bits,
        "gen_tokens": args.gen_tokens,
        "wall_time_sec": round(time.perf_counter() - t_start, 2),
        "gpu_parity_checks": parity_checks,
        "results_by_seq_len": results_by_seq,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== DONE in {report['wall_time_sec']}s | Peak VRAM {report['peak_vram_allocated_gib']} GiB -> {args.output_json} ===", flush=True)


if __name__ == "__main__":
    main()
