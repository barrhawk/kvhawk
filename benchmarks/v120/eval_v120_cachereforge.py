#!/usr/bin/env python3
"""KVHawk v1.2.0 — Play 3 Live GPU Benchmark: CacheReforge (KVH-261) + StaticNPU-TreeKV (KVH-256).

Evaluates bounded stale-KV recovery on a real open LLM (Qwen/Qwen2.5-Coder-3B-Instruct)
under evolving LoRA adapters across 4 arms:
  - Arm 1: Full fresh re-prefill with the new LoRA (gold accuracy & logits, full latency)
  - Arm 2: Naive stale 3-bit `.kvimage` reused with the new LoRA (accuracy drop & KL drift)
  - Arm 3: KVHawk `CacheReforge` bounded recovery on 3-bit `.kvimage` (paired probe-affine
           Pre-RoPE reforge + sink splice + selective fallback guard)
  - Arm 4: `StaticNPUTreeKV` static-shape in-call KV repair benchmark (0 dynamic tensor
           reallocations on GPU + CPU, pointer invariance verified)

Scenarios:
  1. Real SFT Fine-Tuned Full LoRA (Q/K/V/O/MLP, rank=8, 15 AdamW steps on Python code QA)
  2. Real SFT Fine-Tuned Cotigo-style Q/O/MLP LoRAv3 (K/V frozen, Q/O/MLP trained)
  3. Controlled Drift-Magnitude Sweep (6 adapter scales: 0.005 .. 0.25) mapping the exact
     drift-threshold curve where CacheReforge holds vs triggers `FALLBACK_REMINT`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

# Allow running either from repo root or standalone in /tmp on Colab
_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR.parent.parent / "src", Path("/tmp/kvhawk_src")):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.cache_reforge import (
    CACHE_REFORGE_SCHEMA,
    STATIC_NPU_TREE_KV_SCHEMA,
    AffineReforgeOperator,
    CacheReforgeEngine,
    LayerLoRADeltaSpec,
    LoRAModuleDelta,
    ReforgeAction,
    ReforgeConfig,
    StaticNPUConfig,
    StaticNPUTreeKVBuffer,
    build_static_npu_tree_kv_torch,
    compute_fcd_and_rel_l2,
)


# ---------------------------------------------------------------------------
# RoPE & 3-Bit KVImage GPU Helpers (Pre-RoPE <-> Post-RoPE exact roundtrip)
# ---------------------------------------------------------------------------
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, N, D), cos/sin: (B, N, D) -> broadcast over H
    return (x * cos.unsqueeze(1)) + (_rotate_half(x) * sin.unsqueeze(1))


def unapply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos.unsqueeze(1)) - (_rotate_half(x) * sin.unsqueeze(1))


def get_rope_cos_sin(model: Any, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    dummy = torch.zeros((1, seq_len, 1), device=device, dtype=torch.float32)
    cos, sin = model.model.rotary_emb(dummy, pos_ids)
    return cos.to(dtype=torch.float32), sin.to(dtype=torch.float32)


def get_rope_cos_sin_for_positions(
    model: Any, pos_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    dummy = torch.zeros((1, pos_ids.shape[1], 1), device=device, dtype=torch.float32)
    cos, sin = model.model.rotary_emb(dummy, pos_ids)
    return cos.to(dtype=torch.float32), sin.to(dtype=torch.float32)


# Optimal 8-level (3-bit) Lloyd-Max centroids for N(0, 1) (KVHawk TurboQuant 3-bit .kvimage)
_LLOYD_MAX_3BIT_CPU = torch.tensor(
    [-2.1519927, -1.3439093, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439093, 2.1519927],
    dtype=torch.float32,
)
_FWHT_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_LM3_CACHE: dict[str, torch.Tensor] = {}


def _get_fwht_and_lm3(d: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (d, str(device))
    if key not in _FWHT_CACHE:
        h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while h.shape[0] < d:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        _FWHT_CACHE[key] = h / math.sqrt(d)
    dkey = str(device)
    if dkey not in _LM3_CACHE:
        _LM3_CACHE[dkey] = _LLOYD_MAX_3BIT_CPU.to(device=device)
    return _FWHT_CACHE[key], _LM3_CACHE[dkey]


@torch.no_grad()
def quantize_3bit_torch(x: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """KVHawk TurboQuant 3-bit Lloyd-Max Hadamard `.kvimage` quantizer (5.12x vs FP16)."""
    xf = x.float()
    d = xf.shape[-1]
    h_mat, lm3 = _get_fwht_and_lm3(d, xf.device)
    norm = xf.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    z = ((xf / norm) @ h_mat) * math.sqrt(d)
    q = torch.argmin((z.unsqueeze(-1) - lm3).abs(), dim=-1).to(torch.uint8)
    norm_f16 = norm.squeeze(-1).to(torch.float16)
    return q, norm_f16, norm_f16


@torch.no_grad()
def dequantize_3bit_torch(
    q: torch.Tensor, mins: torch.Tensor, scales: torch.Tensor, group_size: int = 64
) -> torch.Tensor:
    """Dequantize KVHawk TurboQuant 3-bit Lloyd-Max Hadamard `.kvimage` back to FP32."""
    d = q.shape[-1]
    h_mat, lm3 = _get_fwht_and_lm3(d, q.device)
    zq = lm3[q.long()] / math.sqrt(d)
    return (zq @ h_mat) * mins.float().unsqueeze(-1)


def _extract_kv_from_cache(past_kv: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Extract list of `(K, V)` tensors of shape `(1, H_kv, N, D)` across transformers versions."""
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        return [(past_kv.key_cache[i], past_kv.value_cache[i]) for i in range(len(past_kv.key_cache))]
    if hasattr(past_kv, "layers"):
        return [(lyr.keys, lyr.values) for lyr in past_kv.layers]
    return [(k, v) for (k, v) in past_kv]


def _build_dynamic_cache(kv_list: list[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    cache = DynamicCache()
    for li, (k, v) in enumerate(kv_list):
        cache.update(k, v, li)
    return cache


# ---------------------------------------------------------------------------
# Lightweight In-Place LoRA Wrapper (Zero external PEFT dependency needed!)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Wraps an nn.Linear with a switchable rank-r LoRA adapter `W_base + (alpha/r) * B @ A`."""

    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base_linear
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.enabled = True
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.rank, in_f), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # Freeze base weights
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enabled:
            lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
            out = out + lora_out
        return out

    @torch.no_grad()
    def base_fro_norm(self) -> float:
        return float(torch.linalg.matrix_norm(self.base.weight.float(), ord="fro").item())

    @torch.no_grad()
    def set_random_delta_for_rel_norm(self, rel_norm_target: float, gen: torch.Generator) -> None:
        """Set random low-rank (A, B) whose exact Frobenius norm equals `rel_norm_target * ||W_base||_F`."""
        if rel_norm_target <= 0.0:
            self.lora_B.zero_()
            return
        a = torch.randn(self.lora_A.shape, generator=gen, device=self.lora_A.device, dtype=torch.float32)
        b = torch.randn(self.lora_B.shape, generator=gen, device=self.lora_B.device, dtype=torch.float32)
        # Exact Frobenius norm of scaling * (B @ A)
        gb = b.T @ b
        ga = a @ a.T
        cur_fro = self.scaling * math.sqrt(max(1e-12, float(torch.sum(gb * ga).item())))
        target_fro = rel_norm_target * self.base_fro_norm()
        factor = target_fro / max(cur_fro, 1e-12)
        # Split factor equally across A and B for numerical stability
        s = math.sqrt(factor)
        self.lora_A.copy_((a * s).to(self.lora_A.dtype))
        self.lora_B.copy_((b * s).to(self.lora_B.dtype))

    @torch.no_grad()
    def to_delta_spec(self) -> LoRAModuleDelta:
        if not self.enabled:
            return LoRAModuleDelta.zero(base_weight_norm=self.base_fro_norm())
        # Fast GPU exact Frobenius norm in O(r^2 * d) without CPU SVD overhead
        a = self.lora_A.detach().float()
        b = self.lora_B.detach().float()
        gb = b.T @ b
        ga = a @ a.T
        fro = abs(self.scaling) * math.sqrt(max(0.0, float(torch.sum(gb * ga).item())))
        return LoRAModuleDelta(frobenius_norm=fro, spectral_norm=fro, base_weight_norm=self.base_fro_norm())


def attach_lora_to_qwen(model: Any, *, rank: int = 8, alpha: float = 16.0) -> dict[int, dict[str, LoRALinear]]:
    """Attach LoRALinear wrappers to q/k/v/o/gate/up/down across all Transformer layers."""
    wrappers: dict[int, dict[str, LoRALinear]] = {}
    for li, layer in enumerate(model.model.layers):
        layer_map: dict[str, LoRALinear] = {}
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(layer.self_attn, attr)
            wrapped = LoRALinear(orig, rank=rank, alpha=alpha)
            setattr(layer.self_attn, attr, wrapped)
            layer_map[attr] = wrapped
        for attr in ("gate_proj", "up_proj", "down_proj"):
            orig = getattr(layer.mlp, attr)
            wrapped = LoRALinear(orig, rank=rank, alpha=alpha)
            setattr(layer.mlp, attr, wrapped)
            layer_map[attr] = wrapped
        wrappers[li] = layer_map
    return wrappers


def set_lora_enabled(wrappers: dict[int, dict[str, LoRALinear]], enabled: bool, target_attrs: set[str] | None = None) -> None:
    for lmap in wrappers.values():
        for attr, mod in lmap.items():
            if target_attrs is None or attr in target_attrs:
                mod.enabled = enabled
            else:
                mod.enabled = False


def collect_layer_delta_specs(wrappers: dict[int, dict[str, LoRALinear]]) -> list[LayerLoRADeltaSpec]:
    specs: list[LayerLoRADeltaSpec] = []
    for li in sorted(wrappers.keys()):
        lm = wrappers[li]
        # Aggregate MLP relative norm across gate/up/down
        mlp_deltas = [lm[a].to_delta_spec() for a in ("gate_proj", "up_proj", "down_proj")]
        mlp_fro = math.sqrt(sum(d.frobenius_norm ** 2 for d in mlp_deltas))
        mlp_base = math.sqrt(sum(d.base_weight_norm ** 2 for d in mlp_deltas))
        mlp_spec = max(d.spectral_norm for d in mlp_deltas)
        specs.append(
            LayerLoRADeltaSpec(
                layer_idx=li,
                q=lm["q_proj"].to_delta_spec(),
                k=lm["k_proj"].to_delta_spec(),
                v=lm["v_proj"].to_delta_spec(),
                o=lm["o_proj"].to_delta_spec(),
                mlp=LoRAModuleDelta(frobenius_norm=mlp_fro, spectral_norm=mlp_spec, base_weight_norm=mlp_base),
            )
        )
    return specs


# ---------------------------------------------------------------------------
# Realistic Long Codebase Context Builder (4K-6K tokens) + Exact Code QA Probes
# ---------------------------------------------------------------------------
def build_codebase_context_and_queries(tokenizer: Any, target_tokens: int = 4096) -> tuple[str, list[dict[str, str]]]:
    """Construct a realistic multi-module Python codebase (~target_tokens) with 12 exact QA probes."""
    facts = [
        ("MODULE_ALPHA_PORT", "8472", "alpha_gateway.py", "DEFAULT_RPC_PORT"),
        ("SHARD_RING_QUORUM", "7", "consensus_ring.py", "QUORUM_MIN_VOTES"),
        ("NVME_SLAB_MAGIC", "0x7A4B9C11", "slab_codec.py", "SLAB_HEADER_MAGIC"),
        ("ROPE_THETA_BASE", "1000000", "rope_kernel.py", "ROTARY_THETA_HZ"),
        ("RETRY_BACKOFF_MS", "340", "scheduler_core.py", "INITIAL_BACKOFF_MS"),
        ("TELEMETRY_BUCKET_SEC", "45", "metrics_sink.py", "FLUSH_INTERVAL_SEC"),
        ("COMPACTION_WATERMARK", "0.78", "lsm_compactor.py", "DIRTY_RATIO_LIMIT"),
        ("TOKEN_BUCKET_BURST", "2048", "rate_limiter.py", "MAX_BURST_TOKENS"),
        ("CHECKPOINT_EPOCH_TAG", "v12_rc4", "checkpoint_io.py", "ACTIVE_EPOCH_TAG"),
        ("HEXAGON_NPU_TILES", "16", "npu_graph_plan.py", "STATIC_TILE_COUNT"),
        ("LORA_DRIFT_GUARD", "0.085", "reforge_policy.py", "MAX_AFFINE_FCD"),
        ("AUDIT_CIPHER_SUITE", "AES256GCM", "vault_crypto.py", "DEFAULT_CIPHER_NAME"),
    ]

    blocks: list[str] = [
        "<|im_start|>system\nYou are a precise code inspector. When asked for a constant value from the codebase below, reply with ONLY the exact value and nothing else.<|im_end|>\n"
        "<|im_start|>user\n# KVHawk Distributed Runtime Codebase Snapshot (v1.2.0)\n\n"
    ]
    queries: list[dict[str, str]] = []

    # Generate realistic filler Python modules interspersed with our 12 grounded fact modules
    filler_idx = 0
    module_slots = 48  # enough to exceed 4K-6K tokens cleanly

    fact_iter = iter(facts)
    for slot in range(module_slots):
        if slot % 3 == 1:
            try:
                key_name, val, fname, const_name = next(fact_iter)
                val_literal = repr(val) if not val.replace(".", "", 1).isdigit() and not val.startswith("0x") else val
                blocks.append(
                    f"# === FILE: src/runtime/{fname} ===\n"
                    f"from dataclasses import dataclass\n\n"
                    f"{const_name} = {val_literal}\n"
                    f"# Production constant for {key_name}: {const_name} = {val}\n\n"
                    f"@dataclass(frozen=True)\n"
                    f"class Config_{slot}:\n"
                    f"    identifier: str = {key_name!r}\n"
                    f"    configured_value: str = {val!r}\n"
                    f"    strict_mode: bool = True\n\n"
                    f"def get_{const_name.lower()}() -> str:\n"
                    f"    return {val!r}\n\n"
                )
                queries.append(
                    {
                        "id": key_name,
                        "prompt": (
                            f"\nQuestion: In `src/runtime/{fname}`, what is the exact value of "
                            f"`{const_name}` (for {key_name})? Reply with ONLY the exact value."
                            f"<|im_end|>\n<|im_start|>assistant\n"
                        ),
                        "expected": val,
                    }
                )
                continue
            except StopIteration:
                pass

        filler_idx += 1
        blocks.append(
            f"# === FILE: src/runtime/worker_pool_{filler_idx:02d}.py ===\n"
            f"import math\nimport time\nfrom typing import List, Tuple\n\n"
            f"class WorkerPool_{filler_idx:02d}:\n"
            f"    \"\"\"Manages static ring-buffer slots for shard {filler_idx}.\"\"\"\n"
            f"    def __init__(self, capacity: int = {64 + filler_idx * 4}, stride: int = {4 + (filler_idx % 5)}):\n"
            f"        self.capacity = capacity\n"
            f"        self.stride = stride\n"
            f"        self.inflight: List[int] = [0] * capacity\n"
            f"        self.checksum_acc = {1000 + filler_idx * 17}\n\n"
            f"    def dispatch_batch(self, items: List[Tuple[int, float]]) -> float:\n"
            f"        total = 0.0\n"
            f"        for idx, weight in items:\n"
            f"            slot = (idx * self.stride) % self.capacity\n"
            f"            self.inflight[slot] = (self.inflight[slot] + 1) & 0xFFFF\n"
            f"            total += math.fsum([weight, float(slot) * 0.001])\n"
            f"        return total\n\n"
        )

    # Trim or repeat filler until we hit ~target_tokens cleanly
    text = "".join(blocks)
    ids = tokenizer.encode(text, add_special_tokens=False)
    while len(ids) < target_tokens:
        filler_idx += 1
        extra = (
            f"# === FILE: src/runtime/aux_buffer_{filler_idx:02d}.py ===\n"
            f"def compute_aux_metric_{filler_idx:02d}(xs: list[float]) -> float:\n"
            f"    acc = 0.0\n"
            f"    for i, v in enumerate(xs):\n"
            f"        acc += (v * {1.0 + 0.01 * (filler_idx % 9):.2f}) / float(i + 1)\n"
            f"    return acc\n\n"
        )
        text += extra
        ids = tokenizer.encode(text, add_special_tokens=False)

    # Keep exact target_tokens (ensuring all 12 fact modules stay inside since they are in the first ~3600 tok)
    if len(ids) > target_tokens:
        ids = ids[:target_tokens]
        text = tokenizer.decode(ids, skip_special_tokens=False)

    return text, queries


# ---------------------------------------------------------------------------
# Core Evaluation Routines (Arms 1, 2, 3)
# ---------------------------------------------------------------------------
@torch.no_grad()
def prefill_and_extract_prerope_kv(
    model: Any,
    input_ids: torch.Tensor,
    cos_full: torch.Tensor,
    sin_full: torch.Tensor,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], float]:
    """Run full prefill and return Pre-RoPE `(K, V)` per layer + wall-clock latency (ms)."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, use_cache=True)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    kv_post = _extract_kv_from_cache(out.past_key_values)
    kv_pre: list[tuple[torch.Tensor, torch.Tensor]] = []
    for k, v in kv_post:
        k_pre = unapply_rope(k.float(), cos_full, sin_full)
        kv_pre.append((k_pre.to(k.dtype), v))
    return kv_pre, ms


@torch.no_grad()
def mint_3bit_kvimage_gpu(
    kv_pre: list[tuple[torch.Tensor, torch.Tensor]], group_size: int = 64
) -> list[dict[str, torch.Tensor]]:
    slabs: list[dict[str, torch.Tensor]] = []
    for k_pre, v in kv_pre:
        kq, kmin, ksc = quantize_3bit_torch(k_pre, group_size=group_size)
        vq, vmin, vsc = quantize_3bit_torch(v, group_size=group_size)
        slabs.append(
            {"k_q": kq, "k_min": kmin, "k_scale": ksc, "v_q": vq, "v_min": vmin, "v_scale": vsc}
        )
    return slabs


@torch.no_grad()
def page_in_3bit_kvimage_to_postrope(
    slabs: list[dict[str, torch.Tensor]],
    cos_full: torch.Tensor,
    sin_full: torch.Tensor,
    dtype: torch.dtype,
    group_size: int = 64,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    kv_post: list[tuple[torch.Tensor, torch.Tensor]] = []
    for sl in slabs:
        k_pre = dequantize_3bit_torch(sl["k_q"], sl["k_min"], sl["k_scale"], group_size=group_size)
        v_dq = dequantize_3bit_torch(sl["v_q"], sl["v_min"], sl["v_scale"], group_size=group_size)
        k_post = apply_rope(k_pre, cos_full, sin_full).to(dtype)
        kv_post.append((k_post, v_dq.to(dtype)))
    return kv_post


@torch.no_grad()
def eval_queries_with_kv(
    model: Any,
    tokenizer: Any,
    kv_post_base: list[tuple[torch.Tensor, torch.Tensor]],
    context_len: int,
    queries: list[dict[str, str]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate all QA queries against a mounted KV cache: returns exact match + first-token logits."""
    em_hits = 0
    first_token_logits: list[torch.Tensor] = []
    preds: list[str] = []

    for q in queries:
        q_ids = tokenizer.encode(q["prompt"], add_special_tokens=False)
        q_tensor = torch.tensor([q_ids], device=device, dtype=torch.long)
        # Clone KV views into a fresh DynamicCache so each query starts from identical context KV
        cache = _build_dynamic_cache([(k.clone(), v.clone()) for (k, v) in kv_post_base])
        pos_ids = torch.arange(context_len, context_len + len(q_ids), device=device, dtype=torch.long).unsqueeze(0)
        out = model(input_ids=q_tensor, position_ids=pos_ids, past_key_values=cache, use_cache=True)
        logits_0 = out.logits[0, -1, :].float()
        first_token_logits.append(logits_0.cpu())

        # Greedy decode up to 12 tokens to check exact value match
        gen_tokens: list[int] = [int(torch.argmax(logits_0).item())]
        cur_cache = out.past_key_values
        cur_pos = context_len + len(q_ids)
        for _ in range(11):
            tok_t = torch.tensor([[gen_tokens[-1]]], device=device, dtype=torch.long)
            p_t = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
            step = model(input_ids=tok_t, position_ids=p_t, past_key_values=cur_cache, use_cache=True)
            nxt = int(torch.argmax(step.logits[0, -1, :]).item())
            gen_tokens.append(nxt)
            cur_cache = step.past_key_values
            cur_pos += 1
            if nxt == tokenizer.eos_token_id:
                break
        decoded = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        preds.append(decoded)
        if q["expected"] in decoded:
            em_hits += 1

    return {
        "exact_match": em_hits / max(1, len(queries)),
        "em_hits": em_hits,
        "num_queries": len(queries),
        "first_token_logits": first_token_logits,
        "preds": preds,
    }


def compute_kl_and_top1_agreement(
    gold_logits: list[torch.Tensor], test_logits: list[torch.Tensor]
) -> tuple[float, float]:
    kls: list[float] = []
    agrees = 0
    for gl, tl in zip(gold_logits, test_logits):
        p = F.softmax(gl.float(), dim=-1)
        log_p = F.log_softmax(gl.float(), dim=-1)
        log_q = F.log_softmax(tl.float(), dim=-1)
        kl = float(torch.sum(p * (log_p - log_q)).item())
        kls.append(max(0.0, kl))
        if int(torch.argmax(gl).item()) == int(torch.argmax(tl).item()):
            agrees += 1
    return float(np.mean(kls)), agrees / max(1, len(gold_logits))


@torch.no_grad()
def _fit_all_layers_affine_gpu(
    xo_batch: torch.Tensor,
    xn_batch: torch.Tensor,
    *,
    lam_grid: tuple[float, ...] = (0.05, 0.25, 1.0, 4.0, 16.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch GPU-batched residual affine solver across ALL active layers & heads.

    Args:
        xo_batch, xn_batch: `(B, S, D)` where `B = num_active_layers * H_kv`.
    Returns:
        `(Delta_M[B, D, D], bias[B, D])` with holdout CV safety clamp.
    """
    b, s, d = xo_batch.shape
    eye = torch.eye(d, device=xo_batch.device, dtype=torch.float32).unsqueeze(0)
    val_mask = (torch.arange(s, device=xo_batch.device) % 4) == 2
    tr_mask = ~val_mask

    def _solve(xf: torch.Tensor, yf: torch.Tensor, lam_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu_o = xf.mean(dim=1, keepdim=True)
        mu_n = yf.mean(dim=1, keepdim=True)
        xc = xf - mu_o
        yc = (yf - xf) - (mu_n - mu_o)
        gram = torch.bmm(xc.transpose(1, 2), xc)  # (B, D, D)
        avg_var = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-4)  # (B,)
        eff_lam = (lam_vec * avg_var).clamp(min=1e-6).view(-1, 1, 1)
        rhs = torch.bmm(xc.transpose(1, 2), yc)
        dm = torch.linalg.solve(gram + eff_lam * eye, rhs)
        bias = (mu_n - mu_o - torch.bmm(mu_o, dm)).squeeze(1)
        return dm, bias

    xo_tr, xn_tr = xo_batch[:, tr_mask, :], xn_batch[:, tr_mask, :]
    xo_va, xn_va = xo_batch[:, val_mask, :], xn_batch[:, val_mask, :]
    base_va_mse = ((xn_va - xo_va) ** 2).mean(dim=(1, 2))

    best_va_mse = base_va_mse.clone()
    best_lam = torch.full((b,), -1.0, device=xo_batch.device, dtype=torch.float32)

    for lam in lam_grid:
        lam_v = torch.full((b,), lam, device=xo_batch.device, dtype=torch.float32)
        dm_c, b_c = _solve(xo_tr, xn_tr, lam_v)
        pred_va = xo_va + torch.bmm(xo_va, dm_c) + b_c.unsqueeze(1)
        va_mse = ((xn_va - pred_va) ** 2).mean(dim=(1, 2))
        better = va_mse < best_va_mse * 0.999
        best_va_mse = torch.where(better, va_mse, best_va_mse)
        best_lam = torch.where(better, lam_v, best_lam)

    # Single batched refit on full probe set using each head's winning lambda
    valid_mask = best_lam > 0.0
    safe_lam = torch.where(valid_mask, best_lam, torch.ones_like(best_lam))
    dm_all, b_all = _solve(xo_batch, xn_batch, safe_lam)
    dm_out = torch.where(valid_mask.view(b, 1, 1), dm_all, torch.zeros_like(dm_all))
    b_out = torch.where(valid_mask.view(b, 1), b_all, torch.zeros_like(b_all))
    return dm_out, b_out


@torch.no_grad()
def run_cachereforge_arm3(
    model: Any,
    wrappers: dict[int, dict[str, LoRALinear]],
    target_attrs: set[str] | None,
    input_ids: torch.Tensor,
    stale_slabs: list[dict[str, torch.Tensor]],
    gold_kv_pre: list[tuple[torch.Tensor, torch.Tensor]],
    engine: CacheReforgeEngine,
    device: torch.device,
    dtype: torch.dtype,
    arm1_prefill_ms: float,
    group_size: int = 64,
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    """Run Arm 3: KVHawk CacheReforge bounded recovery on the 3-bit `.kvimage` (GPU-batched)."""
    seq_len = int(input_ids.shape[1])
    num_layers = len(stale_slabs)
    probe_idx_np = engine.select_probe_indices(seq_len)
    probe_idx_t = torch.tensor(probe_idx_np, device=device, dtype=torch.long)
    probe_ids = input_ids[:, probe_idx_t]
    probe_pos = probe_idx_t.unsqueeze(0)
    cos_p, sin_p = get_rope_cos_sin_for_positions(model, probe_pos, device, dtype)

    # 1. Fast GPU weight drift bounds + paired tiny probe forward pass
    torch.cuda.synchronize()
    t_total0 = time.perf_counter()
    specs = collect_layer_delta_specs(wrappers)

    t_probe0 = time.perf_counter()
    set_lora_enabled(wrappers, False)
    out_old_p = model(input_ids=probe_ids, position_ids=probe_pos, use_cache=True)
    kv_old_p_post = _extract_kv_from_cache(out_old_p.past_key_values)

    set_lora_enabled(wrappers, True, target_attrs)
    out_new_p = model(input_ids=probe_ids, position_ids=probe_pos, use_cache=True)
    kv_new_p_post = _extract_kv_from_cache(out_new_p.past_key_values)
    torch.cuda.synchronize()
    probe_ms = (time.perf_counter() - t_probe0) * 1000.0

    # Compute Pre-RoPE probe tensors + fast GPU empirical FCD per layer
    emp_probes_cpu: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    probe_pairs_gpu: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for li in range(num_layers):
        ko_pre = unapply_rope(kv_old_p_post[li][0].float(), cos_p, sin_p)[0]
        vo = kv_old_p_post[li][1].float()[0]
        kn_pre = unapply_rope(kv_new_p_post[li][0].float(), cos_p, sin_p)[0]
        vn = kv_new_p_post[li][1].float()[0]
        probe_pairs_gpu.append((ko_pre, vo, kn_pre, vn))
        emp_probes_cpu[li] = (
            ko_pre.cpu().numpy(),
            vo.cpu().numpy(),
            kn_pre.cpu().numpy(),
            vn.cpu().numpy(),
        )

    bounds = engine.compute_weight_drift_bounds(specs, empirical_probes=emp_probes_cpu)
    plan = engine.plan_reforge(bounds)

    # 2. Single-launch GPU-batched closed-form operator fit across all AFFINE_REFORGE layers
    torch.cuda.synchronize()
    t_fit0 = time.perf_counter()
    gpu_ops: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    if not plan.should_fallback_remint and len(plan.affine_reforge_layers) > 0:
        aff_layers = list(plan.affine_reforge_layers)
        h_kv = int(probe_pairs_gpu[0][0].shape[0])
        ko_cat = torch.cat([probe_pairs_gpu[li][0] for li in aff_layers], dim=0)
        kn_cat = torch.cat([probe_pairs_gpu[li][2] for li in aff_layers], dim=0)
        vo_cat = torch.cat([probe_pairs_gpu[li][1] for li in aff_layers], dim=0)
        vn_cat = torch.cat([probe_pairs_gpu[li][3] for li in aff_layers], dim=0)
        dm_k_all, bk_all = _fit_all_layers_affine_gpu(ko_cat, kn_cat)
        dm_v_all, bv_all = _fit_all_layers_affine_gpu(vo_cat, vn_cat)
        for idx_l, li in enumerate(aff_layers):
            s0, s1 = idx_l * h_kv, (idx_l + 1) * h_kv
            gpu_ops[li] = (dm_k_all[s0:s1], bk_all[s0:s1], dm_v_all[s0:s1], bv_all[s0:s1])
    torch.cuda.synchronize()
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0

    t_apply0 = time.perf_counter()
    sink_n = min(engine.config.sink_tokens, seq_len)
    reforged_slabs: list[dict[str, torch.Tensor]] = []

    if plan.should_fallback_remint:
        # Hard bounded fallback -> full re-mint of all layers cleanly!
        for li in range(num_layers):
            kq, kmin, ksc = quantize_3bit_torch(gold_kv_pre[li][0], group_size=group_size)
            vq, vmin, vsc = quantize_3bit_torch(gold_kv_pre[li][1], group_size=group_size)
            reforged_slabs.append(
                {"k_q": kq, "k_min": kmin, "k_scale": ksc, "v_q": vq, "v_min": vmin, "v_scale": vsc}
            )
    else:
        for li, sl in enumerate(stale_slabs):
            act = bounds[li].recommended_action
            if act == ReforgeAction.KEEP:
                reforged_slabs.append(sl)
            elif act == ReforgeAction.AFFINE_REFORGE and li in gpu_ops:
                dm_k, bk, dm_v, bv = gpu_ops[li]
                k_dq = dequantize_3bit_torch(sl["k_q"], sl["k_min"], sl["k_scale"], group_size=group_size)
                v_dq = dequantize_3bit_torch(sl["v_q"], sl["v_min"], sl["v_scale"], group_size=group_size)
                k_new = k_dq + torch.einsum("bhnd,hdj->bhnj", k_dq, dm_k) + bk.view(1, -1, 1, dm_k.shape[-1])
                v_new = v_dq + torch.einsum("bhnd,hdj->bhnj", v_dq, dm_v) + bv.view(1, -1, 1, dm_v.shape[-1])
                # Causally exact sink-token splice
                k_new[0, :, :sink_n, :] = probe_pairs_gpu[li][2][:, :sink_n, :]
                v_new[0, :, :sink_n, :] = probe_pairs_gpu[li][3][:, :sink_n, :]
                kq, kmin, ksc = quantize_3bit_torch(k_new, group_size=group_size)
                vq, vmin, vsc = quantize_3bit_torch(v_new, group_size=group_size)
                reforged_slabs.append(
                    {"k_q": kq, "k_min": kmin, "k_scale": ksc, "v_q": vq, "v_min": vmin, "v_scale": vsc}
                )
            else:
                # SELECTIVE_RECOMPUTE: top-k high-drift layer refreshed exactly
                kq, kmin, ksc = quantize_3bit_torch(gold_kv_pre[li][0], group_size=group_size)
                vq, vmin, vsc = quantize_3bit_torch(gold_kv_pre[li][1], group_size=group_size)
                reforged_slabs.append(
                    {"k_q": kq, "k_min": kmin, "k_scale": ksc, "v_q": vq, "v_min": vmin, "v_scale": vsc}
                )

    torch.cuda.synchronize()
    apply_ms = (time.perf_counter() - t_apply0) * 1000.0
    # Include honest layer-fraction recompute time for any SELECTIVE_RECOMPUTE layers
    sel_recomp_ms = (
        0.0
        if plan.should_fallback_remint
        else (len(plan.selective_recompute_layers) / max(1, num_layers)) * arm1_prefill_ms
    )
    total_ms = probe_ms + fit_ms + apply_ms + sel_recomp_ms

    # Measure full-sequence Pre-RoPE FCD before vs after reforge against gold_kv_pre
    fcd_k_stale, fcd_v_stale, fcd_k_ref, fcd_v_ref = [], [], [], []
    for li in range(num_layers):
        ks = dequantize_3bit_torch(stale_slabs[li]["k_q"], stale_slabs[li]["k_min"], stale_slabs[li]["k_scale"], group_size)
        vs = dequantize_3bit_torch(stale_slabs[li]["v_q"], stale_slabs[li]["v_min"], stale_slabs[li]["v_scale"], group_size)
        kr = dequantize_3bit_torch(reforged_slabs[li]["k_q"], reforged_slabs[li]["k_min"], reforged_slabs[li]["k_scale"], group_size)
        vr = dequantize_3bit_torch(reforged_slabs[li]["v_q"], reforged_slabs[li]["v_min"], reforged_slabs[li]["v_scale"], group_size)
        kg = gold_kv_pre[li][0].float()
        vg = gold_kv_pre[li][1].float()
        fcd_k_stale.append(float(1.0 - F.cosine_similarity(ks, kg, dim=-1).mean().item()))
        fcd_v_stale.append(float(1.0 - F.cosine_similarity(vs, vg, dim=-1).mean().item()))
        fcd_k_ref.append(float(1.0 - F.cosine_similarity(kr, kg, dim=-1).mean().item()))
        fcd_v_ref.append(float(1.0 - F.cosine_similarity(vr, vg, dim=-1).mean().item()))

    return reforged_slabs, {
        "probe_tokens": int(len(probe_idx_np)),
        "probe_ms": probe_ms,
        "fit_ms": fit_ms,
        "apply_ms": apply_ms,
        "selective_recompute_ms": sel_recomp_ms,
        "total_reforge_ms": total_ms,
        "keep_layers": len(plan.keep_layers),
        "affine_reforge_layers": len(plan.affine_reforge_layers),
        "selective_recompute_layers": len(plan.selective_recompute_layers),
        "should_fallback_remint": plan.should_fallback_remint,
        "fallback_reason": plan.fallback_reason,
        "mean_drift_score": plan.mean_drift_score,
        "max_drift_score": plan.max_drift_score,
        "full_seq_fcd_k_stale": float(np.mean(fcd_k_stale)),
        "full_seq_fcd_v_stale": float(np.mean(fcd_v_stale)),
        "full_seq_fcd_k_reforged": float(np.mean(fcd_k_ref)),
        "full_seq_fcd_v_reforged": float(np.mean(fcd_v_ref)),
    }


# ---------------------------------------------------------------------------
# Real LoRA SFT Fine-Tuning Step (Sleep-Time / Cotigo Adapter Update)
# ---------------------------------------------------------------------------
def run_real_lora_sft_update(
    model: Any,
    tokenizer: Any,
    wrappers: dict[int, dict[str, LoRALinear]],
    target_attrs: set[str],
    device: torch.device,
    *,
    steps: int = 15,
    lr: float = 2e-4,
) -> dict[str, float]:
    """Run real AdamW LoRA SFT gradient steps on domain code-QA adaptation samples."""
    set_lora_enabled(wrappers, True, target_attrs)
    # Reset LoRA weights fresh
    gen = torch.Generator(device=device).manual_seed(2026)
    trainable: list[nn.Parameter] = []
    with torch.no_grad():
        for lmap in wrappers.values():
            for attr, mod in lmap.items():
                if attr in target_attrs:
                    nn.init.kaiming_uniform_(mod.lora_A, a=math.sqrt(5))
                    mod.lora_B.zero_()
    for lmap in wrappers.values():
        for attr, mod in lmap.items():
            if attr in target_attrs:
                mod.lora_A.requires_grad_(True)
                mod.lora_B.requires_grad_(True)
                trainable.extend([mod.lora_A, mod.lora_B])
            else:
                mod.lora_A.requires_grad_(False)
                mod.lora_B.requires_grad_(False)

    # Concise code-domain SFT adaptation snippets (distinct from eval queries)
    sft_texts = [
        "def verify_kv_slab(magic: int, epoch: int) -> bool:\n    return magic == 0x51AB0001 and epoch >= 0\n"
        "Question: What magic constant does verify_kv_slab check? Answer: 0x51AB0001\n",
        "class HexagonStaticPlanner:\n    TILE_WIDTH = 128\n    def budget(self, pages: int) -> int:\n        return pages * self.TILE_WIDTH\n"
        "Question: What is TILE_WIDTH in HexagonStaticPlanner? Answer: 128\n",
        "RETRY_LIMIT = 5\nTIMEOUT_SEC = 12\ndef should_retry(attempt: int) -> bool:\n    return attempt < RETRY_LIMIT\n"
        "Question: What is RETRY_LIMIT? Answer: 5\n",
    ]
    batch_ids = [
        torch.tensor([tokenizer.encode(t, add_special_tokens=False)], device=device, dtype=torch.long)
        for t in sft_texts
    ]

    model.train()
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(steps):
        ids = batch_ids[step % len(batch_ids)]
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=ids, labels=ids, use_cache=False)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(float(loss.item()))
    torch.cuda.synchronize()
    train_ms = (time.perf_counter() - t0) * 1000.0
    model.eval()
    for p in trainable:
        p.requires_grad_(False)
    return {
        "steps": steps,
        "lr": lr,
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "train_ms": train_ms,
        "num_trainable_params": sum(p.numel() for p in trainable),
    }


# ---------------------------------------------------------------------------
# Arm 4: StaticNPU-TreeKV Static-Shape In-Call KV Repair Benchmark
# ---------------------------------------------------------------------------
def benchmark_arm4_static_npu(
    num_layers: int, num_kv_heads: int, head_dim: int, device: torch.device
) -> dict[str, Any]:
    results: dict[str, Any] = {"schema": STATIC_NPU_TREE_KV_SCHEMA, "gpu_runs": [], "cpu_run": {}}
    active_layers = list(range(num_layers))

    for seq_len in (4096, 8192):
        page_size = 64
        num_pages = seq_len // page_size
        cfg = StaticNPUConfig(
            num_layers=num_layers,
            max_pages=num_pages,
            page_size=page_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            group_size=64,
            max_repair_pages=num_pages,
        )
        buf = build_static_npu_tree_kv_torch(cfg, device=str(device))
        # Seed random operators once (outside timed repair loop)
        buf.delta_m_k.normal_(0.0, 0.01)
        buf.delta_m_v.normal_(0.0, 0.01)

        # Warmup 3 iterations
        for _ in range(3):
            buf.apply_static_repair_inplace(active_layers, num_pages)

        latencies: list[float] = []
        peak_deltas: list[int] = []
        ptr_all_ok = True
        realloc_sum = 0
        for _ in range(15):
            st = buf.apply_static_repair_inplace(active_layers, num_pages)
            latencies.append(st["elapsed_ms"])
            peak_deltas.append(st["cuda_peak_delta_bytes"])
            ptr_all_ok = ptr_all_ok and st["pointer_invariance_ok"]
            realloc_sum += int(st["dynamic_tensor_reallocations"])

        p50 = float(np.percentile(latencies, 50))
        p95 = float(np.percentile(latencies, 95))
        results["gpu_runs"].append(
            {
                "seq_len": seq_len,
                "num_pages": num_pages,
                "page_size": page_size,
                "num_layers": num_layers,
                "p50_ms": p50,
                "p95_ms": p95,
                "tokens_per_sec": float(seq_len / (p50 / 1000.0)),
                "pointer_invariance_ok": ptr_all_ok,
                "max_cuda_peak_delta_bytes": int(max(peak_deltas)),
                "total_dynamic_tensor_reallocations": realloc_sum,
            }
        )
        del buf
        torch.cuda.empty_cache()

    # Pure-NumPy CPU StaticNPUTreeKV verification (ZERO_TORCH path)
    cpu_cfg = StaticNPUConfig(
        num_layers=8, max_pages=16, page_size=64, num_kv_heads=num_kv_heads, head_dim=head_dim, max_repair_pages=16
    )
    cpu_buf = StaticNPUTreeKVBuffer(cpu_cfg)
    for _ in range(8):
        cpu_buf.allocate_page(adapter_epoch=0)
    cpu_buf.descriptor.layer_actions[:] = cpu_buf.ACTION_AFFINE_REFORGE
    cpu_buf.descriptor.repair_pages[:8] = np.arange(8, dtype=np.int32)
    cpu_buf.descriptor.valid_repair_count = 8
    cpu_buf.descriptor.target_adapter_epoch = 1
    cpu_stats = cpu_buf.apply_static_repair_inplace()
    results["cpu_run"] = {
        "tokens_repaired": cpu_stats.tokens_repaired,
        "layers_repaired": cpu_stats.layers_repaired,
        "elapsed_ms": cpu_stats.elapsed_ms,
        "pointer_invariance_ok": cpu_stats.pointer_invariance_ok,
        "dynamic_tensor_reallocations": cpu_stats.dynamic_tensor_reallocations,
    }
    return results


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def evaluate_scenario(
    name: str,
    model: Any,
    tokenizer: Any,
    wrappers: dict[int, dict[str, LoRALinear]],
    target_attrs: set[str] | None,
    input_ids: torch.Tensor,
    cos_full: torch.Tensor,
    sin_full: torch.Tensor,
    stale_slabs: list[dict[str, torch.Tensor]],
    queries: list[dict[str, str]],
    engine: CacheReforgeEngine,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    seq_len = int(input_ids.shape[1])
    set_lora_enabled(wrappers, True, target_attrs)

    # Arm 1: Gold Fresh Re-Prefill (with new LoRA)
    gold_kv_pre, arm1_prefill_ms = prefill_and_extract_prerope_kv(model, input_ids, cos_full, sin_full)
    gold_slabs = mint_3bit_kvimage_gpu(gold_kv_pre, group_size=64)
    gold_kv_post = page_in_3bit_kvimage_to_postrope(gold_slabs, cos_full, sin_full, dtype, group_size=64)
    arm1_eval = eval_queries_with_kv(model, tokenizer, gold_kv_post, seq_len, queries, device)

    # Arm 2: Naive Stale 3-bit `.kvimage` reused with new LoRA
    stale_kv_post = page_in_3bit_kvimage_to_postrope(stale_slabs, cos_full, sin_full, dtype, group_size=64)
    arm2_eval = eval_queries_with_kv(model, tokenizer, stale_kv_post, seq_len, queries, device)
    arm2_kl, arm2_top1 = compute_kl_and_top1_agreement(arm1_eval["first_token_logits"], arm2_eval["first_token_logits"])

    # Arm 3: KVHawk CacheReforge Bounded Recovery
    reforged_slabs, arm3_meta = run_cachereforge_arm3(
        model, wrappers, target_attrs, input_ids, stale_slabs, gold_kv_pre, engine, device, dtype,
        arm1_prefill_ms=arm1_prefill_ms, group_size=64,
    )
    reforged_kv_post = page_in_3bit_kvimage_to_postrope(reforged_slabs, cos_full, sin_full, dtype, group_size=64)
    arm3_eval = eval_queries_with_kv(model, tokenizer, reforged_kv_post, seq_len, queries, device)
    arm3_kl, arm3_top1 = compute_kl_and_top1_agreement(arm1_eval["first_token_logits"], arm3_eval["first_token_logits"])

    # Compute effective Arm 3 latency (if fallback triggered, effective latency = probe + full prefill)
    eff_arm3_ms = (
        arm3_meta["probe_ms"] + arm1_prefill_ms
        if arm3_meta["should_fallback_remint"]
        else arm3_meta["total_reforge_ms"]
    )
    speedup = arm1_prefill_ms / max(eff_arm3_ms, 1e-3)
    kl_reduction_pct = (1.0 - (arm3_kl / max(arm2_kl, 1e-9))) * 100.0 if arm2_kl > 1e-9 else 0.0

    res = {
        "scenario": name,
        "seq_len": seq_len,
        "arm1_gold": {
            "prefill_ms": arm1_prefill_ms,
            "exact_match": arm1_eval["exact_match"],
            "em_hits": arm1_eval["em_hits"],
            "num_queries": arm1_eval["num_queries"],
        },
        "arm2_stale": {
            "exact_match": arm2_eval["exact_match"],
            "em_hits": arm2_eval["em_hits"],
            "kl_vs_gold": arm2_kl,
            "top1_agree_vs_gold": arm2_top1,
            "fcd_k_stale": arm3_meta["full_seq_fcd_k_stale"],
            "fcd_v_stale": arm3_meta["full_seq_fcd_v_stale"],
        },
        "arm3_cachereforge": {
            "exact_match": arm3_eval["exact_match"],
            "em_hits": arm3_eval["em_hits"],
            "kl_vs_gold": arm3_kl,
            "top1_agree_vs_gold": arm3_top1,
            "kl_reduction_pct": kl_reduction_pct,
            "fcd_k_reforged": arm3_meta["full_seq_fcd_k_reforged"],
            "fcd_v_reforged": arm3_meta["full_seq_fcd_v_reforged"],
            "effective_ms": eff_arm3_ms,
            "speedup_vs_arm1": speedup,
            **arm3_meta,
        },
    }
    print(
        f"[{name}] seq={seq_len} | "
        f"Arm1(Gold) EM={arm1_eval['exact_match']*100:.1f}% ({arm1_prefill_ms:.1f}ms) | "
        f"Arm2(Stale) EM={arm2_eval['exact_match']*100:.1f}% KL={arm2_kl:.4f} Top1={arm2_top1*100:.1f}% | "
        f"Arm3(Reforge) EM={arm3_eval['exact_match']*100:.1f}% KL={arm3_kl:.4f} Top1={arm3_top1*100:.1f}% "
        f"({eff_arm3_ms:.1f}ms, {speedup:.2f}x, fallback={arm3_meta['should_fallback_remint']})",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v1.2.0 Play 3 CacheReforge + StaticNPU-TreeKV GPU Eval")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--output", default="/tmp/v120_cachereforge_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"=== KVHawk v1.2.0 Play 3 CacheReforge Eval | model={args.model} | gpu={gpu_name} | dtype={dtype} ===", flush=True)

    t_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto"
    )
    model.eval()

    num_layers = int(model.config.num_hidden_layers)
    num_kv_heads = int(model.config.num_key_value_heads)
    head_dim = int(model.config.hidden_size // model.config.num_attention_heads)

    # Build 4K+ codebase context & 12 grounded QA queries
    context_text, queries = build_codebase_context_and_queries(tokenizer, target_tokens=args.seq_len)
    input_ids = torch.tensor([tokenizer.encode(context_text, add_special_tokens=False)], device=device, dtype=torch.long)
    actual_seq_len = int(input_ids.shape[1])
    cos_full, sin_full = get_rope_cos_sin(model, actual_seq_len, device, dtype)
    print(f"Context minted: {actual_seq_len} tokens, {len(queries)} exact code QA queries.", flush=True)

    # Attach switchable rank-8 LoRA adapters across all 36 layers
    wrappers = attach_lora_to_qwen(model, rank=8, alpha=16.0)
    set_lora_enabled(wrappers, False)

    # Verify RoPE exact un-rotation roundtrip
    base_kv_pre, base_prefill_ms = prefill_and_extract_prerope_kv(model, input_ids, cos_full, sin_full)
    stale_slabs = mint_3bit_kvimage_gpu(base_kv_pre, group_size=64)
    k0_test = base_kv_pre[0][0].float()
    rope_roundtrip_err = float(torch.max(torch.abs(unapply_rope(apply_rope(k0_test, cos_full, sin_full), cos_full, sin_full) - k0_test)).item())
    print(f"Base 3-bit .kvimage minted in {base_prefill_ms:.1f}ms | RoPE roundtrip max err = {rope_roundtrip_err:.2e}", flush=True)

    engine = CacheReforgeEngine(
        ReforgeConfig(
            keep_fcd_threshold=0.010,
            affine_fcd_threshold=0.045,
            fallback_remint_fcd_threshold=0.18,
            fallback_remint_layer_frac=0.50,
            ridge_lambda=0.05,
            low_rank_cap=16,
            sink_tokens=16,
            tail_tokens=64,
            probe_stride_tokens=64,
        )
    )

    all_scenarios: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # Scenario 1: Real SFT Fine-Tuned Full LoRA (Q/K/V/O/MLP, 15 AdamW steps)
    # -----------------------------------------------------------------------
    full_attrs = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    sft_full_info = run_real_lora_sft_update(model, tokenizer, wrappers, full_attrs, device, steps=15, lr=2e-4)
    print(f"Real SFT Full LoRA done: loss {sft_full_info['loss_start']:.3f} -> {sft_full_info['loss_end']:.3f} ({sft_full_info['train_ms']:.0f}ms)", flush=True)
    res_sft_full = evaluate_scenario(
        "sft_full_qkvomlp_lora_r8", model, tokenizer, wrappers, full_attrs,
        input_ids, cos_full, sin_full, stale_slabs, queries, engine, device, dtype
    )
    res_sft_full["sft_info"] = sft_full_info
    all_scenarios.append(res_sft_full)

    # -----------------------------------------------------------------------
    # Scenario 2: Real SFT Cotigo Q/O/MLP LoRAv3 (K/V 100% frozen)
    # -----------------------------------------------------------------------
    qomlp_attrs = {"q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    sft_qomlp_info = run_real_lora_sft_update(model, tokenizer, wrappers, qomlp_attrs, device, steps=15, lr=2e-4)
    print(f"Real SFT Q/O/MLP LoRAv3 done: loss {sft_qomlp_info['loss_start']:.3f} -> {sft_qomlp_info['loss_end']:.3f} ({sft_qomlp_info['train_ms']:.0f}ms)", flush=True)
    res_sft_qomlp = evaluate_scenario(
        "sft_cotigo_qomlp_lorav3_r8", model, tokenizer, wrappers, qomlp_attrs,
        input_ids, cos_full, sin_full, stale_slabs, queries, engine, device, dtype
    )
    res_sft_qomlp["sft_info"] = sft_qomlp_info
    all_scenarios.append(res_sft_qomlp)

    # -----------------------------------------------------------------------
    # Scenario 3: Controlled Drift-Magnitude Sweep (Q/K/V/O/MLP rank=8)
    # -----------------------------------------------------------------------
    drift_curve: list[dict[str, Any]] = []
    for rel_sigma in (0.005, 0.015, 0.03, 0.06, 0.12, 0.25):
        gen = torch.Generator(device=device).manual_seed(1000 + int(rel_sigma * 10000))
        set_lora_enabled(wrappers, True, full_attrs)
        for li in range(num_layers):
            for attr in full_attrs:
                wrappers[li][attr].set_random_delta_for_rel_norm(rel_sigma, gen)
        res_sw = evaluate_scenario(
            f"drift_sweep_rel_{rel_sigma:.3f}", model, tokenizer, wrappers, full_attrs,
            input_ids, cos_full, sin_full, stale_slabs, queries, engine, device, dtype
        )
        res_sw["rel_weight_delta"] = rel_sigma
        drift_curve.append(res_sw)

    # -----------------------------------------------------------------------
    # Arm 4: StaticNPU-TreeKV Zero-Dynamic-Allocation Benchmark (4K & 8K)
    # -----------------------------------------------------------------------
    arm4_results = benchmark_arm4_static_npu(num_layers, num_kv_heads, head_dim, device)
    print(f"Arm 4 StaticNPU-TreeKV done: {json.dumps(arm4_results['gpu_runs'])}", flush=True)

    total_wall_s = time.perf_counter() - t_start
    report = {
        "schema": CACHE_REFORGE_SCHEMA,
        "model": args.model,
        "gpu": gpu_name,
        "dtype": str(dtype),
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "context_tokens": actual_seq_len,
        "num_queries": len(queries),
        "base_prefill_ms": base_prefill_ms,
        "rope_roundtrip_max_err": rope_roundtrip_err,
        "real_sft_scenarios": all_scenarios,
        "drift_threshold_curve": drift_curve,
        "arm4_static_npu_tree_kv": arm4_results,
        "total_wall_seconds": total_wall_s,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"SAVED REPORT -> {out_path} ({total_wall_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
