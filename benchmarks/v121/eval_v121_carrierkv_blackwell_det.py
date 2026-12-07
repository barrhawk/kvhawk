#!/usr/bin/env python3
"""KVHawk v1.2.1 Live GPU Benchmark:
  - Proof A (KVH-301): CarrierKV Pre-RoPE Per-Head Positional Carrier Subtraction + O(1) Logit Regen
    on bias-free Qwen/Qwen3-4B at 8K context (16 long-context RULER/needle/coding QA tasks).
  - Proof B (KVH-303): BlackwellEvalNoise Live Batch-Invariant Determinism Audit
    on N=32 greedy prompts across 4 batch sizes (B in {1, 2, 4, 8}) x 3 shuffled orders.

Runs on Google Colab (G4 RTX PRO 6000 Blackwell -> A100 -> L4).
"""
from __future__ import annotations

import os

# Must be set BEFORE CUDA/cuBLAS initialization so torch.use_deterministic_algorithms(True) works.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

# Allow importing kvhawk from repo or uploaded standalone module
REPO_ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) >= 3 else Path.cwd()
for candidate in [REPO_ROOT / "src", Path("/tmp/kvhawk_src"), Path("/content/kvhawk_src")]:
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from kvhawk.carrier_kv_and_det import (
    BlackwellDetConfig,
    BlackwellDeterministicGate,
    LLOYD_MAX_2BIT_CENTROIDS,
    LLOYD_MAX_2BIT_THRESHOLDS,
    LLOYD_MAX_3BIT_CENTROIDS,
    LLOYD_MAX_3BIT_THRESHOLDS,
    build_prompt_record,
)


# ---------------------------------------------------------------------------
# Fast GPU PyTorch Primitives for CarrierKV & Baselines
# ---------------------------------------------------------------------------


def make_hadamard_matrix(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    """Normalized randomized Walsh-Hadamard matrix H * diag(signs) of shape (D, D) in float32."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(float(dim))
    rng = np.random.default_rng(seed)
    signs = torch.from_numpy(
        rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim)
    )
    # Row-vector convention: x_rot = (x * signs) @ H^T = x @ (diag(signs) @ H^T)
    # Since H is symmetric, H @ diag(signs) has (x * signs) @ H = x @ (diag(signs) @ H)
    mat = (signs[:, None] * h).to(device=device, dtype=torch.float32)
    return mat


def compute_rope_cos_sin_torch(
    seq_len: int,
    head_dim: int,
    rope_theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(0, head_dim, 2, device=device, dtype=torch.float64)
    inv_freq = 1.0 / (float(rope_theta) ** (idx / float(head_dim)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float64)
    angles = torch.outer(pos, inv_freq)
    return torch.cos(angles).to(torch.float32), torch.sin(angles).to(torch.float32)


def apply_rope_half_split_torch(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply forward or inverse half-split RoPE to x of shape (..., L, D)."""
    half = x.shape[-1] // 2
    x_f = x.to(torch.float32)
    c = cos
    s = -sin if inverse else sin
    while c.ndim < x_f.ndim:
        c = c.unsqueeze(0)
        s = s.unsqueeze(0)
    x1 = x_f[..., :half]
    x2 = x_f[..., half:]
    y1 = x1 * c - x2 * s
    y2 = x2 * c + x1 * s
    return torch.cat([y1, y2], dim=-1)


def regenerate_carrier_logits_torch(
    q: torch.Tensor,
    carrier: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """O(1) per-head carrier logit regeneration on GPU: q=(H_q, D), carrier=(H_kv, D)."""
    h_q, d = q.shape
    h_kv = carrier.shape[0]
    half = d // 2
    c_exp = carrier.repeat_interleave(h_q // h_kv, dim=0) if h_q != h_kv else carrier
    q1, q2 = q[:, :half], q[:, half:]
    c1, c2 = c_exp[:, :half], c_exp[:, half:]
    a = q1 * c1 + q2 * c2  # (H_q, D//2)
    b = q2 * c1 - q1 * c2  # (H_q, D//2)
    logits = (a @ cos.T + b @ sin.T) * scale
    return logits


def quantize_hadamard_lloyd_max_torch(
    x: torch.Tensor,
    h_mat: torch.Tensor,
    bits: int,
    centroids: torch.Tensor,
    thresholds: torch.Tensor,
) -> torch.Tensor:
    """Randomized Hadamard + per-token RMS Lloyd-Max quantize-dequantize in float32."""
    x_f = x.to(torch.float32)
    rot = x_f @ h_mat
    rms = torch.sqrt(torch.mean(rot * rot, dim=-1, keepdim=True) + 1e-8)
    normed = rot / rms
    codes = torch.bucketize(normed, thresholds)
    deq_rot = centroids[codes] * rms
    # Inverse of (x @ h_mat) is (deq_rot @ h_mat.T) since h_mat is orthogonal
    return deq_rot @ h_mat.T


def quantize_fp8_e4m3_torch(x: torch.Tensor) -> torch.Tensor:
    """Per-token scaled FP8 E4M3FN roundtrip (native on Blackwell/Hopper/Ada, emulated fallback on Ampere)."""
    x_f = x.to(torch.float32)
    fp8_max = 448.0
    amax = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / fp8_max
    scaled = (x_f / scale).clamp(-fp8_max, fp8_max)
    if hasattr(torch, "float8_e4m3fn"):
        q = scaled.to(torch.float8_e4m3fn).to(torch.float32)
    else:
        # 3-bit mantissa emulation fallback
        q = torch.round(scaled * 8.0) / 8.0
    return q * scale


def quantize_4bit_hadamard_torch(x: torch.Tensor, h_mat: torch.Tensor) -> torch.Tensor:
    """Uniform symmetric 4-bit Hadamard roundtrip for Values (shared across K-quant arms)."""
    x_f = x.to(torch.float32)
    rot = x_f @ h_mat
    amax = rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    q = torch.round((rot / scale).clamp(-7.0, 7.0))
    return (q * scale) @ h_mat.T


def sqnr_db_torch(ref: torch.Tensor, rec: torch.Tensor) -> float:
    r = ref.to(torch.float64)
    e = r - rec.to(torch.float64)
    sig = float(torch.sum(r * r).item())
    err = float(torch.sum(e * e).item())
    if err <= 1e-12:
        return 120.0
    return 10.0 * math.log10(max(sig, 1e-12) / err)


# ---------------------------------------------------------------------------
# Proof A: 16 Long-Context 8K RULER / Needle / Coding QA Tasks
# ---------------------------------------------------------------------------


def build_long_context_tasks(tokenizer: Any, target_tokens: int = 8192, num_tasks: int = 16) -> list[dict[str, Any]]:
    """Build 16 deterministic ~8K-token RULER needle + coding QA tasks."""
    filler_blocks = [
        (
            "def compute_metrics_window(records, window_size=64):\n"
            "    total = 0.0\n"
            "    count = 0\n"
            "    for idx, item in enumerate(records):\n"
            "        if idx >= window_size:\n"
            "            break\n"
            "        total += float(item.get('latency_ms', 0.0))\n"
            "        count += 1\n"
            "    return total / max(1, count)\n\n"
        ),
        (
            "# Subsystem telemetry log: scheduler heartbeat nominal, queue depth steady.\n"
            "# Worker pool verified checksum alignment across storage shards 0..15.\n"
            "# Cache eviction policy uses LRU with weighted priority bands.\n\n"
        ),
        (
            "class RingBufferShard:\n"
            "    def __init__(self, capacity=4096):\n"
            "        self.capacity = capacity\n"
            "        self.entries = []\n"
            "    def append_record(self, key, value):\n"
            "        if len(self.entries) >= self.capacity:\n"
            "            self.entries.pop(0)\n"
            "        self.entries.append((key, value))\n\n"
        ),
        (
            "System architecture note: distributed KV cache paging partitions tensors into\n"
            "contiguous 16-token blocks mapped through a logical block table. Prefill stages\n"
            "saturate tensor cores while decode stages are memory-bandwidth bound.\n\n"
        ),
    ]

    rng = random.Random(20261203)
    tasks: list[dict[str, Any]] = []

    for i in range(num_tasks):
        is_coding = (i % 2 == 1)
        depth_frac = 0.10 + 0.80 * ((i * 7) % num_tasks) / float(max(1, num_tasks - 1))
        if not is_coding:
            code_num = 100000 + rng.randint(10000, 899999)
            entity = f"ORBITAL_KEY_{i:02d}"
            needle = f"\n[CLASSIFIED_RECORD] The exact access code for {entity} is {code_num}.\n"
            question = (
                f"\nBased strictly on the log above, what is the exact access code for {entity}? "
                f"Reply with only the 6-digit number.\nAnswer:"
            )
            answer = str(code_num)
            task_type = "ruler_needle"
        else:
            fn_name = f"verify_shard_checksum_{i:02d}"
            ret_val = 1000 + rng.randint(100, 8999)
            needle = (
                f"\ndef {fn_name}(payload_len: int) -> int:\n"
                f"    \"\"\"Canonical shard sentinel constant for cluster {i:02d}.\"\"\"\n"
                f"    SENTINEL_PORT = {ret_val}\n"
                f"    return SENTINEL_PORT\n"
            )
            question = (
                f"\nBased strictly on the code above, what integer value does SENTINEL_PORT "
                f"have inside `{fn_name}`? Reply with only the integer.\nAnswer:"
            )
            answer = str(ret_val)
            task_type = "coding_qa"

        # Assemble filler to hit ~target_tokens
        header = f"=== ARCHIVE BUNDLE {i:02d} (LONG-CONTEXT AUDIT) ===\n"
        # Estimate ~55 tokens per filler block
        n_blocks = max(20, int((target_tokens - 160) / 52))
        insert_idx = max(1, min(n_blocks - 1, int(n_blocks * depth_frac)))

        parts = [header]
        for b in range(n_blocks):
            if b == insert_idx:
                parts.append(needle)
            parts.append(f"# block_{i:02d}_{b:04d}\n" + filler_blocks[(i + b) % len(filler_blocks)])
        parts.append(question)
        prompt = "".join(parts)

        # Trim or pad filler lightly to stay within target_tokens +- 256
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        if len(ids) > target_tokens:
            # Trim from the side farther from the needle
            excess = len(ids) - target_tokens
            # Keep last 256 tokens (question) and needle safely by trimming filler blocks
            q_ids = tokenizer.encode(question, add_special_tokens=False)
            body_ids = ids[: -len(q_ids)]
            if depth_frac > 0.5:
                body_ids = body_ids[excess:]
            else:
                body_ids = body_ids[:-excess]
            ids = body_ids + q_ids

        tasks.append(
            {
                "task_id": f"task_{i:02d}_{task_type}",
                "task_type": task_type,
                "depth_frac": round(depth_frac, 3),
                "answer": answer,
                "input_ids": ids,
                "seq_len": len(ids),
            }
        )
    return tasks


def _get_cache_kv(cache: DynamicCache, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def clone_and_compress_kv_cache(
    base_cache: DynamicCache,
    arm: str,
    cos: torch.Tensor,
    sin: torch.Tensor,
    h_mat: torch.Tensor,
    centroids_3: torch.Tensor,
    thresholds_3: torch.Tensor,
    centroids_2: torch.Tensor,
    thresholds_2: torch.Tensor,
    skip_sink_tokens: int = 4,
) -> tuple[DynamicCache, dict[str, float]]:
    """Clone KV DynamicCache and apply arm-specific KV compression, returning SQNR & carrier stats."""
    new_cache = DynamicCache()
    k_sqnrs: list[float] = []
    carrier_energy_fracs: list[float] = []
    inv_rope_errs: list[float] = []

    num_layers = len(base_cache)
    for layer_idx in range(num_layers):
        k_orig, v_orig = _get_cache_kv(base_cache, layer_idx)  # (1, H_kv, L, D)
        orig_dtype = k_orig.dtype

        if arm == "bf16_lossless":
            k_hat = k_orig.clone()
            v_hat = v_orig.clone()
        elif arm == "fp8_e4m3fn":
            k_hat = quantize_fp8_e4m3_torch(k_orig).to(orig_dtype)
            v_hat = quantize_fp8_e4m3_torch(v_orig).to(orig_dtype)
        elif arm in ("naive_hadamard_3bit", "naive_hadamard_2bit"):
            bits = 3 if arm.endswith("3bit") else 2
            c_tbl = centroids_3 if bits == 3 else centroids_2
            t_tbl = thresholds_3 if bits == 3 else thresholds_2
            k_hat = quantize_hadamard_lloyd_max_torch(k_orig, h_mat, bits, c_tbl, t_tbl).to(orig_dtype)
            v_hat = quantize_4bit_hadamard_torch(v_orig, h_mat).to(orig_dtype)
        elif arm in ("carrier_kv_3bit", "carrier_kv_2bit"):
            bits = 3 if arm.endswith("3bit") else 2
            c_tbl = centroids_3 if bits == 3 else centroids_2
            t_tbl = thresholds_3 if bits == 3 else thresholds_2

            # 1. Recover exact Pre-RoPE keys via inverse RoPE
            k_pre = apply_rope_half_split_torch(k_orig, cos, sin, inverse=True)
            # 2. Estimate single per-head Pre-RoPE carrier c_h: (1, H_kv, 1, D)
            start = min(skip_sink_tokens, max(0, k_pre.shape[2] - 1))
            c_h = k_pre[:, :, start:, :].mean(dim=2, keepdim=True)
            # Track carrier energy fraction on layer
            total_energy = float(torch.mean(k_pre[:, :, start:, :] ** 2).item()) + 1e-12
            carrier_energy = float(torch.mean(c_h ** 2).item())
            carrier_energy_fracs.append(carrier_energy / total_energy)

            # 3. Subtract carrier BEFORE RoPE, apply RoPE only to residual
            k_res_pre = k_pre - c_h
            k_res_post = apply_rope_half_split_torch(k_res_pre, cos, sin, inverse=False)

            # 4. Quantize residual at 3-bit or 2-bit with Hadamard + Lloyd-Max
            k_res_hat = quantize_hadamard_lloyd_max_torch(k_res_post, h_mat, bits, c_tbl, t_tbl)

            # 5. Reconstruct full key = K_res_hat + RoPE(c_h, i)
            #    (Algebraically identical to O(1) carrier logit regen q.K_res_hat + q.RoPE(c_h, i))
            c_post = apply_rope_half_split_torch(
                c_h.expand_as(k_pre), cos, sin, inverse=False
            )
            k_hat = (k_res_hat + c_post).to(orig_dtype)
            v_hat = quantize_4bit_hadamard_torch(v_orig, h_mat).to(orig_dtype)

            if layer_idx == 0:
                k_round = apply_rope_half_split_torch(k_pre, cos, sin, inverse=False)
                inv_rope_errs.append(float((k_orig.to(torch.float32) - k_round).abs().max().item()))
        else:
            raise ValueError(f"Unknown arm: {arm}")

        if arm != "bf16_lossless":
            k_sqnrs.append(sqnr_db_torch(k_orig, k_hat))

        new_cache.update(k_hat, v_hat, layer_idx)

    stats = {
        "mean_k_sqnr_db": float(np.mean(k_sqnrs)) if k_sqnrs else 120.0,
        "min_k_sqnr_db": float(np.min(k_sqnrs)) if k_sqnrs else 120.0,
        "max_k_sqnr_db": float(np.max(k_sqnrs)) if k_sqnrs else 120.0,
        "mean_carrier_energy_frac": float(np.mean(carrier_energy_fracs)) if carrier_energy_fracs else 0.0,
        "inv_rope_max_err": float(np.max(inv_rope_errs)) if inv_rope_errs else 0.0,
    }
    return new_cache, stats


@torch.no_grad()
def greedy_decode_from_cache(
    model: Any,
    last_token_id: int,
    past_key_values: DynamicCache,
    prefix_len: int,
    max_new_tokens: int = 12,
    eos_token_id: int | None = None,
) -> tuple[list[int], torch.Tensor]:
    """Run greedy decode starting from the final prompt token using the compressed KV cache."""
    device = next(model.parameters()).device
    cur_input = torch.tensor([[last_token_id]], device=device, dtype=torch.long)
    cur_pos = torch.tensor([[prefix_len]], device=device, dtype=torch.long)
    cache = past_key_values

    out = model(input_ids=cur_input, position_ids=cur_pos, past_key_values=cache, use_cache=True)
    first_logits = out.logits[0, -1, :].to(torch.float32).clone()
    cache = out.past_key_values
    next_tok = int(torch.argmax(first_logits).item())
    generated = [next_tok]

    for step in range(1, max_new_tokens):
        if eos_token_id is not None and next_tok == eos_token_id:
            break
        cur_input = torch.tensor([[next_tok]], device=device, dtype=torch.long)
        cur_pos = torch.tensor([[prefix_len + step]], device=device, dtype=torch.long)
        out = model(input_ids=cur_input, position_ids=cur_pos, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        generated.append(next_tok)

    return generated, first_logits


def verify_o1_carrier_regen_live_gpu(
    model: Any,
    base_cache: DynamicCache,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> dict[str, float]:
    """Verify O(1) carrier logit regen on real Qwen3-4B layer keys & random/real queries on GPU."""
    device = next(model.parameters()).device
    head_dim = model.config.head_dim
    num_q_heads = model.config.num_attention_heads
    scale = 1.0 / math.sqrt(float(head_dim))

    k_post, _ = _get_cache_kv(base_cache, 0)
    k_post = k_post[0]  # (H_kv, L, D)
    k_pre = apply_rope_half_split_torch(k_post, cos, sin, inverse=True)
    c_h = k_pre[:, 4:, :].mean(dim=1)  # (H_kv, D)

    gen = torch.Generator(device=device).manual_seed(2026)
    q = torch.randn((num_q_heads, head_dim), generator=gen, device=device, dtype=torch.float32)

    # O(1) per-head frequency-pair regeneration
    t0 = time.perf_counter()
    for _ in range(20):
        fast_logits = regenerate_carrier_logits_torch(q, c_h, cos, sin, scale=scale)
    torch.cuda.synchronize()
    o1_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    # Explicit reference: materialize RoPE(c_h, i) for all L tokens
    h_kv = c_h.shape[0]
    c_broad = c_h[:, None, :].expand(-1, cos.shape[0], -1)
    c_post = apply_rope_half_split_torch(c_broad, cos, sin, inverse=False)
    c_post_exp = c_post.repeat_interleave(num_q_heads // h_kv, dim=0)
    ref_logits = torch.einsum("hd,hld->hl", q, c_post_exp) * scale

    max_err = float((fast_logits - ref_logits).abs().max().item())
    return {
        "o1_regen_max_abs_err": max_err,
        "o1_regen_latency_ms": o1_ms,
        "seq_len": int(cos.shape[0]),
    }


def run_proof_a_carrier_kv(
    model: Any,
    tokenizer: Any,
    target_tokens: int = 8192,
    num_tasks: int = 16,
) -> dict[str, Any]:
    """Run Proof A (KVH-301 CarrierKV) across 6 arms on 16 8K-context tasks."""
    device = next(model.parameters()).device
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    rope_theta = float(getattr(model.config, "rope_theta", 1_000_000.0))
    if hasattr(model.config, "rope_parameters") and isinstance(model.config.rope_parameters, dict):
        rope_theta = float(model.config.rope_parameters.get("rope_theta", rope_theta))

    # Confirm bias-free k_proj on Qwen3
    k_proj_bias_is_none = all(
        layer.self_attn.k_proj.bias is None for layer in model.model.layers
    )
    has_k_norm = hasattr(model.model.layers[0].self_attn, "k_norm")

    h_mat = make_hadamard_matrix(head_dim, seed=1337, device=device)
    centroids_3 = torch.from_numpy(LLOYD_MAX_3BIT_CENTROIDS).to(device=device, dtype=torch.float32)
    thresholds_3 = torch.from_numpy(LLOYD_MAX_3BIT_THRESHOLDS).to(device=device, dtype=torch.float32)
    centroids_2 = torch.from_numpy(LLOYD_MAX_2BIT_CENTROIDS).to(device=device, dtype=torch.float32)
    thresholds_2 = torch.from_numpy(LLOYD_MAX_2BIT_THRESHOLDS).to(device=device, dtype=torch.float32)

    tasks = build_long_context_tasks(tokenizer, target_tokens=target_tokens, num_tasks=num_tasks)
    arms = [
        "bf16_lossless",
        "fp8_e4m3fn",
        "naive_hadamard_3bit",
        "carrier_kv_3bit",
        "naive_hadamard_2bit",
        "carrier_kv_2bit",
    ]

    arm_acc: dict[str, dict[str, Any]] = {
        a: {"correct": 0, "total": 0, "kls": [], "sqnrs": [], "carrier_fracs": [], "details": []}
        for a in arms
    }
    o1_verification: dict[str, float] | None = None

    for t_idx, task in enumerate(tasks):
        ids = task["input_ids"]
        prefix_ids = torch.tensor([ids[:-1]], device=device, dtype=torch.long)
        last_tok = ids[-1]
        prefix_len = prefix_ids.shape[1]

        cos, sin = compute_rope_cos_sin_torch(prefix_len, head_dim, rope_theta, device)

        with torch.no_grad():
            base_cache = DynamicCache()
            chunk_size = 1024
            for c_start in range(0, prefix_len, chunk_size):
                c_end = min(prefix_len, c_start + chunk_size)
                chunk_ids = prefix_ids[:, c_start:c_end]
                chunk_pos = torch.arange(c_start, c_end, device=device, dtype=torch.long).unsqueeze(0)
                prefill_out = model(
                    input_ids=chunk_ids,
                    position_ids=chunk_pos,
                    past_key_values=base_cache,
                    use_cache=True,
                )
                base_cache = prefill_out.past_key_values
                del prefill_out

        if o1_verification is None:
            o1_verification = verify_o1_carrier_regen_live_gpu(model, base_cache, cos, sin)

        # Reference BF16 greedy decode
        bf16_cache, _ = clone_and_compress_kv_cache(
            base_cache, "bf16_lossless", cos, sin, h_mat, centroids_3, thresholds_3, centroids_2, thresholds_2
        )
        bf16_gen, bf16_logits = greedy_decode_from_cache(
            model, last_tok, bf16_cache, prefix_len, max_new_tokens=12, eos_token_id=tokenizer.eos_token_id
        )
        bf16_text = tokenizer.decode(bf16_gen, skip_special_tokens=True).strip()
        bf16_probs = F.softmax(bf16_logits, dim=-1).clamp(min=1e-12)
        bf16_log_probs = torch.log(bf16_probs)
        del bf16_cache

        bf16_ok = task["answer"] in bf16_text
        arm_acc["bf16_lossless"]["correct"] += int(bf16_ok)
        arm_acc["bf16_lossless"]["total"] += 1
        arm_acc["bf16_lossless"]["kls"].append(0.0)
        arm_acc["bf16_lossless"]["sqnrs"].append(120.0)
        arm_acc["bf16_lossless"]["details"].append(
            {"task_id": task["task_id"], "expected": task["answer"], "pred": bf16_text[:40], "ok": bf16_ok}
        )

        for arm in arms[1:]:
            comp_cache, c_stats = clone_and_compress_kv_cache(
                base_cache, arm, cos, sin, h_mat, centroids_3, thresholds_3, centroids_2, thresholds_2
            )
            gen_ids, arm_logits = greedy_decode_from_cache(
                model, last_tok, comp_cache, prefix_len, max_new_tokens=12, eos_token_id=tokenizer.eos_token_id
            )
            pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            arm_log_probs = F.log_softmax(arm_logits, dim=-1)
            kl_val = float(torch.sum(bf16_probs * (bf16_log_probs - arm_log_probs)).clamp(min=0.0).item())
            ok = task["answer"] in pred_text

            arm_acc[arm]["correct"] += int(ok)
            arm_acc[arm]["total"] += 1
            arm_acc[arm]["kls"].append(kl_val)
            arm_acc[arm]["sqnrs"].append(c_stats["mean_k_sqnr_db"])
            if c_stats["mean_carrier_energy_frac"] > 0.0:
                arm_acc[arm]["carrier_fracs"].append(c_stats["mean_carrier_energy_frac"])
            arm_acc[arm]["details"].append(
                {
                    "task_id": task["task_id"],
                    "expected": task["answer"],
                    "pred": pred_text[:40],
                    "ok": ok,
                    "kl": round(kl_val, 6),
                    "sqnr_db": round(c_stats["mean_k_sqnr_db"], 3),
                }
            )
            del comp_cache

        del base_cache
        torch.cuda.empty_cache()
        print(
            f"[Proof A] Task {t_idx+1:02d}/{num_tasks} ({task['seq_len']} tok) | "
            f"BF16={int(bf16_ok)} | "
            f"Naive3b={arm_acc['naive_hadamard_3bit']['details'][-1]['sqnr_db']:.2f}dB/"
            f"ok={int(arm_acc['naive_hadamard_3bit']['details'][-1]['ok'])} | "
            f"Carrier3b={arm_acc['carrier_kv_3bit']['details'][-1]['sqnr_db']:.2f}dB/"
            f"ok={int(arm_acc['carrier_kv_3bit']['details'][-1]['ok'])} | "
            f"Naive2b={arm_acc['naive_hadamard_2bit']['details'][-1]['sqnr_db']:.2f}dB/"
            f"ok={int(arm_acc['naive_hadamard_2bit']['details'][-1]['ok'])} | "
            f"Carrier2b={arm_acc['carrier_kv_2bit']['details'][-1]['sqnr_db']:.2f}dB/"
            f"ok={int(arm_acc['carrier_kv_2bit']['details'][-1]['ok'])}",
            flush=True,
        )

    summary_arms: dict[str, Any] = {}
    for arm in arms:
        d = arm_acc[arm]
        summary_arms[arm] = {
            "accuracy": d["correct"] / float(max(1, d["total"])),
            "correct": d["correct"],
            "total": d["total"],
            "mean_kl": float(np.mean(d["kls"])),
            "median_kl": float(np.median(d["kls"])),
            "mean_k_sqnr_db": float(np.mean(d["sqnrs"])),
            "mean_carrier_energy_frac": float(np.mean(d["carrier_fracs"])) if d["carrier_fracs"] else None,
        }

    sqnr_gain_3bit = summary_arms["carrier_kv_3bit"]["mean_k_sqnr_db"] - summary_arms["naive_hadamard_3bit"]["mean_k_sqnr_db"]
    sqnr_gain_2bit = summary_arms["carrier_kv_2bit"]["mean_k_sqnr_db"] - summary_arms["naive_hadamard_2bit"]["mean_k_sqnr_db"]

    return {
        "model_bias_free_k_proj": k_proj_bias_is_none,
        "model_has_k_norm": has_k_norm,
        "head_dim": head_dim,
        "rope_theta": rope_theta,
        "num_tasks": num_tasks,
        "mean_seq_len": float(np.mean([t["seq_len"] for t in tasks])),
        "o1_carrier_logit_regen_verification": o1_verification,
        "sqnr_gain_3bit_db": sqnr_gain_3bit,
        "sqnr_gain_2bit_db": sqnr_gain_2bit,
        "arms": summary_arms,
        "per_task_details": {a: arm_acc[a]["details"] for a in arms},
    }


# ---------------------------------------------------------------------------
# Proof B: KVH-303 BlackwellEvalNoise Live Batch-Invariant Determinism Audit
# ---------------------------------------------------------------------------


def build_determinism_prompts(num_prompts: int = 32) -> list[tuple[str, str]]:
    """Build N=32 varied-length prompts (reasoning, coding, near-tie completions)."""
    base_prompts = [
        "Explain in one concise sentence why floating-point addition is not associative on GPUs:",
        "Write a Python one-liner to reverse a list and explain its time complexity:",
        "Compare 3-bit Hadamard quantization with FP8 for LLM KV caches in two sentences:",
        "If a train travels 120 km in 1.5 hours, what is its average speed in km/h? Answer:",
        "What is the difference between pre-RoPE and post-RoPE key vectors in transformers?",
        "List three reasons why dynamic batching can cause greedy decoding flips on CUDA GPUs:",
        "Given x = [3, 1, 4, 1, 5, 9, 2, 6], what is sorted(set(x))[2]? Answer:",
        "Summarize how grouped-query attention (GQA) reduces KV cache memory bandwidth:",
    ]
    prompts: list[tuple[str, str]] = []
    for i in range(num_prompts):
        # Vary prompt lengths noticeably so dynamic batching exercises real left-padding differences
        pad_context = " ".join([f"ctx_{j}" for j in range((i % 8) * 14)])
        prefix = f"[REQ {i:02d}] {pad_context}\n" if pad_context else f"[REQ {i:02d}]\n"
        text = prefix + base_prompts[i % len(base_prompts)]
        prompts.append((f"req_{i:02d}", text))
    return prompts


@torch.no_grad()
def run_batched_greedy_eval(
    model: Any,
    tokenizer: Any,
    ordered_items: list[tuple[str, str]],
    batch_size: int,
    max_new_tokens: int = 16,
) -> list[Any]:
    """Run greedy decode in chunks of `batch_size`, returning PromptEvalRecords."""
    device = next(model.parameters()).device
    records = []
    for start in range(0, len(ordered_items), batch_size):
        chunk = ordered_items[start : start + batch_size]
        pids = [p[0] for p in chunk]
        texts = [p[1] for p in chunk]
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        prompt_len = enc["input_ids"].shape[1]

        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        # First generated step logits: shape (B, vocab)
        first_step_logits = out.scores[0].to(torch.float32).cpu().numpy()
        gen_seqs = out.sequences[:, prompt_len:].cpu().numpy()

        for b_idx, pid in enumerate(pids):
            records.append(
                build_prompt_record(
                    prompt_id=pid,
                    greedy_token_ids=gen_seqs[b_idx].tolist(),
                    logits=first_step_logits[b_idx],
                    keep_logits=True,
                )
            )
    return records


def run_proof_b_blackwell_det(
    model: Any,
    tokenizer: Any,
    num_prompts: int = 32,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Run Proof B (KVH-303) across B in {1, 2, 4, 8} x 3 shuffled orders for both modes."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts = build_determinism_prompts(num_prompts=num_prompts)
    batch_sizes = [1, 2, 4, 8]
    orders: list[list[tuple[str, str]]] = []
    for order_id in range(3):
        items = list(prompts)
        if order_id > 0:
            rng = random.Random(1000 + order_id)
            rng.shuffle(items)
        orders.append(items)

    # --- Mode 1: Unprotected dynamic batching / default CUDA reductions ---
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    unprotected_runs = []
    for bs in batch_sizes:
        for order_id, items in enumerate(orders):
            recs = run_batched_greedy_eval(model, tokenizer, items, batch_size=bs, max_new_tokens=max_new_tokens)
            unprotected_runs.append((f"unprot_B{bs}_O{order_id}", bs, order_id, recs))
            print(f"[Proof B][Unprotected] Finished B={bs}, Order={order_id}", flush=True)

    audit_gate = BlackwellDeterministicGate(BlackwellDetConfig(fixed_batch_size=1, seed=42))
    unprotected_report = audit_gate.verify_runs(unprotected_runs, mode="unprotected_dynamic")

    # --- Mode 2: BlackwellDeterministicGate Batch-Invariant Mode ---
    det_cfg = BlackwellDetConfig(
        cublas_workspace_config=":4096:8",
        use_deterministic_algorithms=True,
        cudnn_deterministic=True,
        cudnn_benchmark=False,
        allow_tf32=False,
        fixed_batch_size=1,
        canonical_order_by_id=True,
        seed=42,
        require_byte_identical_logits=True,
    )
    det_gate = BlackwellDeterministicGate(det_cfg)
    det_env_applied = det_gate.apply_torch_determinism(torch)

    det_runs = []
    for bs in batch_sizes:
        for order_id, items in enumerate(orders):
            # Gate plans canonical fixed-size invariant micro-batches regardless of caller bs & order
            planned_batches = det_gate.plan_invariant_batches(items)
            flat_ordered = [pair for batch in planned_batches for pair in batch]
            recs = run_batched_greedy_eval(
                model, tokenizer, flat_ordered, batch_size=det_cfg.fixed_batch_size, max_new_tokens=max_new_tokens
            )
            det_runs.append((f"detgate_B{bs}_O{order_id}", bs, order_id, recs))
            print(f"[Proof B][BlackwellDetGate] Finished caller B={bs}, Order={order_id}", flush=True)

    det_report = det_gate.verify_runs(det_runs, mode="blackwell_det_gate")

    return {
        "num_prompts": num_prompts,
        "batch_sizes": batch_sizes,
        "num_orders": 3,
        "max_new_tokens": max_new_tokens,
        "det_env_applied": det_env_applied,
        "unprotected_dynamic": unprotected_report.to_dict(),
        "blackwell_det_gate": det_report.to_dict(),
    }


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v1.2.1 Live GPU Benchmark (KVH-301 + KVH-303)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--target-tokens", type=int, default=8192)
    parser.add_argument("--num-tasks", type=int, default=16)
    parser.add_argument("--det-prompts", type=int, default=32)
    parser.add_argument("--det-max-new-tokens", type=int, default=16)
    parser.add_argument("--out-json", type=str, default="/tmp/v121_carrierkv_blackwell_det_report.json")
    args = parser.parse_args()

    t_start = time.time()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    cc_major, cc_minor = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    model_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    print(f"=== KVHawk v1.2.1 Live Benchmark on {gpu_name} (sm_{cc_major}{cc_minor}, {gpu_vram_gb:.1f} GB, dtype={model_dtype}) ===", flush=True)
    print(f"Model: {args.model} | Proof A: {args.num_tasks} tasks @ {args.target_tokens} tok | Proof B: {args.det_prompts} prompts", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=model_dtype,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.eval()

    proof_a = run_proof_a_carrier_kv(
        model,
        tokenizer,
        target_tokens=args.target_tokens,
        num_tasks=args.num_tasks,
    )
    gc.collect()
    torch.cuda.empty_cache()

    proof_b = run_proof_b_blackwell_det(
        model,
        tokenizer,
        num_prompts=args.det_prompts,
        max_new_tokens=args.det_max_new_tokens,
    )

    elapsed_s = time.time() - t_start
    report = {
        "schema": "kvhawk.v121_carrierkv_blackwell_det_report/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "gpu_name": gpu_name,
            "compute_capability": f"sm_{cc_major}{cc_minor}",
            "gpu_vram_gb": round(gpu_vram_gb, 2),
            "model_dtype": str(model_dtype),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "model": args.model,
        "elapsed_seconds": round(elapsed_s, 2),
        "proof_a_carrier_kv": proof_a,
        "proof_b_blackwell_det": proof_b,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== DONE in {elapsed_s:.1f}s | Saved report to {out_path} ===", flush=True)

    # Compact console summary
    print("\n--- PROOF A SUMMARY (CarrierKV on Qwen3-4B @ 8K) ---")
    for arm, st in proof_a["arms"].items():
        print(
            f"  {arm:22s} | acc={st['accuracy']*100:5.1f}% ({st['correct']}/{st['total']}) | "
            f"SQNR={st['mean_k_sqnr_db']:6.2f} dB | KL={st['mean_kl']:.5f}"
        )
    print(f"  3-bit SQNR gain: +{proof_a['sqnr_gain_3bit_db']:.2f} dB")
    print(f"  2-bit SQNR gain: +{proof_a['sqnr_gain_2bit_db']:.2f} dB")
    print(f"  O(1) regen max_abs_err: {proof_a['o1_carrier_logit_regen_verification']['o1_regen_max_abs_err']:.3e}")

    print("\n--- PROOF B SUMMARY (BlackwellEvalNoise Determinism Audit) ---")
    u = proof_b["unprotected_dynamic"]
    d = proof_b["blackwell_det_gate"]
    print(
        f"  unprotected_dynamic | flip={u['overall_greedy_verdict_flip_rate']*100:.2f}% | "
        f"byte_ident={u['overall_byte_identical_logit_rate']*100:.2f}% | "
        f"max_logit_diff={u['worst_max_abs_logit_diff']:.5f} | gate_passed={u['gate_passed']}"
    )
    print(
        f"  blackwell_det_gate  | flip={d['overall_greedy_verdict_flip_rate']*100:.2f}% | "
        f"byte_ident={d['overall_byte_identical_logit_rate']*100:.2f}% | "
        f"max_logit_diff={d['worst_max_abs_logit_diff']:.5f} | gate_passed={d['gate_passed']}"
    )


if __name__ == "__main__":
    main()
