#!/usr/bin/env python3
"""KVHawk v1.2.0 Play 2 — Live GPU Training & Eval Proof:
AbridgeKV (KVH-268) + RIPE-Negative (KVH-269) + ScaleRLT CoW N=32 (KVH-270).

Runs on Google Colab L4 / A100 (<= 4.00 CU, ZERO Modal) using `Qwen/Qwen2.5-3B-Instruct`.

Protocol:
  1. Generate disjoint Train (N=80) and Held-Out Unseen Eval (N=30) long-context
     multi-hop reasoning traces (~320-440 tokens of structured entity-relay-vault-code
     chains + realistic distractor logs + mid-CoT reasoning scratchpad).
  2. Train a true AbridgeKV Pause-Token + LoRA Compactor (~1.5-2.5 min on A100):
     - Appends P=16 learnable pause-token embeddings (`pause_embeds`) after the long
       context/CoT span and runs them through the transformer with lightweight LoRA
       adapters (rank-8 on `q_proj`/`v_proj`) so the model's own multi-layer attention
       distills the multi-hop facts into the P=16 pause-token KV slots.
     - Evicts the bulky context span on non-protected layers 0..26 (75% of depth),
       retaining ONLY `4 sink + 16 learned pause-token KV slots` (20 tokens total).
     - Enforces KVH-269 (`RIPE-Negative`): deepest-plane layers 27..35 (top 25% of depth)
       are NEVER evicted strictly by recency; they retain `4 sink + 64 salient anchor
       tokens + 16 learned pause-token slots`.
     - Trained end-to-end with 3-bit STE quantization awareness on concise CoT + answer.
  3. Evaluate 3 Arms on the 30 held-out unseen multi-hop tasks:
     - Arm 1: Full uncompressed BF16 KV cache (baseline accuracy, token count, Wait-loop rate, VRAM).
     - Arm 2: Naive recency-only mid-CoT eviction across all 36 layers (RIPE-Negative violation
              ablation: demonstrates accuracy collapse & Wait-loop / hesitation token bloat).
     - Arm 3: KVHawk AbridgeKV trained pause-token compression + RIPE-Negative deepest-plane
              protection + real 3-bit `.kvimage` export/SHA-256 reload + live GPU ScaleRLT
              deferred CoW `N=32` rollout verification (exact log-prob parity & VRAM savings).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure local kvhawk src is importable when run standalone or on Colab
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from kvhawk.abridge_kv import (
    PauseTokenCompactor,
    RIPENegativePolicy,
    ScaleRLTCoWRollout,
    detect_wait_loop_stats,
)


# ---------------------------------------------------------------------------
# 1. Synthetic Disjoint Multi-Hop Reasoning Dataset (Train vs Unseen Eval)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MultiHopExample:
    example_id: str
    context_text: str
    query_text: str
    target_answer: str
    concise_cot: str
    hop_chain: tuple[str, str, str, str]


_TRAIN_PROJECTS = [
    "Atlas", "Boreal", "Cobalt", "Draco", "Echelon", "Falcon", "Granite", "Helios",
    "Iridium", "Juno", "Kestrel", "Lumen", "Monolith", "Nebula", "Obsidian", "Polaris",
    "Quartz", "Raptor", "Solstice", "Titan", "Umbra", "Vanguard", "Warden", "Xenon",
]
_EVAL_PROJECTS = [
    "Aegis", "Basalt", "Cipher", "Dagger", "Ember", "Fjord", "Galleon", "Horizon",
    "Indigo", "Jackal", "Kraken", "Lantern", "Mirage", "Nimbus", "Onyx", "Pegasus",
]
_DISTRACTOR_EVENTS = [
    "telemetry heartbeat nominal on rack-{r} ({lat}ms p99, queue={q})",
    "checkpoint compaction completed for shard-{r} ({mb} MiB reclaimed)",
    "background scrub verified {cnt} blocks on nvme-pool-{r} (0 errors)",
    "ingress balancer rotated TLS session ticket epoch-{r} (ttl=3600s)",
    "worker pool-{r} drained {cnt} idle connections after burst window",
]


def build_multihop_dataset(
    n_examples: int,
    *,
    seed: int,
    projects: list[str],
    prefix: str,
    n_distractors: int = 12,
) -> list[MultiHopExample]:
    """Generate long-context 3-hop reasoning examples (Project -> Relay -> Vault -> Passcode)."""
    rng = random.Random(seed)
    examples: list[MultiHopExample] = []

    for i in range(n_examples):
        proj = f"{projects[i % len(projects)]}-{prefix}{i:02d}"
        relay = f"RLY-{rng.randint(100, 999)}"
        vault = f"VLT-{chr(65 + rng.randint(0, 25))}{rng.randint(10, 99)}"
        code = f"{rng.randint(1000, 9999)}"

        lines: list[str] = [
            "<|im_start|>system\nYou are a concise incident-response assistant. Always trace the chain in one short line and end with 'ANSWER: <4-digit code>'.<|im_end|>",
            "<|im_start|>user",
            f"=== SYSTEM INCIDENT DOSSIER #{prefix.upper()}-{i:03d} ===",
            "Rules: Resolve Project -> Primary Relay -> Vault -> Passcode.",
        ]
        # Target hop facts placed in the EARLY context (so naive recency eviction drops them!)
        target_facts = [
            f"[FACT-A] Project {proj} routes all traffic through Primary Relay {relay}.",
            f"[FACT-B] Primary Relay {relay} is bound to Encryption Vault {vault}.",
            f"[FACT-C] Encryption Vault {vault} unlocks with Passcode {code}.",
        ]
        for tf in target_facts:
            lines.append(tf)
            lines.append(
                "[LOG] "
                + rng.choice(_DISTRACTOR_EVENTS).format(
                    r=rng.randint(1, 99),
                    lat=rng.randint(4, 85),
                    q=rng.randint(0, 12),
                    mb=rng.randint(128, 2048),
                    cnt=rng.randint(50, 900),
                )
            )

        # Follow with distractor logs & decoy chains
        for d_idx in range(n_distractors):
            decoy_p = f"Decoy-{prefix}{i:02d}-{d_idx:02d}"
            decoy_r = f"RLY-{rng.randint(100, 999)}"
            decoy_v = f"VLT-{chr(65 + rng.randint(0, 25))}{rng.randint(10, 99)}"
            decoy_c = f"{rng.randint(1000, 9999)}"
            if d_idx % 3 == 0:
                lines.append(
                    f"[DECOY] Project {decoy_p} -> Relay {decoy_r} -> Vault {decoy_v} -> Passcode {decoy_c}."
                )
            else:
                lines.append(
                    "[LOG] "
                    + rng.choice(_DISTRACTOR_EVENTS).format(
                        r=rng.randint(1, 99),
                        lat=rng.randint(4, 85),
                        q=rng.randint(0, 12),
                        mb=rng.randint(128, 2048),
                        cnt=rng.randint(50, 900),
                    )
                )

        lines.append(
            f"[SCRATCHPAD] Reviewing dossier for {proj}: filtering {n_distractors} background logs before resolving."
        )
        context_text = "\n".join(lines) + "\n"
        query_text = (
            f"Question: What is the 4-digit Passcode for Project {proj}? "
            f"Reply in one short line ending with 'ANSWER: <4-digit code>'.<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        concise_cot = (
            f"{proj} -> {relay} -> {vault} -> {code}.\n"
            f"ANSWER: {code}<|im_end|>"
        )
        examples.append(
            MultiHopExample(
                example_id=f"{prefix}_{i:03d}",
                context_text=context_text,
                query_text=query_text,
                target_answer=code,
                concise_cot=concise_cot,
                hop_chain=(proj, relay, vault, code),
            )
        )
    return examples


def extract_answer_code(text: str) -> str | None:
    m = re.search(r"ANSWER\s*:\s*(\d{4})", text, re.IGNORECASE)
    if m:
        return m.group(1)
    nums = re.findall(r"\b(\d{4})\b", text)
    return nums[-1] if nums else None


# ---------------------------------------------------------------------------
# 2. Variable-Per-Layer-Length Causal Mask Hook for DynamicCache
# ---------------------------------------------------------------------------
class PerLayerMaskManager:
    """Allows non-protected layers (20 tokens) and RIPE-Negative protected layers (84 tokens) to coexist."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._handles: list[Any] = []
        self._active = False

    def _make_pre_hook(self, layer_idx: int):
        def _hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
            if not self._active:
                return None
            hidden_states = args[0] if args else kwargs.get("hidden_states")
            past_kv = kwargs.get("past_key_values") or kwargs.get("past_key_value")
            if hidden_states is None or past_kv is None:
                return None
            bsz, q_len, _ = hidden_states.shape
            if hasattr(past_kv, "key_cache") and layer_idx < len(past_kv.key_cache):
                past_len = int(past_kv.key_cache[layer_idx].shape[2])
            elif hasattr(past_kv, "layers") and layer_idx < len(past_kv.layers):
                past_len = int(past_kv.layers[layer_idx].keys.shape[2])
            else:
                return None
            total_kv_len = past_len + q_len
            device = hidden_states.device
            dtype = hidden_states.dtype
            if q_len == 1:
                mask = torch.zeros((bsz, 1, 1, total_kv_len), device=device, dtype=dtype)
            else:
                mask = torch.zeros((bsz, 1, q_len, total_kv_len), device=device, dtype=dtype)
                causal = torch.triu(
                    torch.full((q_len, q_len), torch.finfo(dtype).min, device=device, dtype=dtype),
                    diagonal=1,
                )
                mask[:, :, :, past_len:] = causal
            new_kwargs = dict(kwargs)
            new_kwargs["attention_mask"] = mask
            return args, new_kwargs

        return _hook

    def enable(self) -> None:
        if not self._handles:
            for idx, layer in enumerate(self.model.model.layers):
                self._handles.append(layer.register_forward_pre_hook(self._make_pre_hook(idx), with_kwargs=True))
        self._active = True

    def disable(self) -> None:
        self._active = False

    def remove(self) -> None:
        self._active = False
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# 3. Lightweight LoRA Wrapper + Trainable AbridgeKV Pause-Token Compactor
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Toggleable rank-r LoRA adapter attached to q_proj/v_proj for pause-token compaction."""

    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(
            torch.randn(in_f, rank, device=base_linear.weight.device, dtype=torch.bfloat16)
            * (1.0 / math.sqrt(in_f))
        )
        self.lora_b = nn.Parameter(
            torch.zeros(rank, out_f, device=base_linear.weight.device, dtype=torch.bfloat16)
        )
        self.enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enabled:
            out = out + (x @ self.lora_a @ self.lora_b) * self.scale
        return out


def attach_lora_adapters(model: nn.Module, rank: int = 8) -> list[LoRALinear]:
    adapters: list[LoRALinear] = []
    for layer in model.model.layers:
        for attr in ("q_proj", "v_proj"):
            orig = getattr(layer.self_attn, attr)
            wrapped = LoRALinear(orig, rank=rank, alpha=float(rank * 2))
            setattr(layer.self_attn, attr, wrapped)
            adapters.append(wrapped)
    return adapters


def set_lora_enabled(adapters: list[LoRALinear], enabled: bool) -> None:
    for a in adapters:
        a.enabled = enabled


def _ste_3bit_roundtrip_torch(x: torch.Tensor, *, group_size: int = 64) -> torch.Tensor:
    """Straight-through-estimator 3-bit asymmetric groupwise quantize/dequantize (bit-faithful to NumPy)."""
    orig_dtype = x.dtype
    xf = x.float()
    d = xf.shape[-1]
    n_groups = d // group_size
    g = xf.reshape(*xf.shape[:-1], n_groups, group_size)
    g_min = g.amin(dim=-1, keepdim=True)
    g_max = g.amax(dim=-1, keepdim=True)
    span = torch.clamp(g_max - g_min, min=1e-8)
    scale = span / 7.0
    q = torch.clamp(torch.round((g - g_min) / scale), 0.0, 7.0)
    deq = (g_min + q * scale).reshape(xf.shape)
    out = xf + (deq - xf).detach()
    return out.to(orig_dtype)


def compact_with_pause_tokens(
    model: nn.Module,
    pause_embeds: torch.Tensor,
    raw_ctx_kv: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    ctx_len: int,
    protected_set: set[int],
    sink_tokens: int,
    protected_anchor_tokens: int,
    quant_3bit_sim: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Run P learnable pause tokens attending to `raw_ctx_kv`, then evict bulky body on non-protected layers."""
    device = pause_embeds.device
    num_layers = len(raw_ctx_kv)
    n_pause = int(pause_embeds.shape[1])

    # Build fresh DynamicCache holding the frozen context KV so pause tokens attend to the entire span
    ctx_cache = DynamicCache()
    for l_idx, (k, v) in enumerate(raw_ctx_kv):
        ctx_cache.update(k, v, l_idx)

    pause_pos = torch.arange(ctx_len, ctx_len + n_pause, device=device, dtype=torch.long).unsqueeze(0)
    out_p = model(
        inputs_embeds=pause_embeds,
        past_key_values=ctx_cache,
        position_ids=pause_pos,
        use_cache=True,
    )
    full_with_pause = extract_raw_kv(out_p.past_key_values, num_layers)

    abridged: list[tuple[torch.Tensor, torch.Tensor]] = []
    for l_idx, (k_all, v_all) in enumerate(full_with_pause):
        # k_all, v_all have shape (1, H_kv, ctx_len + n_pause, D)
        k_sink = k_all[:, :, :sink_tokens, :]
        v_sink = v_all[:, :, :sink_tokens, :]
        k_pause = k_all[:, :, ctx_len:, :]  # differentiable wrt pause_embeds & LoRA!
        v_pause = v_all[:, :, ctx_len:, :]

        if l_idx in protected_set:
            # KVH-269 RIPE-Negative: NEVER evict deepest-plane layers strictly by recency!
            # Keep sink + top salient anchor tokens (by K*V energy) + learned pause tokens.
            k_body = k_all[:, :, sink_tokens:ctx_len, :]
            v_body = v_all[:, :, sink_tokens:ctx_len, :]
            body_len = int(k_body.shape[2])
            keep = min(body_len, protected_anchor_tokens)
            if keep >= body_len:
                k_c = k_all
                v_c = v_all
            else:
                with torch.no_grad():
                    sal = (k_body.float().norm(dim=-1) * v_body.float().norm(dim=-1)).mean(dim=(0, 1))
                    top_idx = torch.topk(sal, k=keep, largest=True).indices
                    top_idx, _ = torch.sort(top_idx)
                k_c = torch.cat([k_sink, k_body[:, :, top_idx, :], k_pause], dim=2)
                v_c = torch.cat([v_sink, v_body[:, :, top_idx, :], v_pause], dim=2)
        else:
            # KVH-268 AbridgeKV: non-protected layers keep ONLY sink + P learned pause-token KV slots!
            k_c = torch.cat([k_sink, k_pause], dim=2)
            v_c = torch.cat([v_sink, v_pause], dim=2)

        if quant_3bit_sim:
            k_c = _ste_3bit_roundtrip_torch(k_c, group_size=64)
            v_c = _ste_3bit_roundtrip_torch(v_c, group_size=64)

        abridged.append((k_c, v_c))
    return abridged


# ---------------------------------------------------------------------------
# 4. Cache Helpers & Generation Loop
# ---------------------------------------------------------------------------
def extract_raw_kv(past_kv: Any, num_layers: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for l_idx in range(num_layers):
        if hasattr(past_kv, "key_cache"):
            k = past_kv.key_cache[l_idx]
            v = past_kv.value_cache[l_idx]
        elif hasattr(past_kv, "layers"):
            k = past_kv.layers[l_idx].keys
            v = past_kv.layers[l_idx].values
        else:
            k, v = past_kv[l_idx]
        layers.append((k, v))
    return layers


def build_dynamic_cache(layers_kv: list[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    cache = DynamicCache()
    for l_idx, (k, v) in enumerate(layers_kv):
        cache.update(k.clone(), v.clone(), l_idx)
    return cache


def kv_bytes_bf16(layers_kv: list[tuple[torch.Tensor, torch.Tensor]]) -> int:
    return int(sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in layers_kv))


@torch.no_grad()
def greedy_decode_with_kv(
    model: nn.Module,
    tokenizer: Any,
    layers_kv: list[tuple[torch.Tensor, torch.Tensor]],
    query_ids: torch.Tensor,
    *,
    max_new_tokens: int = 80,
    base_pos_offset: int,
    mask_mgr: PerLayerMaskManager,
) -> tuple[str, list[int]]:
    """Run query prefill + greedy decode starting from `layers_kv` using exact RoPE positions."""
    device = query_ids.device
    cache = build_dynamic_cache(layers_kv)
    q_len = int(query_ids.shape[1])
    pos_ids = torch.arange(base_pos_offset, base_pos_offset + q_len, device=device, dtype=torch.long).unsqueeze(0)

    mask_mgr.enable()
    try:
        out = model(
            input_ids=query_ids,
            past_key_values=cache,
            position_ids=pos_ids,
            use_cache=True,
        )
        next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        generated: list[int] = [next_tok]
        cur_pos = base_pos_offset + q_len
        eos_ids = {tokenizer.eos_token_id}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int):
            eos_ids.add(im_end)

        for _ in range(max_new_tokens - 1):
            if next_tok in eos_ids:
                break
            inp = torch.tensor([[next_tok]], device=device, dtype=torch.long)
            p_id = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
            out = model(
                input_ids=inp,
                past_key_values=out.past_key_values,
                position_ids=p_id,
                use_cache=True,
            )
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            generated.append(next_tok)
            cur_pos += 1
            if len(generated) >= 12:
                partial = tokenizer.decode(generated, skip_special_tokens=True)
                if re.search(r"ANSWER\s*:\s*\d{4}", partial):
                    break
    finally:
        mask_mgr.disable()

    text = tokenizer.decode(generated, skip_special_tokens=True)
    return text, generated


# ---------------------------------------------------------------------------
# 5. Live GPU ScaleRLT Deferred CoW N=32 Rollout Verification (KVH-270)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_live_scalerlt_n32_verification(
    model: nn.Module,
    abridged_layers_kv: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    query_ids: torch.Tensor,
    base_pos_offset: int,
    base_tokens: int,
    bf16_uncompressed_bytes: int,
    abridged_3bit_bytes: int,
    kvimage_path: Path,
    mask_mgr: PerLayerMaskManager,
    n_branches: int = 32,
    decode_steps: int = 16,
) -> dict[str, Any]:
    """Run N=32 deferred CoW rollouts sharing a single 3-bit AbridgeKV base on live GPU."""
    device = query_ids.device
    num_layers = len(abridged_layers_kv)
    h_kv = int(abridged_layers_kv[0][0].shape[1])
    head_dim = int(abridged_layers_kv[0][0].shape[3])
    bf16_bpt = num_layers * 2 * h_kv * head_dim * 2
    kv3bit_bpt = num_layers * 2 * (((h_kv * head_dim + 7) // 8) * 3 + h_kv * (head_dim // 64) * 4)

    kvimage_bytes = kvimage_path.read_bytes()
    rlt = ScaleRLTCoWRollout(
        bf16_bytes_per_token=bf16_bpt,
        kv3bit_bytes_per_token=kv3bit_bpt,
        max_deferred_steps=max(32, decode_steps + 4),
    )
    rlt.mount_abridged_base(
        base_id=kvimage_path.name,
        kvimage_slabs={"abridge_3bit_kvimage": kvimage_bytes},
        base_tokens=base_tokens,
        bf16_uncompressed_bytes=bf16_uncompressed_bytes,
        abridged_3bit_bytes=abridged_3bit_bytes,
    )
    branches = rlt.spawn_rollouts(n_branches=n_branches, prefix="rlt")

    q_len = int(query_ids.shape[1])
    pos_ids = torch.arange(base_pos_offset, base_pos_offset + q_len, device=device, dtype=torch.long).unsqueeze(0)

    mask_mgr.enable()
    try:
        shared_cache = build_dynamic_cache(abridged_layers_kv)
        out_q = model(
            input_ids=query_ids,
            past_key_values=shared_cache,
            position_ids=pos_ids,
            use_cache=True,
        )
        base_with_q_kv = extract_raw_kv(out_q.past_key_values, num_layers)
        first_logits = out_q.logits[:, -1, :].float()
        first_probs = F.softmax(first_logits / 0.8, dim=-1)

        gen = torch.Generator(device=device)
        gen.manual_seed(2026)
        start_tokens = torch.multinomial(first_probs, num_samples=n_branches, replacement=True, generator=gen)[0]

        t0 = time.perf_counter()
        for b_idx, bid in enumerate(branches):
            tok = int(start_tokens[b_idx].item())
            cur_pos = base_pos_offset + q_len

            # Shared-base CoW view (zero base duplication)
            cow_cache = DynamicCache()
            for l_idx, (bk, bv) in enumerate(base_with_q_kv):
                cow_cache.update(bk, bv, l_idx)

            check_ref = b_idx < 4
            ref_cache = build_dynamic_cache(base_with_q_kv) if check_ref else None

            branch_lp_cow: list[float] = []
            branch_lp_ref: list[float] = []

            for _ in range(decode_steps):
                inp = torch.tensor([[tok]], device=device, dtype=torch.long)
                p_id = torch.tensor([[cur_pos]], device=device, dtype=torch.long)

                out_cow = model(
                    input_ids=inp,
                    past_key_values=cow_cache,
                    position_ids=p_id,
                    use_cache=True,
                )
                cow_cache = out_cow.past_key_values
                lp_cow_vec = F.log_softmax(out_cow.logits[:, -1, :].float(), dim=-1)
                next_tok = int(torch.argmax(lp_cow_vec, dim=-1).item())
                branch_lp_cow.append(float(lp_cow_vec[0, next_tok].item()))

                if check_ref and ref_cache is not None:
                    out_ref = model(
                        input_ids=inp,
                        past_key_values=ref_cache,
                        position_ids=p_id,
                        use_cache=True,
                    )
                    ref_cache = out_ref.past_key_values
                    lp_ref_vec = F.log_softmax(out_ref.logits[:, -1, :].float(), dim=-1)
                    branch_lp_ref.append(float(lp_ref_vec[0, next_tok].item()))

                tok = next_tok
                cur_pos += 1

            delta_nbytes = decode_steps * kv3bit_bpt
            delta_slab = np.empty((delta_nbytes,), dtype=np.uint8)
            rlt.commit_deferred_step(
                bid,
                step_idx=0,
                delta_payload=delta_slab,
                delta_tokens=decode_steps,
                logprobs_cow=branch_lp_cow,
                logprobs_ref=branch_lp_ref if check_ref else None,
            )
        rollout_wall_s = time.perf_counter() - t0
    finally:
        mask_mgr.disable()

    acct = rlt.memory_accounting()
    parity = rlt.logprob_parity_report(atol=1e-4)
    return {
        "n_branches": n_branches,
        "decode_steps_per_branch": decode_steps,
        "rollout_wall_s": round(rollout_wall_s, 3),
        "memory_accounting": acct,
        "logprob_parity": parity,
    }


# ---------------------------------------------------------------------------
# 6. Main Training + 3-Arm Eval Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v1.2.0 Play 2: AbridgeKV + RIPE-Negative + ScaleRLT")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--train-examples", type=int, default=80)
    parser.add_argument("--eval-examples", type=int, default=30)
    parser.add_argument("--train-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--num-pause-tokens", type=int, default=16)
    parser.add_argument("--protected-anchor-tokens", type=int, default=64)
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--scalerlt-branches", type=int, default=32)
    parser.add_argument("--out-json", default="/tmp/v120_abridgekv_scalerlt_report.json")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[AbridgeKV] Loading {args.model} on {gpu_name}...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    num_layers = int(model.config.num_hidden_layers)
    num_kv_heads = int(model.config.num_key_value_heads)
    head_dim = int(model.config.hidden_size // model.config.num_attention_heads)
    hidden_size = int(model.config.hidden_size)
    print(
        f"[AbridgeKV] Geometry: L={num_layers}, H_kv={num_kv_heads}, D={head_dim}, H={hidden_size}",
        flush=True,
    )

    policy = RIPENegativePolicy(
        num_layers=num_layers,
        deepest_plane_fraction=0.25,
        sink_tokens=args.sink_tokens,
    )
    protected_set = set(policy.protected_layers)
    print(
        f"[RIPE-Negative] Protected deepest-plane layers ({len(policy.protected_layers)}/{num_layers}): "
        f"{policy.protected_layers[0]}..{policy.protected_layers[-1]}",
        flush=True,
    )

    # Attach lightweight toggleable LoRA adapters + learnable pause-token embeddings
    lora_adapters = attach_lora_adapters(model, rank=args.lora_rank)
    embed_std = float(model.model.embed_tokens.weight.float().std().item())
    pause_embeds = nn.Parameter(
        torch.randn(1, args.num_pause_tokens, hidden_size, device=device, dtype=torch.bfloat16) * embed_std
    )
    trainable_params: list[nn.Parameter] = [pause_embeds]
    for a in lora_adapters:
        trainable_params.extend([a.lora_a, a.lora_b])
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"[Train] Trainable params: {n_trainable:,} (P={args.num_pause_tokens} pause embeds + LoRA r={args.lora_rank})",
        flush=True,
    )

    train_data = build_multihop_dataset(
        args.train_examples, seed=101, projects=_TRAIN_PROJECTS, prefix="tr", n_distractors=12
    )
    eval_data = build_multihop_dataset(
        args.eval_examples, seed=909, projects=_EVAL_PROJECTS, prefix="ev", n_distractors=12
    )

    mask_mgr = PerLayerMaskManager(model)

    # Pre-cache frozen context KV (with LoRA disabled) for fast training
    print(f"[Train] Prefilling {len(train_data)} training contexts (frozen base)...", flush=True)
    set_lora_enabled(lora_adapters, False)
    t_pre = time.perf_counter()
    train_cached: list[dict[str, Any]] = []
    for ex in train_data:
        ctx_ids = tokenizer(ex.context_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        q_ids = tokenizer(ex.query_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        a_ids = tokenizer(ex.concise_cot, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        with torch.no_grad():
            out_ctx = model(input_ids=ctx_ids, use_cache=True)
            raw_kv_cpu = [(k.cpu(), v.cpu()) for k, v in extract_raw_kv(out_ctx.past_key_values, num_layers)]
        train_cached.append(
            {
                "ctx_len": int(ctx_ids.shape[1]),
                "raw_kv_cpu": raw_kv_cpu,
                "q_ids": q_ids,
                "a_ids": a_ids,
            }
        )
    print(f"[Train] Context prefill done in {time.perf_counter() - t_pre:.1f}s.", flush=True)

    # Train pause_embeds + LoRA end-to-end with 3-bit STE quantization
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    total_steps = args.train_epochs * len(train_cached)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps))

    t_train_start = time.perf_counter()
    epoch_losses: list[float] = []
    set_lora_enabled(lora_adapters, True)
    mask_mgr.enable()
    try:
        for epoch in range(args.train_epochs):
            order = list(range(len(train_cached)))
            random.Random(2026 + epoch).shuffle(order)
            running_loss = 0.0
            for idx in order:
                item = train_cached[idx]
                ctx_len = item["ctx_len"]
                raw_kv = [(k.to(device), v.to(device)) for k, v in item["raw_kv_cpu"]]

                abridged_kv = compact_with_pause_tokens(
                    model,
                    pause_embeds,
                    raw_kv,
                    ctx_len=ctx_len,
                    protected_set=protected_set,
                    sink_tokens=args.sink_tokens,
                    protected_anchor_tokens=args.protected_anchor_tokens,
                    quant_3bit_sim=True,
                )

                cache = DynamicCache()
                for l_idx, (kc, vc) in enumerate(abridged_kv):
                    cache.update(kc, vc, l_idx)

                qa_ids = torch.cat([item["q_ids"], item["a_ids"]], dim=1)
                q_len = int(item["q_ids"].shape[1])
                qa_len = int(qa_ids.shape[1])
                pos_offset = ctx_len + args.num_pause_tokens
                pos_ids = torch.arange(
                    pos_offset, pos_offset + qa_len, device=device, dtype=torch.long
                ).unsqueeze(0)

                out = model(
                    input_ids=qa_ids,
                    past_key_values=cache,
                    position_ids=pos_ids,
                    use_cache=False,
                )
                logits = out.logits[:, q_len - 1 : -1, :].float()
                targets = item["a_ids"]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                running_loss += float(loss.item())

            mean_loss = running_loss / max(1, len(order))
            epoch_losses.append(round(mean_loss, 5))
            print(
                f"[Train] Epoch {epoch + 1}/{args.train_epochs} | mean CE loss = {mean_loss:.4f} "
                f"| elapsed = {time.perf_counter() - t_train_start:.1f}s",
                flush=True,
            )
    finally:
        mask_mgr.disable()
    train_wall_s = time.perf_counter() - t_train_start
    train_cached.clear()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 3-Arm Evaluation on 30 Held-Out Unseen Multi-Hop Tasks
    # -----------------------------------------------------------------------
    print(f"\n[Eval] Evaluating 3 Arms on {len(eval_data)} held-out unseen multi-hop tasks...", flush=True)
    compactor = PauseTokenCompactor(policy, num_pause_tokens=args.num_pause_tokens, group_size=64)

    arm_metrics: dict[str, dict[str, Any]] = {
        "arm1_full_bf16": {"correct": 0, "tokens": [], "wait_loops": 0, "bloat_fracs": [], "kv_bytes": [], "samples": []},
        "arm2_naive_recency_evict": {"correct": 0, "tokens": [], "wait_loops": 0, "bloat_fracs": [], "kv_bytes": [], "samples": []},
        "arm3_abridgekv_ripe_3bit": {"correct": 0, "tokens": [], "wait_loops": 0, "bloat_fracs": [], "kv_bytes": [], "samples": []},
    }

    scalerlt_result: dict[str, Any] | None = None
    kvimage_roundtrip_verified = False
    kvimage_example_bytes = 0
    kvimage_plan_dict: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for e_idx, ex in enumerate(eval_data):
            ctx_ids = tokenizer(ex.context_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            q_ids = tokenizer(ex.query_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            ctx_len = int(ctx_ids.shape[1])

            with torch.no_grad():
                # Frozen base model for Arm 1 & Arm 2
                set_lora_enabled(lora_adapters, False)
                out_ctx = model(input_ids=ctx_ids, use_cache=True)
                raw_kv = extract_raw_kv(out_ctx.past_key_values, num_layers)
                full_bf16_bytes = kv_bytes_bf16(raw_kv)

                # --- Arm 1: Full Uncompressed BF16 ---
                txt1, toks1 = greedy_decode_with_kv(
                    model, tokenizer, raw_kv, q_ids,
                    max_new_tokens=args.max_new_tokens,
                    base_pos_offset=ctx_len,
                    mask_mgr=mask_mgr,
                )
                pred1 = extract_answer_code(txt1)
                wl1 = detect_wait_loop_stats(txt1, token_count=len(toks1))
                arm_metrics["arm1_full_bf16"]["correct"] += int(pred1 == ex.target_answer)
                arm_metrics["arm1_full_bf16"]["tokens"].append(len(toks1))
                arm_metrics["arm1_full_bf16"]["wait_loops"] += int(wl1.loop_detected)
                arm_metrics["arm1_full_bf16"]["bloat_fracs"].append(wl1.estimated_bloat_fraction)
                arm_metrics["arm1_full_bf16"]["kv_bytes"].append(full_bf16_bytes)
                if e_idx < 3:
                    arm_metrics["arm1_full_bf16"]["samples"].append({"id": ex.example_id, "target": ex.target_answer, "pred": pred1, "text": txt1[:220]})

                # --- Arm 2: Naive Recency-Only Mid-CoT Eviction (RIPE-Negative violation ablation) ---
                keep_recent = args.num_pause_tokens
                recency_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
                for k_l, v_l in raw_kv:
                    k_rec = torch.cat([k_l[:, :, : args.sink_tokens, :], k_l[:, :, -keep_recent:, :]], dim=2)
                    v_rec = torch.cat([v_l[:, :, : args.sink_tokens, :], v_l[:, :, -keep_recent:, :]], dim=2)
                    recency_kv.append((k_rec, v_rec))
                recency_bytes = kv_bytes_bf16(recency_kv)

                txt2, toks2 = greedy_decode_with_kv(
                    model, tokenizer, recency_kv, q_ids,
                    max_new_tokens=args.max_new_tokens,
                    base_pos_offset=ctx_len,
                    mask_mgr=mask_mgr,
                )
                pred2 = extract_answer_code(txt2)
                wl2 = detect_wait_loop_stats(txt2, token_count=len(toks2))
                arm_metrics["arm2_naive_recency_evict"]["correct"] += int(pred2 == ex.target_answer)
                arm_metrics["arm2_naive_recency_evict"]["tokens"].append(len(toks2))
                arm_metrics["arm2_naive_recency_evict"]["wait_loops"] += int(wl2.loop_detected)
                arm_metrics["arm2_naive_recency_evict"]["bloat_fracs"].append(wl2.estimated_bloat_fraction)
                arm_metrics["arm2_naive_recency_evict"]["kv_bytes"].append(recency_bytes)
                if e_idx < 3:
                    arm_metrics["arm2_naive_recency_evict"]["samples"].append({"id": ex.example_id, "target": ex.target_answer, "pred": pred2, "text": txt2[:220]})

                # --- Arm 3: KVHawk AbridgeKV Trained Pause-Token + RIPE-Negative + 3-Bit .kvimage ---
                set_lora_enabled(lora_adapters, True)
                mask_mgr.enable()
                comp_kv_gpu = compact_with_pause_tokens(
                    model,
                    pause_embeds,
                    raw_kv,
                    ctx_len=ctx_len,
                    protected_set=protected_set,
                    sink_tokens=args.sink_tokens,
                    protected_anchor_tokens=args.protected_anchor_tokens,
                    quant_3bit_sim=False,
                )
                mask_mgr.disable()

                if e_idx == 0:
                    plan = compactor.build_plan(
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        source_span_start=0,
                        source_span_end=ctx_len,
                        protected_layer_policy="salient_anchor",
                        protected_anchor_tokens=args.protected_anchor_tokens + args.sink_tokens + args.num_pause_tokens,
                        model_id=args.model,
                    )
                    kvimage_plan_dict = plan.to_dict()
                    np_layers = {
                        l_i: (
                            comp_kv_gpu[l_i][0].squeeze(0).float().cpu().numpy(),
                            comp_kv_gpu[l_i][1].squeeze(0).float().cpu().numpy(),
                        )
                        for l_i in range(num_layers)
                    }
                    kvimg_path = Path(tmpdir) / "abridge_eval0.kvimage"
                    export_manifest = compactor.export_kvimage(
                        np_layers, plan, kvimg_path, metadata={"example_id": ex.example_id}
                    )
                    loaded_manifest, loaded_np_layers = PauseTokenCompactor.load_kvimage(kvimg_path)
                    assert loaded_manifest["aggregate_sha256"] == export_manifest["aggregate_sha256"]
                    kvimage_roundtrip_verified = True
                    kvimage_example_bytes = int(export_manifest["total_payload_bytes"])

                    comp_kv_3bit_gpu = [
                        (
                            torch.from_numpy(loaded_np_layers[l_i][0]).unsqueeze(0).to(device=device, dtype=torch.bfloat16),
                            torch.from_numpy(loaded_np_layers[l_i][1]).unsqueeze(0).to(device=device, dtype=torch.bfloat16),
                        )
                        for l_i in range(num_layers)
                    ]
                    scalerlt_result = run_live_scalerlt_n32_verification(
                        model,
                        comp_kv_3bit_gpu,
                        query_ids=q_ids,
                        base_pos_offset=ctx_len + args.num_pause_tokens,
                        base_tokens=ctx_len,
                        bf16_uncompressed_bytes=full_bf16_bytes,
                        abridged_3bit_bytes=kvimage_example_bytes,
                        kvimage_path=kvimg_path,
                        mask_mgr=mask_mgr,
                        n_branches=args.scalerlt_branches,
                        decode_steps=16,
                    )
                else:
                    comp_kv_3bit_gpu = [
                        (
                            _ste_3bit_roundtrip_torch(kc, group_size=64),
                            _ste_3bit_roundtrip_torch(vc, group_size=64),
                        )
                        for kc, vc in comp_kv_gpu
                    ]

                ex_3bit_bytes = 0
                for kc, _ in comp_kv_gpu:
                    t_len = int(kc.shape[2])
                    elems = num_kv_heads * head_dim
                    packed_b = ((elems + 7) // 8) * 3
                    meta_b = num_kv_heads * (head_dim // 64) * 4
                    ex_3bit_bytes += t_len * 2 * (packed_b + meta_b)

                txt3, toks3 = greedy_decode_with_kv(
                    model, tokenizer, comp_kv_3bit_gpu, q_ids,
                    max_new_tokens=args.max_new_tokens,
                    base_pos_offset=ctx_len + args.num_pause_tokens,
                    mask_mgr=mask_mgr,
                )
                pred3 = extract_answer_code(txt3)
                wl3 = detect_wait_loop_stats(txt3, token_count=len(toks3))
                arm_metrics["arm3_abridgekv_ripe_3bit"]["correct"] += int(pred3 == ex.target_answer)
                arm_metrics["arm3_abridgekv_ripe_3bit"]["tokens"].append(len(toks3))
                arm_metrics["arm3_abridgekv_ripe_3bit"]["wait_loops"] += int(wl3.loop_detected)
                arm_metrics["arm3_abridgekv_ripe_3bit"]["bloat_fracs"].append(wl3.estimated_bloat_fraction)
                arm_metrics["arm3_abridgekv_ripe_3bit"]["kv_bytes"].append(ex_3bit_bytes)
                if e_idx < 3:
                    arm_metrics["arm3_abridgekv_ripe_3bit"]["samples"].append({"id": ex.example_id, "target": ex.target_answer, "pred": pred3, "text": txt3[:220]})

            if (e_idx + 1) % 10 == 0 or e_idx == len(eval_data) - 1:
                print(
                    f"[Eval] {e_idx + 1}/{len(eval_data)} | "
                    f"Arm1(BF16)={arm_metrics['arm1_full_bf16']['correct']}/{e_idx + 1} | "
                    f"Arm2(Recency)={arm_metrics['arm2_naive_recency_evict']['correct']}/{e_idx + 1} | "
                    f"Arm3(AbridgeKV+RIPE+3bit)={arm_metrics['arm3_abridgekv_ripe_3bit']['correct']}/{e_idx + 1}",
                    flush=True,
                )

    mask_mgr.remove()
    total_wall_s = time.perf_counter() - t_start

    n_eval = len(eval_data)
    mean_bf16_bytes = float(np.mean(arm_metrics["arm1_full_bf16"]["kv_bytes"]))
    summary_arms: dict[str, Any] = {}
    for arm_name, m in arm_metrics.items():
        mean_kv_b = float(np.mean(m["kv_bytes"]))
        summary_arms[arm_name] = {
            "exact_match_count": int(m["correct"]),
            "total_eval": n_eval,
            "accuracy_pct": round(100.0 * m["correct"] / max(1, n_eval), 2),
            "mean_gen_tokens": round(float(np.mean(m["tokens"])), 2),
            "wait_loop_count": int(m["wait_loops"]),
            "wait_loop_rate_pct": round(100.0 * m["wait_loops"] / max(1, n_eval), 2),
            "mean_bloat_fraction": round(float(np.mean(m["bloat_fracs"])), 4),
            "mean_kv_bytes": int(round(mean_kv_b)),
            "mean_kv_mib": round(mean_kv_b / (1024.0 ** 2), 4),
            "compression_vs_bf16_x": round(mean_bf16_bytes / max(1.0, mean_kv_b), 2),
            "samples": m["samples"],
        }

    report = {
        "schema": "kvhawk.v120.abridgekv_scalerlt_report/v1",
        "model_id": args.model,
        "gpu_name": gpu_name,
        "geometry": {
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "protected_layers": list(policy.protected_layers),
            "num_pause_tokens": args.num_pause_tokens,
            "protected_anchor_tokens": args.protected_anchor_tokens,
            "sink_tokens": args.sink_tokens,
            "lora_rank": args.lora_rank,
        },
        "training": {
            "train_examples": args.train_examples,
            "train_epochs": args.train_epochs,
            "trainable_params": n_trainable,
            "lr": args.lr,
            "epoch_ce_losses": epoch_losses,
            "train_wall_s": round(train_wall_s, 2),
        },
        "eval_arms": summary_arms,
        "kvimage_3bit_proof": {
            "export_load_sha256_verified": kvimage_roundtrip_verified,
            "example0_payload_bytes": kvimage_example_bytes,
            "plan": kvimage_plan_dict,
        },
        "scalerlt_cow_n32": scalerlt_result,
        "total_wall_s": round(total_wall_s, 2),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Report written to {out_path} in {total_wall_s:.1f}s.", flush=True)
    print(
        json.dumps(
            {
                "eval_arms": {k: {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in summary_arms.items()},
                "scalerlt_cow_n32": scalerlt_result,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
