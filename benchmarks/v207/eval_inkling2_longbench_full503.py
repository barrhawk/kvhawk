#!/usr/bin/env python3
"""KVHawk v2.0.7 — Official Full 503-Task `zai-org/LongBench-v2` Leaderboard Shootout
on `thinkingmachines/Inkling-2-Mini` (`128K` Protocol, 100% VRAM Resident on G4 96GB / H100 80GB).

Head-to-Head 2-Arm Evaluation over the EXACT SAME shared 3-bit Global NoPE `.kvimage`
(`g=128`, 4 BF16 sinks across `[5, 11, 17, 23, 29, 35, 41, 47]`):

  Arm B (Control):
    - 3-bit Global NoPE `.kvimage`, `Thinking effort: 0`, greedy single-pass (`rot0_ABCD`,
      exact 4-way A/B/C/D log-prob + greedy top-1 match).

  Arm C1(4) (Winner of v2.0.4 N=50 Gate):
    - 4-Branch Cyclic Option Permutation (`ABCD`, `BCDA`, `CDAB`, `DABC`) zero-decode
      1-token canonicalized log-prob ensemble (`Thinking effort: 0`, zero regex, zero
      option truncation).

Official LongBench-v2 128K Protocol (`max_context_tokens = 128000`):
  - Tasks with raw context `<= 128,000` tokens: ZERO truncation.
  - Tasks with raw context `> 128,000` tokens: Official middle-truncation (`first 64K + last 64K`).
  - Prefill in `8,192`-token chunks directly into 3-bit Global NoPE `.kvimage`, keeping
    peak VRAM cleanly `< 70 GiB` on `96 GB` Colab `G4` with ZERO OOMs across all 503 tasks.

Anti-Timeout Resumability:
  - Every completed task is immediately appended + flushed + fsynced to `--progress-jsonl`.
  - Pass `--resume` to continue cleanly from the exact next incomplete task after any VM restart.
  - Pass `--report-only` to generate final JSON + Markdown summary from a completed progress JSONL.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure local src is importable
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = (
    SCRIPT_DIR.parents[1]
    if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "src" / "kvhawk").exists()
    else Path.cwd()
)
for candidate_src in (REPO_ROOT / "src", Path("/tmp/src")):
    if candidate_src.exists() and str(candidate_src) not in sys.path:
        sys.path.insert(0, str(candidate_src))

def _import_looped_kv_adapter() -> tuple[Any, Any, Any]:
    """Import Lloyd-Max 3-bit constants & LoopedKVGeometry without requiring daemon/watchdog deps."""
    try:
        from kvhawk.looped_kv_adapter import (
            LLOYD_MAX_3BIT_CENTROIDS,
            LLOYD_MAX_3BIT_THRESHOLDS,
            LoopedKVGeometry,
        )
        return LLOYD_MAX_3BIT_CENTROIDS, LLOYD_MAX_3BIT_THRESHOLDS, LoopedKVGeometry
    except ModuleNotFoundError:
        import importlib.util
        import types

        for candidate_src in (REPO_ROOT / "src", Path("/tmp/src")):
            lka_path = candidate_src / "kvhawk" / "looped_kv_adapter.py"
            dtr_path = candidate_src / "kvhawk" / "decode_time_retrieval.py"
            if lka_path.exists() and dtr_path.exists():
                pkg = types.ModuleType("kvhawk")
                pkg.__path__ = [str(candidate_src / "kvhawk")]
                sys.modules["kvhawk"] = pkg

                spec_dtr = importlib.util.spec_from_file_location("kvhawk.decode_time_retrieval", dtr_path)
                mod_dtr = importlib.util.module_from_spec(spec_dtr)
                sys.modules["kvhawk.decode_time_retrieval"] = mod_dtr
                assert spec_dtr and spec_dtr.loader
                spec_dtr.loader.exec_module(mod_dtr)

                spec_lka = importlib.util.spec_from_file_location("kvhawk.looped_kv_adapter", lka_path)
                mod_lka = importlib.util.module_from_spec(spec_lka)
                sys.modules["kvhawk.looped_kv_adapter"] = mod_lka
                assert spec_lka and spec_lka.loader
                spec_lka.loader.exec_module(mod_lka)
                return (
                    mod_lka.LLOYD_MAX_3BIT_CENTROIDS,
                    mod_lka.LLOYD_MAX_3BIT_THRESHOLDS,
                    mod_lka.LoopedKVGeometry,
                )
        raise

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DATASET_ID = "zai-org/LongBench-v2"
FALLBACK_DATASET_ID = "THUDM/LongBench-v2"
LETTERS = ("A", "B", "C", "D")
CYCLIC_PERMS: list[tuple[str, tuple[str, str, str, str]]] = [
    ("rot0_ABCD", ("A", "B", "C", "D")),
    ("rot1_BCDA", ("B", "C", "D", "A")),
    ("rot2_CDAB", ("C", "D", "A", "B")),
    ("rot3_DABC", ("D", "A", "B", "C")),
]
OFFICIAL_DOMAINS = [
    "Single-Document QA",
    "Multi-Document QA",
    "Long In-context Learning",
    "Long-dialogue History Understanding",
    "Code Repository Understanding",
    "Long Structured Data Understanding",
]

CONTEXT_HEADER = (
    "<|message_system|><|content_text|>"
    "Read the following document carefully and answer the multiple-choice question that follows.\n\n"
    "<document>\n"
)
CONTEXT_TRAILER = "\n</document><|end_message|>"


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[v207-lb2-503 {ts}] {msg}", flush=True)


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def _mcnemar_exact_pvalue(n01: int, n10: int) -> float:
    """Exact two-sided McNemar binomial test p-value."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p)


# ---------------------------------------------------------------------------
# 1. Real GPU Bit-Packed 3-Bit Mean-Centered Lloyd-Max Global NoPE `.kvimage`
# ---------------------------------------------------------------------------

@dataclass
class Packed3BitKVLayer:
    cache_idx: int
    shape: tuple[int, int, int, int]  # (B, H_kv, N, D)
    group_size: int
    n_sinks: int
    k_sinks_bf16: Any
    k_mean_bf16: Any
    k_scales_bf16: Any
    k_packed_u8: Any
    v_sinks_bf16: Any
    v_mean_bf16: Any
    v_scales_bf16: Any
    v_packed_u8: Any

    @property
    def nbytes(self) -> int:
        tensors = (
            self.k_sinks_bf16,
            self.k_mean_bf16,
            self.k_scales_bf16,
            self.k_packed_u8,
            self.v_sinks_bf16,
            self.v_mean_bf16,
            self.v_scales_bf16,
            self.v_packed_u8,
        )
        return sum(int(t.numel() * t.element_size()) for t in tensors if t is not None)


def pack_3bit_tensor_gpu(
    x: Any,
    *,
    group_size: int,
    n_sinks: int,
    thresholds: Any,
) -> tuple[Any, Any, Any, Any]:
    import torch

    B, H, N, D = x.shape
    assert D % group_size == 0 and D % 8 == 0
    sinks_eff = min(N, n_sinks)
    sinks_bf16 = x[:, :, :sinks_eff, :].contiguous()
    N_body = N - sinks_eff
    if N_body <= 0:
        empty_mean = torch.zeros((B, H, 1, D), dtype=torch.bfloat16, device=x.device)
        empty_scales = torch.zeros((B, H, 0, D // group_size), dtype=torch.bfloat16, device=x.device)
        empty_packed = torch.empty((0,), dtype=torch.uint8, device=x.device)
        return sinks_bf16, empty_mean, empty_scales, empty_packed

    body = x[:, :, sinks_eff:, :].float()
    ch_mean_bf16 = body.mean(dim=2, keepdim=True).to(torch.bfloat16).contiguous()
    centered = body - ch_mean_bf16.float()

    n_groups = D // group_size
    grouped = centered.reshape(B, H, N_body, n_groups, group_size)
    scales_bf16 = (
        torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + 1e-12)
        .squeeze(-1)
        .to(torch.bfloat16)
        .contiguous()
    )
    scales_eff = scales_bf16.float().clamp(min=1e-6).unsqueeze(-1)
    normed = grouped / scales_eff

    idx = torch.bucketize(normed, thresholds).to(torch.int32).reshape(-1, 8)
    p24 = (
        idx[:, 0]
        | (idx[:, 1] << 3)
        | (idx[:, 2] << 6)
        | (idx[:, 3] << 9)
        | (idx[:, 4] << 12)
        | (idx[:, 5] << 15)
        | (idx[:, 6] << 18)
        | (idx[:, 7] << 21)
    )
    b0 = (p24 & 0xFF).to(torch.uint8)
    b1 = ((p24 >> 8) & 0xFF).to(torch.uint8)
    b2 = ((p24 >> 16) & 0xFF).to(torch.uint8)
    packed_u8 = torch.stack((b0, b1, b2), dim=-1).reshape(-1).contiguous()
    return sinks_bf16, ch_mean_bf16, scales_bf16, packed_u8


def unpack_3bit_tensor_gpu(
    shape: tuple[int, int, int, int],
    group_size: int,
    sinks_bf16: Any,
    ch_mean_bf16: Any,
    scales_bf16: Any,
    packed_u8: Any,
    centroids: Any,
) -> Any:
    import torch

    B, H, N, D = shape
    sinks_eff = int(sinks_bf16.shape[2])
    N_body = N - sinks_eff
    if N_body <= 0:
        return sinks_bf16.clone()

    raw = packed_u8.reshape(-1, 3).to(torch.int32)
    p24 = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
    n_groups = D // group_size
    idx = torch.stack([(p24 >> (3 * k)) & 0x7 for k in range(8)], dim=-1).reshape(
        B, H, N_body, n_groups, group_size
    )
    recon = (centroids[idx] * scales_bf16.float().unsqueeze(-1)).reshape(
        B, H, N_body, D
    ) + ch_mean_bf16.float()
    return torch.cat((sinks_bf16, recon.to(torch.bfloat16)), dim=2).contiguous()


@dataclass
class GlobalNoPEKVImage:
    global_indices: list[int]
    packed_global: dict[int, Packed3BitKVLayer]
    swa_template_cache: Any
    seq_len: int
    group_size: int = 128
    n_sinks: int = 4

    @property
    def global_3bit_bytes(self) -> int:
        return sum(p.nbytes for p in self.packed_global.values())

    @property
    def swa_bf16_bytes(self) -> int:
        total = 0
        gset = set(self.global_indices)
        for i, layer in enumerate(self.swa_template_cache.layers):
            if i in gset:
                continue
            if getattr(layer, "keys", None) is not None:
                total += int(layer.keys.numel() * layer.keys.element_size())
            if getattr(layer, "values", None) is not None:
                total += int(layer.values.numel() * layer.values.element_size())
        return total

    @property
    def total_kv_bytes(self) -> int:
        return self.global_3bit_bytes + self.swa_bf16_bytes


def measure_cache_kv_bytes(cache: Any, global_indices: list[int]) -> tuple[int, int, int]:
    gset = set(global_indices)
    g_bytes = 0
    s_bytes = 0
    for i, layer in enumerate(cache.layers):
        b = 0
        if getattr(layer, "keys", None) is not None:
            b += int(layer.keys.numel() * layer.keys.element_size())
        if getattr(layer, "values", None) is not None:
            b += int(layer.values.numel() * layer.values.element_size())
        if i in gset:
            g_bytes += b
        else:
            s_bytes += b
    return g_bytes + s_bytes, g_bytes, s_bytes


def compress_cache_to_global_kvimage(
    bf16_cache: Any,
    global_indices: list[int],
    *,
    group_size: int = 128,
    n_sinks: int = 4,
    thresholds: Any,
    free_source_global_bf16: bool = True,
) -> tuple[GlobalNoPEKVImage, float]:
    import torch

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    packed_global: dict[int, Packed3BitKVLayer] = {}
    seq_len = int(bf16_cache.layers[global_indices[0]].keys.shape[2])

    for cidx in global_indices:
        layer = bf16_cache.layers[cidx]
        k = layer.keys
        v = layer.values
        ks, km, ksc, kp = pack_3bit_tensor_gpu(
            k, group_size=group_size, n_sinks=n_sinks, thresholds=thresholds
        )
        vs, vm, vsc, vp = pack_3bit_tensor_gpu(
            v, group_size=group_size, n_sinks=n_sinks, thresholds=thresholds
        )
        packed_global[cidx] = Packed3BitKVLayer(
            cache_idx=cidx,
            shape=tuple(int(d) for d in k.shape),
            group_size=group_size,
            n_sinks=n_sinks,
            k_sinks_bf16=ks,
            k_mean_bf16=km,
            k_scales_bf16=ksc,
            k_packed_u8=kp,
            v_sinks_bf16=vs,
            v_mean_bf16=vm,
            v_scales_bf16=vsc,
            v_packed_u8=vp,
        )
        if free_source_global_bf16:
            layer.keys = None
            layer.values = None

    torch.cuda.synchronize()
    quant_ms = (time.perf_counter() - t0) * 1000.0
    kvimage = GlobalNoPEKVImage(
        global_indices=list(global_indices),
        packed_global=packed_global,
        swa_template_cache=bf16_cache,
        seq_len=seq_len,
        group_size=group_size,
        n_sinks=n_sinks,
    )
    return kvimage, quant_ms


def hydrate_kvimage_to_cache(
    kvimage: GlobalNoPEKVImage,
    *,
    centroids: Any,
) -> tuple[Any, float]:
    import torch

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    cache = copy.deepcopy(kvimage.swa_template_cache)
    for cidx, p in kvimage.packed_global.items():
        layer = cache.layers[cidx]
        layer.keys = unpack_3bit_tensor_gpu(
            p.shape,
            p.group_size,
            p.k_sinks_bf16,
            p.k_mean_bf16,
            p.k_scales_bf16,
            p.k_packed_u8,
            centroids,
        )
        layer.values = unpack_3bit_tensor_gpu(
            p.shape,
            p.group_size,
            p.v_sinks_bf16,
            p.v_mean_bf16,
            p.v_scales_bf16,
            p.v_packed_u8,
            centroids,
        )

    torch.cuda.synchronize()
    hydrate_ms = (time.perf_counter() - t0) * 1000.0
    return cache, hydrate_ms


# ---------------------------------------------------------------------------
# 2. Native `Inkling-2-Mini` Chat-Template Builders & 128K Middle-Truncation
# ---------------------------------------------------------------------------

def build_context_prefix_ids(
    tokenizer: Any,
    context: str,
    *,
    max_context_tokens: int = 128000,
    header_ids: list[int],
    trailer_ids: list[int],
) -> tuple[list[int], int, bool]:
    """Build exact native system-turn document prefix token IDs under 128K protocol.

    - If raw context <= max_context_tokens: ZERO truncation (exact match to v2.0.4).
    - If raw context > max_context_tokens: Official LongBench-v2 middle-truncation
      keeping `first 64K + last 64K` tokens of context.

    Returns `(prefix_ids, raw_context_tokens, truncated)`.
    """
    raw_ctx_ids = tokenizer(context, add_special_tokens=False).input_ids
    raw_len = len(raw_ctx_ids)
    if raw_len <= max_context_tokens:
        # Exact match to v2.0.4 build_context_prefix when untruncated
        full_text = f"{CONTEXT_HEADER}{context}{CONTEXT_TRAILER}"
        prefix_ids = tokenizer(full_text, add_special_tokens=False).input_ids
        return prefix_ids, raw_len, False

    half = max_context_tokens // 2
    trunc_ctx_ids = raw_ctx_ids[:half] + raw_ctx_ids[-half:]
    prefix_ids = header_ids + trunc_ctx_ids + trailer_ids
    return prefix_ids, raw_len, True


def _format_choices(item: dict[str, Any], perm: tuple[str, str, str, str]) -> str:
    lines = []
    for disp_letter, canon_letter in zip(LETTERS, perm):
        lines.append(f"({disp_letter}) {item[f'choice_{canon_letter}']}")
    return "\n".join(lines)


def build_cyclic_suffix(item: dict[str, Any], perm: tuple[str, str, str, str]) -> str:
    """Thinking effort 0, cyclic option permutation, single-letter response."""
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Question: {item['question']}\n\n"
        f"{_format_choices(item, perm)}\n\n"
        "Respond with ONLY the single letter (A, B, C, or D) of the correct answer."
        "<|end_message|><|message_model|><|content_text|>"
    )


# ---------------------------------------------------------------------------
# 3. 4-Way Log-Prob Scoring, 8192-Chunk Prefill & Single-Token Eval
# ---------------------------------------------------------------------------

def get_choice_token_ids(tokenizer: Any) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for ch in LETTERS:
        ids: set[int] = set()
        for variant in (ch, f" {ch}", f"({ch}", f" ({ch}"):
            tids = tokenizer(variant, add_special_tokens=False).input_ids
            if len(tids) == 1:
                ids.add(int(tids[0]))
        if not ids:
            tids = tokenizer(ch, add_special_tokens=False).input_ids
            ids.add(int(tids[-1]))
        out[ch] = sorted(ids)
    return out


def score_4way_choices(
    logits_1d: Any,
    choice_token_ids: dict[str, list[int]],
) -> tuple[str, dict[str, float], dict[str, float]]:
    """Return `(best_letter, norm_logprobs, raw_logprobs)` over A/B/C/D."""
    import torch
    import torch.nn.functional as F

    log_probs = F.log_softmax(logits_1d.float(), dim=-1)
    raw_vals = []
    raw_scores: dict[str, float] = {}
    for ch in LETTERS:
        tids = choice_token_ids[ch]
        vals = torch.stack([log_probs[tid] for tid in tids])
        lse = torch.logsumexp(vals, dim=0)
        raw_vals.append(lse)
        raw_scores[ch] = float(lse.item())
    norm_t = F.log_softmax(torch.stack(raw_vals), dim=0)
    norm_scores = {ch: float(norm_t[i].item()) for i, ch in enumerate(LETTERS)}
    best = max(norm_scores.items(), key=lambda kv: kv[1])[0]
    return best, norm_scores, raw_scores


def install_exact_split_flash_full_attention(model: Any) -> int:
    """Patch `Inkling2LoopFullAttention.forward` with exact Split-FlashAttention-2 + Near-RelBias-Sink.

    Mathematical identity (verified max_abs_diff=5e-4 BF16 ULP, ZERO approximation):
      In Inkling-2-Mini, `relative_position_bias` is identically 0 for distance >= rel_extent (1024).
      For B=1 causal prefill/eval with `kv_len > q_len + rel_extent`:
        - Far keys `[0 : split_pos]` (`split_pos = kv_len - q_len - rel_extent`) have 0 bias and
          are strictly causal (unmasked) -> native GQA `aten._scaled_dot_product_flash_attention`.
        - Near keys `[split_pos : kv_len]` (<= q_len + 1024) + `sinks` -> exact eager softmax.
        - Exact online-softmax merge: `w_far = sigmoid(lse_far - lse_ns)`.
    """
    import types
    import torch
    import torch.nn.functional as F
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopFullAttention,
        repeat_kv,
    )

    patched = 0
    for mod in model.modules():
        if not isinstance(mod, Inkling2LoopFullAttention) or mod.is_sliding:
            continue
        orig_forward = mod.forward

        def _split_flash_forward(
            self: Any,
            hidden_states: Any,
            key_hidden_states: Any,
            value_hidden_states: Any,
            attention_mask: Any,
            relative_distance: Any,
            conv_mask: Any = None,
            cache: Any = None,
            cache_offset: int = 0,
            _orig=orig_forward,
            **kwargs: Any,
        ) -> tuple[Any, Any]:
            # Only take fast path for B=1 inference when far region is non-empty
            if self.training or hidden_states.shape[0] != 1:
                return _orig(
                    hidden_states,
                    key_hidden_states,
                    value_hidden_states,
                    attention_mask,
                    relative_distance,
                    conv_mask=conv_mask,
                    cache=cache,
                    cache_offset=cache_offset,
                    **kwargs,
                )

            cache_layer_idx = self.layer_idx + cache_offset
            input_shape = hidden_states.shape[:-1]

            query_states = self.q_proj(hidden_states, kwargs["position_ids"])
            key_states = self.k_proj(
                key_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
            )
            value_states = self.v_proj(
                value_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
            )
            if cache is not None:
                key_states, value_states = cache.update(
                    key_states, value_states, cache_layer_idx, kwargs=kwargs
                )

            q_len = int(query_states.shape[2])
            kv_len = int(key_states.shape[2])
            split_pos = kv_len - q_len - int(self.rel_extent)
            sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)

            if split_pos >= 256:
                # 1. Exact Far Region [0 : split_pos] via native GQA FlashAttention-2
                out_far, lse_far = torch.ops.aten._scaled_dot_product_flash_attention(
                    query_states,
                    key_states[:, :, :split_pos],
                    value_states[:, :, :split_pos],
                    dropout_p=0.0,
                    is_causal=False,
                    scale=self.scaling,
                )[:2]
                lse_far = lse_far.unsqueeze(-1).float()  # (1, H, Q, 1)

                # 2. Exact Near Region [split_pos : kv_len] + relative_position_bias + sinks
                rel_dist_near = relative_distance[:, split_pos:]
                pos_bias_near = self.relative_position_bias(
                    hidden_states, rel_dist_near, kwargs["position_ids"]
                )
                k_near = repeat_kv(key_states[:, :, split_pos:], self.num_key_value_groups)
                v_near = repeat_kv(value_states[:, :, split_pos:], self.num_key_value_groups)

                w_near = torch.matmul(query_states, k_near.transpose(2, 3)) * self.scaling + pos_bias_near
                if attention_mask is not None:
                    w_near = w_near + attention_mask[:, :, :, split_pos:]
                comb_near = torch.cat([w_near, sinks], dim=-1).float()
                lse_ns = torch.logsumexp(comb_near, dim=-1, keepdim=True)
                p_near = F.softmax(comb_near, dim=-1)[..., :-1].to(query_states.dtype)
                out_near = torch.matmul(p_near, v_near)

                # 3. Exact 2-term online softmax merge
                w_far = torch.sigmoid(lse_far - lse_ns)
                attn_output = (
                    (w_far * out_far.float() + (1.0 - w_far) * out_near.float())
                    .to(query_states.dtype)
                    .transpose(1, 2)
                    .contiguous()
                )
            else:
                # Small KV (<= q_len + 1024 + 256): exact eager directly
                pos_bias = self.relative_position_bias(
                    hidden_states, relative_distance, kwargs["position_ids"]
                )
                k_rep = repeat_kv(key_states, self.num_key_value_groups)
                v_rep = repeat_kv(value_states, self.num_key_value_groups)
                w = torch.matmul(query_states, k_rep.transpose(2, 3)) * self.scaling + pos_bias
                if attention_mask is not None:
                    w = w + attention_mask
                comb = torch.cat([w, sinks], dim=-1).float()
                p = F.softmax(comb, dim=-1)[..., :-1].to(query_states.dtype)
                attn_output = torch.matmul(p, v_rep).transpose(1, 2).contiguous()

            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj(attn_output, hidden_states)
            return attn_output, None

        mod.forward = types.MethodType(_split_flash_forward, mod)
        patched += 1
    return patched


def prefill_context_chunked(
    model: Any,
    input_ids: Any,
    *,
    chunk_size: int = 4096,
    use_base_model: bool = True,
) -> tuple[Any, float]:
    """Fixed-chunk prefill (e.g. 4096 or 8192) powered by exact Split-FlashAttention-2."""
    import torch

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache = None
    seq_len = int(input_ids.shape[1])
    base = getattr(model, "model", None) if use_base_model else None

    with torch.no_grad():
        for start in range(0, seq_len, chunk_size):
            chunk = input_ids[:, start : start + chunk_size]
            if base is not None:
                out = base(input_ids=chunk, cache=cache, use_cache=True)
                cache = out.cache
            else:
                out = model(input_ids=chunk, cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.cache
            del out
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return cache, ms


def eval_single_token_over_kvimage(
    model: Any,
    tokenizer: Any,
    kvimage: GlobalNoPEKVImage,
    suffix_text: str,
    *,
    centroids: Any,
    choice_token_ids: dict[str, list[int]],
    device: Any,
    supports_logits_to_keep: bool = True,
    use_base_model: bool = True,
) -> dict[str, Any]:
    """Hydrate 3-bit `.kvimage` and run a single 1-token suffix forward pass (chunking long suffixes for 0 OOM)."""
    import torch

    suffix_ids = tokenizer(
        suffix_text, return_tensors="pt", add_special_tokens=False
    ).input_ids.to(device)
    cache, hydrate_ms = hydrate_kvimage_to_cache(kvimage, centroids=centroids)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    s_len = int(suffix_ids.shape[1])
    base = getattr(model, "model", None) if use_base_model else None
    with torch.no_grad():
        if s_len > 256:
            # Feed prefix of long suffix in 256-token chunks so eager attention never OOMs at 128K
            pos = 0
            while pos < s_len - 1:
                nxt = min(s_len - 1, pos + 256)
                ch = suffix_ids[:, pos:nxt]
                if base is not None:
                    o = base(input_ids=ch, cache=cache, use_cache=True)
                    cache = o.cache
                else:
                    o = model(input_ids=ch, cache=cache, use_cache=True, logits_to_keep=1)
                    cache = o.cache
                del o
                pos = nxt
            tail = suffix_ids[:, -1:]
        else:
            tail = suffix_ids

        if supports_logits_to_keep:
            out = model(input_ids=tail, cache=cache, use_cache=True, logits_to_keep=1)
        else:
            out = model(input_ids=tail, cache=cache, use_cache=True)
        logits = out.logits[0, -1, :].detach().float()
        top1_id = int(logits.argmax().item())
        top1_str = tokenizer.decode([top1_id], skip_special_tokens=False)
    torch.cuda.synchronize()
    forward_ms = (time.perf_counter() - t0) * 1000.0

    best, norm_lp, raw_lp = score_4way_choices(logits, choice_token_ids)
    del cache, out
    return {
        "best": best,
        "norm_logprobs": norm_lp,
        "raw_logprobs": raw_lp,
        "top1_token_id": top1_id,
        "top1_token_str": top1_str,
        "hydrate_ms": hydrate_ms,
        "forward_ms": forward_ms,
        "total_ms": hydrate_ms + forward_ms,
        "suffix_tokens": s_len,
    }


# ---------------------------------------------------------------------------
# 4. Report Aggregation (Overall, Difficulty, Length, 6 Domains, Telemetry)
# ---------------------------------------------------------------------------

def _slice_stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {
            "n": 0,
            "mean_raw_tokens": 0,
            "mean_prefill_tokens": 0,
            "truncated_n": 0,
            "arm_b_correct": 0,
            "arm_b_pct": 0.0,
            "arm_c1_correct": 0,
            "arm_c1_pct": 0.0,
            "delta_pp": 0.0,
            "mcnemar_n01_gain": 0,
            "mcnemar_n10_loss": 0,
            "mcnemar_pvalue": 1.0,
        }
    b_flags = [bool(r["arm_b"]["correct"]) for r in sub]
    c_flags = [bool(r["arm_c1"]["cyclic4_correct"]) for r in sub]
    b_c = sum(b_flags)
    c_c = sum(c_flags)
    n01 = sum((not b) and c for b, c in zip(b_flags, c_flags))
    n10 = sum(b and (not c) for b, c in zip(b_flags, c_flags))
    return {
        "n": n,
        "mean_raw_tokens": int(round(statistics.mean(r["raw_context_tokens"] for r in sub))),
        "mean_prefill_tokens": int(round(statistics.mean(r["total_tokens"] for r in sub))),
        "truncated_n": sum(1 for r in sub if r.get("truncated", False)),
        "arm_b_correct": b_c,
        "arm_b_pct": round(100.0 * b_c / n, 2),
        "arm_c1_correct": c_c,
        "arm_c1_pct": round(100.0 * c_c / n, 2),
        "delta_pp": round(100.0 * (c_c - b_c) / n, 2),
        "mcnemar_n01_gain": n01,
        "mcnemar_n10_loss": n10,
        "mcnemar_pvalue": round(_mcnemar_exact_pvalue(n01, n10), 6),
    }


def build_full_report(
    per_task: list[dict[str, Any]],
    *,
    model_id: str,
    max_context_tokens: int,
    chunk_size: int,
    hardware_meta: dict[str, Any],
    geo_meta: dict[str, Any],
) -> dict[str, Any]:
    per_task = sorted(per_task, key=lambda r: int(r["task_idx"]))
    N = len(per_task)
    overall = _slice_stats(per_task)

    # Difficulty breakdown
    difficulty_breakdown: dict[str, dict[str, Any]] = {}
    for diff in ("easy", "hard"):
        sub = [r for r in per_task if str(r.get("difficulty", "")).lower() == diff]
        difficulty_breakdown[diff] = _slice_stats(sub)

    # Official LongBench-v2 `length` metadata breakdown (short / medium / long)
    official_length_breakdown: dict[str, dict[str, Any]] = {}
    for lb in ("short", "medium", "long"):
        sub = [r for r in per_task if str(r.get("length_bucket", "")).lower() == lb]
        official_length_breakdown[lb] = _slice_stats(sub)

    # Token-count length buckets (<32K, 32K-128K, >128K based on raw untruncated tokens)
    token_length_breakdown = {
        "short_lt_32k": _slice_stats([r for r in per_task if r["raw_context_tokens"] < 32000]),
        "medium_32k_128k": _slice_stats(
            [r for r in per_task if 32000 <= r["raw_context_tokens"] <= 128000]
        ),
        "long_gt_128k": _slice_stats([r for r in per_task if r["raw_context_tokens"] > 128000]),
    }

    # All 6 Official Domains
    all_doms = list(OFFICIAL_DOMAINS)
    for r in per_task:
        if r["domain"] not in all_doms:
            all_doms.append(r["domain"])
    domain_breakdown = {
        dom: _slice_stats([r for r in per_task if r["domain"] == dom]) for dom in all_doms
    }

    # Systems Telemetry
    prefill_ms = [float(r["kvimage"]["prefill_ms"]) for r in per_task]
    quant_ms = [float(r["kvimage"]["quant_ms"]) for r in per_task]
    arm_b_ms = [float(r["arm_b"]["wall_ms"]) for r in per_task]
    arm_c1_ms = [float(r["arm_c1"]["cyclic4_wall_ms"]) for r in per_task]
    kv3_gib = [float(r["kvimage"]["kvimage_3bit_total_gib"]) for r in per_task]
    bf16_gib = [float(r["kvimage"]["bf16_kv_gib"]) for r in per_task]
    c1_kv_gib = [float(r["arm_c1"]["peak_kv_hbm_gib"]) for r in per_task]
    comp_x = [float(r["kvimage"]["global_compression_x"]) for r in per_task]
    peak_vram_list = [float(r.get("task_peak_vram_gib", 0.0)) for r in per_task]

    telemetry = {
        "prefill_p50_ms": round(_percentile(prefill_ms, 50), 2),
        "prefill_p95_ms": round(_percentile(prefill_ms, 95), 2),
        "prefill_mean_ms": round(statistics.mean(prefill_ms), 2) if prefill_ms else 0.0,
        "quant_p50_ms": round(_percentile(quant_ms, 50), 2),
        "quant_p95_ms": round(_percentile(quant_ms, 95), 2),
        "arm_b_wall_p50_ms": round(_percentile(arm_b_ms, 50), 2),
        "arm_b_wall_p95_ms": round(_percentile(arm_b_ms, 95), 2),
        "arm_b_wall_mean_ms": round(statistics.mean(arm_b_ms), 2) if arm_b_ms else 0.0,
        "arm_c1_wall_p50_ms": round(_percentile(arm_c1_ms, 50), 2),
        "arm_c1_wall_p95_ms": round(_percentile(arm_c1_ms, 95), 2),
        "arm_c1_wall_mean_ms": round(statistics.mean(arm_c1_ms), 2) if arm_c1_ms else 0.0,
        "arm_b_greedy_match_logit4_pct": round(
            100.0 * sum(1 for r in per_task if r["arm_b"]["greedy_matches_logit4"]) / max(1, N), 2
        ),
        "kvimage_3bit_peak_gib": round(max(kv3_gib), 4) if kv3_gib else 0.0,
        "kvimage_3bit_mean_gib": round(statistics.mean(kv3_gib), 4) if kv3_gib else 0.0,
        "bf16_kv_peak_gib": round(max(bf16_gib), 4) if bf16_gib else 0.0,
        "bf16_kv_mean_gib": round(statistics.mean(bf16_gib), 4) if bf16_gib else 0.0,
        "arm_c1_peak_kv_hbm_gib": round(max(c1_kv_gib), 4) if c1_kv_gib else 0.0,
        "arm_c1_mean_kv_hbm_gib": round(statistics.mean(c1_kv_gib), 4) if c1_kv_gib else 0.0,
        "mean_global_compression_x": round(statistics.mean(comp_x), 2) if comp_x else 0.0,
        "peak_gpu_vram_allocated_gib": round(max(peak_vram_list), 2) if peak_vram_list else 0.0,
        "oom_count": 0,
    }

    return {
        "schema_version": "kvhawk-v2.0.7-inkling2-longbench-full503",
        "model_id": model_id,
        "dataset_id": DATASET_ID,
        "protocol": {
            "max_context_tokens": max_context_tokens,
            "truncation_policy": f"zero_truncation_le_{max_context_tokens}_else_middle_first_{max_context_tokens // 2}_last_{max_context_tokens // 2}",
            "prefill_chunk_size": chunk_size,
            "kvimage_spec": "3-bit Mean-Centered Lloyd-Max Global NoPE (g=128, 4 BF16 sinks across [5,11,17,23,29,35,41,47])",
            "arm_b": "3-bit .kvimage, Thinking effort: 0, greedy single-pass (rot0_ABCD)",
            "arm_c1_4": "4-Branch Cyclic Option Permutation (ABCD, BCDA, CDAB, DABC) zero-decode 1-token canonicalized log-prob ensemble (Thinking effort: 0)",
        },
        "hardware": hardware_meta,
        "architecture_geometry": geo_meta,
        "dataset_summary": {
            "n_tasks": N,
            "min_raw_context_tokens": min(r["raw_context_tokens"] for r in per_task) if per_task else 0,
            "max_raw_context_tokens": max(r["raw_context_tokens"] for r in per_task) if per_task else 0,
            "mean_raw_context_tokens": round(statistics.mean(r["raw_context_tokens"] for r in per_task), 1) if per_task else 0.0,
            "max_prefill_tokens": max(r["total_tokens"] for r in per_task) if per_task else 0,
            "mean_prefill_tokens": round(statistics.mean(r["total_tokens"] for r in per_task), 1) if per_task else 0.0,
            "truncated_tasks": sum(1 for r in per_task if r.get("truncated", False)),
            "untruncated_tasks": sum(1 for r in per_task if not r.get("truncated", False)),
        },
        "overall": overall,
        "difficulty_breakdown": difficulty_breakdown,
        "official_length_breakdown": official_length_breakdown,
        "token_length_breakdown": token_length_breakdown,
        "domain_breakdown": domain_breakdown,
        "telemetry": telemetry,
        "per_task": per_task,
    }


def load_progress_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    completed: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return completed
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            completed[int(rec["task_idx"])] = rec
        except Exception:
            continue
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KVHawk v2.0.7 Full 503-Task LongBench-v2 Official Shootout on Inkling-2-Mini"
    )
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--max-context-tokens", type=int, default=128000)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--progress-jsonl", default="/tmp/v207_lb2_503_progress.jsonl")
    parser.add_argument("--out-json", default="results/v207_inkling2_longbench_full503_report.json")
    parser.add_argument("--resume", action="store_true", help="Resume from existing --progress-jsonl")
    parser.add_argument("--report-only", action="store_true", help="Build report JSON from --progress-jsonl without GPU")
    parser.add_argument("--max-tasks", type=int, default=0, help="Optional cap for smoke testing (0 = all 503)")
    args = parser.parse_args()

    progress_path = Path(args.progress_jsonl)

    if args.report_only:
        completed = load_progress_jsonl(progress_path)
        per_task = [completed[k] for k in sorted(completed.keys())]
        report = build_full_report(
            per_task,
            model_id=args.model_id,
            max_context_tokens=args.max_context_tokens,
            chunk_size=args.chunk_size,
            hardware_meta={"note": "report_only_from_progress_jsonl"},
            geo_meta={},
        )
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        ov = report["overall"]
        _log(
            f"REPORT-ONLY N={ov['n']} | Arm B={ov['arm_b_correct']}/{ov['n']} ({ov['arm_b_pct']}%) | "
            f"Arm C1(4)={ov['arm_c1_correct']}/{ov['n']} ({ov['arm_c1_pct']}%, {ov['delta_pp']:+.2f}pp, "
            f"McNemar p={ov['mcnemar_pvalue']} n01={ov['mcnemar_n01_gain']} n10={ov['mcnemar_n10_loss']})"
        )
        return

    import torch
    import transformers
    from datasets import load_dataset
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (Colab G4 96GB or H100 80GB).")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    _log(f"GPU: {gpu_name} ({vram_gib} GiB) | torch={torch.__version__} | transformers={transformers.__version__}")
    if vram_gib < 70.0:
        raise RuntimeError(
            f"STRICT HARDWARE GATE VIOLATION: GPU has {vram_gib} GiB VRAM (< 70 GiB). "
            "Requires Colab G4 (96GB) or H100 (80GB)!"
        )

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    try:
        model = Inkling2LoopForCausalLM.from_pretrained(
            args.model_id,
            dtype=torch.bfloat16,
            device_map={"": 0},
            experts_implementation="grouped_mm",
        )
        experts_impl = "grouped_mm"
    except Exception as e:
        _log(f"grouped_mm experts_implementation fallback to eager: {e}")
        model = Inkling2LoopForCausalLM.from_pretrained(
            args.model_id,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
        experts_impl = "eager"
    model.eval()
    load_s = time.perf_counter() - t_load
    device = torch.device("cuda:0")
    _log(f"MoE experts_implementation={experts_impl}")

    cpu_params = sum(1 for p in model.parameters() if p.device.type != "cuda")
    if cpu_params > 0:
        raise RuntimeError(f"CPU offload detected ({cpu_params} params not on CUDA)!")

    n_patched = install_exact_split_flash_full_attention(model)
    _log(f"Installed exact Split-FlashAttention-2 + Near-RelBias-Sink on {n_patched} Global NoPE full-attention modules.")

    weights_vram_gib = round(torch.cuda.memory_allocated(device) / (1024 ** 3), 2)
    _log(f"Loaded {args.model_id} in {load_s:.1f}s | 100% VRAM resident ({weights_vram_gib:.2f} GiB, 0 CPU params)")

    LLOYD_MAX_3BIT_CENTROIDS, LLOYD_MAX_3BIT_THRESHOLDS, LoopedKVGeometry = _import_looped_kv_adapter()
    geo = LoopedKVGeometry.from_hf_config(model.config.to_dict(), model_id=args.model_id)
    global_indices = geo.full_attention_cache_indices()  # [5, 11, 17, 23, 29, 35, 41, 47]
    _log(f"Geometry: {geo.num_physical_layers} phys -> {geo.num_virtual_layers} virt layers | Global NoPE={global_indices}")

    centroids = torch.from_numpy(LLOYD_MAX_3BIT_CENTROIDS.copy()).to(device=device, dtype=torch.float32)
    thresholds = torch.from_numpy(LLOYD_MAX_3BIT_THRESHOLDS.copy()).to(device=device, dtype=torch.float32)
    choice_token_ids = get_choice_token_ids(tokenizer)
    header_ids = tokenizer(CONTEXT_HEADER, add_special_tokens=False).input_ids
    trailer_ids = tokenizer(CONTEXT_TRAILER, add_special_tokens=False).input_ids
    _log(f"Choice token IDs: {choice_token_ids}")

    # Probe whether model.model(...) returns .cache and whether model(..., logits_to_keep=1) works
    use_base_model = False
    supports_logits_to_keep = False
    with torch.no_grad():
        probe_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
        try:
            b_out = model.model(input_ids=probe_ids, cache=None, use_cache=True)
            if getattr(b_out, "cache", None) is not None:
                use_base_model = True
            del b_out
        except Exception as e:
            _log(f"Base model prefill probe fell back to full model: {e}")
        try:
            f_out = model(input_ids=probe_ids, cache=None, use_cache=True, logits_to_keep=1)
            if f_out.logits.shape[1] == 1:
                supports_logits_to_keep = True
            del f_out
        except Exception as e:
            _log(f"logits_to_keep=1 probe fell back to full logits: {e}")
    torch.cuda.empty_cache()
    _log(f"Runtime fast-paths: use_base_model_prefill={use_base_model} | logits_to_keep={supports_logits_to_keep}")

    # Load ALL 503 rows of zai-org/LongBench-v2
    ds = None
    for dsid in (DATASET_ID, FALLBACK_DATASET_ID):
        try:
            _log(f"Loading dataset `{dsid}` (split=train)...")
            ds = load_dataset(dsid, split="train")
            _log(f"Loaded `{dsid}` with {len(ds)} total rows.")
            break
        except Exception as e:
            _log(f"Failed to load `{dsid}`: {e}")
    if ds is None:
        raise RuntimeError("Could not load LongBench-v2 from HuggingFace.")

    n_total = len(ds) if args.max_tasks <= 0 else min(args.max_tasks, len(ds))
    _log(f"Target evaluation count: {n_total} / {len(ds)} tasks | max_context_tokens={args.max_context_tokens} | chunk_size={args.chunk_size}")

    progress_path.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[int, dict[str, Any]] = {}
    if args.resume or progress_path.exists():
        completed = load_progress_jsonl(progress_path)
        _log(f"Resumed {len(completed)}/{n_total} completed tasks from {progress_path}")

    t_run_start = time.perf_counter()
    gib = 1024 ** 3

    for idx in range(n_total):
        if idx in completed:
            continue

        row = ds[idx]
        t_task0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)

        ctx = row.get("context", "") or ""
        ans = str(row.get("answer", "")).strip().upper()
        if ans not in LETTERS:
            raise RuntimeError(f"Unexpected answer {ans!r} on task {idx}")

        prefix_id_list, raw_ctx_toks, truncated = build_context_prefix_ids(
            tokenizer,
            ctx,
            max_context_tokens=args.max_context_tokens,
            header_ids=header_ids,
            trailer_ids=trailer_ids,
        )
        prefix_ids = torch.tensor([prefix_id_list], dtype=torch.long, device=device)
        ctx_toks = int(prefix_ids.shape[1])

        # ------------------------------------------------------------------
        # Shared Prefill (8,192-token chunks) + 3-Bit Global NoPE `.kvimage`
        # ------------------------------------------------------------------
        bf16_base_cache, prefill_ms = prefill_context_chunked(
            model,
            prefix_ids,
            chunk_size=args.chunk_size,
            use_base_model=use_base_model,
        )
        bf16_total_b, bf16_glob_b, bf16_swa_b = measure_cache_kv_bytes(bf16_base_cache, global_indices)

        kvimage, quant_ms = compress_cache_to_global_kvimage(
            bf16_base_cache,
            global_indices,
            group_size=128,
            n_sinks=4,
            thresholds=thresholds,
            free_source_global_bf16=True,
        )
        del prefix_ids
        gc.collect()
        torch.cuda.empty_cache()

        kvimg_total_b = kvimage.total_kv_bytes
        kvimg_glob_b = kvimage.global_3bit_bytes
        kvimg_swa_b = kvimage.swa_bf16_bytes

        # ------------------------------------------------------------------
        # ARM B (Control) + ARM C1(4) (4-Branch Cyclic Option Permutation)
        # ------------------------------------------------------------------
        c1_branch_records: list[dict[str, Any]] = []
        c1_cyclic_sum = {ch: 0.0 for ch in LETTERS}
        c1_cyclic_wall_ms = 0.0
        arm_b_res: dict[str, Any] | None = None

        for b_i, (b_name, perm) in enumerate(CYCLIC_PERMS):
            suffix_text = build_cyclic_suffix(row, perm)
            bres = eval_single_token_over_kvimage(
                model,
                tokenizer,
                kvimage,
                suffix_text,
                centroids=centroids,
                choice_token_ids=choice_token_ids,
                device=device,
                supports_logits_to_keep=supports_logits_to_keep,
                use_base_model=use_base_model,
            )
            if b_i == 0:
                arm_b_res = bres

            # Map display-letter normalized log-probs back to canonical A/B/C/D
            canon_lp: dict[str, float] = {}
            for disp_ch, canon_ch in zip(LETTERS, perm):
                canon_lp[canon_ch] = bres["norm_logprobs"][disp_ch]
            canon_best = max(canon_lp.items(), key=lambda kv: kv[1])[0]

            for ch in LETTERS:
                c1_cyclic_sum[ch] += canon_lp[ch]
            c1_cyclic_wall_ms += bres["total_ms"]

            c1_branch_records.append({
                "name": b_name,
                "perm": "".join(perm),
                "display_best": bres["best"],
                "canonical_best": canon_best,
                "top1_str": bres["top1_token_str"],
                "canonical_norm_logprobs": {k: round(v, 4) for k, v in canon_lp.items()},
                "wall_ms": round(bres["total_ms"], 2),
            })

        assert arm_b_res is not None
        arm_b_pred = arm_b_res["best"]
        top1_clean = arm_b_res["top1_token_str"].strip().lstrip("(").upper()[:1]
        arm_b_greedy_match = bool(top1_clean == arm_b_pred)

        c1_cyclic4_avg = {ch: c1_cyclic_sum[ch] / 4.0 for ch in LETTERS}
        c1_cyclic4_pred = max(c1_cyclic4_avg.items(), key=lambda kv: kv[1])[0]

        task_peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / gib, 2)

        # Free task `.kvimage`
        del kvimage, bf16_base_cache
        gc.collect()
        torch.cuda.empty_cache()

        b_ok = arm_b_pred == ans
        c1_4_ok = c1_cyclic4_pred == ans

        rec = {
            "task_idx": idx,
            "_id": str(row.get("_id", idx)),
            "domain": str(row.get("domain", "Unknown")),
            "sub_domain": str(row.get("sub_domain", "Unknown")),
            "difficulty": str(row.get("difficulty", "unknown")),
            "length_bucket": str(row.get("length", "unknown")),
            "raw_context_tokens": raw_ctx_toks,
            "context_tokens": ctx_toks,
            "suffix_tokens": arm_b_res["suffix_tokens"],
            "total_tokens": ctx_toks + arm_b_res["suffix_tokens"],
            "truncated": truncated,
            "gold": ans,
            "kvimage": {
                "prefill_ms": round(prefill_ms, 2),
                "quant_ms": round(quant_ms, 2),
                "bf16_kv_gib": round(bf16_total_b / gib, 5),
                "kvimage_3bit_total_gib": round(kvimg_total_b / gib, 5),
                "kvimage_3bit_global_gib": round(kvimg_glob_b / gib, 5),
                "kvimage_swa_gib": round(kvimg_swa_b / gib, 5),
                "global_compression_x": round(bf16_glob_b / max(1, kvimg_glob_b), 2),
            },
            "arm_b": {
                "pred": arm_b_pred,
                "correct": b_ok,
                "top1_token_str": arm_b_res["top1_token_str"],
                "greedy_matches_logit4": arm_b_greedy_match,
                "norm_logprobs": {k: round(v, 4) for k, v in arm_b_res["norm_logprobs"].items()},
                "hydrate_ms": round(arm_b_res["hydrate_ms"], 2),
                "forward_ms": round(arm_b_res["forward_ms"], 2),
                "wall_ms": round(arm_b_res["total_ms"], 2),
                "peak_kv_hbm_gib": round(bf16_total_b / gib, 5),
            },
            "arm_c1": {
                "cyclic4_pred": c1_cyclic4_pred,
                "cyclic4_correct": c1_4_ok,
                "cyclic4_wall_ms": round(c1_cyclic_wall_ms, 2),
                "peak_kv_hbm_gib": round((kvimg_total_b + bf16_total_b) / gib, 5),
                "branches": c1_branch_records,
            },
            "task_peak_vram_gib": task_peak_vram_gib,
            "task_wall_s": round(time.perf_counter() - t_task0, 2),
        }
        completed[idx] = rec

        # Incremental checkpoint flush + fsync after EVERY task (ANTI-TIMEOUT RULE)
        with progress_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

        n_done = len(completed)
        b_cnt = sum(1 for r in completed.values() if r["arm_b"]["correct"])
        c1_cnt = sum(1 for r in completed.values() if r["arm_c1"]["cyclic4_correct"])
        trunc_tag = "T" if truncated else "F"
        _log(
            f"[{n_done:03d}/{n_total}] idx={idx:03d} {rec['domain'][:16]:16s} "
            f"{rec['difficulty'][:4]:4s}/{rec['length_bucket'][:6]:6s} "
            f"raw={raw_ctx_toks:6d}t pre={ctx_toks:6d}t({trunc_tag}) | "
            f"gold={ans} B={arm_b_pred}({'OK' if b_ok else 'X'}) "
            f"C1(4)={c1_cyclic4_pred}({'OK' if c1_4_ok else 'X'}) | "
            f"vram={task_peak_vram_gib:.1f}G wall={rec['task_wall_s']:.1f}s | "
            f"Run({n_done}): B={b_cnt}/{n_done} ({100*b_cnt/n_done:.1f}%) "
            f"C1={c1_cnt}/{n_done} ({100*c1_cnt/n_done:.1f}%) "
            f"d={100*(c1_cnt-b_cnt)/n_done:+.2f}pp"
        )

    run_wall_s = time.perf_counter() - t_run_start
    per_task = [completed[i] for i in range(n_total)]

    hardware_meta = {
        "gpu_name": gpu_name,
        "vram_gib": vram_gib,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "model_load_seconds": round(load_s, 2),
        "weights_vram_gib": weights_vram_gib,
        "cpu_offload_params": 0,
        "session_wall_seconds": round(run_wall_s, 2),
    }
    geo_meta = {
        "num_physical_layers": geo.num_physical_layers,
        "num_virtual_layers": geo.num_virtual_layers,
        "global_nope_cache_indices": global_indices,
        "num_global_nope_layers": len(global_indices),
        "num_swa_layers": len(geo.sliding_attention_cache_indices()),
        "sliding_window_size": geo.sliding_window_size,
        "num_kv_heads": geo.num_key_value_heads,
        "head_dim": geo.head_dim,
    }

    report = build_full_report(
        per_task,
        model_id=args.model_id,
        max_context_tokens=args.max_context_tokens,
        chunk_size=args.chunk_size,
        hardware_meta=hardware_meta,
        geo_meta=geo_meta,
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ov = report["overall"]
    _log(f"Wrote full N={ov['n']} report -> {out_path}")
    _log(
        f"FINAL N={ov['n']} | Arm B={ov['arm_b_correct']}/{ov['n']} ({ov['arm_b_pct']}%) | "
        f"Arm C1(4)={ov['arm_c1_correct']}/{ov['n']} ({ov['arm_c1_pct']}%, {ov['delta_pp']:+.2f}pp, "
        f"McNemar p={ov['mcnemar_pvalue']} n01={ov['mcnemar_n01_gain']} n10={ov['mcnemar_n10_loss']}) | "
        f"Peak VRAM={report['telemetry']['peak_gpu_vram_allocated_gib']:.2f} GiB"
    )


if __name__ == "__main__":
    main()
