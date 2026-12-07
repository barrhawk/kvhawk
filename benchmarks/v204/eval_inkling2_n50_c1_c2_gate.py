#!/usr/bin/env python3
"""KVHawk v2.0.4 — `thinkingmachines/Inkling-2-Mini` LongBench-v2 N=50 Go/No-Go Gate.

Evaluates 3 arms over the EXACT SAME prefilled & hydrated 3-bit Global NoPE `.kvimage`
(g=128, 4 BF16 sinks across [5, 11, 17, 23, 29, 35, 41, 47]) on N=50 stratified
untruncated 12K-32K `zai-org/LongBench-v2` tasks (100% VRAM resident on G4 96GB / H100 80GB):

  Arm B (Control):
    - 3-bit Global NoPE `.kvimage`, `Thinking effort: 0`, greedy single-pass
      (exact 4-way A/B/C/D log-prob + greedy top-1 match).

  Arm C1 (Fast Zero-Decode CoW LogProb Ensemble — N=6 branches, `Thinking effort: 0`, 1 token/branch):
    - Branches 1-4 (Cyclic Option Permutation): ABCD, BCDA, CDAB, DABC over shared `.kvimage`,
      4-way normalized log-probs mapped back to canonical A/B/C/D and averaged.
    - Branches 5-6 (Prompt Framing):
        Branch 5: "Output only the single letter A, B, C, or D."
        Branch 6: "Based strictly on verbatim evidence in the text, the correct option is ("
    - Logs both 4-branch Cyclic-only ablation and 6-branch Full C1.

  Arm C2 (Native Reasoning CoW Self-Consistency — N=5 odd branches, `Thinking effort: low`,
          max_new_tokens=1024, temp=0.6):
    - Uses Inkling-2-Mini native `Thinking effort level: 0.2` (`low`) chat template over the
      exact same shared 3-bit `.kvimage` (document in leading system turn).
    - Runs N=5 branches batched (`B=5`) over the hydrated KV with per-branch early-stop on
      EOS (`<|content_model_end_sampling|>` / `<|endoftext|>`) or `Final Answer: \\boxed{X}`.
    - Deterministic tie-breaker (NO regex fallback): extracts `\\boxed{X}`; if any branch fails
      to close `\\boxed{X}` OR if the 5-branch vote is a tie (2-2-1 or 1-1-1-1-1), appends
      `"Final Answer: ("` to those branch(es) and takes argmax of exact 4-way A/B/C/D log-probs.

Go/No-Go Gate: Does Arm C1 or Arm C2 beat Arm B by >= +3.0 pp on N=50?
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Ensure local src is importable
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = (
    SCRIPT_DIR.parents[1]
    if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "src" / "kvhawk").exists()
    else Path.cwd()
)
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from kvhawk.looped_kv_adapter import (
    LLOYD_MAX_3BIT_CENTROIDS,
    LLOYD_MAX_3BIT_THRESHOLDS,
    LoopedKVGeometry,
)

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
BOXED_RE = re.compile(r"Final\s+Answer\s*:\s*\\boxed\{\s*([ABCD])\s*\}", flags=re.IGNORECASE)
ANY_BOXED_RE = re.compile(r"\\boxed\{\s*([ABCD])\s*\}", flags=re.IGNORECASE)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[v204-n50-gate {ts}] {msg}", flush=True)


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
    idx = torch.stack([(p24 >> (3 * k)) & 0x7 for k in range(8)], dim=-1).reshape(B, H, N_body, n_groups, group_size)
    recon = (centroids[idx] * scales_bf16.float().unsqueeze(-1)).reshape(B, H, N_body, D) + ch_mean_bf16.float()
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
        ks, km, ksc, kp = pack_3bit_tensor_gpu(k, group_size=group_size, n_sinks=n_sinks, thresholds=thresholds)
        vs, vm, vsc, vp = pack_3bit_tensor_gpu(v, group_size=group_size, n_sinks=n_sinks, thresholds=thresholds)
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
            p.shape, p.group_size, p.k_sinks_bf16, p.k_mean_bf16, p.k_scales_bf16, p.k_packed_u8, centroids
        )
        layer.values = unpack_3bit_tensor_gpu(
            p.shape, p.group_size, p.v_sinks_bf16, p.v_mean_bf16, p.v_scales_bf16, p.v_packed_u8, centroids
        )

    torch.cuda.synchronize()
    hydrate_ms = (time.perf_counter() - t0) * 1000.0
    return cache, hydrate_ms


def expand_cache_batch(cache: Any, batch_size: int) -> Any:
    """Recursively repeat all B=1 tensors in an Inkling2 cache along dim=0 to batch_size."""
    import torch

    if batch_size == 1:
        return cache

    def _rep(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            if obj.ndim >= 1 and obj.shape[0] == 1:
                reps = [batch_size] + [1] * (obj.ndim - 1)
                return obj.repeat(*reps).contiguous()
            return obj
        if isinstance(obj, list):
            return [_rep(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(_rep(x) for x in obj)
        if isinstance(obj, dict):
            return {k: _rep(v) for k, v in obj.items()}
        return obj

    for attr, val in list(vars(cache).items()):
        if attr == "layers":
            continue
        setattr(cache, attr, _rep(val))

    for layer in cache.layers:
        for attr, val in list(vars(layer).items()):
            setattr(layer, attr, _rep(val))
    return cache


def slice_cache_batch_item(cache: Any, batch_idx: int) -> Any:
    """Extract a single B=1 cache for item `batch_idx` from a batched cache (for tie-breaker probe)."""
    import torch

    out = copy.copy(cache)

    def _sl(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor) and obj.ndim >= 1 and obj.shape[0] > batch_idx:
            return obj[batch_idx : batch_idx + 1].contiguous()
        return copy.deepcopy(obj)

    for attr, val in list(vars(cache).items()):
        if attr == "layers":
            continue
        if isinstance(val, torch.Tensor):
            setattr(out, attr, _sl(val))
        elif isinstance(val, list):
            setattr(out, attr, [_sl(x) for x in val])

    new_layers = []
    for layer in cache.layers:
        nl = copy.copy(layer)
        for attr, val in list(vars(layer).items()):
            if isinstance(val, torch.Tensor):
                setattr(nl, attr, _sl(val))
            elif isinstance(val, list):
                setattr(nl, attr, [_sl(x) for x in val])
        new_layers.append(nl)
    out.layers = new_layers
    return out


# ---------------------------------------------------------------------------
# 2. Native `Inkling-2-Mini` Chat-Template Builders (Shared System Prefix!)
# ---------------------------------------------------------------------------
# In Inkling-2-Mini's `chat_template.jinja`, `emit_thinking_effort()` fires AFTER
# all leading `system` messages and immediately BEFORE the first `user` message.
# Placing the document in the leading `system` message allows Arm B, Arm C1
# (`Thinking effort level: 0`), and Arm C2 (`Thinking effort level: 0.2`) to share
# the EXACT SAME prefilled 3-bit `.kvimage` with 100% native template fidelity!

def build_context_prefix(context: str) -> str:
    return (
        "<|message_system|><|content_text|>"
        "Read the following document carefully and answer the multiple-choice question that follows.\n\n"
        f"<document>\n{context}\n</document><|end_message|>"
    )


def _format_choices(item: dict[str, Any], perm: tuple[str, str, str, str]) -> str:
    lines = []
    for disp_letter, canon_letter in zip(LETTERS, perm):
        lines.append(f"({disp_letter}) {item[f'choice_{canon_letter}']}")
    return "\n".join(lines)


def build_arm_b_suffix(item: dict[str, Any]) -> str:
    """Arm B (Control): Thinking effort 0, canonical ABCD, single-letter response."""
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Question: {item['question']}\n\n"
        f"{_format_choices(item, LETTERS)}\n\n"
        "Respond with ONLY the single letter (A, B, C, or D) of the correct answer."
        "<|end_message|><|message_model|><|content_text|>"
    )


def build_arm_c1_branches(item: dict[str, Any]) -> list[dict[str, Any]]:
    """Arm C1: 6 zero-decode branches (4 cyclic permutations + 2 prompt framings)."""
    branches: list[dict[str, Any]] = []
    # Branches 1-4: Cyclic Option Permutation
    for name, perm in CYCLIC_PERMS:
        suffix = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>"
            f"Question: {item['question']}\n\n"
            f"{_format_choices(item, perm)}\n\n"
            "Respond with ONLY the single letter (A, B, C, or D) of the correct answer."
            "<|end_message|><|message_model|><|content_text|>"
        )
        branches.append({
            "name": name,
            "group": "cyclic",
            "perm": perm,
            "suffix": suffix,
        })

    # Branch 5: Crisp strict single-letter framing
    b5 = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Question: {item['question']}\n\n"
        f"{_format_choices(item, LETTERS)}\n\n"
        "Output only the single letter A, B, C, or D."
        "<|end_message|><|message_model|><|content_text|>"
    )
    branches.append({
        "name": "framing_strict",
        "group": "framing",
        "perm": LETTERS,
        "suffix": b5,
    })

    # Branch 6: Verbatim-evidence assistant prefill ending in "("
    b6 = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Question: {item['question']}\n\n"
        f"{_format_choices(item, LETTERS)}\n\n"
        "Based strictly on verbatim evidence in the text, select the single correct option."
        "<|end_message|><|message_model|><|content_text|>"
        "Based strictly on verbatim evidence in the text, the correct option is ("
    )
    branches.append({
        "name": "framing_verbatim",
        "group": "framing",
        "perm": LETTERS,
        "suffix": b6,
    })
    return branches


def build_arm_c2_suffix(item: dict[str, Any]) -> str:
    """Arm C2: Native Thinking effort level: 0.2 (`low`), forced `Final Answer: \\boxed{X}`."""
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Question: {item['question']}\n\n"
        f"{_format_choices(item, LETTERS)}\n\n"
        "Think carefully based on the document, then conclude with the exact format: "
        r"Final Answer: \boxed{X} where X is A, B, C, or D."
        "<|end_message|><|message_model|>"
    )


# ---------------------------------------------------------------------------
# 3. Stratified N=50 LongBench-v2 Loader (Zero Truncation, 12K-32K Tokens)
# ---------------------------------------------------------------------------

def load_stratified_longbench_v2(
    tokenizer: Any,
    *,
    n_tasks: int = 50,
    min_tokens: int = 12000,
    max_tokens: int = 32000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    from datasets import load_dataset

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

    candidates: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        ctx = row.get("context", "") or ""
        if not (20_000 <= len(ctx) <= 210_000):
            continue
        ans = str(row.get("answer", "")).strip().upper()
        if ans not in LETTERS:
            continue
        prefix = build_context_prefix(ctx)
        suffix = build_arm_b_suffix(row)
        p_ids = tokenizer(prefix, add_special_tokens=False).input_ids
        s_ids = tokenizer(suffix, add_special_tokens=False).input_ids
        total_toks = len(p_ids) + len(s_ids)
        if min_tokens <= total_toks <= max_tokens:
            candidates.append({
                "dataset_idx": idx,
                "_id": str(row.get("_id", idx)),
                "domain": str(row.get("domain", "Unknown")),
                "sub_domain": str(row.get("sub_domain", "Unknown")),
                "difficulty": str(row.get("difficulty", "unknown")),
                "length_bucket": str(row.get("length", "unknown")),
                "question": str(row["question"]),
                "choice_A": str(row["choice_A"]),
                "choice_B": str(row["choice_B"]),
                "choice_C": str(row["choice_C"]),
                "choice_D": str(row["choice_D"]),
                "answer": ans,
                "context": ctx,
                "context_tokens": len(p_ids),
                "suffix_tokens": len(s_ids),
                "total_tokens": total_toks,
            })

    _log(f"Found {len(candidates)} exact [{min_tokens}, {max_tokens}]-token LongBench-v2 candidates (zero truncation).")
    if len(candidates) < n_tasks:
        raise RuntimeError(f"Only {len(candidates)} tasks in [{min_tokens}, {max_tokens}] tokens; need {n_tasks}.")

    rng = np.random.default_rng(seed)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_domain[c["domain"]].append(c)

    for dom in by_domain:
        items = sorted(by_domain[dom], key=lambda x: x["_id"])
        perm = rng.permutation(len(items))
        shuffled = [items[i] for i in perm]
        easy = [x for x in shuffled if x["difficulty"].lower() == "easy"]
        hard = [x for x in shuffled if x["difficulty"].lower() != "easy"]
        interleaved = []
        for i in range(max(len(easy), len(hard))):
            if i < len(hard):
                interleaved.append(hard[i])
            if i < len(easy):
                interleaved.append(easy[i])
        by_domain[dom] = interleaved

    selected: list[dict[str, Any]] = []
    domains = sorted(by_domain.keys())
    cursors = {d: 0 for d in domains}
    while len(selected) < n_tasks:
        progressed = False
        for d in domains:
            if len(selected) >= n_tasks:
                break
            if cursors[d] < len(by_domain[d]):
                selected.append(by_domain[d][cursors[d]])
                cursors[d] += 1
                progressed = True
        if not progressed:
            break

    dom_counts = Counter(x["domain"] for x in selected)
    diff_counts = Counter(x["difficulty"] for x in selected)
    _log(
        f"Selected N={len(selected)} stratified tasks | "
        f"tokens=[{min(x['total_tokens'] for x in selected)}..{max(x['total_tokens'] for x in selected)}] "
        f"(mean={int(statistics.mean(x['total_tokens'] for x in selected))}) | "
        f"domains={dict(dom_counts)} | difficulty={dict(diff_counts)}"
    )
    return selected


# ---------------------------------------------------------------------------
# 4. 4-Way Log-Prob Scoring, Prefill, Single-Token Eval & Batched Arm C2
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


def prefill_context_chunked(
    model: Any,
    input_ids: Any,
    *,
    chunk_size: int = 2048,
) -> tuple[Any, float]:
    import torch

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache = None
    seq_len = int(input_ids.shape[1])
    with torch.no_grad():
        for start in range(0, seq_len, chunk_size):
            chunk = input_ids[:, start : start + chunk_size]
            out = model(input_ids=chunk, cache=cache, use_cache=True)
            cache = out.cache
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
) -> dict[str, Any]:
    """Hydrate 3-bit `.kvimage` and run a single 1-token suffix forward pass."""
    import torch

    suffix_ids = tokenizer(suffix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    cache, hydrate_ms = hydrate_kvimage_to_cache(kvimage, centroids=centroids)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=suffix_ids, cache=cache, use_cache=True)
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
        "suffix_tokens": int(suffix_ids.shape[1]),
    }


def extract_boxed_answer(text: str) -> str | None:
    """Strictly extract `Final Answer: \\boxed{X}` (or `\\boxed{X}` outside thinking). NO regex fallback."""
    m = list(BOXED_RE.finditer(text))
    if m:
        return m[-1].group(1).upper()
    m2 = list(ANY_BOXED_RE.finditer(text))
    if m2:
        return m2[-1].group(1).upper()
    return None


def probe_branch_4way_logprobs(
    model: Any,
    tokenizer: Any,
    kvimage: GlobalNoPEKVImage,
    suffix_ids_1: Any,
    branch_gen_ids: list[int],
    *,
    in_thinking: bool,
    centroids: Any,
    choice_token_ids: dict[str, list[int]],
    device: Any,
) -> tuple[str, dict[str, float]]:
    """Deterministic tie-breaker / unclosed-box probe: hydrate .kvimage, replay exact branch
    tokens (zero pad contamination), append `Final Answer: (`, and take 4-way logprobs."""
    import torch

    if in_thinking:
        probe_text = "<|end_message|><|message_model|><|content_text|>Final Answer: ("
    else:
        probe_text = "\nFinal Answer: ("
    probe_ids = tokenizer(probe_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    if branch_gen_ids:
        gen_t = torch.tensor([branch_gen_ids], dtype=suffix_ids_1.dtype, device=device)
        full_tail = torch.cat((suffix_ids_1, gen_t, probe_ids), dim=1)
    else:
        full_tail = torch.cat((suffix_ids_1, probe_ids), dim=1)

    b_cache, _ = hydrate_kvimage_to_cache(kvimage, centroids=centroids)
    with torch.no_grad():
        out = model(input_ids=full_tail, cache=b_cache, use_cache=True)
        logits = out.logits[0, -1, :].detach().float()
    best, norm_lp, _ = score_4way_choices(logits, choice_token_ids)
    del b_cache, out
    return best, norm_lp


def run_arm_c2_batched(
    model: Any,
    tokenizer: Any,
    kvimage: GlobalNoPEKVImage,
    suffix_text: str,
    *,
    centroids: Any,
    choice_token_ids: dict[str, list[int]],
    device: Any,
    n_branches: int = 5,
    max_new_tokens: int = 1024,
    temperature: float = 0.6,
    top_p: float = 0.9,
    seed: int = 42,
    global_indices: list[int],
    geo: LoopedKVGeometry,
) -> dict[str, Any]:
    """Run N=5 native reasoning (`Thinking effort: low`) branches batched (B=5) over hydrated 3-bit KV."""
    import torch
    import torch.nn.functional as F

    torch.cuda.synchronize()
    t_wall0 = time.perf_counter()

    eos_id = tokenizer.eos_token_id
    end_sampling_id = tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>")
    thinking_tok_id = tokenizer.convert_tokens_to_ids("<|content_thinking|>")
    text_tok_id = tokenizer.convert_tokens_to_ids("<|content_text|>")
    end_msg_id = tokenizer.convert_tokens_to_ids("<|end_message|>")
    stop_ids = {x for x in (eos_id, end_sampling_id) if x is not None and x >= 0}
    pad_id = eos_id if (eos_id is not None and eos_id >= 0) else 0

    suffix_ids_1 = tokenizer(suffix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    suffix_tok_len = int(suffix_ids_1.shape[1])
    suffix_ids_b = suffix_ids_1.repeat(n_branches, 1).contiguous()

    # Hydrate 3-bit .kvimage once and expand to B=5
    cache, hydrate_ms = hydrate_kvimage_to_cache(kvimage, centroids=centroids)
    cache = expand_cache_batch(cache, n_branches)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    def _sample_batch(logits_2d: Any) -> Any:
        # logits_2d: (B, V)
        if temperature <= 1e-6:
            return torch.argmax(logits_2d, dim=-1, keepdim=True)
        scaled = logits_2d.float() / temperature
        probs = F.softmax(scaled, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum = torch.cumsum(sorted_probs, dim=-1)
            mask = (cum - sorted_probs) > top_p
            sorted_probs = sorted_probs.masked_fill(mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            sampled_rel = torch.multinomial(sorted_probs, num_samples=1, generator=gen)
            return torch.gather(sorted_idx, -1, sampled_rel)
        return torch.multinomial(probs, num_samples=1, generator=gen)

    # Initial suffix prefill (batched B=5)
    with torch.no_grad():
        out = model(input_ids=suffix_ids_b, cache=cache, use_cache=True)
        next_toks = _sample_batch(out.logits[:, -1, :])  # (B, 1)
        cur_cache = out.cache

    branch_ids: list[list[int]] = [[int(next_toks[b, 0].item())] for b in range(n_branches)]
    finished: list[bool] = [branch_ids[b][0] in stop_ids for b in range(n_branches)]
    early_stop_reason: list[str] = ["eos" if finished[b] else "" for b in range(n_branches)]
    # Track whether each branch has entered <|content_text|> after thinking
    saw_thinking: list[bool] = [branch_ids[b][0] == thinking_tok_id for b in range(n_branches)]
    saw_text: list[bool] = [branch_ids[b][0] == text_tok_id for b in range(n_branches)]
    boxed_votes_so_far: list[str | None] = [None] * n_branches
    majority_needed = (n_branches // 2) + 1

    decode_steps = 0
    with torch.no_grad():
        for step in range(1, max_new_tokens):
            if all(finished):
                break
            # Mathematical unbeatable-majority early stop: once >=3/5 branches have closed the
            # exact same \boxed{X}, the majority vote is 100% determined (lossless speedup!).
            closed_counts = Counter(v for v in boxed_votes_so_far if v is not None)
            if closed_counts and closed_counts.most_common(1)[0][1] >= majority_needed:
                for b in range(n_branches):
                    if not finished[b]:
                        finished[b] = True
                        early_stop_reason[b] = "majority_decided_early_stop"
                break
            # Feed pad_id for already-finished branches (their tokens won't be recorded)
            step_in = next_toks.clone()
            for b in range(n_branches):
                if finished[b]:
                    step_in[b, 0] = pad_id
            step_out = model(input_ids=step_in, cache=cur_cache, use_cache=True)
            next_toks = _sample_batch(step_out.logits[:, -1, :])
            cur_cache = step_out.cache
            decode_steps += 1

            for b in range(n_branches):
                if finished[b]:
                    continue
                tid = int(next_toks[b, 0].item())
                if tid in stop_ids:
                    finished[b] = True
                    early_stop_reason[b] = "eos"
                    full_raw = tokenizer.decode(branch_ids[b], skip_special_tokens=False)
                    ans_region = full_raw.split("<|content_text|>")[-1] if "<|content_text|>" in full_raw else full_raw
                    boxed_votes_so_far[b] = extract_boxed_answer(ans_region.replace("<|end_message|>", "").strip())
                    continue
                branch_ids[b].append(tid)
                if tid == thinking_tok_id:
                    saw_thinking[b] = True
                elif tid == text_tok_id:
                    saw_text[b] = True

                # Check for Final Answer: \boxed{X} when "}" appears in text phase
                if (step % 4 == 0) or (len(branch_ids[b]) >= 8 and saw_text[b]):
                    tail_txt = tokenizer.decode(branch_ids[b][-32:], skip_special_tokens=False)
                    if "}" in tail_txt:
                        full_raw = tokenizer.decode(branch_ids[b], skip_special_tokens=False)
                        ans_region = full_raw.split("<|content_text|>")[-1] if "<|content_text|>" in full_raw else full_raw
                        m_box = BOXED_RE.search(ans_region)
                        if m_box:
                            finished[b] = True
                            early_stop_reason[b] = "boxed_early_stop"
                            boxed_votes_so_far[b] = m_box.group(1).upper()

    # Measure peak hydrated B=5 KV bytes and free batched cache BEFORE any probes
    hydrated_b5_kv_bytes, _, _ = measure_cache_kv_bytes(cur_cache, global_indices)
    del cur_cache, cache
    gc.collect()
    torch.cuda.empty_cache()

    # Parse each branch strictly for \boxed{X}
    branch_records: list[dict[str, Any]] = []
    branch_votes: list[str] = []
    probed_logprobs: dict[int, dict[str, float]] = {}

    for b in range(n_branches):
        raw_text = tokenizer.decode(branch_ids[b], skip_special_tokens=False)
        if "<|content_text|>" in raw_text:
            think_part, ans_part = raw_text.split("<|content_text|>", 1)
            in_thinking_at_end = False
        else:
            think_part = raw_text if saw_thinking[b] else ""
            ans_part = "" if saw_thinking[b] else raw_text
            in_thinking_at_end = saw_thinking[b]

        ans_clean = ans_part.replace("<|end_message|>", "").strip()
        boxed = extract_boxed_answer(ans_clean) if ans_clean else None
        used_probe = False
        probe_lp: dict[str, float] | None = None

        if boxed is None:
            # Deterministic 4-way logprob probe (NO regex fallback!)
            boxed, probe_lp = probe_branch_4way_logprobs(
                model,
                tokenizer,
                kvimage,
                suffix_ids_1,
                branch_ids[b],
                in_thinking=in_thinking_at_end,
                centroids=centroids,
                choice_token_ids=choice_token_ids,
                device=device,
            )
            probed_logprobs[b] = probe_lp
            used_probe = True

        branch_votes.append(boxed)
        branch_records.append({
            "branch_idx": b,
            "pred": boxed,
            "boxed_closed": not used_probe,
            "used_logprob_probe": used_probe,
            "saw_native_thinking": saw_thinking[b],
            "saw_text_phase": saw_text[b],
            "n_gen_tokens": len(branch_ids[b]),
            "stop_reason": early_stop_reason[b] or "max_new_tokens",
            "think_chars": len(think_part),
            "ans_snippet": ans_clean[:200],
        })

    # Vote tally & deterministic tie-breaker (2-2-1 or 1-1-1-1-1)
    vote_counts = Counter(branch_votes)
    most_common = vote_counts.most_common()
    top_count = most_common[0][1]
    tied_letters = [ch for ch, cnt in most_common if cnt == top_count]
    was_tie = len(tied_letters) > 1

    if not was_tie:
        final_pred = tied_letters[0]
    else:
        for b in range(n_branches):
            if b not in probed_logprobs:
                in_th = branch_records[b]["saw_native_thinking"] and (not branch_records[b]["saw_text_phase"])
                _, lp = probe_branch_4way_logprobs(
                    model,
                    tokenizer,
                    kvimage,
                    suffix_ids_1,
                    branch_ids[b],
                    in_thinking=in_th,
                    centroids=centroids,
                    choice_token_ids=choice_token_ids,
                    device=device,
                )
                probed_logprobs[b] = lp
        avg_lp = {
            ch: sum(probed_logprobs[b][ch] for b in range(n_branches)) / n_branches
            for ch in tied_letters
        }
        final_pred = max(avg_lp.items(), key=lambda kv: kv[1])[0]

    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0

    # Exact CoW 5-branch KV bytes (1 shared 3-bit global base + 5 private deltas + 5 SWA-1024)
    mean_priv_toks = suffix_tok_len + statistics.mean(r["n_gen_tokens"] for r in branch_records)
    priv_global_bytes_per_branch = int(
        len(global_indices) * 2 * geo.num_key_value_heads * round(mean_priv_toks) * geo.head_dim * 2
    )
    cow_5branch_kv_bytes = kvimage.global_3bit_bytes + n_branches * priv_global_bytes_per_branch + n_branches * kvimage.swa_bf16_bytes

    return {
        "pred": final_pred,
        "branch_votes": branch_votes,
        "was_tie": was_tie,
        "tied_letters": tied_letters if was_tie else [],
        "branches": branch_records,
        "hydrate_ms": round(hydrate_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "decode_steps": decode_steps,
        "mean_gen_tokens": round(statistics.mean(r["n_gen_tokens"] for r in branch_records), 1),
        "max_gen_tokens": max(r["n_gen_tokens"] for r in branch_records),
        "n_native_thinking": sum(1 for r in branch_records if r["saw_native_thinking"]),
        "n_boxed_closed": sum(1 for r in branch_records if r["boxed_closed"]),
        "hydrated_b5_kv_gib": round(hydrated_b5_kv_bytes / (1024 ** 3), 4),
        "cow_5branch_kv_gib": round(cow_5branch_kv_bytes / (1024 ** 3), 4),
    }


# ---------------------------------------------------------------------------
# 5. Smoke Test & Main N=50 Driver (with Incremental JSONL Checkpointing)
# ---------------------------------------------------------------------------

def run_template_smoke(model: Any, tokenizer: Any, device: Any) -> None:
    """Quick 5-second smoke test verifying native `Thinking effort level: 0.2` and B=5 cache batching."""
    import torch

    _log("=== SMOKE TEST: Native Inkling-2-Mini Template + B=5 Batched CoW Cache ===")
    dummy_ctx = "Project Aurora was founded in 2019 in Zurich by Dr. Elena Vance. Its primary reactor uses helium-3."
    dummy_item = {
        "question": "Where was Project Aurora founded?",
        "choice_A": "Geneva",
        "choice_B": "Zurich",
        "choice_C": "Basel",
        "choice_D": "Bern",
    }
    prefix = build_context_prefix(dummy_ctx)
    c2_suffix = build_arm_c2_suffix(dummy_item)
    p_ids = tokenizer(prefix, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    cache, _ = prefill_context_chunked(model, p_ids, chunk_size=2048)

    geo = LoopedKVGeometry.from_hf_config(model.config.to_dict(), model_id=MODEL_ID)
    global_indices = geo.full_attention_cache_indices()
    thresholds = torch.from_numpy(LLOYD_MAX_3BIT_THRESHOLDS.copy()).to(device=device, dtype=torch.float32)
    centroids = torch.from_numpy(LLOYD_MAX_3BIT_CENTROIDS.copy()).to(device=device, dtype=torch.float32)
    choice_ids = get_choice_token_ids(tokenizer)

    kvimg, _ = compress_cache_to_global_kvimage(
        cache, global_indices, group_size=128, n_sinks=4, thresholds=thresholds, free_source_global_bf16=True
    )
    res_b = eval_single_token_over_kvimage(
        model, tokenizer, kvimg, build_arm_b_suffix(dummy_item),
        centroids=centroids, choice_token_ids=choice_ids, device=device,
    )
    res_c2 = run_arm_c2_batched(
        model, tokenizer, kvimg, c2_suffix,
        centroids=centroids, choice_token_ids=choice_ids, device=device,
        n_branches=5, max_new_tokens=256, temperature=0.6, seed=42,
        global_indices=global_indices, geo=geo,
    )
    _log(f"Smoke Arm B: pred={res_b['best']} top1={res_b['top1_token_str']!r}")
    _log(
        f"Smoke Arm C2 (B=5): pred={res_c2['pred']} votes={res_c2['branch_votes']} "
        f"native_thinking={res_c2['n_native_thinking']}/5 boxed_closed={res_c2['n_boxed_closed']}/5 "
        f"mean_toks={res_c2['mean_gen_tokens']} wall_ms={res_c2['wall_ms']}"
    )
    for br in res_c2["branches"]:
        _log(f"  branch {br['branch_idx']}: pred={br['pred']} think={br['saw_native_thinking']}({br['think_chars']}c) ans={br['ans_snippet']!r}")
    del kvimg, cache
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v2.0.4 Inkling-2-Mini LongBench-v2 N=50 Go/No-Go Gate")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--n-tasks", type=int, default=50)
    parser.add_argument("--min-tokens", type=int, default=12000)
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--c2-branches", type=int, default=5)
    parser.add_argument("--c2-max-new-tokens", type=int, default=1024)
    parser.add_argument("--c2-temp", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-jsonl", default="/tmp/v204_n50_checkpoint.jsonl")
    parser.add_argument("--out-json", default="results/v204_inkling2_n50_c1_c2_gate_report.json")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-c2", action="store_true", help="Run Arm B + Arm C1 (4-cyclic & 6-full) only")
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (G4 96GB or H100 80GB).")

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
    model = Inkling2LoopForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.eval()
    load_s = time.perf_counter() - t_load
    device = torch.device("cuda:0")

    cpu_params = sum(1 for p in model.parameters() if p.device.type != "cuda")
    if cpu_params > 0:
        raise RuntimeError(f"CPU offload detected ({cpu_params} params not on CUDA)!")

    weights_vram_gib = round(torch.cuda.memory_allocated(device) / (1024 ** 3), 2)
    _log(f"Loaded {args.model_id} in {load_s:.1f}s | 100% VRAM resident ({weights_vram_gib:.2f} GiB, 0 CPU params)")

    if args.smoke_only:
        run_template_smoke(model, tokenizer, device)
        return

    geo = LoopedKVGeometry.from_hf_config(model.config.to_dict(), model_id=args.model_id)
    global_indices = geo.full_attention_cache_indices()  # [5, 11, 17, 23, 29, 35, 41, 47]
    _log(f"Geometry: {geo.num_physical_layers} phys -> {geo.num_virtual_layers} virt layers | Global NoPE={global_indices}")

    centroids = torch.from_numpy(LLOYD_MAX_3BIT_CENTROIDS.copy()).to(device=device, dtype=torch.float32)
    thresholds = torch.from_numpy(LLOYD_MAX_3BIT_THRESHOLDS.copy()).to(device=device, dtype=torch.float32)
    choice_token_ids = get_choice_token_ids(tokenizer)
    _log(f"Choice token IDs: {choice_token_ids}")

    # Run quick 5s template smoke first to guarantee native Thinking effort=0.2 & B=5 work cleanly
    if not args.skip_c2:
        run_template_smoke(model, tokenizer, device)

    # Load N=50 stratified 12K-32K LongBench-v2 tasks (zero truncation!)
    tasks = load_stratified_longbench_v2(
        tokenizer,
        n_tasks=args.n_tasks,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    # Load existing checkpoint if resuming
    ckpt_path = Path(args.checkpoint_jsonl)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[int, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            completed[int(rec["task_idx"])] = rec
        _log(f"Resumed {len(completed)}/{len(tasks)} completed tasks from {ckpt_path}")

    t_run_start = time.perf_counter()
    gib = 1024 ** 3

    for idx, task in enumerate(tasks):
        if idx in completed:
            continue

        t_task0 = time.perf_counter()
        prefix_text = build_context_prefix(task["context"])
        prefix_ids = tokenizer(prefix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        ctx_toks = int(prefix_ids.shape[1])

        # ------------------------------------------------------------------
        # Shared Prefill + 3-Bit Global NoPE `.kvimage` Compression (ONCE/task)
        # ------------------------------------------------------------------
        bf16_base_cache, prefill_ms = prefill_context_chunked(model, prefix_ids, chunk_size=args.chunk_size)
        bf16_total_b, bf16_glob_b, bf16_swa_b = measure_cache_kv_bytes(bf16_base_cache, global_indices)

        kvimage, quant_ms = compress_cache_to_global_kvimage(
            bf16_base_cache,
            global_indices,
            group_size=128,
            n_sinks=4,
            thresholds=thresholds,
            free_source_global_bf16=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

        kvimg_total_b = kvimage.total_kv_bytes
        kvimg_glob_b = kvimage.global_3bit_bytes
        kvimg_swa_b = kvimage.swa_bf16_bytes

        # ------------------------------------------------------------------
        # ARM B (Control) — 3-bit `.kvimage`, Thinking effort: 0, Single-Pass
        # ------------------------------------------------------------------
        arm_b_res = eval_single_token_over_kvimage(
            model,
            tokenizer,
            kvimage,
            build_arm_b_suffix(task),
            centroids=centroids,
            choice_token_ids=choice_token_ids,
            device=device,
        )
        arm_b_pred = arm_b_res["best"]
        top1_clean = arm_b_res["top1_token_str"].strip().lstrip("(").upper()[:1]
        arm_b_greedy_match = bool(top1_clean == arm_b_pred)
        gc.collect()
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # ARM C1 — Fast Zero-Decode CoW LogProb Ensemble (N=6, Thinking effort: 0)
        # ------------------------------------------------------------------
        c1_specs = build_arm_c1_branches(task)
        c1_branch_records: list[dict[str, Any]] = []
        c1_cyclic_sum = {ch: 0.0 for ch in LETTERS}
        c1_full_sum = {ch: 0.0 for ch in LETTERS}
        c1_cyclic_wall_ms = 0.0
        c1_full_wall_ms = 0.0

        for b_i, spec in enumerate(c1_specs):
            # Branch 0 (rot0_ABCD) is identical to Arm B; reuse its exact forward pass for parity
            if b_i == 0:
                bres = arm_b_res
            else:
                bres = eval_single_token_over_kvimage(
                    model,
                    tokenizer,
                    kvimage,
                    spec["suffix"],
                    centroids=centroids,
                    choice_token_ids=choice_token_ids,
                    device=device,
                )
            # Map display-letter normalized log-probs back to canonical letter A/B/C/D
            perm = spec["perm"]
            canon_lp: dict[str, float] = {}
            for disp_ch, canon_ch in zip(LETTERS, perm):
                canon_lp[canon_ch] = bres["norm_logprobs"][disp_ch]
            canon_best = max(canon_lp.items(), key=lambda kv: kv[1])[0]

            for ch in LETTERS:
                c1_full_sum[ch] += canon_lp[ch]
                if spec["group"] == "cyclic":
                    c1_cyclic_sum[ch] += canon_lp[ch]

            c1_full_wall_ms += bres["total_ms"]
            if spec["group"] == "cyclic":
                c1_cyclic_wall_ms += bres["total_ms"]

            c1_branch_records.append({
                "name": spec["name"],
                "group": spec["group"],
                "perm": "".join(perm),
                "display_best": bres["best"],
                "canonical_best": canon_best,
                "top1_str": bres["top1_token_str"],
                "canonical_norm_logprobs": {k: round(v, 4) for k, v in canon_lp.items()},
                "wall_ms": round(bres["total_ms"], 2),
            })

        c1_cyclic4_avg = {ch: c1_cyclic_sum[ch] / 4.0 for ch in LETTERS}
        c1_full6_avg = {ch: c1_full_sum[ch] / 6.0 for ch in LETTERS}
        c1_cyclic4_pred = max(c1_cyclic4_avg.items(), key=lambda kv: kv[1])[0]
        c1_full6_pred = max(c1_full6_avg.items(), key=lambda kv: kv[1])[0]

        gc.collect()
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # ARM C2 — Native Reasoning CoW Self-Consistency (N=5, Thinking effort: low)
        # ------------------------------------------------------------------
        arm_c2_res: dict[str, Any] | None = None
        if not args.skip_c2:
            arm_c2_res = run_arm_c2_batched(
                model,
                tokenizer,
                kvimage,
                build_arm_c2_suffix(task),
                centroids=centroids,
                choice_token_ids=choice_token_ids,
                device=device,
                n_branches=args.c2_branches,
                max_new_tokens=args.c2_max_new_tokens,
                temperature=args.c2_temp,
                top_p=0.9,
                seed=args.seed * 1000 + idx,
                global_indices=global_indices,
                geo=geo,
            )

        # Free task `.kvimage`
        del kvimage, bf16_base_cache
        gc.collect()
        torch.cuda.empty_cache()

        gold = task["answer"]
        b_ok = arm_b_pred == gold
        c1_4_ok = c1_cyclic4_pred == gold
        c1_6_ok = c1_full6_pred == gold
        c2_ok = (arm_c2_res["pred"] == gold) if arm_c2_res is not None else None

        rec = {
            "task_idx": idx,
            "_id": task["_id"],
            "domain": task["domain"],
            "sub_domain": task["sub_domain"],
            "difficulty": task["difficulty"],
            "context_tokens": ctx_toks,
            "suffix_tokens": arm_b_res["suffix_tokens"],
            "total_tokens": ctx_toks + arm_b_res["suffix_tokens"],
            "truncated": False,
            "gold": gold,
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
                "peak_kv_hbm_gib": round(bf16_total_b / gib, 5),  # 1 hydrated cache during eval
            },
            "arm_c1": {
                "cyclic4_pred": c1_cyclic4_pred,
                "cyclic4_correct": c1_4_ok,
                "cyclic4_wall_ms": round(c1_cyclic_wall_ms, 2),
                "full6_pred": c1_full6_pred,
                "full6_correct": c1_6_ok,
                "full6_wall_ms": round(c1_full_wall_ms, 2),
                "peak_kv_hbm_gib": round((kvimg_total_b + bf16_total_b) / gib, 5),
                "branches": c1_branch_records,
            },
            "arm_c2": (
                {
                    **arm_c2_res,
                    "correct": c2_ok,
                    "oracle_of_5_correct": gold in arm_c2_res["branch_votes"],
                }
                if arm_c2_res is not None
                else None
            ),
            "task_wall_s": round(time.perf_counter() - t_task0, 2),
        }
        completed[idx] = rec

        # Incremental checkpoint flush after EVERY task!
        with ckpt_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

        done_list = [completed[k] for k in sorted(completed.keys())]
        n_done = len(done_list)
        b_cnt = sum(r["arm_b"]["correct"] for r in done_list)
        c1_4_cnt = sum(r["arm_c1"]["cyclic4_correct"] for r in done_list)
        c1_6_cnt = sum(r["arm_c1"]["full6_correct"] for r in done_list)
        if arm_c2_res is not None:
            c2_cnt = sum(r["arm_c2"]["correct"] for r in done_list if r["arm_c2"] is not None)
            c2_str = (
                f"C2={arm_c2_res['pred']}({'OK' if c2_ok else 'X'}, v={''.join(arm_c2_res['branch_votes'])}, "
                f"th={arm_c2_res['n_native_thinking']}/5, box={arm_c2_res['n_boxed_closed']}/5, "
                f"{arm_c2_res['mean_gen_tokens']:.0f}t, {arm_c2_res['wall_ms']/1000:.1f}s) | "
                f"Run({n_done}): B={b_cnt}/{n_done} ({100*b_cnt/n_done:.1f}%) "
                f"C1_4={c1_4_cnt}/{n_done} ({100*c1_4_cnt/n_done:.1f}%) "
                f"C1_6={c1_6_cnt}/{n_done} ({100*c1_6_cnt/n_done:.1f}%) "
                f"C2={c2_cnt}/{n_done} ({100*c2_cnt/n_done:.1f}%)"
            )
        else:
            c2_str = (
                f"wall={rec['task_wall_s']:.1f}s | "
                f"Run({n_done}): B={b_cnt}/{n_done} ({100*b_cnt/n_done:.1f}%) "
                f"C1_4={c1_4_cnt}/{n_done} ({100*c1_4_cnt/n_done:.1f}%) "
                f"C1_6={c1_6_cnt}/{n_done} ({100*c1_6_cnt/n_done:.1f}%)"
            )
        _log(
            f"[{idx+1:02d}/{len(tasks)}] {task['domain'][:16]:16s} ({rec['total_tokens']:5d}t) | "
            f"gold={gold} B={arm_b_pred}({'OK' if b_ok else 'X'}) "
            f"C1(4)={c1_cyclic4_pred}({'OK' if c1_4_ok else 'X'}) "
            f"C1(6)={c1_full6_pred}({'OK' if c1_6_ok else 'X'}) "
            f"{c2_str}"
        )

    run_wall_s = time.perf_counter() - t_run_start
    per_task = [completed[i] for i in range(len(tasks))]
    N = len(per_task)

    def _arm_stats(correct_flags: list[bool], base_flags: list[bool], wall_ms_list: list[float], peak_kv_list: list[float]) -> dict[str, Any]:
        c = sum(correct_flags)
        b_c = sum(base_flags)
        n01 = sum((not b) and a for a, b in zip(correct_flags, base_flags))
        n10 = sum(b and (not a) for a, b in zip(correct_flags, base_flags))
        return {
            "correct": c,
            "total": N,
            "accuracy_pct": round(100.0 * c / N, 2),
            "delta_vs_arm_b_pp": round(100.0 * (c - b_c) / N, 2),
            "mcnemar_n01_gain": n01,
            "mcnemar_n10_loss": n10,
            "mcnemar_pvalue_vs_b": round(_mcnemar_exact_pvalue(n01, n10), 4),
            "wall_p50_ms": round(_percentile(wall_ms_list, 50), 2),
            "wall_p95_ms": round(_percentile(wall_ms_list, 95), 2),
            "wall_mean_ms": round(statistics.mean(wall_ms_list), 2),
            "peak_kv_hbm_gib": round(max(peak_kv_list), 4),
            "mean_kv_hbm_gib": round(statistics.mean(peak_kv_list), 4),
        }

    b_flags = [r["arm_b"]["correct"] for r in per_task]
    c1_4_flags = [r["arm_c1"]["cyclic4_correct"] for r in per_task]
    c1_6_flags = [r["arm_c1"]["full6_correct"] for r in per_task]
    has_c2 = all(r.get("arm_c2") is not None for r in per_task)

    arm_b_sum = _arm_stats(
        b_flags,
        b_flags,
        [r["arm_b"]["wall_ms"] for r in per_task],
        [r["kvimage"]["kvimage_3bit_total_gib"] for r in per_task],
    )
    arm_b_sum["greedy_match_logit4_pct"] = round(
        100.0 * sum(r["arm_b"]["greedy_matches_logit4"] for r in per_task) / N, 2
    )
    arm_b_sum["mean_global_compression_x"] = round(
        statistics.mean(r["kvimage"]["global_compression_x"] for r in per_task), 2
    )

    arm_c1_4_sum = _arm_stats(
        c1_4_flags,
        b_flags,
        [r["arm_c1"]["cyclic4_wall_ms"] for r in per_task],
        [r["arm_c1"]["peak_kv_hbm_gib"] for r in per_task],
    )
    arm_c1_6_sum = _arm_stats(
        c1_6_flags,
        b_flags,
        [r["arm_c1"]["full6_wall_ms"] for r in per_task],
        [r["arm_c1"]["peak_kv_hbm_gib"] for r in per_task],
    )
    arm_c2_sum: dict[str, Any] | None = None
    if has_c2:
        c2_flags = [r["arm_c2"]["correct"] for r in per_task]
        arm_c2_sum = _arm_stats(
            c2_flags,
            b_flags,
            [r["arm_c2"]["wall_ms"] for r in per_task],
            [r["arm_c2"]["hydrated_b5_kv_gib"] for r in per_task],
        )
        arm_c2_sum["cow_5branch_kv_peak_gib"] = round(max(r["arm_c2"]["cow_5branch_kv_gib"] for r in per_task), 4)
        arm_c2_sum["cow_5branch_kv_mean_gib"] = round(statistics.mean(r["arm_c2"]["cow_5branch_kv_gib"] for r in per_task), 4)
        arm_c2_sum["oracle_of_5_correct"] = sum(r["arm_c2"]["oracle_of_5_correct"] for r in per_task)
        arm_c2_sum["oracle_of_5_pct"] = round(100.0 * arm_c2_sum["oracle_of_5_correct"] / N, 2)
        arm_c2_sum["native_thinking_branch_pct"] = round(
            100.0 * sum(r["arm_c2"]["n_native_thinking"] for r in per_task) / (N * args.c2_branches), 2
        )
        arm_c2_sum["boxed_closed_branch_pct"] = round(
            100.0 * sum(r["arm_c2"]["n_boxed_closed"] for r in per_task) / (N * args.c2_branches), 2
        )
        arm_c2_sum["tie_tasks_count"] = sum(1 for r in per_task if r["arm_c2"]["was_tie"])
        arm_c2_sum["mean_gen_tokens_per_branch"] = round(
            statistics.mean(r["arm_c2"]["mean_gen_tokens"] for r in per_task), 1
        )

    # Domain breakdown
    domain_breakdown: dict[str, dict[str, Any]] = {}
    for dom in sorted(set(r["domain"] for r in per_task)):
        sub = [r for r in per_task if r["domain"] == dom]
        domain_breakdown[dom] = {
            "n": len(sub),
            "mean_tokens": int(statistics.mean(r["total_tokens"] for r in sub)),
            "arm_b_correct": sum(r["arm_b"]["correct"] for r in sub),
            "arm_c1_cyclic4_correct": sum(r["arm_c1"]["cyclic4_correct"] for r in sub),
            "arm_c1_full6_correct": sum(r["arm_c1"]["full6_correct"] for r in sub),
            "arm_c2_correct": sum(r["arm_c2"]["correct"] for r in sub) if has_c2 else None,
        }

    # Explicit Go/No-Go Gate Verdict (>= +3.0 pp vs Arm B on N=50)
    best_c1_delta = max(arm_c1_4_sum["delta_vs_arm_b_pp"], arm_c1_6_sum["delta_vs_arm_b_pp"])
    c1_pass = best_c1_delta >= 3.0
    c2_pass = (arm_c2_sum["delta_vs_arm_b_pp"] >= 3.0) if arm_c2_sum is not None else False
    overall_go = c1_pass or c2_pass

    report = {
        "schema_version": "kvhawk-v2.0.4-inkling2-n50-c1-c2-gate",
        "model_id": args.model_id,
        "dataset_id": DATASET_ID,
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "model_load_seconds": round(load_s, 2),
            "weights_vram_gib": weights_vram_gib,
            "cpu_offload_params": 0,
            "run_wall_seconds": round(run_wall_s, 2),
        },
        "architecture_geometry": {
            "num_physical_layers": geo.num_physical_layers,
            "num_virtual_layers": geo.num_virtual_layers,
            "global_nope_cache_indices": global_indices,
            "num_global_nope_layers": len(global_indices),
            "num_swa_layers": len(geo.sliding_attention_cache_indices()),
            "sliding_window_size": geo.sliding_window_size,
            "num_kv_heads": geo.num_key_value_heads,
            "head_dim": geo.head_dim,
        },
        "dataset_summary": {
            "n_tasks": N,
            "min_tokens_actual": min(r["total_tokens"] for r in per_task),
            "max_tokens_actual": max(r["total_tokens"] for r in per_task),
            "mean_tokens_actual": round(statistics.mean(r["total_tokens"] for r in per_task), 1),
            "truncated_tasks": 0,
        },
        "go_nogo_gate": {
            "threshold_delta_pp": 3.0,
            "arm_c1_cyclic4_delta_pp": arm_c1_4_sum["delta_vs_arm_b_pp"],
            "arm_c1_full6_delta_pp": arm_c1_6_sum["delta_vs_arm_b_pp"],
            "arm_c2_delta_pp": arm_c2_sum["delta_vs_arm_b_pp"] if arm_c2_sum is not None else None,
            "arm_c1_pass": c1_pass,
            "arm_c2_pass": c2_pass if arm_c2_sum is not None else None,
            "verdict": "GO" if overall_go else "NO-GO",
        },
        "summary": {
            "arm_b_control_3bit": arm_b_sum,
            "arm_c1_cyclic4": arm_c1_4_sum,
            "arm_c1_full6": arm_c1_6_sum,
            "arm_c2_reasoning5": arm_c2_sum,
        },
        "domain_breakdown": domain_breakdown,
        "per_task": per_task,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"Wrote full N={N} report -> {out_path}")
    c2_tail = (
        f" | Arm C2(5-low)={arm_c2_sum['correct']}/{N} ({arm_c2_sum['accuracy_pct']}%, {arm_c2_sum['delta_vs_arm_b_pp']:+.1f}pp, p={arm_c2_sum['mcnemar_pvalue_vs_b']})"
        if arm_c2_sum is not None
        else ""
    )
    _log(
        f"FINAL N={N} VERDICT={report['go_nogo_gate']['verdict']} | "
        f"Arm B={arm_b_sum['correct']}/{N} ({arm_b_sum['accuracy_pct']}%) | "
        f"Arm C1(4-cyc)={arm_c1_4_sum['correct']}/{N} ({arm_c1_4_sum['accuracy_pct']}%, {arm_c1_4_sum['delta_vs_arm_b_pp']:+.1f}pp, p={arm_c1_4_sum['mcnemar_pvalue_vs_b']}) | "
        f"Arm C1(6-full)={arm_c1_6_sum['correct']}/{N} ({arm_c1_6_sum['accuracy_pct']}%, {arm_c1_6_sum['delta_vs_arm_b_pp']:+.1f}pp, p={arm_c1_6_sum['mcnemar_pvalue_vs_b']})"
        f"{c2_tail}"
    )


if __name__ == "__main__":
    main()
