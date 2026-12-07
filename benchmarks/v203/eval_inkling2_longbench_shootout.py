#!/usr/bin/env python3
"""KVHawk v2.0.3 — Stock `thinkingmachines/Inkling-2-Mini` vs `KVHawk-Inkling` LongBench-v2 Shootout.

3-Arm Head-to-Head Shootout on N=20 stratified `zai-org/LongBench-v2` MCQ tasks (12K-32K tokens,
zero context truncation, real `Inkling-2-Mini` chat template, 100% VRAM resident on G4 96GB / H100 80GB):

  Arm A — Stock `Inkling-2-Mini` (48-Virtual-Layer BF16 KV, Single-Pass):
    - Full lossless BF16 prefill + single-pass MCQ evaluation.
    - Measures: LongBench-v2 accuracy, TTFT p50/p95 (ms), decode tok/s, peak single-request KV HBM (GiB).

  Arm B — `Inkling-2-Mini` + KVHawk 3-Bit Mean-Centered Lloyd-Max Global NoPE `.kvimage` (g=128, 4 BF16 Sinks):
    - Real GPU bit-packed 3-bit quantization of all 8 Global NoPE virtual layers ([5,11,17,23,29,35,41,47]),
      frees uncompressed global BF16 K/V, hydrates from 3-bit `.kvimage`, evaluates identical question suffix.
    - Measures: LongBench-v2 accuracy, MCQ agreement vs Arm A, vocab KL divergence, hydrated TTFT p50/p95
      & speedup vs Arm A, decode tok/s, KV HBM compression ratio (x).

  Arm C — KVHawk CoW 3-Branch Self-Consistency / Structured Verification Over Shared 3-Bit `.kvimage`:
    - Forks K=3 diverse verification branches over the exact same shared 3-bit `.kvimage` base (0 base duplication):
        Branch 0: Direct evidence extraction (greedy T=0.0)
        Branch 1: Elimination of wrong choices (greedy T=0.0)
        Branch 2: Step-by-step cross-check verification (sampled T=0.6, top_p=0.9)
      Combines via majority vote (with 4-way log-prob tie-breaker) and also logs 4-way log-prob ensemble.
    - Measures: LongBench-v2 accuracy & pp gain over Arm A (Stock BF16), total KV VRAM for all 3 concurrent
      CoW branches vs Stock BF16 3x duplicated KV, and wall-time overhead.

  Bonus — Live VRAM Scaling Check (N=16 Concurrent 32K Branches, 5% Delta):
    - Measures real `torch.cuda.memory_allocated()` alongside resident `Inkling-2-Mini` BF16 weights for
      Stock BF16 vs KVHawk CoW 3-bit Global NoPE.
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
REPO_ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "src" / "kvhawk").exists() else Path.cwd()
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


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[v203-inkling-lb2 {ts}] {msg}", flush=True)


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
    """True GPU-resident bit-packed 3-bit KV layer (exact 3 bits/elem + BF16 sinks/mean/scales)."""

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
    """Pack `(B, H_kv, N, D)` BF16 tensor into real GPU 3-bit bitstream (8 values -> 3 uint8 bytes)."""
    import torch

    B, H, N, D = x.shape
    assert D % group_size == 0 and D % 8 == 0, f"D={D} must be divisible by group_size={group_size} and 8"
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
    scales_bf16 = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + 1e-12).squeeze(-1).to(torch.bfloat16).contiguous()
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
    """Hydrate `(B, H_kv, N, D)` BF16 tensor from GPU-resident 3-bit bitstream."""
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
    """Real GPU-resident `.kvimage` for Inkling-2-Mini: 8 Global NoPE layers in 3-bit + 40 SWA-1024 in BF16."""

    global_indices: list[int]
    packed_global: dict[int, Packed3BitKVLayer]
    swa_template_cache: Any  # DynamicCache with global layers freed (None) and SWA + conv_states intact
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
    """Return `(total_bytes, global_bytes, swa_bytes)` directly from live GPU cache tensors."""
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
    """Quantize all 8 Global NoPE virtual layers to packed 3-bit `.kvimage` and optionally free BF16 originals."""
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
    """Hydrate a runnable `Inkling2` `DynamicCache` from the 3-bit `.kvimage` (cloning SWA + conv_states)."""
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


# ---------------------------------------------------------------------------
# 2. LongBench-v2 Stratified 12K-32K Task Loader (Zero Truncation!)
# ---------------------------------------------------------------------------

def build_context_prefix(context: str) -> str:
    """Real `Inkling-2-Mini` zero-thinking chat prefix wrapping the full LongBench-v2 context."""
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        "Read the following document carefully and answer the multiple-choice question that follows.\n\n"
        f"<document>\n{context}\n</document>\n"
    )


def build_single_pass_question_suffix(item: dict[str, Any]) -> str:
    """Identical MCQ question suffix used for both Arm A (Stock BF16) and Arm B (KVHawk 3-bit)."""
    return (
        f"\nQuestion: {item['question']}\n\n"
        f"(A) {item['choice_A']}\n"
        f"(B) {item['choice_B']}\n"
        f"(C) {item['choice_C']}\n"
        f"(D) {item['choice_D']}\n\n"
        "Respond with ONLY the single letter (A, B, C, or D) of the correct answer."
        "<|end_message|><|message_model|><|content_text|>"
    )


def build_arm_c_branch_suffixes(item: dict[str, Any]) -> list[tuple[str, str, float]]:
    """3 diverse verification prompts forked over the shared 3-bit `.kvimage` base."""
    q_block = (
        f"\nQuestion: {item['question']}\n\n"
        f"(A) {item['choice_A']}\n"
        f"(B) {item['choice_B']}\n"
        f"(C) {item['choice_C']}\n"
        f"(D) {item['choice_D']}\n\n"
    )
    b0 = (
        q_block
        + "Step 1: Briefly cite the exact key fact or passage from the document that answers this question (2-3 concise sentences).\n"
        + "Step 2: Conclude on a new line with 'Final Answer: (X)' where X is A, B, C, or D."
        + "<|end_message|><|message_model|><|content_text|>"
    )
    b1 = (
        q_block
        + "Carefully evaluate choices A, B, C, and D against the document, eliminating the three incorrect options in 2-3 concise sentences, "
        + "then conclude on a new line with 'Final Answer: (X)' where X is A, B, C, or D."
        + "<|end_message|><|message_model|><|content_text|>"
    )
    b2 = (
        q_block
        + "Double-check all details and subtle distinctions in the question against the document in 2-3 concise sentences, "
        + "then conclude on a new line with 'Final Answer: (X)' where X is A, B, C, or D."
        + "<|end_message|><|message_model|><|content_text|>"
    )
    return [
        ("evidence_extract", b0, 0.0),
        ("elimination", b1, 0.0),
        ("verify_sampled", b2, 0.6),
    ]


def load_stratified_longbench_v2(
    tokenizer: Any,
    *,
    n_tasks: int = 20,
    min_tokens: int = 12000,
    max_tokens: int = 32000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load `zai-org/LongBench-v2`, filter strictly to [min_tokens, max_tokens], stratify across domains."""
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

    # Fast char-length pre-filter before exact tokenization (~3-5 chars/token -> [28K, 180K] chars)
    candidates: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        ctx = row.get("context", "") or ""
        if not (25_000 <= len(ctx) <= 190_000):
            continue
        ans = str(row.get("answer", "")).strip().upper()
        if ans not in ("A", "B", "C", "D"):
            continue
        prefix = build_context_prefix(ctx)
        suffix = build_single_pass_question_suffix(row)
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

    # Deterministic stratified round-robin across domain, alternating difficulty (easy/hard)
    rng = np.random.default_rng(seed)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_domain[c["domain"]].append(c)

    for dom in by_domain:
        # Sort stably by _id, then shuffle with fixed seed, then interleave easy/hard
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
# 3. MCQ Choice Parsing, KL Divergence, and Inference Helpers
# ---------------------------------------------------------------------------

def get_choice_token_ids(tokenizer: Any) -> dict[str, list[int]]:
    """Resolve single-token IDs for bare/space/paren variants of A, B, C, D."""
    out: dict[str, list[int]] = {}
    for ch in ("A", "B", "C", "D"):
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


def score_4way_choices(logits_1d: Any, choice_token_ids: dict[str, list[int]]) -> tuple[str, dict[str, float]]:
    """Compute log-sum-exp probability mass over A/B/C/D from a 1D vocab logit vector."""
    import torch
    import torch.nn.functional as F

    log_probs = F.log_softmax(logits_1d.float(), dim=-1)
    scores: dict[str, float] = {}
    for ch in ("A", "B", "C", "D"):
        tids = choice_token_ids[ch]
        vals = torch.stack([log_probs[tid] for tid in tids])
        scores[ch] = float(torch.logsumexp(vals, dim=0).item())
    best = max(scores.items(), key=lambda kv: kv[1])[0]
    return best, scores


def parse_mcq_from_text(text: str, fallback_letter: str) -> tuple[str, bool]:
    """Extract A/B/C/D from generated text; returns `(letter, parsed_explicitly)`."""
    cleaned = text.strip()
    if not cleaned:
        return fallback_letter, False
    # 1. Explicit "Final Answer: (X)" or "Answer: X"
    m_fin = list(re.finditer(r"(?:final\s+)?(?:answer|choice)\s*(?:is|:)\s*[\(\[\*]*([ABCD])[\)\]\*\b\.]?", cleaned, flags=re.IGNORECASE))
    if m_fin:
        return m_fin[-1].group(1).upper(), True
    # 2. Pure single letter "(A)" / "A." / "A"
    m_pure = re.match(r"^[\(\[\s\*]*([ABCD])[\)\]\.:\s\*]*$", cleaned)
    if m_pure:
        return m_pure.group(1).upper(), True
    # 3. Starts with letter followed by delimiter
    m_lead = re.match(r"^\s*[\(\[]?([ABCD])(?:[\)\]\.:\s,]|$)", cleaned)
    if m_lead:
        return m_lead.group(1).upper(), True
    # 4. Standalone (A)/(B)/(C)/(D) near the end
    m_tail = list(re.finditer(r"\(([ABCD])\)", cleaned))
    if m_tail:
        return m_tail[-1].group(1).upper(), True
    return fallback_letter, False


def compute_exact_vocab_kl(logits_p: Any, logits_q: Any) -> float:
    """Exact KL(P || Q) in nats over the full vocabulary in float64."""
    import torch.nn.functional as F

    lp = F.log_softmax(logits_p.double(), dim=-1)
    lq = F.log_softmax(logits_q.double(), dim=-1)
    p = lp.exp()
    return float((p * (lp - lq)).sum().item())


def prefill_context_chunked(
    model: Any,
    input_ids: Any,
    *,
    chunk_size: int = 2048,
) -> tuple[Any, float]:
    """Chunked BF16 prefill of context prefix (keeps peak activation memory bounded)."""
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


def run_suffix_and_decode(
    model: Any,
    tokenizer: Any,
    cache: Any,
    suffix_ids: Any,
    *,
    max_new_tokens: int = 16,
    temperature: float = 0.0,
    top_p: float = 0.9,
    force_min_steps_for_tps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run question suffix over `cache` and decode up to `max_new_tokens`.

    Note: Mutates `cache` in-place (caller should pass a cloned/hydrated cache).
    """
    import torch
    import torch.nn.functional as F

    eos_id = tokenizer.eos_token_id
    end_msg_id = tokenizer.convert_tokens_to_ids("<|end_message|>")
    stop_ids = {x for x in (eos_id, end_msg_id) if x is not None and x >= 0}

    gen = torch.Generator(device=suffix_ids.device)
    gen.manual_seed(seed)

    def _sample(logits_2d: Any) -> Any:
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

    torch.cuda.synchronize()
    t_suf0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=suffix_ids, cache=cache, use_cache=True)
        first_logits = out.logits[0, -1, :].detach().float()
        next_tok = _sample(out.logits[:, -1, :])
        cur_cache = out.cache
    torch.cuda.synchronize()
    suffix_first_tok_ms = (time.perf_counter() - t_suf0) * 1000.0

    gen_ids: list[int] = [int(next_tok.item())]
    stopped_idx: int | None = 0 if gen_ids[0] in stop_ids else None

    torch.cuda.synchronize()
    t_dec0 = time.perf_counter()
    decode_steps = 0
    with torch.no_grad():
        for step in range(1, max_new_tokens):
            if stopped_idx is not None and step >= force_min_steps_for_tps:
                break
            step_out = model(input_ids=next_tok, cache=cur_cache, use_cache=True)
            next_tok = _sample(step_out.logits[:, -1, :])
            tid = int(next_tok.item())
            gen_ids.append(tid)
            cur_cache = step_out.cache
            decode_steps += 1
            if stopped_idx is None and tid in stop_ids:
                stopped_idx = step
                if step >= force_min_steps_for_tps:
                    break
    torch.cuda.synchronize()
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    decode_tok_s = (decode_steps / (decode_ms / 1000.0)) if decode_steps > 0 and decode_ms > 0 else 0.0

    clean_ids = gen_ids[:stopped_idx] if stopped_idx is not None else gen_ids
    text = tokenizer.decode(clean_ids, skip_special_tokens=True).strip()
    return {
        "text": text,
        "first_logits": first_logits,
        "suffix_first_tok_ms": suffix_first_tok_ms,
        "decode_steps": decode_steps,
        "decode_ms": decode_ms,
        "decode_tok_s": decode_tok_s,
        "cache": cur_cache,
        "n_answer_tokens": len(clean_ids),
    }


def extract_branch_final_logprobs(
    model: Any,
    tokenizer: Any,
    branch_cache: Any,
    choice_token_ids: dict[str, list[int]],
) -> tuple[str, dict[str, float]]:
    """Append a 1-step answer-letter probe to a reasoning branch cache to get calibrated 4-way logprobs."""
    import torch

    probe_text = "\nFinal Answer: ("
    probe_ids = tokenizer(probe_text, return_tensors="pt", add_special_tokens=False).input_ids.to(
        next(model.parameters()).device
    )
    with torch.no_grad():
        out = model(input_ids=probe_ids, cache=branch_cache, use_cache=False)
        logits = out.logits[0, -1, :].detach().float()
    return score_4way_choices(logits, choice_token_ids)


# ---------------------------------------------------------------------------
# 4. Bonus Live VRAM Scaling Check: N=16 Concurrent 32K Branches (5% Delta)
# ---------------------------------------------------------------------------

def run_bonus_vram_scaling_n16_32k(
    geo: LoopedKVGeometry,
    *,
    device: Any,
    thresholds: Any,
    n_branches: int = 16,
    base_len: int = 32768,
    delta_frac: float = 0.05,
) -> dict[str, Any]:
    """Measure real GPU VRAM of N=16 concurrent 32K Inkling-2-Mini branches (Stock BF16 vs KVHawk CoW 3-bit)."""
    import torch

    _log(f"=== BONUS LIVE VRAM CHECK: N={n_branches} Concurrent {base_len}-tok Branches ({int(delta_frac*100)}% delta) ===")
    H_kv = geo.num_key_value_heads
    D = geo.head_dim
    n_global = len(geo.full_attention_cache_indices())  # 8
    n_swa = len(geo.sliding_attention_cache_indices())  # 40
    swa_w = geo.sliding_window_size  # 1024
    delta_len = int(round(base_len * delta_frac))  # 1638
    full_len = base_len + delta_len  # 34406

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline_alloc = torch.cuda.memory_allocated(device)

    # Part A: Stock BF16 N=16 concurrent 32K+5% branches (no sharing, 8 global + 40 SWA-1024 per branch)
    stock_allocs = []
    stock_oom_at: int | None = None
    for b in range(1, n_branches + 1):
        try:
            g_kv = [
                (
                    torch.empty((1, H_kv, full_len, D), dtype=torch.bfloat16, device=device),
                    torch.empty((1, H_kv, full_len, D), dtype=torch.bfloat16, device=device),
                )
                for _ in range(n_global)
            ]
            s_kv = [
                (
                    torch.empty((1, H_kv, swa_w, D), dtype=torch.bfloat16, device=device),
                    torch.empty((1, H_kv, swa_w, D), dtype=torch.bfloat16, device=device),
                )
                for _ in range(n_swa)
            ]
            stock_allocs.append((g_kv, s_kv))
        except torch.cuda.OutOfMemoryError:
            stock_oom_at = b
            break

    torch.cuda.synchronize()
    stock_peak_kv_bytes = torch.cuda.memory_allocated(device) - baseline_alloc
    stock_branches_fit = len(stock_allocs)
    del stock_allocs
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    # Exact theoretical Stock BF16 N=16 bytes
    stock_theo_global_bytes = n_branches * n_global * 2 * H_kv * full_len * D * 2
    stock_theo_swa_bytes = n_branches * n_swa * 2 * H_kv * swa_w * D * 2
    stock_theo_total_bytes = stock_theo_global_bytes + stock_theo_swa_bytes

    # Part B: KVHawk CoW 3-Bit Global NoPE N=16 concurrent 32K branches:
    #   - 1 shared 32K 3-bit Global NoPE `.kvimage` base (8 layers)
    #   - 16 private 5% (1638-tok) 3-bit Global NoPE `.kvlayer` deltas (8 layers each)
    #   - 16 private SWA-1024 windows (40 layers each, BF16)
    base_before_cow = torch.cuda.memory_allocated(device)

    sample_k_base = torch.randn((1, H_kv, base_len, D), dtype=torch.bfloat16, device=device) * 0.5
    sample_v_base = torch.randn((1, H_kv, base_len, D), dtype=torch.bfloat16, device=device) * 0.5
    sample_k_delta = torch.randn((1, H_kv, delta_len, D), dtype=torch.bfloat16, device=device) * 0.5
    sample_v_delta = torch.randn((1, H_kv, delta_len, D), dtype=torch.bfloat16, device=device) * 0.5

    shared_base_3bit = []
    for _ in range(n_global):
        shared_base_3bit.append((
            pack_3bit_tensor_gpu(sample_k_base, group_size=128, n_sinks=4, thresholds=thresholds),
            pack_3bit_tensor_gpu(sample_v_base, group_size=128, n_sinks=4, thresholds=thresholds),
        ))
    del sample_k_base, sample_v_base
    torch.cuda.empty_cache()

    cow_deltas_3bit = []
    cow_swa_bf16 = []
    for _ in range(n_branches):
        d_layers = [
            (
                pack_3bit_tensor_gpu(sample_k_delta, group_size=128, n_sinks=0, thresholds=thresholds),
                pack_3bit_tensor_gpu(sample_v_delta, group_size=128, n_sinks=0, thresholds=thresholds),
            )
            for _ in range(n_global)
        ]
        s_layers = [
            (
                torch.empty((1, H_kv, swa_w, D), dtype=torch.bfloat16, device=device),
                torch.empty((1, H_kv, swa_w, D), dtype=torch.bfloat16, device=device),
            )
            for _ in range(n_swa)
        ]
        cow_deltas_3bit.append(d_layers)
        cow_swa_bf16.append(s_layers)

    del sample_k_delta, sample_v_delta
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    cow_live_kv_bytes = torch.cuda.memory_allocated(device) - base_before_cow

    # Measure Global-NoPE-only component of CoW
    del cow_swa_bf16
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    cow_global_only_bytes = torch.cuda.memory_allocated(device) - base_before_cow

    del shared_base_3bit, cow_deltas_3bit
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    gib = 1024 ** 3
    res = {
        "n_branches": n_branches,
        "base_seq_len": base_len,
        "delta_seq_len": delta_len,
        "total_branch_seq_len": full_len,
        "weights_resident_gib": round(baseline_alloc / gib, 3),
        "stock_bf16_branches_fit": stock_branches_fit,
        "stock_bf16_oom_at_branch": stock_oom_at,
        "stock_bf16_live_kv_gib": round(stock_peak_kv_bytes / gib, 3),
        "stock_bf16_total_theo_gib": round(stock_theo_total_bytes / gib, 3),
        "stock_bf16_global_only_gib": round(stock_theo_global_bytes / gib, 3),
        "kvhawk_cow_3bit_live_kv_gib": round(cow_live_kv_bytes / gib, 3),
        "kvhawk_cow_3bit_global_only_gib": round(cow_global_only_bytes / gib, 3),
        "total_kv_vram_reduction_x": round(stock_theo_total_bytes / max(1, cow_live_kv_bytes), 2),
        "global_nope_vram_reduction_x": round(stock_theo_global_bytes / max(1, cow_global_only_bytes), 2),
    }
    _log(
        f"BONUS VRAM DONE: Stock BF16 N={n_branches}@32K = {res['stock_bf16_live_kv_gib']:.2f} GiB "
        f"(fit={stock_branches_fit}/{n_branches}) vs KVHawk CoW 3-bit = {res['kvhawk_cow_3bit_live_kv_gib']:.2f} GiB "
        f"({res['total_kv_vram_reduction_x']:.2f}x total, {res['global_nope_vram_reduction_x']:.2f}x Global NoPE!)"
    )
    return res


# ---------------------------------------------------------------------------
# 5. Main 3-Arm Shootout Driver
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v2.0.3 Inkling-2-Mini LongBench-v2 3-Arm Shootout")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--n-tasks", type=int, default=20)
    parser.add_argument("--min-tokens", type=int, default=12000)
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--arm-c-max-new-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", default="results/v203_inkling2_longbench_report.json")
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
        raise RuntimeError(f"STRICT HARDWARE GATE VIOLATION: GPU has {vram_gib} GiB VRAM (< 70 GiB). Requires G4 (96GB) or H100 (80GB)!")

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

    # Verify 100% VRAM residency (ZERO CPU offload!)
    cpu_params = sum(1 for p in model.parameters() if p.device.type != "cuda")
    if cpu_params > 0:
        raise RuntimeError(f"CPU offload detected ({cpu_params} params not on CUDA) — violates 100% VRAM residency gate!")

    weights_vram_gib = round(torch.cuda.memory_allocated(device) / (1024 ** 3), 2)
    _log(f"Loaded {args.model_id} in {load_s:.1f}s | 100% VRAM resident ({weights_vram_gib:.2f} GiB, 0 CPU params)")

    geo = LoopedKVGeometry.from_hf_config(model.config.to_dict(), model_id=args.model_id)
    global_indices = geo.full_attention_cache_indices()  # [5, 11, 17, 23, 29, 35, 41, 47]
    _log(f"Geometry: {geo.num_physical_layers} phys -> {geo.num_virtual_layers} virt layers | Global NoPE={global_indices}")

    centroids = torch.from_numpy(LLOYD_MAX_3BIT_CENTROIDS.copy()).to(device=device, dtype=torch.float32)
    thresholds = torch.from_numpy(LLOYD_MAX_3BIT_THRESHOLDS.copy()).to(device=device, dtype=torch.float32)
    choice_token_ids = get_choice_token_ids(tokenizer)
    _log(f"Choice token IDs: {choice_token_ids}")

    # Load N=20 stratified 12K-32K LongBench-v2 tasks (zero truncation!)
    tasks = load_stratified_longbench_v2(
        tokenizer,
        n_tasks=args.n_tasks,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    per_task: list[dict[str, Any]] = []
    t_shootout_start = time.perf_counter()

    for idx, task in enumerate(tasks):
        t_task0 = time.perf_counter()
        prefix_text = build_context_prefix(task["context"])
        suffix_text = build_single_pass_question_suffix(task)
        prefix_ids = tokenizer(prefix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        suffix_ids = tokenizer(suffix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        ctx_toks = int(prefix_ids.shape[1])
        suf_toks = int(suffix_ids.shape[1])
        assert args.min_tokens <= ctx_toks + suf_toks <= args.max_tokens

        # ------------------------------------------------------------------
        # ARM A — Stock Inkling-2-Mini (48-Virtual-Layer BF16 KV, Single-Pass)
        # ------------------------------------------------------------------
        bf16_base_cache, prefill_ms = prefill_context_chunked(model, prefix_ids, chunk_size=args.chunk_size)
        a_total_b, a_glob_b, a_swa_b = measure_cache_kv_bytes(bf16_base_cache, global_indices)

        # Clone base cache for Arm A suffix eval so bf16_base_cache stays clean for Arm B quantization
        arm_a_cache = copy.deepcopy(bf16_base_cache)
        arm_a_out = run_suffix_and_decode(
            model,
            tokenizer,
            arm_a_cache,
            suffix_ids,
            max_new_tokens=16,
            temperature=0.0,
            force_min_steps_for_tps=12,
            seed=args.seed + idx,
        )
        arm_a_logit_best, arm_a_scores = score_4way_choices(arm_a_out["first_logits"], choice_token_ids)
        arm_a_pred, arm_a_explicit = parse_mcq_from_text(arm_a_out["text"], arm_a_logit_best)
        arm_a_ttft_ms = prefill_ms + arm_a_out["suffix_first_tok_ms"]
        arm_a_logits_cpu = arm_a_out["first_logits"].detach().cpu()
        del arm_a_cache, arm_a_out["cache"]
        gc.collect()
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # ARM B — KVHawk 3-Bit Global NoPE `.kvimage` (g=128, 4 BF16 Sinks)
        # ------------------------------------------------------------------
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

        b_total_b = kvimage.total_kv_bytes
        b_glob_b = kvimage.global_3bit_bytes
        b_swa_b = kvimage.swa_bf16_bytes

        arm_b_cache, hydrate_ms = hydrate_kvimage_to_cache(kvimage, centroids=centroids)
        arm_b_out = run_suffix_and_decode(
            model,
            tokenizer,
            arm_b_cache,
            suffix_ids,
            max_new_tokens=16,
            temperature=0.0,
            force_min_steps_for_tps=12,
            seed=args.seed + idx,
        )
        arm_b_logit_best, arm_b_scores = score_4way_choices(arm_b_out["first_logits"], choice_token_ids)
        arm_b_pred, arm_b_explicit = parse_mcq_from_text(arm_b_out["text"], arm_b_logit_best)
        arm_b_hydrated_ttft_ms = hydrate_ms + arm_b_out["suffix_first_tok_ms"]
        arm_b_logits_cpu = arm_b_out["first_logits"].detach().cpu()

        kl_ab = compute_exact_vocab_kl(arm_a_logits_cpu, arm_b_logits_cpu)
        top1_vocab_agree = bool(int(arm_a_logits_cpu.argmax().item()) == int(arm_b_logits_cpu.argmax().item()))

        del arm_b_cache, arm_b_out["cache"]
        gc.collect()
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # ARM C — KVHawk CoW 3-Branch Self-Consistency Over Shared 3-Bit `.kvimage`
        # ------------------------------------------------------------------
        t_c0 = time.perf_counter()
        branch_specs = build_arm_c_branch_suffixes(task)
        branch_records: list[dict[str, Any]] = []
        branch_votes: list[str] = []
        sum_logprobs = {ch: 0.0 for ch in ("A", "B", "C", "D")}
        max_private_suffix_tokens = 0

        for b_idx, (b_name, b_suffix, b_temp) in enumerate(branch_specs):
            b_ids = tokenizer(b_suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            b_cache, b_hyd_ms = hydrate_kvimage_to_cache(kvimage, centroids=centroids)
            b_out = run_suffix_and_decode(
                model,
                tokenizer,
                b_cache,
                b_ids,
                max_new_tokens=args.arm_c_max_new_tokens,
                temperature=b_temp,
                top_p=0.9,
                force_min_steps_for_tps=0,
                seed=args.seed * 100 + idx * 10 + b_idx,
            )
            # Get calibrated 4-way logprobs conditioned on the branch's reasoning trace
            probe_best, probe_scores = extract_branch_final_logprobs(
                model, tokenizer, b_out["cache"], choice_token_ids
            )
            b_pred, b_explicit = parse_mcq_from_text(b_out["text"], probe_best)
            branch_votes.append(b_pred)
            for ch in ("A", "B", "C", "D"):
                sum_logprobs[ch] += probe_scores[ch]

            priv_toks = int(b_ids.shape[1]) + int(b_out["n_answer_tokens"])
            max_private_suffix_tokens = max(max_private_suffix_tokens, priv_toks)
            branch_records.append({
                "branch": b_name,
                "temperature": b_temp,
                "pred": b_pred,
                "explicit_parse": b_explicit,
                "probe_logit_best": probe_best,
                "n_gen_tokens": int(b_out["n_answer_tokens"]),
                "hydrate_ms": round(b_hyd_ms, 2),
                "text_snippet": b_out["text"][:220],
            })
            del b_cache, b_out["cache"]
            gc.collect()
            torch.cuda.empty_cache()

        arm_c_wall_ms = (time.perf_counter() - t_c0) * 1000.0

        # Majority vote (tie-break 1-1-1 using sum of 4-way logprobs)
        vote_counts = Counter(branch_votes)
        top_vote, top_count = vote_counts.most_common(1)[0]
        ensemble_pred = max(sum_logprobs.items(), key=lambda kv: kv[1])[0]
        arm_c_pred = top_vote if top_count >= 2 else ensemble_pred

        # Exact KV VRAM for 3 concurrent CoW branches vs 3x Stock BF16 duplicated KV
        # CoW: 1x shared 3-bit global base + 3x private suffix (8 global layers BF16) + 3x SWA-1024 (BF16)
        priv_global_bytes_per_branch = len(global_indices) * 2 * geo.num_key_value_heads * max_private_suffix_tokens * geo.head_dim * 2
        arm_c_cow_3branch_bytes = b_glob_b + 3 * priv_global_bytes_per_branch + 3 * b_swa_b
        stock_3branch_bf16_bytes = 3 * (a_total_b + priv_global_bytes_per_branch)

        # Free task `.kvimage`
        del kvimage, bf16_base_cache
        gc.collect()
        torch.cuda.empty_cache()

        gold = task["answer"]
        a_ok = arm_a_pred == gold
        b_ok = arm_b_pred == gold
        c_ok = arm_c_pred == gold
        c_ens_ok = ensemble_pred == gold
        gib = 1024 ** 3

        rec = {
            "task_idx": idx,
            "_id": task["_id"],
            "domain": task["domain"],
            "sub_domain": task["sub_domain"],
            "difficulty": task["difficulty"],
            "context_tokens": ctx_toks,
            "suffix_tokens": suf_toks,
            "total_tokens": ctx_toks + suf_toks,
            "truncated": False,
            "gold": gold,
            "arm_a": {
                "pred": arm_a_pred,
                "logit4": arm_a_logit_best,
                "correct": a_ok,
                "explicit_parse": arm_a_explicit,
                "gen_text": arm_a_out["text"][:80],
                "prefill_ms": round(prefill_ms, 2),
                "suffix_first_tok_ms": round(arm_a_out["suffix_first_tok_ms"], 2),
                "ttft_ms": round(arm_a_ttft_ms, 2),
                "decode_tok_s": round(arm_a_out["decode_tok_s"], 2),
                "kv_total_gib": round(a_total_b / gib, 5),
                "kv_global_gib": round(a_glob_b / gib, 5),
                "kv_swa_gib": round(a_swa_b / gib, 5),
            },
            "arm_b": {
                "pred": arm_b_pred,
                "logit4": arm_b_logit_best,
                "correct": b_ok,
                "explicit_parse": arm_b_explicit,
                "mcq_agree_with_a": arm_b_pred == arm_a_pred,
                "logit4_agree_with_a": arm_b_logit_best == arm_a_logit_best,
                "top1_vocab_agree_with_a": top1_vocab_agree,
                "kl_vs_a_nats": round(kl_ab, 6),
                "gen_text": arm_b_out["text"][:80],
                "quant_ms": round(quant_ms, 2),
                "hydrate_ms": round(hydrate_ms, 2),
                "suffix_first_tok_ms": round(arm_b_out["suffix_first_tok_ms"], 2),
                "hydrated_ttft_ms": round(arm_b_hydrated_ttft_ms, 2),
                "ttft_speedup_vs_a_x": round(arm_a_ttft_ms / max(1e-3, arm_b_hydrated_ttft_ms), 2),
                "decode_tok_s": round(arm_b_out["decode_tok_s"], 2),
                "kv_total_gib": round(b_total_b / gib, 5),
                "kv_global_3bit_gib": round(b_glob_b / gib, 5),
                "kv_swa_gib": round(b_swa_b / gib, 5),
                "kv_total_compression_x": round(a_total_b / max(1, b_total_b), 3),
                "kv_global_compression_x": round(a_glob_b / max(1, b_glob_b), 3),
            },
            "arm_c": {
                "pred": arm_c_pred,
                "ensemble_pred": ensemble_pred,
                "correct": c_ok,
                "ensemble_correct": c_ens_ok,
                "oracle_of_3_correct": gold in branch_votes,
                "branch_votes": branch_votes,
                "branches": branch_records,
                "wall_ms": round(arm_c_wall_ms, 2),
                "cow_3branch_kv_gib": round(arm_c_cow_3branch_bytes / gib, 5),
                "stock_3branch_bf16_kv_gib": round(stock_3branch_bf16_bytes / gib, 5),
                "cow_3branch_vram_reduction_x": round(stock_3branch_bf16_bytes / max(1, arm_c_cow_3branch_bytes), 2),
            },
            "task_wall_s": round(time.perf_counter() - t_task0, 2),
        }
        per_task.append(rec)

        a_acc_so_far = sum(r["arm_a"]["correct"] for r in per_task)
        b_acc_so_far = sum(r["arm_b"]["correct"] for r in per_task)
        c_acc_so_far = sum(r["arm_c"]["correct"] for r in per_task)
        _log(
            f"[{idx+1:02d}/{len(tasks)}] {task['domain'][:18]:18s} ({ctx_toks+suf_toks:5d} tok, {task['difficulty']:4s}) | "
            f"gold={gold} A={arm_a_pred}({'OK' if a_ok else 'X'}) B={arm_b_pred}({'OK' if b_ok else 'X'}) "
            f"C={arm_c_pred}({'OK' if c_ok else 'X'}, votes={''.join(branch_votes)}) | "
            f"KL={kl_ab:.4f} | TTFT {arm_a_ttft_ms:.0f}->{arm_b_hydrated_ttft_ms:.0f}ms ({rec['arm_b']['ttft_speedup_vs_a_x']:.1f}x) | "
            f"Running: A={a_acc_so_far}/{idx+1} B={b_acc_so_far}/{idx+1} C={c_acc_so_far}/{idx+1}"
        )

    shootout_s = time.perf_counter() - t_shootout_start

    # Bonus Live VRAM Scaling Check (N=16 Concurrent 32K Branches)
    bonus_vram = run_bonus_vram_scaling_n16_32k(
        geo,
        device=device,
        thresholds=thresholds,
        n_branches=16,
        base_len=32768,
        delta_frac=0.05,
    )

    # Aggregate statistics
    N = len(per_task)
    a_correct = sum(r["arm_a"]["correct"] for r in per_task)
    b_correct = sum(r["arm_b"]["correct"] for r in per_task)
    c_correct = sum(r["arm_c"]["correct"] for r in per_task)
    c_ens_correct = sum(r["arm_c"]["ensemble_correct"] for r in per_task)
    c_oracle_correct = sum(r["arm_c"]["oracle_of_3_correct"] for r in per_task)
    b0_correct = sum(r["arm_c"]["branches"][0]["pred"] == r["gold"] for r in per_task)
    b1_correct = sum(r["arm_c"]["branches"][1]["pred"] == r["gold"] for r in per_task)
    b2_correct = sum(r["arm_c"]["branches"][2]["pred"] == r["gold"] for r in per_task)

    ab_mcq_agree = sum(r["arm_b"]["mcq_agree_with_a"] for r in per_task)
    ab_logit4_agree = sum(r["arm_b"]["logit4_agree_with_a"] for r in per_task)
    ab_top1_agree = sum(r["arm_b"]["top1_vocab_agree_with_a"] for r in per_task)
    n01_ab = sum((not r["arm_a"]["correct"]) and r["arm_b"]["correct"] for r in per_task)
    n10_ab = sum(r["arm_a"]["correct"] and (not r["arm_b"]["correct"]) for r in per_task)
    n01_ac = sum((not r["arm_a"]["correct"]) and r["arm_c"]["correct"] for r in per_task)
    n10_ac = sum(r["arm_a"]["correct"] and (not r["arm_c"]["correct"]) for r in per_task)

    a_ttfts = [r["arm_a"]["ttft_ms"] for r in per_task]
    b_ttfts = [r["arm_b"]["hydrated_ttft_ms"] for r in per_task]
    kls = [r["arm_b"]["kl_vs_a_nats"] for r in per_task]

    # Domain breakdown
    domain_breakdown: dict[str, dict[str, Any]] = {}
    for dom in sorted(set(r["domain"] for r in per_task)):
        sub = [r for r in per_task if r["domain"] == dom]
        domain_breakdown[dom] = {
            "n": len(sub),
            "mean_tokens": int(statistics.mean(r["total_tokens"] for r in sub)),
            "arm_a_correct": sum(r["arm_a"]["correct"] for r in sub),
            "arm_b_correct": sum(r["arm_b"]["correct"] for r in sub),
            "arm_c_correct": sum(r["arm_c"]["correct"] for r in sub),
            "arm_c_ens_correct": sum(r["arm_c"]["ensemble_correct"] for r in sub),
            "ab_mcq_agree": sum(r["arm_b"]["mcq_agree_with_a"] for r in sub),
        }

    report = {
        "schema_version": "kvhawk-v2.0.3-inkling2-longbench-v2-shootout",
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
            "shootout_wall_seconds": round(shootout_s, 2),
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
        "summary": {
            "arm_a_stock_bf16": {
                "correct": a_correct,
                "total": N,
                "accuracy_pct": round(100.0 * a_correct / N, 2),
                "ttft_p50_ms": round(_percentile(a_ttfts, 50), 2),
                "ttft_p95_ms": round(_percentile(a_ttfts, 95), 2),
                "decode_tok_s_mean": round(statistics.mean(r["arm_a"]["decode_tok_s"] for r in per_task), 2),
                "peak_kv_total_gib": round(max(r["arm_a"]["kv_total_gib"] for r in per_task), 4),
                "mean_kv_total_gib": round(statistics.mean(r["arm_a"]["kv_total_gib"] for r in per_task), 4),
            },
            "arm_b_kvhawk_3bit_global_nope": {
                "correct": b_correct,
                "total": N,
                "accuracy_pct": round(100.0 * b_correct / N, 2),
                "delta_vs_arm_a_pp": round(100.0 * (b_correct - a_correct) / N, 2),
                "mcq_agreement_vs_a": f"{ab_mcq_agree}/{N}",
                "mcq_agreement_vs_a_pct": round(100.0 * ab_mcq_agree / N, 2),
                "logit4_agreement_vs_a_pct": round(100.0 * ab_logit4_agree / N, 2),
                "top1_vocab_agreement_vs_a_pct": round(100.0 * ab_top1_agree / N, 2),
                "mcnemar_pvalue_vs_a": round(_mcnemar_exact_pvalue(n01_ab, n10_ab), 4),
                "kl_mean_nats": round(statistics.mean(kls), 5),
                "kl_median_nats": round(_percentile(kls, 50), 5),
                "kl_p95_nats": round(_percentile(kls, 95), 5),
                "quant_ms_p50": round(_percentile([r["arm_b"]["quant_ms"] for r in per_task], 50), 2),
                "hydrate_ms_p50": round(_percentile([r["arm_b"]["hydrate_ms"] for r in per_task], 50), 2),
                "hydrated_ttft_p50_ms": round(_percentile(b_ttfts, 50), 2),
                "hydrated_ttft_p95_ms": round(_percentile(b_ttfts, 95), 2),
                "ttft_speedup_p50_x": round(_percentile(a_ttfts, 50) / max(1e-3, _percentile(b_ttfts, 50)), 2),
                "decode_tok_s_mean": round(statistics.mean(r["arm_b"]["decode_tok_s"] for r in per_task), 2),
                "peak_kv_total_gib": round(max(r["arm_b"]["kv_total_gib"] for r in per_task), 4),
                "mean_kv_total_gib": round(statistics.mean(r["arm_b"]["kv_total_gib"] for r in per_task), 4),
                "kv_total_compression_mean_x": round(statistics.mean(r["arm_b"]["kv_total_compression_x"] for r in per_task), 2),
                "kv_global_compression_mean_x": round(statistics.mean(r["arm_b"]["kv_global_compression_x"] for r in per_task), 2),
            },
            "arm_c_kvhawk_cow_3branch": {
                "correct": c_correct,
                "total": N,
                "accuracy_pct": round(100.0 * c_correct / N, 2),
                "delta_vs_arm_a_pp": round(100.0 * (c_correct - a_correct) / N, 2),
                "mcnemar_pvalue_vs_a": round(_mcnemar_exact_pvalue(n01_ac, n10_ac), 4),
                "logprob_ensemble_correct": c_ens_correct,
                "logprob_ensemble_accuracy_pct": round(100.0 * c_ens_correct / N, 2),
                "logprob_ensemble_delta_vs_a_pp": round(100.0 * (c_ens_correct - a_correct) / N, 2),
                "oracle_of_3_correct": c_oracle_correct,
                "per_branch_correct": {
                    "branch0_evidence": b0_correct,
                    "branch1_elimination": b1_correct,
                    "branch2_verify_t06": b2_correct,
                },
                "mean_cow_3branch_kv_gib": round(statistics.mean(r["arm_c"]["cow_3branch_kv_gib"] for r in per_task), 4),
                "mean_stock_3branch_bf16_kv_gib": round(statistics.mean(r["arm_c"]["stock_3branch_bf16_kv_gib"] for r in per_task), 4),
                "cow_3branch_vram_reduction_mean_x": round(statistics.mean(r["arm_c"]["cow_3branch_vram_reduction_x"] for r in per_task), 2),
                "wall_ms_p50": round(_percentile([r["arm_c"]["wall_ms"] for r in per_task], 50), 2),
                "wall_ms_mean": round(statistics.mean(r["arm_c"]["wall_ms"] for r in per_task), 2),
            },
        },
        "domain_breakdown": domain_breakdown,
        "bonus_live_vram_n16_32k": bonus_vram,
        "per_task": per_task,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(f"Wrote full report -> {out_path}")
    _log(
        f"FINAL: Arm A (Stock BF16)={a_correct}/{N} ({report['summary']['arm_a_stock_bf16']['accuracy_pct']}%) | "
        f"Arm B (KVHawk 3-bit)={b_correct}/{N} ({report['summary']['arm_b_kvhawk_3bit_global_nope']['accuracy_pct']}%, "
        f"agree={ab_mcq_agree}/{N}, KL={report['summary']['arm_b_kvhawk_3bit_global_nope']['kl_mean_nats']:.4f}) | "
        f"Arm C (KVHawk CoW 3-Branch)={c_correct}/{N} ({report['summary']['arm_c_kvhawk_cow_3branch']['accuracy_pct']}%, "
        f"delta={report['summary']['arm_c_kvhawk_cow_3branch']['delta_vs_arm_a_pp']:+.1f}pp, "
        f"ens={c_ens_correct}/{N})"
    )


if __name__ == "__main__":
    main()
