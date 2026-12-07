#!/usr/bin/env python3
"""KVHawk v2.5.0 — Official `zai-org/LongBench-v2` (`503/503`) `>66.9%` Push on `thinkingmachines/Inkling-2-Mini`.

Combines four proven KVHawk + Inkling-2-Mini architectural levers over ONE shared
3-bit Mean-Centered Lloyd-Max Global NoPE `.kvimage` (`g=128`, 4 BF16 sinks across
virtual layers `[5, 11, 17, 23, 29, 35, 41, 47]`, `5.12x` compression):

  1. 256K NoPE Context (`--max-context-tokens 256000`, `1.84 GiB` 3-bit `.kvimage`):
     Eliminates truncation on 399/503 (79.3%) of LongBench-v2 (vs 274/503 in v2.0.7),
     fitting cleanly in pure BF16 on BOTH `A100-SXM4-80GB` (~63 GiB) and Blackwell `G4` 96GB.
  2. Exact Split-FlashAttention-2 + Near-RelBias-Sink + `grouped_mm` MoE + `logits_to_keep=1`:
     Zero-approximation O(N) attention on BOTH chunked prefill AND every autoregressive decode step.
  3. Shared-System-Prefix Template Fidelity:
     Document lives in `<|message_system|>`, while `Thinking effort level: 0` vs `0.9`
     is emitted in the suffix — allowing ALL 4 arms to reuse the EXACT SAME 3-bit `.kvimage`
     with ZERO re-prefill:
       - Arm B     : `Thinking effort: 0`, single-pass `rot0_ABCD` (256K baseline).
       - Arm C1(4) : `Thinking effort: 0`, 4-cyclic zero-decode CoW ensemble (`ABCD/BCDA/CDAB/DABC`).
       - Arm T1    : Native `Thinking effort: 0.9` (`high`), single-pass `rot0_ABCD` over 3-bit `.kvimage`.
       - Arm T-CoW : KVHawk Adaptive Cyclic-Permuted Thinking Ensemble over the EXACT SAME 3-bit `.kvimage`:
                     * Early-exits on unanimous `C1(4)` (`4/4` & `prob_margin >= 2.5`) matching `T1`.
                     * Otherwise hydrates the shared `.kvimage` (0 re-prefill!) for `rot1_BCDA` + `rot2_CDAB`
                       (plus `rot3_DABC` on `1-1-1` splits), debiasing option-order AND reasoning variance!
  4. Stratified-50-First Official 503 Ordering + Crash-Proof Resumability:
     Indices `0..49` form an exact stratified representative `N=50` slice across all 6 domains,
     difficulties, and length buckets, followed seamlessly by `50..502` for full `503/503`.
     Every task fsyncs immediately to `--progress-jsonl` and optionally syncs to `--gdrive-dir`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = (
    SCRIPT_DIR.parents[1]
    if len(SCRIPT_DIR.parents) > 1 and (SCRIPT_DIR.parents[1] / "src" / "kvhawk").exists()
    else Path.cwd()
)
for _p in (
    REPO_ROOT / "src",
    REPO_ROOT / "benchmarks" / "v207",
    Path("/tmp/src"),
    Path("/tmp/benchmarks/v207"),
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_inkling2_longbench_full503 import (  # noqa: E402
    CONTEXT_HEADER,
    CONTEXT_TRAILER,
    CYCLIC_PERMS,
    DATASET_ID,
    FALLBACK_DATASET_ID,
    LETTERS,
    MODEL_ID,
    _format_choices,
    _import_looped_kv_adapter,
    _mcnemar_exact_pvalue,
    _percentile,
    build_context_prefix_ids,
    build_cyclic_suffix,
    compress_cache_to_global_kvimage,
    eval_single_token_over_kvimage,
    get_choice_token_ids,
    hydrate_kvimage_to_cache,
    install_exact_split_flash_full_attention,
    measure_cache_kv_bytes,
    prefill_context_chunked,
    score_4way_choices,
)

BOXED_RE = re.compile(r"Final\s+Answer\s*:\s*(?:\\boxed\{\s*|\(\s*)?([ABCD])(?:\s*\}|\s*\))?", flags=re.IGNORECASE)
ANY_BOXED_RE = re.compile(r"\\boxed\{\s*\(?([ABCD])\)?\s*\}", flags=re.IGNORECASE)
CORRECT_IS_RE = re.compile(
    r"(?:the\s+correct\s+answer\s+is|answer\s+is|final\s+answer\s*[:is]+)\s*\(?([ABCD])\)?(?:\b|\.|,|$)",
    flags=re.IGNORECASE,
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[v250-inkling-lb2 {ts}] {msg}", flush=True)


def build_thinking_suffix(
    item: dict[str, Any],
    perm: tuple[str, str, str, str],
    *,
    thinking_effort: float = 0.9,
) -> str:
    """Native Inkling-2-Mini reasoning suffix compatible with the shared `<|message_system|>` document `.kvimage`."""
    eff_str = "0" if thinking_effort == 0.0 else f"{thinking_effort:g}"
    return (
        f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Question: {item['question']}\n\n"
        f"{_format_choices(item, perm)}\n\n"
        "Think carefully based strictly on the document, then conclude with the exact format: "
        r"Final Answer: \boxed{X} where X is A, B, C, or D."
        "<|end_message|><|message_model|>"
    )


def extract_answer_strict(ans_text: str) -> str | None:
    """Strictly extract display choice A/B/C/D from model answer text (never leading-letter fallback)."""
    if not ans_text:
        return None
    matches = BOXED_RE.findall(ans_text)
    if matches:
        return matches[-1].upper()
    matches = ANY_BOXED_RE.findall(ans_text)
    if matches:
        return matches[-1].upper()
    matches = CORRECT_IS_RE.findall(ans_text)
    if matches:
        return matches[-1].upper()
    cleaned = ans_text.strip().strip("().*")
    if cleaned in LETTERS:
        return cleaned
    return None


def map_display_to_canonical(disp_letter: str, perm: tuple[str, str, str, str]) -> str:
    return perm[LETTERS.index(disp_letter)]


def map_logprobs_to_canonical(
    disp_lp: dict[str, float], perm: tuple[str, str, str, str]
) -> dict[str, float]:
    return {orig: float(disp_lp[disp]) for disp, orig in zip(LETTERS, perm)}


def compute_stratified_order(rows: list[dict[str, Any]], *, n_first: int = 50, seed: int = 42) -> list[int]:
    """Return permutation of `0..len(rows)-1` whose first `n_first` indices are stratified by
    `(domain, difficulty, length)` and whose full list covers all `len(rows)` tasks exactly once.
    """
    import random

    rng = random.Random(seed)
    total = len(rows)
    if n_first >= total:
        return list(range(total))

    # Proportional quota per domain first, interleaved across (difficulty, length)
    by_dom: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_dom[str(r.get("domain", "Unknown"))].append(i)

    # Shuffle deterministically within each (domain, difficulty, length) cell and interleave
    interleaved_by_dom: dict[str, list[int]] = {}
    for dom in sorted(by_dom.keys()):
        cells: dict[tuple[str, str], list[int]] = defaultdict(list)
        for idx in by_dom[dom]:
            r = rows[idx]
            cells[(str(r.get("difficulty", "")), str(r.get("length", "")))].append(idx)
        for k in sorted(cells.keys()):
            cells[k].sort(key=lambda idx: str(rows[idx].get("_id", idx)))
            rng.shuffle(cells[k])
        ordered: list[int] = []
        cell_keys = sorted(cells.keys())
        pos = {k: 0 for k in cell_keys}
        while len(ordered) < len(by_dom[dom]):
            for k in cell_keys:
                if pos[k] < len(cells[k]):
                    ordered.append(cells[k][pos[k]])
                    pos[k] += 1
        interleaved_by_dom[dom] = ordered

    # Exact largest-remainder quota per domain so N=50 mirrors all 6 official domains
    exact_quotas = {dom: n_first * len(idxs) / total for dom, idxs in by_dom.items()}
    quotas = {dom: int(math.floor(q)) for dom, q in exact_quotas.items()}
    rem = n_first - sum(quotas.values())
    for dom, _ in sorted(exact_quotas.items(), key=lambda kv: -(kv[1] - quotas[kv[0]])):
        if rem <= 0:
            break
        quotas[dom] += 1
        rem -= 1

    first_slice: list[int] = []
    used: set[int] = set()
    # Interleave domains round-robin inside the first N=50 so live logs show all domains early
    cursors = {dom: 0 for dom in sorted(by_dom.keys())}
    while len(first_slice) < n_first:
        progressed = False
        for dom in sorted(by_dom.keys()):
            if cursors[dom] < quotas[dom] and cursors[dom] < len(interleaved_by_dom[dom]):
                idx = interleaved_by_dom[dom][cursors[dom]]
                first_slice.append(idx)
                used.add(idx)
                cursors[dom] += 1
                progressed = True
        if not progressed:
            break

    rest = [i for i in range(total) if i not in used]
    order = first_slice + rest
    assert len(order) == total and len(set(order)) == total
    return order


def _feed_tokens_chunked(
    model: Any,
    token_ids: Any,
    cache: Any,
    *,
    chunk_size: int = 256,
    use_base_model: bool = True,
    supports_logits_to_keep: bool = True,
) -> tuple[Any, Any]:
    """Feed `token_ids` (1, S) into `cache` and return `(last_logits_1d, updated_cache)`."""
    import torch

    s_len = int(token_ids.shape[1])
    base = getattr(model, "model", None) if use_base_model else None
    with torch.no_grad():
        if s_len > chunk_size:
            pos = 0
            while pos < s_len - 1:
                nxt = min(s_len - 1, pos + chunk_size)
                ch = token_ids[:, pos:nxt]
                if base is not None:
                    o = base(input_ids=ch, cache=cache, use_cache=True)
                else:
                    o = model(input_ids=ch, cache=cache, use_cache=True, logits_to_keep=1)
                cache = o.cache
                del o
                pos = nxt
            tail = token_ids[:, -1:]
        else:
            tail = token_ids

        if supports_logits_to_keep:
            out = model(input_ids=tail, cache=cache, use_cache=True, logits_to_keep=1)
        else:
            out = model(input_ids=tail, cache=cache, use_cache=True)
        logits = out.logits[0, -1, :].detach().float()
        cache = out.cache
        del out
    return logits, cache


def _sample_next_token(logits_1d: Any, *, temperature: float, top_p: float, generator: Any) -> int:
    import torch

    if temperature <= 0.0:
        return int(logits_1d.argmax().item())
    probs = torch.softmax(logits_1d.float() / float(temperature), dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        mask = (cdf - sorted_probs) > top_p
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-12)
        rel = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return int(sorted_idx[rel].item())
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def run_single_thinking_branch(
    model: Any,
    tokenizer: Any,
    kvimage: Any,
    item: dict[str, Any],
    *,
    perm_name: str,
    perm: tuple[str, str, str, str],
    thinking_effort: float,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    centroids: Any,
    choice_token_ids: dict[str, list[int]],
    device: Any,
    supports_logits_to_keep: bool,
    use_base_model: bool,
) -> dict[str, Any]:
    """Hydrate shared 3-bit `.kvimage` and run ONE B=1 Split-Flash native thinking branch."""
    import torch

    torch.cuda.synchronize()
    t_wall0 = time.perf_counter()

    suffix_text = build_thinking_suffix(item, perm, thinking_effort=thinking_effort)
    suffix_ids = tokenizer(suffix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    cache, hydrate_ms = hydrate_kvimage_to_cache(kvimage, centroids=centroids)

    # Resolve Inkling special token IDs once
    def _tok_id(tok: str) -> int | None:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is None or tid == getattr(tokenizer, "unk_token_id", -1):
            return None
        return int(tid)

    thinking_tok_id = _tok_id("<|content_thinking|>")
    text_tok_id = _tok_id("<|content_text|>")
    stop_ids: set[int] = set()
    for st in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
        tid = _tok_id(st)
        if tid is not None:
            stop_ids.add(tid)
    if tokenizer.eos_token_id is not None:
        stop_ids.add(int(tokenizer.eos_token_id))

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    # Prefill suffix onto hydrated cache
    logits, cache = _feed_tokens_chunked(
        model,
        suffix_ids,
        cache,
        chunk_size=256,
        use_base_model=use_base_model,
        supports_logits_to_keep=supports_logits_to_keep,
    )
    first_tok = _sample_next_token(logits, temperature=temperature, top_p=top_p, generator=gen)
    gen_ids: list[int] = []
    saw_thinking = first_tok == thinking_tok_id
    saw_text = first_tok == text_tok_id
    stop_reason = "max_new_tokens"

    t_dec0 = time.perf_counter()
    if first_tok in stop_ids:
        stop_reason = "eos_step0"
    else:
        gen_ids.append(first_tok)
        cur_tok = first_tok
        with torch.no_grad():
            for step in range(1, max_new_tokens):
                inp = torch.tensor([[cur_tok]], dtype=torch.long, device=device)
                if supports_logits_to_keep:
                    out = model(input_ids=inp, cache=cache, use_cache=True, logits_to_keep=1)
                else:
                    out = model(input_ids=inp, cache=cache, use_cache=True)
                logits = out.logits[0, -1, :].detach().float()
                cache = out.cache
                del out

                nxt = _sample_next_token(logits, temperature=temperature, top_p=top_p, generator=gen)
                if nxt in stop_ids:
                    stop_reason = "eos"
                    break
                gen_ids.append(nxt)
                cur_tok = nxt
                if nxt == thinking_tok_id:
                    saw_thinking = True
                elif nxt == text_tok_id:
                    saw_text = True

                # Fast early-stop once `\boxed{X}` closes in text phase
                if saw_text and (step % 4 == 0 or len(gen_ids) >= 8):
                    tail_txt = tokenizer.decode(gen_ids[-24:], skip_special_tokens=False)
                    if "}" in tail_txt:
                        full_raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
                        ans_region = full_raw.split("<|content_text|>")[-1] if "<|content_text|>" in full_raw else full_raw
                        if BOXED_RE.search(ans_region) or ANY_BOXED_RE.search(ans_region):
                            stop_reason = "boxed_early_stop"
                            break

    torch.cuda.synchronize()
    decode_s = max(1e-6, time.perf_counter() - t_dec0)
    decode_tok_s = len(gen_ids) / decode_s

    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    if "<|content_text|>" in raw_text:
        think_part, ans_part = raw_text.split("<|content_text|>", 1)
        in_thinking_at_end = False
    else:
        think_part = raw_text if saw_thinking else ""
        ans_part = "" if saw_thinking else raw_text
        in_thinking_at_end = saw_thinking

    ans_clean = ans_part.replace("<|end_message|>", "").strip()
    disp_pred = extract_answer_strict(ans_clean) if ans_clean else None
    used_probe = False

    # Always obtain calibrated 4-way logprob readout directly from the live `cache` (0 re-hydration!)
    if in_thinking_at_end:
        probe_text = "\n<|content_text|>Final Answer: ("
    elif disp_pred is None:
        probe_text = "\nFinal Answer: ("
    else:
        probe_text = "\nFinal Answer: ("

    probe_ids = tokenizer(probe_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    probe_logits, cache = _feed_tokens_chunked(
        model,
        probe_ids,
        cache,
        chunk_size=128,
        use_base_model=use_base_model,
        supports_logits_to_keep=supports_logits_to_keep,
    )
    probe_disp_best, probe_disp_lp, _ = score_4way_choices(probe_logits, choice_token_ids)
    canon_lp = map_logprobs_to_canonical(probe_disp_lp, perm)

    if disp_pred is None:
        disp_pred = probe_disp_best
        used_probe = True

    canon_pred = map_display_to_canonical(disp_pred, perm)
    del cache
    gc.collect()
    torch.cuda.empty_cache()

    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    return {
        "name": perm_name,
        "perm": "".join(perm),
        "display_pred": disp_pred,
        "canonical_pred": canon_pred,
        "probe_canonical_best": map_display_to_canonical(probe_disp_best, perm),
        "canonical_norm_logprobs": {ch: round(canon_lp[ch], 4) for ch in LETTERS},
        "boxed_closed": not used_probe,
        "used_logprob_probe": used_probe,
        "saw_native_thinking": saw_thinking,
        "saw_text_phase": saw_text,
        "n_gen_tokens": len(gen_ids),
        "decode_tok_per_s": round(decode_tok_s, 2),
        "stop_reason": stop_reason,
        "think_chars": len(think_part),
        "ans_snippet": ans_clean[:240],
        "hydrate_ms": round(hydrate_ms, 2),
        "wall_ms": round(wall_ms, 2),
    }


def aggregate_tcow_branches(
    branches: list[dict[str, Any]],
    c1_canon_lp_sums: dict[str, float],
) -> tuple[str, dict[str, Any]]:
    """Aggregate canonical votes across thinking branches with calibrated logprob tie-breaking."""
    votes = [b["canonical_pred"] for b in branches]
    vc = Counter(votes)
    ranked = vc.most_common()
    top_cnt = ranked[0][1]
    tied = [ch for ch, cnt in ranked if cnt == top_cnt]

    # Sum calibrated post-thinking logprobs + small 0.25x C1(4) prior ONLY for exact vote ties
    lp_sums = {
        ch: sum(float(b["canonical_norm_logprobs"][ch]) for b in branches)
        + 0.25 * float(c1_canon_lp_sums.get(ch, 0.0))
        for ch in LETTERS
    }
    if len(tied) == 1:
        pred = tied[0]
        was_tie = False
    else:
        pred = max(tied, key=lambda ch: lp_sums[ch])
        was_tie = True

    return pred, {
        "votes": votes,
        "vote_counts": dict(vc),
        "was_tie": was_tie,
        "tied_letters": tied if was_tie else [],
        "tiebreak_scores": {ch: round(lp_sums[ch], 4) for ch in LETTERS},
    }


def _slice_stats_v250(sub: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {"n": 0}
    out: dict[str, Any] = {
        "n": n,
        "mean_raw_tokens": round(statistics.mean(r["raw_context_tokens"] for r in sub), 1),
        "mean_prefill_tokens": round(statistics.mean(r["context_tokens"] for r in sub), 1),
        "truncated_n": sum(int(r["truncated"]) for r in sub),
    }
    for key in ("arm_b", "arm_c1", "arm_t1"):
        c = sum(int(r[key]["correct"]) for r in sub)
        out[f"{key}_correct"] = c
        out[f"{key}_pct"] = round(100.0 * c / n, 2)

    tcow_sub = [
        r for r in sub
        if not r.get("arm_tcow", {}).get("skipped", False)
        and r.get("arm_tcow", {}).get("correct") is not None
    ]
    n_tcow = len(tcow_sub)
    out["arm_tcow_n"] = n_tcow
    if n_tcow > 0:
        c_tcow = sum(int(r["arm_tcow"]["correct"]) for r in tcow_sub)
        out["arm_tcow_correct"] = c_tcow
        out["arm_tcow_pct"] = round(100.0 * c_tcow / n_tcow, 2)
    else:
        out["arm_tcow_correct"] = 0
        out["arm_tcow_pct"] = 0.0

    def _pair(a: str, b: str, rows_sub: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(rows_sub)
        if m == 0:
            return {"n": 0, "delta_pp": 0.0, "n01_gain": 0, "n10_loss": 0, "mcnemar_p": 1.0}
        n01 = sum(int((not r[a]["correct"]) and r[b]["correct"]) for r in rows_sub)
        n10 = sum(int(r[a]["correct"] and (not r[b]["correct"])) for r in rows_sub)
        return {
            "n": m,
            "delta_pp": round(100.0 * (n01 - n10) / m, 2),
            "n01_gain": n01,
            "n10_loss": n10,
            "mcnemar_p": round(_mcnemar_exact_pvalue(n01, n10), 6),
        }

    out["tcow_vs_t1"] = _pair("arm_t1", "arm_tcow", tcow_sub)
    out["tcow_vs_c1"] = _pair("arm_c1", "arm_tcow", tcow_sub)
    out["t1_vs_c1"] = _pair("arm_c1", "arm_t1", sub)
    out["mean_thinking_branches"] = (
        round(statistics.mean(r["arm_tcow"]["n_thinking_branches"] for r in tcow_sub), 2)
        if n_tcow > 0
        else 0.0
    )
    out["early_exit_pct"] = (
        round(100.0 * sum(int(r["arm_tcow"]["early_exited"]) for r in tcow_sub) / n_tcow, 2)
        if n_tcow > 0
        else 0.0
    )
    return out


def build_report(
    records: list[dict[str, Any]],
    *,
    meta: dict[str, Any],
    out_json: Path,
    out_md: Path,
) -> dict[str, Any]:
    overall = _slice_stats_v250(records)
    by_dom = {
        dom: _slice_stats_v250([r for r in records if r["domain"] == dom])
        for dom in sorted({r["domain"] for r in records})
    }
    by_diff = {
        d: _slice_stats_v250([r for r in records if r["difficulty"] == d])
        for d in sorted({r["difficulty"] for r in records})
    }
    by_len = {
        lb: _slice_stats_v250([r for r in records if r["length_bucket"] == lb])
        for lb in ("short", "medium", "long")
        if any(r["length_bucket"] == lb for r in records)
    }
    report = {
        "schema_version": "kvhawk.v250.inkling2_longbench_thinking_cow.v1",
        "meta": meta,
        "n_completed": len(records),
        "overall": overall,
        "by_difficulty": by_diff,
        "by_length": by_len,
        "by_domain": by_dom,
        "telemetry": {
            "prefill_p50_s": round(_percentile([r["prefill_s"] for r in records], 50), 2) if records else 0.0,
            "kvimage_peak_gib": round(max((r["kvimage_gib"] for r in records), default=0.0), 4),
            "peak_vram_gib": round(max((r["peak_vram_gib"] for r in records), default=0.0), 3),
            "t1_decode_tok_s_p50": round(
                _percentile([r["arm_t1"]["branch"]["decode_tok_per_s"] for r in records], 50), 2
            ) if records else 0.0,
            "t1_gen_tokens_p50": round(
                _percentile([r["arm_t1"]["branch"]["n_gen_tokens"] for r in records], 50), 1
            ) if records else 0.0,
            "t1_boxed_closed_pct": round(
                100.0 * sum(int(r["arm_t1"]["branch"]["boxed_closed"]) for r in records) / max(1, len(records)), 2
            ),
            "task_wall_p50_s": round(_percentile([r["task_wall_s"] for r in records], 50), 2) if records else 0.0,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        f"# KVHawk `v2.5.0` — `Inkling-2-Mini` Official `LongBench-v2` (`N = {len(records)}`) Thinking + CoW Scoreboard",
        "",
        f"- **Model:** `{meta.get('model_id', MODEL_ID)}` | **Max Context:** `{meta.get('max_context_tokens')}` tok (`3-bit .kvimage`) | **Thinking Effort:** `{meta.get('thinking_effort')}` | **Max New Tokens:** `{meta.get('max_new_tokens')}`",
        f"- **Hardware:** `{meta.get('gpu_name', 'unknown')}` (`{meta.get('vram_gib', '?')} GiB`) | **Peak VRAM:** `{report['telemetry']['peak_vram_gib']} GiB` | **Decode p50:** `{report['telemetry']['t1_decode_tok_s_p50']} tok/s` (`p50 = {report['telemetry']['t1_gen_tokens_p50']} tok`)",
        "",
        "## Headline Accuracy Table",
        "",
        "| Arm | Accuracy | Delta vs C1(4) | Delta vs T1 | Notes |",
        "| :--- | :---: | :---: | :---: | :--- |",
        f"| **Arm B (`effort=0`, 1-pass)** | `{overall['arm_b_correct']}/{overall['n']}` (`{overall['arm_b_pct']}%`) | — | — | 3-bit `.kvimage` single-pass |",
        f"| **Arm C1(4) (`effort=0`, 4-cyclic)** | `{overall['arm_c1_correct']}/{overall['n']}` (`{overall['arm_c1_pct']}%`) | `0.00 pp` | — | Zero-decode cyclic ensemble |",
        f"| **Arm T1 (`effort={meta.get('thinking_effort')}`, 1-pass)** | **`{overall['arm_t1_correct']}/{overall['n']}` (`{overall['arm_t1_pct']}%`)** | `{overall['t1_vs_c1']['delta_pp']:+.2f} pp` (`p={overall['t1_vs_c1']['mcnemar_p']}`) | `0.00 pp` | Native reasoning over 3-bit `.kvimage` |",
        (
            f"| **Arm T-CoW (Adaptive Cyclic Thinking)** | `{overall['arm_tcow_correct']}/{overall['arm_tcow_n']}` (`{overall['arm_tcow_pct']}%`) | `{overall['tcow_vs_c1']['delta_pp']:+.2f} pp` (`p={overall['tcow_vs_c1']['mcnemar_p']}`) | `{overall['tcow_vs_t1']['delta_pp']:+.2f} pp` (`{overall['tcow_vs_t1']['n01_gain']}/{overall['tcow_vs_t1']['n10_loss']}`, `p={overall['tcow_vs_t1']['mcnemar_p']}`) | Avg `{overall['mean_thinking_branches']}` branches (`{overall['early_exit_pct']}%` EE){' — disabled after N=' + str(overall['arm_tcow_n']) if overall['arm_tcow_n'] < overall['n'] else ''} |"
            if overall["arm_tcow_n"] > 0
            else "| **Arm T-CoW (Adaptive Cyclic Thinking)** | `skipped` (`0/0`) | — | — | Disabled via `--skip-tcow` |"
        ),
        "",
        "## Domain Breakdown",
        "",
        "| Domain | N | Trunc | Arm B | Arm C1(4) | Arm T1 | Arm T-CoW (N) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for dom, st in by_dom.items():
        tcow_cell = f"{st['arm_tcow_pct']}% ({st['arm_tcow_n']})" if st["arm_tcow_n"] > 0 else "—"
        md_lines.append(
            f"| {dom} | {st['n']} | {st['truncated_n']} | {st['arm_b_pct']}% | {st['arm_c1_pct']}% | **{st['arm_t1_pct']}%** | {tcow_cell} |"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def _sync_gdrive(local_paths: list[Path], gdrive_dir: str | None) -> None:
    if not gdrive_dir:
        return
    for p in local_paths:
        if p.exists():
            try:
                subprocess.run(
                    ["rclone", "copy", str(p), gdrive_dir],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=45,
                )
            except Exception:
                pass


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk v2.5.0 Inkling-2-Mini LongBench-v2 Thinking + CoW Push")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--max-context-tokens", type=int, default=256000)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--thinking-effort", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=3072)
    ap.add_argument("--branch-temp", type=float, default=0.2)
    ap.add_argument("--branch-top-p", type=float, default=0.95)
    ap.add_argument("--early-exit-margin", type=float, default=2.5)
    ap.add_argument("--stratified-first", action="store_true", default=True)
    ap.add_argument("--no-stratified-first", dest="stratified_first", action="store_false")
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=None)
    ap.add_argument("--max-tasks", type=int, default=503)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--progress-jsonl", type=Path, default=Path("/tmp/v250_inkling_lb2_progress.jsonl"))
    ap.add_argument("--output-json", type=Path, default=Path("/tmp/v250_inkling_lb2_report.json"))
    ap.add_argument("--output-md", type=Path, default=Path("/tmp/V250_INKLING2_LONGBENCH_REPORT.md"))
    ap.add_argument("--gdrive-dir", type=str, default="")
    ap.add_argument("--sync-every", type=int, default=3)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument(
        "--skip-tcow",
        action="store_true",
        default=False,
        help="Skip multi-branch T-CoW decode (run Arm B, C1(4), and T1 only; preserves existing T-CoW rows cleanly without mixing configs).",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    completed_by_id: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    if args.progress_jsonl.exists():
        for line in args.progress_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rid = str(rec["_id"])
                if rid not in completed_by_id:
                    completed_by_id[rid] = rec
                    records.append(rec)
        _log(f"Loaded {len(records)} existing records from {args.progress_jsonl}.")

    meta: dict[str, Any] = {
        "model_id": args.model_id,
        "max_context_tokens": args.max_context_tokens,
        "chunk_size": args.chunk_size,
        "thinking_effort": args.thinking_effort,
        "max_new_tokens": args.max_new_tokens,
        "branch_temp": args.branch_temp,
        "early_exit_margin": args.early_exit_margin,
        "stratified_first": args.stratified_first,
        "skip_tcow": bool(args.skip_tcow),
    }
    if args.report_only:
        rep = build_report(records, meta=meta, out_json=args.output_json, out_md=args.output_md)
        _log(f"Report written: N={rep['n_completed']} | Overall={rep['overall']}")
        return

    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        meta["gpu_name"] = props.name
        meta["vram_gib"] = round(props.total_memory / (1024**3), 2)
    _log(f"Starting v2.5.0 on {meta.get('gpu_name', device)} ({meta.get('vram_gib', '?')} GiB) | ctx<={args.max_context_tokens} | effort={args.thinking_effort}")

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    experts_impl = "grouped_mm"
    try:
        model = Inkling2LoopForCausalLM.from_pretrained(
            args.model_id,
            dtype=torch.bfloat16,
            device_map={"": device},
            experts_implementation="grouped_mm",
        )
    except Exception as exc:
        _log(f"grouped_mm fallback to eager: {exc}")
        experts_impl = "eager"
        model = Inkling2LoopForCausalLM.from_pretrained(
            args.model_id,
            dtype=torch.bfloat16,
            device_map={"": device},
        )
    model.eval()
    n_split = install_exact_split_flash_full_attention(model)
    meta["experts_impl"] = experts_impl
    meta["split_flash_layers"] = n_split
    meta["weights_vram_gib"] = round(torch.cuda.memory_allocated() / (1024**3), 2) if device.type == "cuda" else 0.0
    _log(
        f"Loaded {args.model_id} in {time.perf_counter()-t_load0:.1f}s | experts={experts_impl} "
        f"| split_flash={n_split} | weights={meta['weights_vram_gib']} GiB"
    )

    # Probe runtime fast paths
    use_base_model = False
    supports_logits_to_keep = False
    with torch.no_grad():
        probe = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
        try:
            bo = model.model(input_ids=probe, cache=None, use_cache=True)
            use_base_model = getattr(bo, "cache", None) is not None
            del bo
        except Exception:
            pass
        try:
            fo = model(input_ids=probe, cache=None, use_cache=True, logits_to_keep=1)
            supports_logits_to_keep = fo.logits.shape[1] == 1
            del fo
        except Exception:
            pass
    torch.cuda.empty_cache()
    _log(f"Fast paths: use_base_model={use_base_model} | logits_to_keep={supports_logits_to_keep}")

    LLOYD_MAX_3BIT_CENTROIDS, LLOYD_MAX_3BIT_THRESHOLDS, LoopedKVGeometry = _import_looped_kv_adapter()
    geo = LoopedKVGeometry.from_hf_config(model.config.to_dict(), model_id=args.model_id)
    global_indices = list(geo.full_attention_cache_indices())
    thresholds = torch.tensor(LLOYD_MAX_3BIT_THRESHOLDS, dtype=torch.float32, device=device)
    centroids = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, dtype=torch.float32, device=device)
    choice_token_ids = get_choice_token_ids(tokenizer)
    header_ids = tokenizer(CONTEXT_HEADER, add_special_tokens=False).input_ids
    trailer_ids = tokenizer(CONTEXT_TRAILER, add_special_tokens=False).input_ids

    ds = None
    for dsid in (DATASET_ID, FALLBACK_DATASET_ID):
        try:
            ds = load_dataset(dsid, split="train")
            _log(f"Loaded `{dsid}`: {len(ds)} tasks.")
            break
        except Exception as exc:
            _log(f"Dataset load failed for `{dsid}`: {exc}")
    if ds is None:
        raise RuntimeError("Could not load LongBench-v2 dataset.")

    rows = [dict(ds[i]) for i in range(len(ds))]
    order = compute_stratified_order(rows, n_first=50, seed=args.seed) if args.stratified_first else list(range(len(rows)))
    end_idx = args.end_idx if args.end_idx is not None else min(len(order), args.start_idx + args.max_tasks)
    slice_positions = list(range(args.start_idx, min(end_idx, len(order))))
    _log(f"Scheduled {len(slice_positions)} tasks (slice [{args.start_idx}:{end_idx}], stratified_first={args.stratified_first}).")

    args.progress_jsonl.parent.mkdir(parents=True, exist_ok=True)
    newly_done = 0

    for pos in slice_positions:
        orig_idx = order[pos]
        item = rows[orig_idx]
        rid = str(item.get("_id", orig_idx))
        if args.resume and rid in completed_by_id:
            continue

        t_task0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        gold = str(item["answer"]).strip().upper()
        ctx = item.get("context", "") or ""
        prefix_ids_list, raw_ctx_toks, truncated = build_context_prefix_ids(
            tokenizer,
            ctx,
            max_context_tokens=args.max_context_tokens,
            header_ids=header_ids,
            trailer_ids=trailer_ids,
        )
        prefix_ids = torch.tensor([prefix_ids_list], dtype=torch.long, device=device)
        ctx_toks = len(prefix_ids_list)

        # 1. Single shared chunked prefill -> 3-bit Global NoPE `.kvimage`
        cache, prefill_ms = prefill_context_chunked(
            model, prefix_ids, chunk_size=args.chunk_size, use_base_model=use_base_model
        )
        kvimage, quant_ms = compress_cache_to_global_kvimage(
            cache,
            global_indices,
            group_size=128,
            n_sinks=4,
            thresholds=thresholds,
            free_source_global_bf16=True,
        )
        del cache, prefix_ids
        torch.cuda.empty_cache()

        # 2. Arm B + Arm C1(4) zero-decode over shared 3-bit `.kvimage`
        c1_branches: list[dict[str, Any]] = []
        c1_canon_lp_sums = {ch: 0.0 for ch in LETTERS}
        c1_canon_prob_sums = {ch: 0.0 for ch in LETTERS}
        arm_b_res: dict[str, Any] = {}
        for b_idx, (b_name, perm) in enumerate(CYCLIC_PERMS):
            suf = build_cyclic_suffix(item, perm)
            res = eval_single_token_over_kvimage(
                model,
                tokenizer,
                kvimage,
                suf,
                centroids=centroids,
                choice_token_ids=choice_token_ids,
                device=device,
                supports_logits_to_keep=supports_logits_to_keep,
                use_base_model=use_base_model,
            )
            canon_lp = map_logprobs_to_canonical(res["norm_logprobs"], perm)
            canon_best = map_display_to_canonical(res["best"], perm)
            for ch in LETTERS:
                c1_canon_lp_sums[ch] += canon_lp[ch]
                c1_canon_prob_sums[ch] += math.exp(canon_lp[ch])
            if b_idx == 0:
                arm_b_res = {
                    "pred": canon_best,
                    "correct": canon_best == gold,
                    "wall_ms": round(res["total_ms"], 2),
                }
            c1_branches.append(
                {
                    "name": b_name,
                    "perm": "".join(perm),
                    "canonical_best": canon_best,
                    "canonical_norm_logprobs": {ch: round(canon_lp[ch], 4) for ch in LETTERS},
                    "wall_ms": round(res["total_ms"], 2),
                }
            )

        c1_pred = max(c1_canon_lp_sums.items(), key=lambda kv: kv[1])[0]
        c1_votes = [b["canonical_best"] for b in c1_branches]
        c1_unanimous = len(set(c1_votes)) == 1
        ranked_probs = sorted(c1_canon_prob_sums.values(), reverse=True)
        c1_prob_margin = float(ranked_probs[0] - ranked_probs[1])

        # 3. Arm T1: Native Thinking single-pass `rot0_ABCD` (greedy T=0.0) over exact same 3-bit `.kvimage`
        t_branches: list[dict[str, Any]] = []
        b0 = run_single_thinking_branch(
            model,
            tokenizer,
            kvimage,
            item,
            perm_name="rot0_ABCD",
            perm=CYCLIC_PERMS[0][1],
            thinking_effort=args.thinking_effort,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            seed=args.seed + orig_idx * 10,
            centroids=centroids,
            choice_token_ids=choice_token_ids,
            device=device,
            supports_logits_to_keep=supports_logits_to_keep,
            use_base_model=use_base_model,
        )
        t_branches.append(b0)
        t1_pred = b0["canonical_pred"]

        # 4. Arm T-CoW: Adaptive Cyclic-Permuted Thinking Ensemble (or skipped via --skip-tcow)
        if args.skip_tcow:
            early_exited = False
            tcow_rec: dict[str, Any] = {
                "skipped": True,
                "pred": None,
                "correct": None,
                "early_exited": False,
                "n_thinking_branches": 0,
                "aggregation": None,
                "branches": [],
            }
        else:
            early_exited = bool(
                c1_unanimous
                and c1_prob_margin >= args.early_exit_margin
                and t1_pred == c1_pred
                and b0["boxed_closed"]
            )
            if not early_exited:
                # Spawn rot1_BCDA and rot2_CDAB over exact same shared `.kvimage` (0 re-prefill!)
                for b_k in (1, 2):
                    p_name, perm = CYCLIC_PERMS[b_k]
                    bk = run_single_thinking_branch(
                        model,
                        tokenizer,
                        kvimage,
                        item,
                        perm_name=p_name,
                        perm=perm,
                        thinking_effort=args.thinking_effort,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.branch_temp,
                        top_p=args.branch_top_p,
                        seed=args.seed + orig_idx * 10 + b_k,
                        centroids=centroids,
                        choice_token_ids=choice_token_ids,
                        device=device,
                        supports_logits_to_keep=supports_logits_to_keep,
                        use_base_model=use_base_model,
                    )
                    t_branches.append(bk)
                # If 3-way split (1-1-1), complete the 4-cyclic symmetry group with rot3_DABC!
                if len({b["canonical_pred"] for b in t_branches}) == 3:
                    p_name, perm = CYCLIC_PERMS[3]
                    b3 = run_single_thinking_branch(
                        model,
                        tokenizer,
                        kvimage,
                        item,
                        perm_name=p_name,
                        perm=perm,
                        thinking_effort=args.thinking_effort,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.branch_temp,
                        top_p=args.branch_top_p,
                        seed=args.seed + orig_idx * 10 + 3,
                        centroids=centroids,
                        choice_token_ids=choice_token_ids,
                        device=device,
                        supports_logits_to_keep=supports_logits_to_keep,
                        use_base_model=use_base_model,
                    )
                    t_branches.append(b3)

            tcow_pred, tcow_agg = aggregate_tcow_branches(t_branches, c1_canon_lp_sums)
            tcow_rec = {
                "skipped": False,
                "pred": tcow_pred,
                "correct": tcow_pred == gold,
                "early_exited": early_exited,
                "n_thinking_branches": len(t_branches),
                "aggregation": tcow_agg,
                "branches": t_branches,
            }
        peak_vram_gib = (
            round(torch.cuda.max_memory_allocated() / (1024**3), 3) if device.type == "cuda" else 0.0
        )
        kvimage_gib = round(kvimage.total_kv_bytes / (1024**3), 4)
        task_wall_s = round(time.perf_counter() - t_task0, 2)

        del kvimage
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        rec = {
            "order_pos": pos,
            "task_idx": orig_idx,
            "_id": rid,
            "domain": str(item.get("domain", "Unknown")),
            "sub_domain": str(item.get("sub_domain", "Unknown")),
            "difficulty": str(item.get("difficulty", "unknown")),
            "length_bucket": str(item.get("length", "unknown")),
            "raw_context_tokens": raw_ctx_toks,
            "context_tokens": ctx_toks,
            "truncated": truncated,
            "gold": gold,
            "prefill_s": round(prefill_ms / 1000.0, 2),
            "quant_ms": round(quant_ms, 2),
            "kvimage_gib": kvimage_gib,
            "peak_vram_gib": peak_vram_gib,
            "task_wall_s": task_wall_s,
            "arm_b": arm_b_res,
            "arm_c1": {
                "pred": c1_pred,
                "correct": c1_pred == gold,
                "unanimous": c1_unanimous,
                "prob_margin": round(c1_prob_margin, 4),
                "votes": c1_votes,
                "branches": c1_branches,
            },
            "arm_t1": {
                "pred": t1_pred,
                "correct": t1_pred == gold,
                "branch": b0,
            },
            "arm_tcow": tcow_rec,
        }
        with args.progress_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        completed_by_id[rid] = rec
        records.append(rec)
        newly_done += 1

        n_done = len(records)
        cb = sum(int(r["arm_b"]["correct"]) for r in records)
        cc1 = sum(int(r["arm_c1"]["correct"]) for r in records)
        ct1 = sum(int(r["arm_t1"]["correct"]) for r in records)
        tcow_rows = [
            r for r in records
            if not r.get("arm_tcow", {}).get("skipped", False)
            and r.get("arm_tcow", {}).get("correct") is not None
        ]
        ctcow = sum(int(r["arm_tcow"]["correct"]) for r in tcow_rows)
        ntcow = len(tcow_rows)
        tcow_str = f"T-CoW={ctcow}/{ntcow} ({100*ctcow/ntcow:.1f}%)" if ntcow > 0 else "T-CoW=skipped"
        mode_tag = "T1-only" if args.skip_tcow else ("EE" if early_exited else "CoW")
        _log(
            f"[{n_done:03d}/{len(slice_positions)}] id={rid[:8]} ({ctx_toks//1000}K{'*' if truncated else ''}) "
            f"gold={gold} | B={cb}/{n_done} ({100*cb/n_done:.1f}%) C1={cc1}/{n_done} ({100*cc1/n_done:.1f}%) "
            f"T1={ct1}/{n_done} ({100*ct1/n_done:.1f}%) {tcow_str} "
            f"| br={len(t_branches)} ({mode_tag}) "
            f"t1_toks={b0['n_gen_tokens']}@{b0['decode_tok_per_s']}t/s wall={task_wall_s}s vram={peak_vram_gib}G"
        )

        if newly_done % max(1, args.sync_every) == 0 or n_done in (10, 25, 50, 100, 250, 503):
            build_report(records, meta=meta, out_json=args.output_json, out_md=args.output_md)
            _sync_gdrive([args.progress_jsonl, args.output_json, args.output_md], args.gdrive_dir)

    rep = build_report(records, meta=meta, out_json=args.output_json, out_md=args.output_md)
    _sync_gdrive([args.progress_jsonl, args.output_json, args.output_md], args.gdrive_dir)
    _log(f"COMPLETE N={rep['n_completed']} | Overall={json.dumps(rep['overall'])}")


if __name__ == "__main__":
    main()
