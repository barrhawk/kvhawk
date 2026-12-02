#!/usr/bin/env python3
"""KVHawk v0.8.2 — Campaign #1: Full 3-Archetype Matrix.

Evaluates KVHawk 3-bit Pre-RoPE `.kvimage` paging across all three modern KV-cache
architectures on the frozen `100/100` `THUDM/LongBench-v2` manifest (50 Code Repo +
50 Multi-Doc QA), plus multi-length RULER Needle/KV curves (`4K`–`32K`/`64K`) and a
same-GPU `vLLM` Automatic Prefix Caching (APC) baseline:

  1. Gemma-4 `26B-A4B` (Hybrid `K == V` + Sliding Window, `1,940 B/tok`, `10.56x`):
     Canonical verified `100/100` numbers loaded directly from
     `results/hypic_longbench_v2_report.json` (no re-run).
  2. `Qwen/Qwen2.5-Coder-7B-Instruct` (Pure GQA `K != V`, `11,200 B/tok`, `5.12x` +
     zero-byte `k_proj.bias` debiasing):
     Full `100/100` LongBench-v2 (`Arm Q-BF16` vs `Arm Q-KVHawk`), RULER `4K/8K/16K/32K`
     (+ `64K` YaRN if clean), and same-GPU `vLLM` APC baseline (`8K` & `16K`, `N=20`).
  3. `deepseek-ai/DeepSeek-V2-Lite-Chat` (MLA `c_KV + k_pe`, `5,940 B/tok`, `5.24x` vs
     BF16 MLA / `46.55x` vs BF16 MHA):
     Full `100/100` LongBench-v2 (`Arm D-BF16` vs `Arm D-KVHawk`) and RULER `4K/8K/16K/32K`.

Scientific Integrity Guardrails:
  - Frozen `THUDM/LongBench-v2` 100-item manifest (`sha256=10930b0463ceb212...`).
  - Verbatim upstream `prompts/0shot_rag.txt`, `extract_answer()`, and `result.py`
    (`compensated=False`, zero partial credit).
  - Deterministic greedy decode (`do_sample=False`), `0` weight updates verified via
    `weight_sha_before == weight_sha_after`.
  - 1000-resample deterministic CPU bootstrap 95% CIs & exact two-sided paired McNemar
    binomial p-values (`math.comb`, zero SciPy).
  - Zero-PyTorch default: importing this module NEVER imports `torch`, `triton`,
    `transformers`, or `vllm`.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure repo `src/` is importable when run standalone on Colab or locally
_THIS_DIR = Path(__file__).resolve().parent
if len(_THIS_DIR.parents) >= 2:
    _REPO_ROOT = _THIS_DIR.parents[1]
    _SRC_DIR = _REPO_ROOT / "src"
    if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))

from kvhawk.dual_kv_paging import (  # noqa: E402
    DEFAULT_BASE_SEED,
    DEFAULT_LEFT_CTX_TOKENS,
    DEFAULT_SEGMENT_MAX_TOKENS,
    DualKV3BitCodec,
    DualKV3BitImage,
    DualKVGeometry,
    mint_dual_kv_image,
    page_in_dual_kv_to_dynamic_cache,
)
from kvhawk.kv_block_guard import BlockJackMACGuard  # noqa: E402
from kvhawk.mla_kv_paging import (  # noqa: E402
    DEEPSEEK_V2_LITE_GEOMETRY,
    MLA3BitCodec,
    MLA3BitImage,
    MLAGeometry,
    apply_mla_rope_on_page_in,
    extract_mla_latents_pre_rope,
    mint_mla_kv_image,
    page_in_mla_kv_to_cache,
)

REPORT_SCHEMA = "kvhawk.v082.3archetype_matrix/v1"
MANIFEST_EXPECTED_SHA256 = "10930b0463ceb212bfbe8b0c1ff3d7ec7d89bbe97a6ffdb2970e7a1d4de44e12"

QWEN_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEEPSEEK_MODEL_ID = "deepseek-ai/DeepSeek-V2-Lite-Chat"
GEMMA4_MODEL_ID = "google/gemma-4-26B-A4B-it"

DEFAULT_CONTEXT_BUDGET = 8_192
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_BOOTSTRAP_RESAMPLES = 1_000
DEFAULT_BOOTSTRAP_SEED = 42

QWEN25_CODER_7B_GEOMETRY = DualKVGeometry(
    model_id=QWEN_MODEL_ID,
    num_layers=28,
    num_kv_heads=4,
    head_dim=128,
    rotary_dim=128,
    rope_theta=1_000_000.0,
)

UPSTREAM_0SHOT_RAG_TEMPLATE = (
    "Please read the following retrieved text chunks and answer the question below.\n\n"
    "<text>\n$DOC$\n</text>\n\n"
    "What is the correct answer to this question: $Q$\n"
    "Choices:\n"
    "(A) $C_A$\n"
    "(B) $C_B$\n"
    "(C) $C_C$\n"
    "(D) $C_D$\n\n"
    'Format your response as follows: "The correct answer is (insert answer here)".'
)


def _log(msg: str) -> None:
    print(f"[v082-matrix] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Verbatim Upstream LongBench-v2 Extractor, Scorer & Stats (Zero-PyTorch)
# ---------------------------------------------------------------------------
def extract_answer(response: str) -> str | None:
    """Verbatim upstream `THUDM/LongBench-v2` `pred.py:58-68` answer extractor."""
    response = response.replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", response)
    if match:
        return match.group(1)
    match = re.search(r"The correct answer is ([A-D])", response)
    if match:
        return match.group(1)
    return None


def score_prediction(pred: str | None, answer: str, *, compensated: bool = False) -> tuple[bool, float]:
    """Verbatim upstream `result.py` scoring (`compensated=False`, zero partial credit)."""
    assert compensated is False, "Policy forbids compensated=True partial credit!"
    judge = pred == answer
    return judge, (1.0 if judge else 0.0)


def upstream_result_py_metrics(records: list[dict[str, Any]], *, compensated: bool = False) -> dict[str, Any]:
    """Verbatim upstream `result.py` aggregation across Overall/Easy/Hard/Short/Medium/Long."""
    assert compensated is False, "Policy forbids compensated=True partial credit!"
    easy = hard = short = medium = long_n = 0
    easy_acc = hard_acc = short_acc = medium_acc = long_acc = 0.0
    for pred in records:
        acc = float(int(bool(pred["judge"])))
        if pred.get("difficulty") == "easy":
            easy += 1
            easy_acc += acc
        else:
            hard += 1
            hard_acc += acc
        length = pred.get("length")
        if length == "short":
            short += 1
            short_acc += acc
        elif length == "medium":
            medium += 1
            medium_acc += acc
        else:
            long_n += 1
            long_acc += acc
    n = max(1, len(records))
    return {
        "count": len(records),
        "overall_acc": round(100.0 * (easy_acc + hard_acc) / n, 1),
        "easy_acc": round(100.0 * easy_acc / max(1, easy), 1),
        "hard_acc": round(100.0 * hard_acc / max(1, hard), 1),
        "short_acc": round(100.0 * short_acc / max(1, short), 1),
        "medium_acc": round(100.0 * medium_acc / max(1, medium), 1),
        "long_acc": round(100.0 * long_acc / max(1, long_n), 1),
    }


def exact_mcnemar_pvalue(a_correct: list[bool], b_correct: list[bool]) -> dict[str, Any]:
    """Exact two-sided paired McNemar test using stdlib `math.comb` (zero SciPy)."""
    assert len(a_correct) == len(b_correct), f"Length mismatch: {len(a_correct)} vs {len(b_correct)}"
    n = len(a_correct)
    both_win = sum(1 for a, b in zip(a_correct, b_correct) if a and b)
    both_lose = sum(1 for a, b in zip(a_correct, b_correct) if (not a) and (not b))
    a_only = sum(1 for a, b in zip(a_correct, b_correct) if a and (not b))
    b_only = sum(1 for a, b in zip(a_correct, b_correct) if (not a) and b)
    disc = a_only + b_only
    if disc == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(disc, i) for i in range(k + 1)) / float(1 << disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n": n,
        "acc_a_pct": round(100.0 * sum(1 for a in a_correct if a) / max(1, n), 2),
        "acc_b_pct": round(100.0 * sum(1 for b in b_correct if b) / max(1, n), 2),
        "delta_pp": round(100.0 * (a_only - b_only) / max(1, n), 2),
        "both_win": both_win,
        "a_only_win": a_only,
        "b_only_win": b_only,
        "both_lose": both_lose,
        "discordant": disc,
        "mcnemar_exact_p": round(p_val, 6),
    }


def bootstrap_ci_mean(
    values: list[float],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Deterministic 1000-resample CPU percentile bootstrap 95% CI (in percentage points)."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / float(n))
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return round(100.0 * lo, 2), round(100.0 * hi, 2)


def percentile(xs: list[float], q: float) -> float:
    """Standard Type-7 linear-interpolation percentile."""
    if not xs:
        return 0.0
    s = sorted(float(x) for x in xs)
    if len(s) == 1:
        return round(s[0], 2)
    pos = max(0.0, min(float(len(s) - 1), float(q) * float(len(s) - 1)))
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, int(math.ceil(pos)))
    frac = pos - float(lo)
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 2)


def dist_summary(xs: list[float]) -> dict[str, Any]:
    if not xs:
        return {"n": 0, "min": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "n": len(xs),
        "min": round(min(xs), 2),
        "p50": percentile(xs, 0.50),
        "p95": percentile(xs, 0.95),
        "max": round(max(xs), 2),
    }


def summarize_longbench_arm(
    records: list[dict[str, Any]],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute Overall, Code Repo, Multi-Doc QA, 95% CIs, TTFT, and verbatim `result.py` metrics."""
    n = len(records)
    correct_flags = [1.0 if bool(r["judge"]) else 0.0 for r in records]
    code_recs = [r for r in records if r.get("domain") == "Code Repository Understanding"]
    mdoc_recs = [r for r in records if r.get("domain") == "Multi-Document QA"]
    code_flags = [1.0 if bool(r["judge"]) else 0.0 for r in code_recs]
    mdoc_flags = [1.0 if bool(r["judge"]) else 0.0 for r in mdoc_recs]

    parse_failures = sum(1 for r in records if r.get("pred") is None)
    ttfts = [float(r["ttft_ms"]) for r in records if "ttft_ms" in r]
    totals = [float(r["total_latency_ms"]) for r in records if "total_latency_ms" in r]
    gen_toks = [float(r["generated_tokens"]) for r in records if "generated_tokens" in r]
    page_ins = [float(r["page_in_ms"]) for r in records if "page_in_ms" in r]
    mints = [float(r["mint_ms"]) for r in records if "mint_ms" in r]

    out: dict[str, Any] = {
        "count": n,
        "correct": int(sum(correct_flags)),
        "accuracy_pct": round(100.0 * sum(correct_flags) / max(1, n), 2),
        "bootstrap_95_ci_pct": list(bootstrap_ci_mean(correct_flags, n_boot=n_boot, seed=seed)),
        "code_repo_correct": int(sum(code_flags)),
        "code_repo_total": len(code_recs),
        "code_repo_acc_pct": round(100.0 * sum(code_flags) / max(1, len(code_recs)), 2),
        "code_repo_95_ci_pct": list(bootstrap_ci_mean(code_flags, n_boot=n_boot, seed=seed + 1)),
        "multi_doc_correct": int(sum(mdoc_flags)),
        "multi_doc_total": len(mdoc_recs),
        "multi_doc_acc_pct": round(100.0 * sum(mdoc_flags) / max(1, len(mdoc_recs)), 2),
        "multi_doc_95_ci_pct": list(bootstrap_ci_mean(mdoc_flags, n_boot=n_boot, seed=seed + 2)),
        "parse_failures": parse_failures,
        "parse_failure_rate_pct": round(100.0 * parse_failures / max(1, n), 2),
        "ttft_ms": dist_summary(ttfts),
        "total_latency_ms": dist_summary(totals),
        "generated_tokens": dist_summary(gen_toks),
        "upstream_result_py": upstream_result_py_metrics(records, compensated=False),
    }
    if page_ins:
        out["page_in_ms"] = dist_summary(page_ins)
    if mints:
        out["mint_ms"] = dist_summary(mints)
    return out


def pair_longbench_arms(
    kvhawk_records: list[dict[str, Any]],
    bf16_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Paired McNemar tests (Overall, Code Repo, Multi-Doc QA) and TTFT speedup."""
    by_id_k = {str(r["_id"]): r for r in kvhawk_records}
    by_id_b = {str(r["_id"]): r for r in bf16_records}
    common_ids = [str(r["_id"]) for r in bf16_records if str(r["_id"]) in by_id_k]

    k_all = [bool(by_id_k[i]["judge"]) for i in common_ids]
    b_all = [bool(by_id_b[i]["judge"]) for i in common_ids]

    code_ids = [i for i in common_ids if by_id_b[i].get("domain") == "Code Repository Understanding"]
    mdoc_ids = [i for i in common_ids if by_id_b[i].get("domain") == "Multi-Document QA"]

    k_ttfts = [float(by_id_k[i]["ttft_ms"]) for i in common_ids if "ttft_ms" in by_id_k[i]]
    b_ttfts = [float(by_id_b[i]["ttft_ms"]) for i in common_ids if "ttft_ms" in by_id_b[i]]
    k_p50 = percentile(k_ttfts, 0.50) if k_ttfts else 0.0
    b_p50 = percentile(b_ttfts, 0.50) if b_ttfts else 0.0
    ttft_speedup = round(b_p50 / k_p50, 2) if k_p50 > 0 else 0.0

    return {
        "overall": exact_mcnemar_pvalue(k_all, b_all),
        "code_repo": exact_mcnemar_pvalue(
            [bool(by_id_k[i]["judge"]) for i in code_ids],
            [bool(by_id_b[i]["judge"]) for i in code_ids],
        ),
        "multi_doc": exact_mcnemar_pvalue(
            [bool(by_id_k[i]["judge"]) for i in mdoc_ids],
            [bool(by_id_b[i]["judge"]) for i in mdoc_ids],
        ),
        "bf16_ttft_p50_ms": b_p50,
        "kvhawk_ttft_p50_ms": k_p50,
        "ttft_speedup_x": ttft_speedup,
    }


# ---------------------------------------------------------------------------
# Frozen LongBench-v2 Bundle Builder & Loader (Zero-PyTorch)
# ---------------------------------------------------------------------------
def build_longbench_bundle(longbench_dir: Path, output_path: Path) -> dict[str, Any]:
    """Package frozen 100/100 manifest + RAG contexts + questions into compact `.json.gz`."""
    manifest_path = longbench_dir / "longbench_v2_100_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha != MANIFEST_EXPECTED_SHA256:
        raise ValueError(f"Manifest SHA-256 mismatch: {manifest_sha} != {MANIFEST_EXPECTED_SHA256}")
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    rag_by_id: dict[str, dict[str, Any]] = {}
    with (longbench_dir / "arm2_rag_contexts.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rag_by_id[str(row["_id"])] = row

    with (longbench_dir / "data.json").open("r", encoding="utf-8") as f:
        raw_data = json.load(f)
    data_by_id = {str(d["_id"]): d for d in raw_data}

    prompt_path = longbench_dir / "upstream_repo" / "prompts" / "0shot_rag.txt"
    prompt_template = prompt_path.read_text(encoding="utf-8") if prompt_path.is_file() else UPSTREAM_0SHOT_RAG_TEMPLATE

    items: list[dict[str, Any]] = []
    for m in manifest["items"]:
        iid = str(m["_id"])
        d = data_by_id[iid]
        rag = rag_by_id[iid]
        items.append(
            {
                "_id": iid,
                "domain": d["domain"],
                "sub_domain": d["sub_domain"],
                "difficulty": d["difficulty"],
                "length": d["length"],
                "question": d["question"],
                "choice_A": d["choice_A"],
                "choice_B": d["choice_B"],
                "choice_C": d["choice_C"],
                "choice_D": d["choice_D"],
                "answer": d["answer"],
                "formatted_context": rag["formatted_context"],
                "selected_tokens_gemma4": int(rag.get("selected_tokens", 8192)),
            }
        )

    assert len(items) == 100, f"Expected 100 items, got {len(items)}"
    n_code = sum(1 for x in items if x["domain"] == "Code Repository Understanding")
    n_mdoc = sum(1 for x in items if x["domain"] == "Multi-Document QA")
    assert n_code == 50 and n_mdoc == 50, f"Expected 50/50 split, got {n_code}/{n_mdoc}"

    bundle = {
        "schema": "kvhawk.longbench_v2_100_bundle/v1",
        "manifest_sha256": manifest_sha,
        "prompt_template_0shot_rag": prompt_template,
        "item_count": len(items),
        "domains": {"Code Repository Understanding": n_code, "Multi-Document QA": n_mdoc},
        "items": items,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_path, "wt", encoding="utf-8") as gz:
        json.dump(bundle, gz, ensure_ascii=False)
    return {
        "output_path": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "manifest_sha256": manifest_sha,
        "item_count": len(items),
    }


def load_longbench_bundle(bundle_path: Path) -> dict[str, Any]:
    if str(bundle_path).endswith(".gz"):
        with gzip.open(bundle_path, "rt", encoding="utf-8") as gz:
            bundle = json.load(gz)
    else:
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if bundle.get("manifest_sha256") != MANIFEST_EXPECTED_SHA256:
        raise ValueError(f"Bundle manifest SHA-256 mismatch: {bundle.get('manifest_sha256')}")
    return bundle


# ---------------------------------------------------------------------------
# RULER Synthetic Multi-Needle + Key-Value Probe Generator (Zero-PyTorch)
# ---------------------------------------------------------------------------
_RULER_TOPICS = [
    "distributed storage compaction",
    "kernel memory page tables",
    "compiler register allocation",
    "network congestion control",
    "database write-ahead logging",
    "gpu warp scheduling",
    "cryptographic hash trees",
    "asynchronous io completion rings",
    "lock-free ring buffers",
    "vector quantization codebooks",
    "filesystem journaling recovery",
    "rpc serialization framing",
]

_RULER_CODENAMES = [
    "ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO",
    "FOXTROT", "GOLF", "HOTEL", "INDIA", "JULIET",
    "KILO", "LIMA", "MIKE", "NOVEMBER", "OSCAR",
    "PAPA", "QUEBEC", "ROMEO", "SIERRA", "TANGO",
]


def _make_filler_paragraph(rng: random.Random, para_idx: int) -> str:
    topic = _RULER_TOPICS[para_idx % len(_RULER_TOPICS)]
    lat = rng.randint(12, 940)
    bw = rng.randint(18, 640)
    rev = rng.randint(100, 999)
    node = rng.randint(1, 64)
    return (
        f"[Log #{para_idx:05d} | subsystem={topic} | rev={rev}] "
        f"Node {node:02d} completed scheduled telemetry sweep across active shards with "
        f"median latency {lat} microseconds and sustained bandwidth {bw} MB/s. "
        f"Checksum verification reported zero silent corruption events and all background "
        f"compaction queues remained within nominal thermal and memory thresholds.\n"
    )


def build_ruler_probes(
    target_tokens: int,
    *,
    n_haystacks: int = 4,
    needles_per_haystack: int = 5,
    seed: int = 2026082,
    approx_chars_per_token: float = 3.8,
) -> list[dict[str, Any]]:
    """Build deterministic RULER multi-needle + KV retrieval suites (`n_haystacks * needles_per_haystack = 20` probes).

    Each haystack has `needles_per_haystack` distinct `(KEY, PASSKEY)` records planted at
    stratified depths spanning 5%..95% of the context.
    """
    rng = random.Random(seed + target_tokens)
    suites: list[dict[str, Any]] = []
    # Reserve ~200 tokens for header + query; fill context to target_tokens
    target_chars = int(max(1024, (target_tokens - 160)) * approx_chars_per_token)
    para_counter = 0

    for h_idx in range(n_haystacks):
        # Generate filler paragraphs up to target_chars
        paras: list[str] = []
        total_chars = 0
        while total_chars < target_chars:
            p = _make_filler_paragraph(rng, para_counter)
            para_counter += 1
            paras.append(p)
            total_chars += len(p)

        # Stratified depths across [5%, 95%] with slight offset per haystack
        base_depths = [0.08 + 0.03 * h_idx + 0.19 * j for j in range(needles_per_haystack)]
        needles: list[dict[str, Any]] = []
        # Insert from back to front so earlier indices don't shift
        insert_plan: list[tuple[int, dict[str, Any]]] = []
        for j, depth in enumerate(base_depths):
            d_clamped = max(0.05, min(0.95, depth))
            pos = max(1, min(len(paras) - 1, int(round(d_clamped * len(paras)))))
            codename = _RULER_CODENAMES[(h_idx * needles_per_haystack + j) % len(_RULER_CODENAMES)]
            key_id = f"{codename}-{target_tokens // 1024:02d}{j + 1}"
            val_code = f"{rng.randint(100000, 999999)}"
            needle_text = (
                f"CRITICAL RECORD: The secret vault passkey for project {key_id} is {val_code}. "
                f"Store {key_id} = {val_code} verbatim.\n"
            )
            needle = {
                "probe_id": f"ruler_{target_tokens // 1024}k_h{h_idx}_n{j}",
                "key_id": key_id,
                "expected_value": val_code,
                "depth_frac": round(d_clamped, 3),
                "needle_text": needle_text,
                "question": (
                    f"What is the exact 6-digit secret vault passkey for project {key_id}? "
                    f"Reply with ONLY the 6-digit number."
                ),
            }
            needles.append(needle)
            insert_plan.append((pos, needle))

        for pos, nd in sorted(insert_plan, key=lambda x: x[0], reverse=True):
            paras.insert(pos, nd["needle_text"])

        suites.append(
            {
                "haystack_id": f"ruler_{target_tokens // 1024}k_h{h_idx}",
                "target_tokens": int(target_tokens),
                "context_text": "".join(paras),
                "probes": needles,
            }
        )
    return suites


def grade_ruler_response(response: str, expected_value: str) -> bool:
    """Exact substring match for the 6-digit needle passkey."""
    return str(expected_value) in str(response)


# ---------------------------------------------------------------------------
# Gemma-4 Canonical Loader (Zero-PyTorch, NO re-run!)
# ---------------------------------------------------------------------------
def load_gemma4_canonical_100(hypic_report_path: Path) -> dict[str, Any]:
    """Pull verified Gemma-4 26B-A4B `100/100` LongBench-v2 numbers from existing report."""
    data = json.loads(hypic_report_path.read_text(encoding="utf-8"))
    arm2 = data["arms_100"]["arm2"]
    arm3 = data["arms_100"]["arm3_v071_hypic"]
    mcn = data["paired_mcnemar_100"]["hypic_vs_arm2"]
    mcn_code = data["paired_mcnemar_100"]["hypic_vs_arm2_code_repo"]
    mcn_mdoc = data["paired_mcnemar_100"]["hypic_vs_arm2_multi_doc"]
    same_gpu = data.get("same_gpu_blackwell_g4_latency", {})
    bf16_ttft = float(same_gpu.get("arm2_8k_rag_bf16_n10", {}).get("ttft_ms", {}).get("p50", arm2["ttft_ms"]["p50"]))
    kvhawk_ttft = float(arm3["ttft_ms"]["p50"])
    return {
        "model_id": GEMMA4_MODEL_ID,
        "archetype": "Hybrid K==V + Sliding Window (5/30 global)",
        "source_report": str(hypic_report_path.name),
        "gpu_name": data["model_and_integrity"]["gpu_name"],
        "bytes_per_token_bf16": 20_480,
        "bytes_per_token_3bit": 1_940,
        "compression_ratio": 10.56,
        "bf16_arm": {
            "name": "Arm 2 (8K Flat BF16 RAG)",
            "overall_acc_pct": arm2["accuracy_pct"],
            "bootstrap_95_ci_pct": arm2["bootstrap_95_ci_pct"],
            "code_repo_acc_pct": arm2["code_repo_acc_pct"],
            "multi_doc_acc_pct": arm2["multi_doc_acc_pct"],
            "ttft_p50_ms": bf16_ttft,
            "parse_failures": arm2["parse_failures"],
        },
        "kvhawk_arm": {
            "name": "Arm 3 v0.7.1 HYPIC (3-bit K==V Paged)",
            "overall_acc_pct": arm3["accuracy_pct"],
            "bootstrap_95_ci_pct": arm3["bootstrap_95_ci_pct"],
            "code_repo_acc_pct": arm3["code_repo_acc_pct"],
            "multi_doc_acc_pct": arm3["multi_doc_acc_pct"],
            "ttft_p50_ms": kvhawk_ttft,
            "parse_failures": arm3["parse_failures"],
        },
        "paired_mcnemar": {
            "overall": mcn,
            "code_repo": mcn_code,
            "multi_doc": mcn_mdoc,
        },
        "ttft_speedup_x": round(bf16_ttft / kvhawk_ttft, 2) if kvhawk_ttft > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Checkpoint JSONL Helpers
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# GPU Helpers (torch / transformers / vllm imported lazily ONLY inside funcs)
# ---------------------------------------------------------------------------
def _compute_weight_sha256(model: Any) -> str:
    """Deterministic SHA-256 over sampled parameter tensors to prove 0 weight updates."""
    import torch

    h = hashlib.sha256()
    with torch.no_grad():
        for idx, (name, p) in enumerate(model.named_parameters()):
            if idx % 17 == 0 or idx < 4:
                t = p.detach().float().reshape(-1)
                step = max(1, t.numel() // 64)
                sample = t[::step][:64].cpu().numpy().tobytes()
                h.update(name.encode("utf-8"))
                h.update(sample)
    return h.hexdigest()


def _chat_parts(tok: Any) -> tuple[str, str]:
    sentinel = "__KVHAWK_V082_SENTINEL__"
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": sentinel}]
        try:
            rendered = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if sentinel in rendered:
            pre, suf = rendered.split(sentinel, 1)
            return pre, suf
    return "User: ", "\n\nAssistant:"


def _eos_ids(tok: Any, model: Any) -> set[int]:
    ids: set[int] = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gen_eos, int):
        ids.add(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        ids.update(int(x) for x in gen_eos)
    return ids


def _extract_cache_layer_kv(cache: Any, num_layers: int) -> list[tuple[Any, Any]]:
    if hasattr(cache, "layers") and len(cache.layers) >= num_layers:
        return [(cache.layers[i].keys.clone(), cache.layers[i].values.clone()) for i in range(num_layers)]
    if hasattr(cache, "key_cache") and len(cache.key_cache) >= num_layers:
        return [(cache.key_cache[i].clone(), cache.value_cache[i].clone()) for i in range(num_layers)]
    return [(cache[i][0].clone(), cache[i][1].clone()) for i in range(num_layers)]


def _greedy_decode_from_logits(
    model: Any,
    first_logits: Any,
    past_key_values: Any,
    *,
    start_pos: int,
    max_new_tokens: int,
    eos_ids: set[int],
) -> tuple[list[int], float]:
    import torch

    device = first_logits.device
    next_tok = int(first_logits.argmax(dim=-1).item())
    gen = [next_tok]
    if next_tok in eos_ids or max_new_tokens <= 1:
        return gen, 0.0

    t0 = time.perf_counter()
    pos = start_pos
    with torch.inference_mode():
        for _ in range(max_new_tokens - 1):
            inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            pos_t = torch.tensor([[pos]], dtype=torch.long, device=device)
            out = model(
                input_ids=inp,
                position_ids=pos_t,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
            gen.append(next_tok)
            pos += 1
            if next_tok in eos_ids:
                break
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return gen, (time.perf_counter() - t0) * 1000.0


def _split_ids_into_segments(token_ids: list[int], segment_max_tokens: int, prefix: str = "seg") -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for idx, off in enumerate(range(0, len(token_ids), segment_max_tokens)):
        chunk = token_ids[off : off + segment_max_tokens]
        specs.append(
            {
                "seg_id": f"{prefix}_{idx:02d}",
                "rel_path": f"{prefix}_{idx:02d}.bin",
                "token_ids": chunk,
                "source_sha256": hashlib.sha256(bytes(str(chunk[:16]), "utf-8")).hexdigest()[:16],
            }
        )
    return specs


def _load_qwen_model(model_id: str = QWEN_MODEL_ID, *, yarn_64k: bool = False) -> tuple[Any, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    if yarn_64k:
        orig_max = int(getattr(cfg, "max_position_embeddings", 32768))
        if orig_max < 65536:
            rp = getattr(cfg, "rope_parameters", None) or {}
            base_theta = float(getattr(cfg, "rope_theta", None) or rp.get("rope_theta", 1_000_000.0))
            yarn_cfg = {
                "rope_type": "yarn",
                "rope_theta": base_theta,
                "factor": 2.0,
                "original_max_position_embeddings": orig_max,
            }
            if hasattr(cfg, "rope_parameters") and cfg.rope_parameters is not None:
                cfg.rope_parameters = yarn_cfg
            else:
                cfg.rope_scaling = yarn_cfg
            cfg.max_position_embeddings = 65536
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        config=cfg,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def _load_deepseek_model(model_id: str = DEEPSEEK_MODEL_ID) -> tuple[Any, Any, bool]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
            trust_remote_code=False,
        )
        used_remote = False
    except Exception as exc:
        _log(f"Native DeepSeek load failed ({type(exc).__name__}: {exc}); falling back to trust_remote_code=True")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
            trust_remote_code=True,
        )
        used_remote = True
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok, used_remote


def _verify_mla_unquantized_parity(model: Any, geom: MLAGeometry) -> tuple[MLAGeometry, dict[str, float]]:
    """Auto-detect exact `rope_interleaved` matching loaded `transformers` DeepSeek-V2 implementation."""
    import torch

    device = next(model.parameters()).device
    probe_ids = torch.arange(100, 132, dtype=torch.long, device=device).unsqueeze(0)
    with torch.inference_mode():
        ref_out = model(input_ids=probe_ids, use_cache=True)
        ref_kv = _extract_cache_layer_kv(ref_out.past_key_values, geom.num_layers)
        del ref_out

    c_list, kpe_list = extract_mla_latents_pre_rope(model, probe_ids, geometry=geom, drop_prefix=0)
    layers = getattr(model, "model", model).layers
    rotary_emb = getattr(getattr(model, "model", model), "rotary_emb", None) or layers[0].self_attn.rotary_emb
    pos_ids = torch.arange(0, 32, dtype=torch.long, device=device).unsqueeze(0)
    attn0 = layers[0].self_attn
    compressed_cache = hasattr(attn0, "expand_kv")

    best_mode = geom.rope_interleaved
    best_k_diff = float("inf")
    v_diff_l0 = 0.0
    for interleaved in (True, False):
        layer_rot = getattr(attn0, "rotary_emb", rotary_emb)
        with torch.inference_mode():
            k_pe_4d = kpe_list[0].view(1, 32, 1, geom.qk_rope_head_dim).transpose(1, 2)
            k_pe_r = apply_mla_rope_on_page_in(k_pe_4d, pos_ids, layer_rot, interleaved=interleaved)
            if compressed_cache:
                c_hat = c_list[0].view(1, 1, 32, geom.kv_lora_rank)
                k_diff = float((k_pe_r - ref_kv[0][1]).abs().max().item())
                v_diff = float((c_hat - ref_kv[0][0]).abs().max().item())
            else:
                H = geom.num_attention_heads
                kv_exp = attn0.kv_b_proj(c_list[0].unsqueeze(0)).view(
                    1, 32, H, geom.qk_nope_head_dim + geom.v_head_dim
                ).transpose(1, 2)
                k_nope, v_hat = torch.split(kv_exp, [geom.qk_nope_head_dim, geom.v_head_dim], dim=-1)
                k_hat = torch.cat((k_nope, k_pe_r.expand(1, H, 32, geom.qk_rope_head_dim)), dim=-1)
                k_diff = float((k_hat - ref_kv[0][0]).abs().max().item())
                v_diff = float((v_hat - ref_kv[0][1]).abs().max().item())
        if k_diff < best_k_diff:
            best_k_diff = k_diff
            best_mode = interleaved
            v_diff_l0 = v_diff

    if best_mode != geom.rope_interleaved:
        geom = MLAGeometry(
            model_id=geom.model_id,
            num_layers=geom.num_layers,
            num_attention_heads=geom.num_attention_heads,
            kv_lora_rank=geom.kv_lora_rank,
            qk_nope_head_dim=geom.qk_nope_head_dim,
            qk_rope_head_dim=geom.qk_rope_head_dim,
            v_head_dim=geom.v_head_dim,
            k_pe_mode=geom.k_pe_mode,
            rope_theta=geom.rope_theta,
            rope_interleaved=best_mode,
        )
    return geom, {
        "selected_rope_interleaved": float(1.0 if best_mode else 0.0),
        "unquantized_k_max_abs_diff_l0": round(best_k_diff, 6),
        "unquantized_v_max_abs_diff_l0": round(v_diff_l0, 6),
    }


def _split_0shot_rag_prompt(
    template: str,
    item: dict[str, Any],
    pre_chat: str,
    suf_chat: str,
) -> tuple[str, str, str]:
    """Split verbatim `0shot_rag.txt` around `$DOC$` so `header + doc + query` is byte-identical."""
    doc_marker = "$DOC$"
    before_doc, after_doc = template.split(doc_marker, 1)
    header_str = pre_chat + before_doc
    doc_str = str(item["formatted_context"]).strip()
    query_str = (
        after_doc.replace("$Q$", str(item["question"]).strip())
        .replace("$C_A$", str(item["choice_A"]).strip())
        .replace("$C_B$", str(item["choice_B"]).strip())
        .replace("$C_C$", str(item["choice_C"]).strip())
        .replace("$C_D$", str(item["choice_D"]).strip())
        + suf_chat
    )
    return header_str, doc_str, query_str


# ---------------------------------------------------------------------------
# Phase 1 & 2: Full 100/100 LongBench-v2 on Qwen2.5-Coder-7B & DeepSeek-V2-Lite
# ---------------------------------------------------------------------------
def run_longbench_100_archetype(
    archetype: str,
    bundle_path: Path,
    work_dir: Path,
    *,
    context_budget: int = DEFAULT_CONTEXT_BUDGET,
    segment_max_tokens: int = DEFAULT_SEGMENT_MAX_TOKENS,
    left_ctx_tokens: int = DEFAULT_LEFT_CTX_TOKENS,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_items: int | None = None,
) -> dict[str, Any]:
    """Run full `100/100` LongBench-v2 (`Arm BF16` vs `Arm KVHawk`) for `qwen` or `deepseek`."""
    import torch

    assert archetype in ("qwen", "deepseek"), f"Unknown archetype: {archetype}"
    assert torch.cuda.is_available(), "CUDA GPU required!"

    bundle = load_longbench_bundle(bundle_path)
    items = bundle["items"][:max_items] if max_items else bundle["items"]
    template = bundle.get("prompt_template_0shot_rag", UPSTREAM_0SHOT_RAG_TEMPLATE)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (2**30), 2)
    work_dir.mkdir(parents=True, exist_ok=True)
    bf16_jsonl = work_dir / f"lb100_{archetype}_bf16.jsonl"
    kvhawk_jsonl = work_dir / f"lb100_{archetype}_kvhawk.jsonl"

    done_bf16 = {str(r["_id"]): r for r in load_jsonl(bf16_jsonl)}
    done_kvhawk = {str(r["_id"]): r for r in load_jsonl(kvhawk_jsonl)}

    t_load0 = time.perf_counter()
    if archetype == "qwen":
        model_id = QWEN_MODEL_ID
        model, tok = _load_qwen_model(model_id)
        geom: Any = DualKVGeometry.from_hf_config(model.config, model_id=model_id)
        codec: Any = DualKV3BitCodec(geom.head_dim, num_layers=geom.num_layers, base_seed=DEFAULT_BASE_SEED)
        parity_info: dict[str, Any] = {"subtract_proj_bias": True}
        bytes_per_tok_3bit = geom.bytes_per_token_3bit
        bytes_per_tok_bf16 = geom.bytes_per_token_bf16
        compression_ratio = round(geom.compression_ratio, 2)
    else:
        model_id = DEEPSEEK_MODEL_ID
        model, tok, used_remote = _load_deepseek_model(model_id)
        geom = MLAGeometry.from_hf_config(model.config, model_id=model_id, k_pe_mode="3bit")
        geom, parity_info = _verify_mla_unquantized_parity(model, geom)
        parity_info["used_remote_code"] = used_remote
        codec = MLA3BitCodec.from_geometry(geom, base_seed=DEFAULT_BASE_SEED)
        bytes_per_tok_3bit = geom.bytes_per_token_3bit
        bytes_per_tok_bf16 = geom.bytes_per_token_bf16_mla
        compression_ratio = round(geom.compression_vs_bf16_mla, 2)

    torch.cuda.synchronize()
    load_s = round(time.perf_counter() - t_load0, 2)
    weight_sha_before = _compute_weight_sha256(model)
    pre_chat, suf_chat = _chat_parts(tok)
    eos_ids = _eos_ids(tok, model)

    _log(
        f"[{archetype}] Loaded {model_id} in {load_s}s on {gpu_name} ({vram_gib} GiB) | "
        f"3-bit={bytes_per_tok_3bit} B/tok vs BF16={bytes_per_tok_bf16} B/tok ({compression_ratio}x) | "
        f"resuming bf16={len(done_bf16)}/{len(items)}, kvhawk={len(done_kvhawk)}/{len(items)}"
    )

    # Warmup CUDA allocator & SDPA once
    with torch.inference_mode():
        w_ids = tok.encode(pre_chat + "Warmup.", add_special_tokens=False)
        _ = model(input_ids=torch.tensor([w_ids], dtype=torch.long, device="cuda:0"), use_cache=True)
    torch.cuda.synchronize()

    tenant_id = f"tenant-{archetype}-lb100"
    t_loop0 = time.perf_counter()

    for idx, item in enumerate(items):
        iid = str(item["_id"])
        need_bf16 = iid not in done_bf16
        need_kvhawk = iid not in done_kvhawk
        if not need_bf16 and not need_kvhawk:
            continue

        header_str, doc_str, query_str = _split_0shot_rag_prompt(template, item, pre_chat, suf_chat)
        header_ids = list(tok.encode(header_str, add_special_tokens=False))
        if archetype == "deepseek" and tok.bos_token_id is not None and (not header_ids or header_ids[0] != int(tok.bos_token_id)):
            header_ids = [int(tok.bos_token_id)] + header_ids
        doc_ids = list(tok.encode(doc_str, add_special_tokens=False))
        q_ids = list(tok.encode(query_str, add_special_tokens=False))

        # Enforce exact 8K context budget (header + doc <= context_budget)
        max_doc = max(256, context_budget - len(header_ids))
        if len(doc_ids) > max_doc:
            doc_ids = doc_ids[:max_doc]

        # -- Arm BF16: 8K Flat BF16 RAG --
        if need_bf16:
            full_ids = header_ids + doc_ids + q_ids
            full_inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                b_out = model(input_ids=full_inp, use_cache=True)
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            first_logits = b_out.logits[0, -1].detach().clone()
            gen_ids, dec_ms = _greedy_decode_from_logits(
                model,
                first_logits,
                b_out.past_key_values,
                start_pos=len(full_ids),
                max_new_tokens=max_new_tokens,
                eos_ids=eos_ids,
            )
            del b_out, first_logits, full_inp
            torch.cuda.empty_cache()

            resp = tok.decode(gen_ids, skip_special_tokens=True).strip()
            pred = extract_answer(resp)
            judge, _ = score_prediction(pred, str(item["answer"]), compensated=False)
            rec_b = {
                "_id": iid,
                "domain": item["domain"],
                "sub_domain": item["sub_domain"],
                "difficulty": item["difficulty"],
                "length": item["length"],
                "answer": item["answer"],
                "pred": pred,
                "judge": bool(judge),
                "context_tokens": len(header_ids) + len(doc_ids),
                "query_tokens": len(q_ids),
                "generated_tokens": len(gen_ids),
                "ttft_ms": round(ttft_ms, 2),
                "decode_ms": round(dec_ms, 2),
                "total_latency_ms": round(ttft_ms + dec_ms, 2),
                "response_tail": resp[-240:],
            }
            append_jsonl(bf16_jsonl, rec_b)
            done_bf16[iid] = rec_b

        # -- Arm KVHawk: 8K 3-bit Paged (4K segs, left_ctx=256, verify-once + pinned H2D + BlockJack) --
        if need_kvhawk:
            seg_specs = _split_ids_into_segments(doc_ids, segment_max_tokens, prefix=f"{archetype}_{idx:03d}")
            sink_ids = header_ids[: min(64, len(header_ids))]
            with tempfile.TemporaryDirectory(prefix=f"v082_{archetype}_{idx:03d}_") as img_dir:
                t_m0 = time.perf_counter()
                if archetype == "qwen":
                    img, mint_stats = mint_dual_kv_image(
                        model,
                        seg_specs,
                        img_dir,
                        sink_ids=sink_ids,
                        initial_left_ctx_ids=(),
                        left_ctx_tokens=left_ctx_tokens,
                        segment_max_tokens=segment_max_tokens,
                        base_seed=DEFAULT_BASE_SEED,
                        model_id=model_id,
                    )
                    del img
                    cold_img: Any = DualKV3BitImage.open(img_dir, verify_once=True)
                else:
                    img, mint_stats = mint_mla_kv_image(
                        model,
                        seg_specs,
                        img_dir,
                        sink_ids=sink_ids,
                        initial_left_ctx_ids=(),
                        left_ctx_tokens=left_ctx_tokens,
                        segment_max_tokens=segment_max_tokens,
                        k_pe_mode="3bit",
                        base_seed=DEFAULT_BASE_SEED,
                        model_id=model_id,
                    )
                    del img
                    cold_img = MLA3BitImage.open(img_dir, verify_once=True)
                mint_ms = (time.perf_counter() - t_m0) * 1000.0

                cold_img.preload_pinned_host()
                guard = BlockJackMACGuard()
                guard.register_tenant(tenant_id, b"v082-matrix-blockjack-key-32byte")
                cold_img.bind_blockjack_guard(guard, tenant_id)

                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                t_h0 = time.perf_counter()
                with torch.inference_mode():
                    h_inp = torch.tensor([header_ids], dtype=torch.long, device="cuda:0")
                    h_out = model(input_ids=h_inp, use_cache=True)
                    header_kv = _extract_cache_layer_kv(h_out.past_key_values, geom.num_layers)
                    del h_out, h_inp
                torch.cuda.synchronize()
                header_ms = (time.perf_counter() - t_h0) * 1000.0

                if archetype == "qwen":
                    paged_cache, pin_tel = page_in_dual_kv_to_dynamic_cache(
                        cold_img,
                        model,
                        header_kv=header_kv,
                        header_len=len(header_ids),
                        verify_sha256=True,
                        verify_once=True,
                        use_pinned_host=True,
                        blockjack_guard=guard,
                        tenant_id=tenant_id,
                        codec=codec,
                    )
                else:
                    paged_cache, pin_tel = page_in_mla_kv_to_cache(
                        cold_img,
                        model,
                        header_kv=header_kv,
                        header_len=len(header_ids),
                        verify_sha256=True,
                        verify_once=True,
                        use_pinned_host=True,
                        blockjack_guard=guard,
                        tenant_id=tenant_id,
                        codec=codec,
                    )
                del header_kv

                start_q_pos = len(header_ids) + cold_img.total_tokens
                q_inp = torch.tensor([q_ids], dtype=torch.long, device="cuda:0")
                q_pos = torch.arange(start_q_pos, start_q_pos + len(q_ids), dtype=torch.long, device="cuda:0").unsqueeze(0)
                t_q0 = time.perf_counter()
                with torch.inference_mode():
                    p_out = model(
                        input_ids=q_inp,
                        position_ids=q_pos,
                        past_key_values=paged_cache,
                        use_cache=True,
                    )
                torch.cuda.synchronize()
                q_prefill_ms = (time.perf_counter() - t_q0) * 1000.0
                page_in_ms = float(pin_tel["total_page_in_ms"])
                ttft_ms = header_ms + page_in_ms + q_prefill_ms

                first_logits = p_out.logits[0, -1].detach().clone()
                gen_ids, dec_ms = _greedy_decode_from_logits(
                    model,
                    first_logits,
                    p_out.past_key_values,
                    start_pos=start_q_pos + len(q_ids),
                    max_new_tokens=max_new_tokens,
                    eos_ids=eos_ids,
                )
                cold_img.release_pinned_host()
                del p_out, paged_cache, first_logits, q_inp, q_pos, cold_img
                torch.cuda.empty_cache()

            resp = tok.decode(gen_ids, skip_special_tokens=True).strip()
            pred = extract_answer(resp)
            judge, _ = score_prediction(pred, str(item["answer"]), compensated=False)
            rec_k = {
                "_id": iid,
                "domain": item["domain"],
                "sub_domain": item["sub_domain"],
                "difficulty": item["difficulty"],
                "length": item["length"],
                "answer": item["answer"],
                "pred": pred,
                "judge": bool(judge),
                "context_tokens": len(header_ids) + len(doc_ids),
                "query_tokens": len(q_ids),
                "generated_tokens": len(gen_ids),
                "header_ms": round(header_ms, 2),
                "page_in_ms": round(page_in_ms, 2),
                "query_prefill_ms": round(q_prefill_ms, 2),
                "ttft_ms": round(ttft_ms, 2),
                "decode_ms": round(dec_ms, 2),
                "total_latency_ms": round(ttft_ms + dec_ms, 2),
                "mint_ms": round(mint_ms, 2),
                "used_pinned_host": bool(pin_tel.get("used_pinned_host", False)),
                "blockjack_verified": bool(pin_tel.get("blockjack_verified", False)),
                "sha256_reverified": bool(pin_tel.get("sha256_reverified", False)),
                "response_tail": resp[-240:],
            }
            append_jsonl(kvhawk_jsonl, rec_k)
            done_kvhawk[iid] = rec_k

        if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
            b_acc = 100.0 * sum(1 for r in done_bf16.values() if r["judge"]) / max(1, len(done_bf16))
            k_acc = 100.0 * sum(1 for r in done_kvhawk.values() if r["judge"]) / max(1, len(done_kvhawk))
            elapsed = time.perf_counter() - t_loop0
            _log(
                f"[{archetype}] {idx + 1}/{len(items)} done ({elapsed:.1f}s) | "
                f"BF16={b_acc:.1f}% vs KVHawk={k_acc:.1f}%"
            )

    weight_sha_after = _compute_weight_sha256(model)
    assert weight_sha_before == weight_sha_after, "Weight SHA-256 changed during evaluation!"

    bf16_list = [done_bf16[str(it["_id"])] for it in items]
    kvhawk_list = [done_kvhawk[str(it["_id"])] for it in items]

    summary = {
        "archetype": archetype,
        "model_id": model_id,
        "gpu_name": gpu_name,
        "vram_total_gib": vram_gib,
        "model_load_s": load_s,
        "weight_sha_before": weight_sha_before,
        "weight_sha_after": weight_sha_after,
        "weight_updates": 0,
        "bytes_per_token_3bit": bytes_per_tok_3bit,
        "bytes_per_token_bf16": bytes_per_tok_bf16,
        "compression_ratio": compression_ratio,
        "extra_geometry": (
            {"compression_vs_bf16_mha": round(geom.compression_vs_bf16_mha, 2), "bytes_per_token_bf16_mha": geom.bytes_per_token_bf16_mha}
            if archetype == "deepseek"
            else {}
        ),
        "parity_info": parity_info,
        "config": {
            "context_budget": context_budget,
            "segment_max_tokens": segment_max_tokens,
            "left_ctx_tokens": left_ctx_tokens,
            "max_new_tokens": max_new_tokens,
            "bootstrap_resamples": DEFAULT_BOOTSTRAP_RESAMPLES,
        },
        "bf16": summarize_longbench_arm(bf16_list),
        "kvhawk": summarize_longbench_arm(kvhawk_list),
        "paired": pair_longbench_arms(kvhawk_list, bf16_list),
    }

    out_path = work_dir / f"summary_lb100_{archetype}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------
# Phase 3: RULER Multi-Length Needle/KV Curve (4K / 8K / 16K / 32K [/ 64K])
# ---------------------------------------------------------------------------
def run_ruler_curve_archetype(
    archetype: str,
    work_dir: Path,
    *,
    lengths: list[int],
    n_haystacks: int = 4,
    needles_per_haystack: int = 5,
    segment_max_tokens: int = DEFAULT_SEGMENT_MAX_TOKENS,
    left_ctx_tokens: int = DEFAULT_LEFT_CTX_TOKENS,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Run RULER synthetic multi-needle + KV retrieval curve (`N=20` probes/length)."""
    import torch

    assert archetype in ("qwen", "deepseek")
    assert torch.cuda.is_available()

    gpu_name = torch.cuda.get_device_name(0)
    work_dir.mkdir(parents=True, exist_ok=True)
    need_yarn_64k = archetype == "qwen" and any(L > 32768 for L in lengths)

    if archetype == "qwen":
        model_id = QWEN_MODEL_ID
        model, tok = _load_qwen_model(model_id, yarn_64k=need_yarn_64k)
        geom: Any = DualKVGeometry.from_hf_config(model.config, model_id=model_id)
        codec: Any = DualKV3BitCodec(geom.head_dim, num_layers=geom.num_layers, base_seed=DEFAULT_BASE_SEED)
        bytes_per_tok_3bit = geom.bytes_per_token_3bit
        bytes_per_tok_bf16 = geom.bytes_per_token_bf16
    else:
        model_id = DEEPSEEK_MODEL_ID
        model, tok, _ = _load_deepseek_model(model_id)
        geom = MLAGeometry.from_hf_config(model.config, model_id=model_id, k_pe_mode="3bit")
        geom, _ = _verify_mla_unquantized_parity(model, geom)
        codec = MLA3BitCodec.from_geometry(geom, base_seed=DEFAULT_BASE_SEED)
        bytes_per_tok_3bit = geom.bytes_per_token_3bit
        bytes_per_tok_bf16 = geom.bytes_per_token_bf16_mla

    max_pos = int(getattr(model.config, "max_position_embeddings", 32768))
    pre_chat, suf_chat = _chat_parts(tok)
    eos_ids = _eos_ids(tok, model)
    tenant_id = f"tenant-{archetype}-ruler"

    # Warmup
    with torch.inference_mode():
        w_ids = tok.encode(pre_chat + "Warmup.", add_special_tokens=False)
        _ = model(input_ids=torch.tensor([w_ids], dtype=torch.long, device="cuda:0"), use_cache=True)
    torch.cuda.synchronize()

    per_length: dict[str, Any] = {}
    for target_len in lengths:
        if target_len > max_pos:
            _log(f"[{archetype}-ruler] Skipping {target_len} > max_position_embeddings={max_pos}")
            continue
        _log(f"[{archetype}-ruler] Running length={target_len} ({n_haystacks}x{needles_per_haystack} probes)...")
        suites = build_ruler_probes(
            target_len,
            n_haystacks=n_haystacks,
            needles_per_haystack=needles_per_haystack,
        )
        bf16_hits = 0
        kvhawk_hits = 0
        bf16_ttfts: list[float] = []
        kvhawk_ttfts: list[float] = []
        page_in_ms_list: list[float] = []
        actual_ctx_lens: list[int] = []
        probe_records: list[dict[str, Any]] = []

        header_str = pre_chat + "Read the following system logs carefully and remember every secret vault passkey.\n\n<logs>\n"
        header_ids = list(tok.encode(header_str, add_special_tokens=False))
        if archetype == "deepseek" and tok.bos_token_id is not None and (not header_ids or header_ids[0] != int(tok.bos_token_id)):
            header_ids = [int(tok.bos_token_id)] + header_ids
        sink_ids = header_ids[: min(64, len(header_ids))]

        for h_idx, suite in enumerate(suites):
            doc_ids = list(tok.encode(suite["context_text"], add_special_tokens=False))
            max_doc = max(512, target_len - len(header_ids) - 96)
            if len(doc_ids) > max_doc:
                # Truncate only if needed; check that needles aren't dropped by trimming excess cleanly
                doc_ids = doc_ids[:max_doc]
            actual_ctx_lens.append(len(header_ids) + len(doc_ids))

            seg_specs = _split_ids_into_segments(doc_ids, segment_max_tokens, prefix=f"r{target_len}_h{h_idx}")
            with tempfile.TemporaryDirectory(prefix=f"v082_ruler_{archetype}_{target_len}_h{h_idx}_") as img_dir:
                if archetype == "qwen":
                    img, _ = mint_dual_kv_image(
                        model,
                        seg_specs,
                        img_dir,
                        sink_ids=sink_ids,
                        initial_left_ctx_ids=(),
                        left_ctx_tokens=left_ctx_tokens,
                        segment_max_tokens=segment_max_tokens,
                        base_seed=DEFAULT_BASE_SEED,
                        model_id=model_id,
                    )
                    del img
                    cold_img: Any = DualKV3BitImage.open(img_dir, verify_once=True)
                else:
                    img, _ = mint_mla_kv_image(
                        model,
                        seg_specs,
                        img_dir,
                        sink_ids=sink_ids,
                        initial_left_ctx_ids=(),
                        left_ctx_tokens=left_ctx_tokens,
                        segment_max_tokens=segment_max_tokens,
                        k_pe_mode="3bit",
                        base_seed=DEFAULT_BASE_SEED,
                        model_id=model_id,
                    )
                    del img
                    cold_img = MLA3BitImage.open(img_dir, verify_once=True)

                cold_img.preload_pinned_host()
                guard = BlockJackMACGuard()
                guard.register_tenant(tenant_id, b"v082-ruler-blockjack-key-32bytes")
                cold_img.bind_blockjack_guard(guard, tenant_id)

                for probe in suite["probes"]:
                    q_str = f"\n</logs>\n\n{probe['question']}" + suf_chat
                    q_ids = list(tok.encode(q_str, add_special_tokens=False))

                    # -- Full BF16 --
                    full_ids = header_ids + doc_ids + q_ids
                    full_inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        b_out = model(input_ids=full_inp, use_cache=True)
                    torch.cuda.synchronize()
                    b_ttft = (time.perf_counter() - t0) * 1000.0
                    b_logits = b_out.logits[0, -1].detach().clone()
                    b_gen, _ = _greedy_decode_from_logits(
                        model,
                        b_logits,
                        b_out.past_key_values,
                        start_pos=len(full_ids),
                        max_new_tokens=max_new_tokens,
                        eos_ids=eos_ids,
                    )
                    del b_out, b_logits, full_inp
                    torch.cuda.empty_cache()
                    b_resp = tok.decode(b_gen, skip_special_tokens=True).strip()
                    b_ok = grade_ruler_response(b_resp, probe["expected_value"])
                    bf16_hits += int(b_ok)
                    bf16_ttfts.append(b_ttft)

                    # -- KVHawk 3-bit Paged --
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    t_h0 = time.perf_counter()
                    with torch.inference_mode():
                        h_inp = torch.tensor([header_ids], dtype=torch.long, device="cuda:0")
                        h_out = model(input_ids=h_inp, use_cache=True)
                        header_kv = _extract_cache_layer_kv(h_out.past_key_values, geom.num_layers)
                        del h_out, h_inp
                    torch.cuda.synchronize()
                    h_ms = (time.perf_counter() - t_h0) * 1000.0

                    if archetype == "qwen":
                        paged_cache, pin_tel = page_in_dual_kv_to_dynamic_cache(
                            cold_img,
                            model,
                            header_kv=header_kv,
                            header_len=len(header_ids),
                            verify_sha256=True,
                            verify_once=True,
                            use_pinned_host=True,
                            blockjack_guard=guard,
                            tenant_id=tenant_id,
                            codec=codec,
                        )
                    else:
                        paged_cache, pin_tel = page_in_mla_kv_to_cache(
                            cold_img,
                            model,
                            header_kv=header_kv,
                            header_len=len(header_ids),
                            verify_sha256=True,
                            verify_once=True,
                            use_pinned_host=True,
                            blockjack_guard=guard,
                            tenant_id=tenant_id,
                            codec=codec,
                        )
                    del header_kv

                    start_q_pos = len(header_ids) + cold_img.total_tokens
                    q_inp = torch.tensor([q_ids], dtype=torch.long, device="cuda:0")
                    q_pos = torch.arange(start_q_pos, start_q_pos + len(q_ids), dtype=torch.long, device="cuda:0").unsqueeze(0)
                    t_q0 = time.perf_counter()
                    with torch.inference_mode():
                        p_out = model(
                            input_ids=q_inp,
                            position_ids=q_pos,
                            past_key_values=paged_cache,
                            use_cache=True,
                        )
                    torch.cuda.synchronize()
                    q_ms = (time.perf_counter() - t_q0) * 1000.0
                    pin_ms = float(pin_tel["total_page_in_ms"])
                    k_ttft = h_ms + pin_ms + q_ms
                    k_logits = p_out.logits[0, -1].detach().clone()
                    k_gen, _ = _greedy_decode_from_logits(
                        model,
                        k_logits,
                        p_out.past_key_values,
                        start_pos=start_q_pos + len(q_ids),
                        max_new_tokens=max_new_tokens,
                        eos_ids=eos_ids,
                    )
                    del p_out, paged_cache, k_logits, q_inp, q_pos
                    torch.cuda.empty_cache()
                    k_resp = tok.decode(k_gen, skip_special_tokens=True).strip()
                    k_ok = grade_ruler_response(k_resp, probe["expected_value"])
                    kvhawk_hits += int(k_ok)
                    kvhawk_ttfts.append(k_ttft)
                    page_in_ms_list.append(pin_ms)

                    probe_records.append(
                        {
                            "probe_id": probe["probe_id"],
                            "depth_frac": probe["depth_frac"],
                            "bf16_ok": b_ok,
                            "kvhawk_ok": k_ok,
                            "bf16_ttft_ms": round(b_ttft, 2),
                            "kvhawk_ttft_ms": round(k_ttft, 2),
                        }
                    )

                cold_img.release_pinned_host()
                del cold_img

        n_probes = len(probe_records)
        b_p50 = percentile(bf16_ttfts, 0.50)
        k_p50 = percentile(kvhawk_ttfts, 0.50)
        per_length[f"{target_len // 1024}K"] = {
            "target_tokens": target_len,
            "mean_actual_context_tokens": round(sum(actual_ctx_lens) / max(1, len(actual_ctx_lens)), 1),
            "n_probes": n_probes,
            "bf16_correct": bf16_hits,
            "bf16_acc_pct": round(100.0 * bf16_hits / max(1, n_probes), 1),
            "kvhawk_correct": kvhawk_hits,
            "kvhawk_acc_pct": round(100.0 * kvhawk_hits / max(1, n_probes), 1),
            "bf16_ttft_ms": dist_summary(bf16_ttfts),
            "kvhawk_ttft_ms": dist_summary(kvhawk_ttfts),
            "page_in_ms": dist_summary(page_in_ms_list),
            "ttft_speedup_x": round(b_p50 / k_p50, 2) if k_p50 > 0 else 0.0,
            "kv_bytes_per_token_bf16": bytes_per_tok_bf16,
            "kv_bytes_per_token_3bit": bytes_per_tok_3bit,
            "kv_on_disk_mib_3bit": round((bytes_per_tok_3bit * target_len) / (2**20), 2),
            "kv_vram_mib_bf16": round((bytes_per_tok_bf16 * target_len) / (2**20), 2),
        }
        _log(
            f"[{archetype}-ruler] {target_len // 1024}K: "
            f"BF16={bf16_hits}/{n_probes} ({b_p50:.1f}ms) vs "
            f"KVHawk={kvhawk_hits}/{n_probes} ({k_p50:.1f}ms, {per_length[f'{target_len // 1024}K']['ttft_speedup_x']}x)"
        )

    out = {
        "archetype": archetype,
        "model_id": model_id,
        "gpu_name": gpu_name,
        "max_position_embeddings": max_pos,
        "yarn_64k_enabled": need_yarn_64k,
        "bytes_per_token_3bit": bytes_per_tok_3bit,
        "bytes_per_token_bf16": bytes_per_tok_bf16,
        "lengths": per_length,
    }
    (work_dir / f"summary_ruler_{archetype}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Phase 4: Same-GPU vLLM Automatic Prefix Caching (APC) / LMCache Baseline
# ---------------------------------------------------------------------------
def run_vllm_apc_baseline(
    work_dir: Path,
    *,
    lengths: list[int] | None = None,
    n_items: int = 20,
) -> dict[str, Any]:
    """Run same-GPU `vLLM` Automatic Prefix Caching (APC) baseline on `Qwen2.5-Coder-7B-Instruct`."""
    import torch
    from transformers import AutoTokenizer
    import vllm
    from vllm import LLM, SamplingParams

    lengths = lengths or [8192, 16384]
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (2**30), 2)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Check whether lmcache is cleanly installed
    lmcache_available = False
    lmcache_version = None
    try:
        import lmcache  # type: ignore

        lmcache_available = True
        lmcache_version = getattr(lmcache, "__version__", "installed")
    except Exception:
        lmcache_available = False

    tok = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
    pre_chat, suf_chat = _chat_parts(tok)
    max_model_len = max(lengths) + 512

    _log(
        f"[vllm-apc] Starting vLLM {vllm.__version__} on {gpu_name} ({vram_gib} GiB) | "
        f"enable_prefix_caching=True | lmcache_available={lmcache_available}"
    )
    t_init0 = time.perf_counter()
    llm = LLM(
        model=QWEN_MODEL_ID,
        dtype="bfloat16",
        enable_prefix_caching=True,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.85,
    )
    init_s = round(time.perf_counter() - t_init0, 2)
    vllm_allocated_mib = round(torch.cuda.memory_allocated() / (2**20), 1)
    vllm_reserved_mib = round(torch.cuda.memory_reserved() / (2**20), 1)

    # Single-token generation measures exact end-to-end TTFT in vLLM offline engine
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1)

    # Warmup vLLM CUDA graphs
    _ = llm.generate(["Hello, warmup test."], sp_ttft, use_tqdm=False)

    per_length: dict[str, Any] = {}
    bytes_per_tok_bf16 = QWEN25_CODER_7B_GEOMETRY.bytes_per_token_bf16  # 57,344

    for target_len in lengths:
        suites = build_ruler_probes(target_len, n_haystacks=4, needles_per_haystack=5, seed=9900 + target_len)
        # 20 cold prompts (unique salt prefix so vLLM prefix cache CANNOT hit)
        cold_ttfts: list[float] = []
        warm_ttfts: list[float] = []

        # Build 20 unique cold prompts of exact target_len tokens
        base_ctx = suites[0]["context_text"]
        base_ids = tok.encode(base_ctx, add_special_tokens=False)
        body_len = target_len - 64

        for i in range(n_items):
            salt = f"[COLD-SESSION-{target_len}-{i:03d}-{hashlib.sha256(str(i).encode()).hexdigest()[:12]}]\n"
            salt_ids = tok.encode(pre_chat + salt, add_special_tokens=False)
            q_ids = tok.encode(f"\nQuestion {i}: reply with OK." + suf_chat, add_special_tokens=False)
            prompt_ids = (salt_ids + base_ids)[: target_len - len(q_ids)] + q_ids
            prompt_text = tok.decode(prompt_ids, skip_special_tokens=False)
            t0 = time.perf_counter()
            _ = llm.generate([prompt_text], sp_ttft, use_tqdm=False)
            cold_ttfts.append((time.perf_counter() - t0) * 1000.0)

        # Warm prefix-hit prompts: 1 shared prefix (target_len - 48 tokens), 20 distinct query suffixes
        shared_prefix_ids = tok.encode(pre_chat + f"[WARM-SHARED-PREFIX-{target_len}]\n", add_special_tokens=False)
        shared_prefix_ids = (shared_prefix_ids + base_ids)[:body_len]
        shared_prefix_text = tok.decode(shared_prefix_ids, skip_special_tokens=False)
        # Prime the prefix cache once
        _ = llm.generate([shared_prefix_text + "\nPrime query." + suf_chat], sp_ttft, use_tqdm=False)

        for i in range(n_items):
            q_suffix = f"\nWarm query #{i:02d}: what is the status of shard {i:02d}?" + suf_chat
            t0 = time.perf_counter()
            _ = llm.generate([shared_prefix_text + q_suffix], sp_ttft, use_tqdm=False)
            warm_ttfts.append((time.perf_counter() - t0) * 1000.0)

        kv_vram_mib = round((bytes_per_tok_bf16 * target_len) / (2**20), 2)
        cold_p50 = percentile(cold_ttfts, 0.50)
        warm_p50 = percentile(warm_ttfts, 0.50)
        per_length[f"{target_len // 1024}K"] = {
            "target_tokens": target_len,
            "n_items": n_items,
            "cold_prefill_ttft_ms": dist_summary(cold_ttfts),
            "warm_prefix_hit_ttft_ms": dist_summary(warm_ttfts),
            "apc_warm_vs_cold_speedup_x": round(cold_p50 / warm_p50, 2) if warm_p50 > 0 else 0.0,
            "kv_vram_mib_per_context_bf16": kv_vram_mib,
            "on_disk_kv_mib": None,
            "on_disk_kv_note": "N/A (GPU-RAM only; pure vLLM APC has no persistent on-disk compressed KV format)",
        }
        _log(
            f"[vllm-apc] {target_len // 1024}K: cold p50={cold_p50:.1f}ms | "
            f"warm hit p50={warm_p50:.1f}ms ({per_length[f'{target_len // 1024}K']['apc_warm_vs_cold_speedup_x']}x) | "
            f"KV VRAM/ctx={kv_vram_mib} MiB"
        )

    out = {
        "backend": "vllm_apc_only",
        "disclosure": (
            "Pure vLLM Automatic Prefix Caching (enable_prefix_caching=True, GPU-RAM KV block pool only). "
            + ("LMCache detected but benchmarked pure vLLM APC for clean apples-to-apples GPU prefix caching."
               if lmcache_available
               else "LMCache not installed; pure vLLM APC benchmarked.")
        ),
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "lmcache_available": lmcache_available,
        "lmcache_version": lmcache_version,
        "model_id": QWEN_MODEL_ID,
        "gpu_name": gpu_name,
        "vram_total_gib": vram_gib,
        "engine_init_s": init_s,
        "vllm_gpu_allocated_mib": vllm_allocated_mib,
        "vllm_gpu_reserved_mib": vllm_reserved_mib,
        "lengths": per_length,
    }
    (work_dir / "summary_vllm_apc.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Unified Report Builder (JSON + Markdown) — Pure Python, Zero-PyTorch
# ---------------------------------------------------------------------------
def build_unified_report(
    *,
    hypic_report_path: Path,
    qwen_lb100: dict[str, Any],
    deepseek_lb100: dict[str, Any],
    qwen_ruler: dict[str, Any],
    deepseek_ruler: dict[str, Any],
    vllm_apc: dict[str, Any],
    compute_ledger: dict[str, Any],
    output_json: Path,
    output_md: Path,
) -> dict[str, Any]:
    """Assemble unified 3-Archetype JSON & Markdown reports."""
    gemma4 = load_gemma4_canonical_100(hypic_report_path)

    report = {
        "schema": REPORT_SCHEMA,
        "version": "0.8.2",
        "branch": "feat/v082-3archetype-matrix",
        "dataset": {
            "name": "THUDM/LongBench-v2",
            "manifest_items": 100,
            "manifest_sha256": MANIFEST_EXPECTED_SHA256,
            "domains": {"Code Repository Understanding": 50, "Multi-Document QA": 50},
            "scoring": "verbatim upstream result.py (compensated=False, exact extract_answer)",
            "bootstrap_resamples": DEFAULT_BOOTSTRAP_RESAMPLES,
        },
        "archetypes_longbench_100": {
            "gemma4_26b_keqv": gemma4,
            "qwen25_coder_7b_gqa": qwen_lb100,
            "deepseek_v2_lite_mla": deepseek_lb100,
        },
        "ruler_curves": {
            "qwen25_coder_7b_gqa": qwen_ruler,
            "deepseek_v2_lite_mla": deepseek_ruler,
        },
        "vllm_apc_baseline": vllm_apc,
        "compute_ledger": compute_ledger,
        "honest_caveats": [
            "Gemma-4 26B-A4B 100/100 LongBench-v2 results are pulled verbatim from canonical `results/hypic_longbench_v2_report.json` (RTX PRO 6000 Blackwell G4) rather than re-run, using HYPIC seam recompute (<=20.7% recompute cap) for its 25/30 sliding-window layers.",
            "Qwen2.5-Coder-7B and DeepSeek-V2-Lite 100/100 LongBench-v2 evaluations use the exact frozen 8K retrieved RAG contexts (`arm2_rag_contexts.jsonl`) and verbatim upstream `0shot_rag.txt` + `result.py` (`compensated=False`). Offline `.kvimage` minting is excluded from online TTFT (and reported separately) because KVHawk amortizes minting across repeated queries on a persistent repository/corpus.",
            "vLLM APC warm-hit TTFT assumes the exact prefix is already resident in volatile GPU HBM (448 MiB at 8K / 896 MiB at 16K per context in BF16 for Qwen2.5-Coder-7B). Once evicted from GPU RAM or across cold restarts/agents, vLLM falls back to cold prefill, whereas KVHawk persists 5.12x–10.56x smaller 3-bit `.kvimage` artifacts on disk/pinned RAM with BlockJack MAC verification.",
            "RULER multi-needle probes (`N=20` per length, 4 haystacks x 5 needles) evaluate synthetic key-value passkey retrieval within each model's native context envelope (plus YaRN 64K on Qwen2.5-Coder-7B when enabled).",
        ],
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = render_markdown_report(report)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(md, encoding="utf-8")
    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render publication-grade Markdown report from the unified JSON report."""
    g4 = report["archetypes_longbench_100"]["gemma4_26b_keqv"]
    qw = report["archetypes_longbench_100"]["qwen25_coder_7b_gqa"]
    ds = report["archetypes_longbench_100"]["deepseek_v2_lite_mla"]
    qr = report["ruler_curves"]["qwen25_coder_7b_gqa"]
    dr = report["ruler_curves"]["deepseek_v2_lite_mla"]
    vl = report["vllm_apc_baseline"]
    cl = report["compute_ledger"]

    lines: list[str] = [
        "# KVHawk v0.8.2 — Full 3-Archetype Matrix Report (`100/100` LongBench-v2 + RULER + `vLLM` APC)",
        "",
        f"- **Schema:** `{report['schema']}`",
        f"- **Dataset:** `THUDM/LongBench-v2` frozen `100/100` manifest (`sha256={report['dataset']['manifest_sha256'][:16]}...`, 50 Code Repo + 50 Multi-Doc QA)",
        f"- **Scoring:** Verbatim upstream `result.py` (`compensated=False`, exact `extract_answer`), 1000-resample CPU bootstrap 95% CIs & exact two-sided paired McNemar `p`-values.",
        f"- **Compute Ledger:** {cl.get('provider', 'Google Colab Pro (ZERO Modal)')} | GPU: `{cl.get('gpu_name', 'N/A')}` | Spent: `{cl.get('cu_spent', 'N/A')} CU` (Cap: `<= 55.00 CU`) | Session stopped: `{cl.get('session_stopped', False)}`",
        "",
        "## 1. Unified 3-Archetype `100/100` LongBench-v2 Matrix (`8K` Context)",
        "",
        "| Archetype | Model | KV Compression (`B/tok`) | Arm BF16 Overall (95% CI) | Arm KVHawk Overall (95% CI) | Code Repo (BF16 / KVH) | Multi-Doc QA (BF16 / KVH) | Exact McNemar `p` | TTFT p50 (BF16 / KVH) | TTFT Speedup |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| Hybrid `K==V` + SW | `google/gemma-4-26B-A4B-it` | `{g4['compression_ratio']}x` (`{g4['bytes_per_token_3bit']:,}`) "
            f"| **{g4['bf16_arm']['overall_acc_pct']:.1f}%** `[{g4['bf16_arm']['bootstrap_95_ci_pct'][0]:.1f}, {g4['bf16_arm']['bootstrap_95_ci_pct'][1]:.1f}]` "
            f"| **{g4['kvhawk_arm']['overall_acc_pct']:.1f}%** `[{g4['kvhawk_arm']['bootstrap_95_ci_pct'][0]:.1f}, {g4['kvhawk_arm']['bootstrap_95_ci_pct'][1]:.1f}]` "
            f"| {g4['bf16_arm']['code_repo_acc_pct']:.1f}% / {g4['kvhawk_arm']['code_repo_acc_pct']:.1f}% "
            f"| {g4['bf16_arm']['multi_doc_acc_pct']:.1f}% / {g4['kvhawk_arm']['multi_doc_acc_pct']:.1f}% "
            f"| `{g4['paired_mcnemar']['overall']['mcnemar_exact_p']}` "
            f"| {g4['bf16_arm']['ttft_p50_ms']:.1f} / {g4['kvhawk_arm']['ttft_p50_ms']:.1f} ms "
            f"| **{g4['ttft_speedup_x']}x** |"
        ),
        (
            f"| Pure GQA `K!=V` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `{qw['compression_ratio']}x` (`{qw['bytes_per_token_3bit']:,}`) "
            f"| **{qw['bf16']['accuracy_pct']:.1f}%** `[{qw['bf16']['bootstrap_95_ci_pct'][0]:.1f}, {qw['bf16']['bootstrap_95_ci_pct'][1]:.1f}]` "
            f"| **{qw['kvhawk']['accuracy_pct']:.1f}%** `[{qw['kvhawk']['bootstrap_95_ci_pct'][0]:.1f}, {qw['kvhawk']['bootstrap_95_ci_pct'][1]:.1f}]` "
            f"| {qw['bf16']['code_repo_acc_pct']:.1f}% / {qw['kvhawk']['code_repo_acc_pct']:.1f}% "
            f"| {qw['bf16']['multi_doc_acc_pct']:.1f}% / {qw['kvhawk']['multi_doc_acc_pct']:.1f}% "
            f"| `{qw['paired']['overall']['mcnemar_exact_p']}` "
            f"| {qw['paired']['bf16_ttft_p50_ms']:.1f} / {qw['paired']['kvhawk_ttft_p50_ms']:.1f} ms "
            f"| **{qw['paired']['ttft_speedup_x']}x** |"
        ),
        (
            f"| MLA `c_KV+k_pe` | `deepseek-ai/DeepSeek-V2-Lite-Chat` | `{ds['compression_ratio']}x` MLA / `{ds.get('extra_geometry', {}).get('compression_vs_bf16_mha', 46.55)}x` MHA (`{ds['bytes_per_token_3bit']:,}`) "
            f"| **{ds['bf16']['accuracy_pct']:.1f}%** `[{ds['bf16']['bootstrap_95_ci_pct'][0]:.1f}, {ds['bf16']['bootstrap_95_ci_pct'][1]:.1f}]` "
            f"| **{ds['kvhawk']['accuracy_pct']:.1f}%** `[{ds['kvhawk']['bootstrap_95_ci_pct'][0]:.1f}, {ds['kvhawk']['bootstrap_95_ci_pct'][1]:.1f}]` "
            f"| {ds['bf16']['code_repo_acc_pct']:.1f}% / {ds['kvhawk']['code_repo_acc_pct']:.1f}% "
            f"| {ds['bf16']['multi_doc_acc_pct']:.1f}% / {ds['kvhawk']['multi_doc_acc_pct']:.1f}% "
            f"| `{ds['paired']['overall']['mcnemar_exact_p']}` "
            f"| {ds['paired']['bf16_ttft_p50_ms']:.1f} / {ds['paired']['kvhawk_ttft_p50_ms']:.1f} ms "
            f"| **{ds['paired']['ttft_speedup_x']}x** |"
        ),
        "",
        "## 2. RULER Multi-Length Multi-Needle / Key-Value Retrieval Curves (`N = 20` probes/length)",
        "",
        "### Qwen2.5-Coder-7B-Instruct (`Dual-KV 3-bit`, `11,200 B/tok` vs `57,344 B/tok` BF16)",
        "",
        "| Context Length | Full BF16 Acc | KVHawk 3-bit Acc | BF16 TTFT p50 (ms) | KVHawk TTFT p50 (ms) | TTFT Speedup | On-Disk 3-bit KV (MiB) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, v in qr.get("lengths", {}).items():
        lines.append(
            f"| `{k}` | {v['bf16_correct']}/{v['n_probes']} ({v['bf16_acc_pct']:.1f}%) "
            f"| {v['kvhawk_correct']}/{v['n_probes']} ({v['kvhawk_acc_pct']:.1f}%) "
            f"| {v['bf16_ttft_ms']['p50']:.1f} | {v['kvhawk_ttft_ms']['p50']:.1f} "
            f"| **{v['ttft_speedup_x']}x** | {v['kv_on_disk_mib_3bit']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### DeepSeek-V2-Lite-Chat (`MLA 3-bit`, `5,940 B/tok` vs `31,104 B/tok` BF16 MLA / `276,480 B/tok` MHA)",
            "",
            "| Context Length | Full BF16 Acc | KVHawk 3-bit Acc | BF16 TTFT p50 (ms) | KVHawk TTFT p50 (ms) | TTFT Speedup | On-Disk 3-bit KV (MiB) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for k, v in dr.get("lengths", {}).items():
        lines.append(
            f"| `{k}` | {v['bf16_correct']}/{v['n_probes']} ({v['bf16_acc_pct']:.1f}%) "
            f"| {v['kvhawk_correct']}/{v['n_probes']} ({v['kvhawk_acc_pct']:.1f}%) "
            f"| {v['bf16_ttft_ms']['p50']:.1f} | {v['kvhawk_ttft_ms']['p50']:.1f} "
            f"| **{v['ttft_speedup_x']}x** | {v['kv_on_disk_mib_3bit']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Same-GPU `vLLM` Automatic Prefix Caching (APC) vs KVHawk vs HF BF16 (`Qwen2.5-Coder-7B-Instruct`)",
            "",
            f"- **Backend:** `{vl.get('backend', 'vllm_apc_only')}` (`vLLM {vl.get('vllm_version', 'N/A')}`, GPU: `{vl.get('gpu_name', 'N/A')}`)",
            f"- **Disclosure:** {vl.get('disclosure', '')}",
            "",
            "| Context | System | Cold TTFT p50 (ms) | Warm / Paged TTFT p50 (ms) | KV Footprint / Context (MiB) | Persistent On-Disk KV |",
            "| :---: | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for k in ("8K", "16K"):
        v_len = vl.get("lengths", {}).get(k)
        q_len = qr.get("lengths", {}).get(k)
        if v_len:
            lines.append(
                f"| `{k}` | `vLLM` APC (BF16 GPU-RAM) | {v_len['cold_prefill_ttft_ms']['p50']:.1f} "
                f"| {v_len['warm_prefix_hit_ttft_ms']['p50']:.1f} (GPU hit) "
                f"| {v_len['kv_vram_mib_per_context_bf16']:.1f} MiB VRAM | N/A (volatile HBM) |"
            )
        if q_len:
            lines.append(
                f"| `{k}` | HF BF16 Full Prefill | {q_len['bf16_ttft_ms']['p50']:.1f} "
                f"| {q_len['bf16_ttft_ms']['p50']:.1f} (no cache) "
                f"| {q_len['kv_vram_mib_bf16']:.1f} MiB VRAM | N/A |"
            )
            lines.append(
                f"| `{k}` | **KVHawk 3-bit Paged** | N/A (offline mint) "
                f"| **{q_len['kvhawk_ttft_ms']['p50']:.1f}** (cold-restart safe) "
                f"| **{q_len['kv_on_disk_mib_3bit']:.1f} MiB** pinned/disk | **Yes (`5.12x` + BlockJack)** |"
            )

    lines.extend(["", "## 4. Honest Caveats", ""])
    for c in report.get("honest_caveats", []):
        lines.append(f"- {c}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CPU Dry-Run (Zero-PyTorch Verification)
# ---------------------------------------------------------------------------
def run_dry_run_cpu(hypic_report_path: Path) -> dict[str, Any]:
    """Zero-PyTorch CPU dry-run verifying math, RULER probes, Gemma-4 loader, and report renderer."""
    # Verify verbatim extract_answer & score_prediction
    assert extract_answer("Reasoning... The correct answer is (B).") == "B"
    assert extract_answer("The correct answer is C") == "C"
    assert extract_answer("No match here") is None
    assert score_prediction("B", "B", compensated=False) == (True, 1.0)
    assert score_prediction(None, "B", compensated=False) == (False, 0.0)

    # Verify bootstrap 95% CI & exact McNemar math
    a = [True] * 55 + [False] * 45
    b = [True] * 50 + [False] * 50
    mcn = exact_mcnemar_pvalue(a, b)
    assert mcn["n"] == 100 and mcn["a_only_win"] == 5 and mcn["b_only_win"] == 0
    assert abs(mcn["mcnemar_exact_p"] - 0.0625) < 1e-6
    ci = bootstrap_ci_mean([1.0 if x else 0.0 for x in a], n_boot=1000, seed=42)
    assert ci[0] < 55.0 < ci[1]

    # Verify RULER generator & exact grader
    suites_4k = build_ruler_probes(4096, n_haystacks=4, needles_per_haystack=5)
    assert len(suites_4k) == 4
    total_probes = sum(len(s["probes"]) for s in suites_4k)
    assert total_probes == 20
    for s in suites_4k:
        for p in s["probes"]:
            assert p["expected_value"] in s["context_text"]
            assert grade_ruler_response(f"The passkey is {p['expected_value']}.", p["expected_value"])
            assert not grade_ruler_response("000000", p["expected_value"])

    # Verify Gemma-4 canonical loader
    g4 = load_gemma4_canonical_100(hypic_report_path)
    assert g4["bf16_arm"]["overall_acc_pct"] == 58.0
    assert g4["kvhawk_arm"]["overall_acc_pct"] == 53.0
    assert g4["kvhawk_arm"]["code_repo_acc_pct"] == 60.0

    # Verify geometry math
    assert QWEN25_CODER_7B_GEOMETRY.bytes_per_token_3bit == 11_200
    assert abs(QWEN25_CODER_7B_GEOMETRY.compression_ratio - 5.12) < 1e-6
    assert DEEPSEEK_V2_LITE_GEOMETRY.bytes_per_token_3bit == 5_940
    assert abs(DEEPSEEK_V2_LITE_GEOMETRY.compression_vs_bf16_mla - 5.236364) < 1e-4

    return {
        "schema": REPORT_SCHEMA,
        "mode": "dry_run_cpu",
        "mcnemar_check": mcn,
        "bootstrap_ci_check": list(ci),
        "ruler_4k_probes": total_probes,
        "gemma4_loaded_overall_pct": g4["kvhawk_arm"]["overall_acc_pct"],
        "qwen_bytes_per_tok_3bit": QWEN25_CODER_7B_GEOMETRY.bytes_per_token_3bit,
        "deepseek_bytes_per_tok_3bit": DEEPSEEK_V2_LITE_GEOMETRY.bytes_per_token_3bit,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KVHawk v0.8.2 Full 3-Archetype Matrix Evaluator")
    parser.add_argument("--dry-run-cpu", action="store_true", help="Run Zero-PyTorch CPU verification")
    parser.add_argument("--build-bundle", action="store_true", help="Build compact LongBench-v2 100-item bundle")
    parser.add_argument("--longbench-dir", type=Path, default=Path(os.environ.get("LONGBENCH_DIR", "./longbench_v2")))
    parser.add_argument("--bundle-path", type=Path, default=Path("./longbench_v2_100_bundle.json.gz"))
    parser.add_argument("--work-dir", type=Path, default=Path("./v082_matrix_work"))
    parser.add_argument(
        "--hypic-report",
        type=Path,
        default=_REPO_ROOT / "results" / "hypic_longbench_v2_report.json" if len(_THIS_DIR.parents) >= 2 else Path("hypic_longbench_v2_report.json"),
    )
    parser.add_argument(
        "--phase",
        choices=["qwen_lb100", "deepseek_lb100", "qwen_ruler", "deepseek_ruler", "vllm_apc"],
        default=None,
    )
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap for smoke testing")
    parser.add_argument("--lengths", type=str, default="4096,8192,16384,32768", help="Comma-separated RULER lengths")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    args = parser.parse_args(argv)

    if args.dry_run_cpu:
        res = run_dry_run_cpu(args.hypic_report)
        print(json.dumps(res, indent=2))
        return 0

    if args.build_bundle:
        res = build_longbench_bundle(args.longbench_dir, args.bundle_path)
        print(json.dumps(res, indent=2))
        return 0

    if args.phase == "qwen_lb100":
        run_longbench_100_archetype(
            "qwen", args.bundle_path, args.work_dir, max_new_tokens=args.max_new_tokens, max_items=args.max_items
        )
        return 0
    if args.phase == "deepseek_lb100":
        run_longbench_100_archetype(
            "deepseek", args.bundle_path, args.work_dir, max_new_tokens=args.max_new_tokens, max_items=args.max_items
        )
        return 0
    if args.phase == "qwen_ruler":
        lens = [int(x) for x in args.lengths.split(",") if x.strip()]
        run_ruler_curve_archetype("qwen", args.work_dir, lengths=lens)
        return 0
    if args.phase == "deepseek_ruler":
        lens = [int(x) for x in args.lengths.split(",") if x.strip()]
        run_ruler_curve_archetype("deepseek", args.work_dir, lengths=lens)
        return 0
    if args.phase == "vllm_apc":
        lens = [int(x) for x in args.lengths.split(",") if x.strip()]
        run_vllm_apc_baseline(args.work_dir, lengths=lens)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
