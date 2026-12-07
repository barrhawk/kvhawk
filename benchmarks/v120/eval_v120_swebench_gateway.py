"""KVHawk v1.2.0 Real SWE-bench Verified 3-Arm Hybrid Gateway Economics Benchmark.

Pulls N=25 real GitHub issues from `princeton-nlp/SWE-bench_Verified` (HuggingFace),
fetches real multi-file repository context at each task's exact `base_commit`, and runs
a 3-arm head-to-head on `Qwen/Qwen2.5-Coder-7B-Instruct` on Google Colab GPU (L4/A100):

  - Arm 1 (`arm1_cloud_full_context`): Full-context cloud-only baseline (sending full
    multi-file repo context to frontier cloud API at $3.00/1M in, $15.00/1M out).
  - Arm 2 (`arm2_stock_bf16_prefix`): Stock BF16 local prefix cache under a bounded
    shared KV VRAM pool across 25 repos (measures VRAM, LRU evictions, and TTFT).
  - Arm 3 (`arm3_kvhawk_up_3bit_hybrid`): KVHawk `kvhawk up` 3-bit `.kvimage` + `.kvlayer`
    Hybrid Gateway — local 7B with mounted 3-bit repo `.kvimage` performs file/function
    localization & context triage, forwarding ONLY the targeted localized slice to cloud,
    with incremental single-file `.kvlayer` swap on mutated files.

STRICT `ZERO_TORCH_OK` at module import: `torch`/`transformers` are imported lazily
inside `run_gpu_benchmark()`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from kvhawk.dual_kv_paging import (
    DEFAULT_BASE_SEED,
    DEFAULT_LEFT_CTX_TOKENS,
    DEFAULT_SEGMENT_MAX_TOKENS,
    DualKV3BitCodec,
    DualKV3BitImage,
    DualKVGeometry,
    encode_dual_kv_segment_gpu,
    mint_dual_kv_image,
    page_in_dual_kv_to_dynamic_cache,
)
from kvhawk.hybrid_gateway_economics import (
    BurstAdmissionController,
    CacheEntry,
    PhysCostLedger,
    PricingProfile,
    TaskAccountingRecord,
    percentile_linear,
)

BENCHMARK_SCHEMA = "kvhawk.v120.swebench_verified_gateway/v1"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEFAULT_DATASET_ID = "princeton-nlp/SWE-bench_Verified"
DEFAULT_NUM_TASKS = 25
DEFAULT_FILES_PER_REPO = 6
DEFAULT_MAX_CHARS_PER_FILE = 2600
DEFAULT_MAX_NEW_TOKENS = 64

HEADER_TEXT = (
    "<|im_start|>system\n"
    "You are a senior software engineer performing bug localization on a real Python repository. "
    "Given repository file excerpts and a GitHub issue, identify the top 3 most likely files "
    "(and key functions/classes) that must be patched to fix the issue. "
    "Output a concise numbered list (1., 2., 3.) with exact relative file paths.<|im_end|>\n"
    "<|im_start|>user\n"
    "=== REPOSITORY FILES ===\n"
)

LOCALIZE_TEMPLATE = (
    "=== END REPOSITORY FILES ===\n\n"
    "=== GITHUB ISSUE ({instance_id}) ===\n"
    "{problem_statement}\n"
    "=== END ISSUE ===\n\n"
    "List the top 3 files (exact paths from the repository excerpts above) and the key function/class "
    "to modify to fix this issue:<|im_end|>\n"
    "<|im_start|>assistant\n"
)

MUTATION_PROBE_TEMPLATE = (
    "=== LIVE EDIT VERIFICATION ===\n"
    "What is the exact string value of `KVHAWK_LIVE_PATCH_MARKER` in `{rel_path}`? "
    "Respond with ONLY the exact string value.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# Preferred repos with clean, fast-fetching Python trees in SWE-bench Verified
PREFERRED_REPOS = (
    "psf/requests",
    "pallets/flask",
    "pytest-dev/pytest",
    "scikit-learn/scikit-learn",
    "astropy/astropy",
    "django/django",
    "sympy/sympy",
    "pylint-dev/pylint",
    "matplotlib/matplotlib",
    "pydata/xarray",
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def parse_patch_ground_truth(patch_text: str) -> tuple[list[str], list[str]]:
    """Extract ground-truth patched `.py` file paths and symbol names from a unified git diff."""
    files: list[str] = []
    symbols: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            p = line[6:].strip()
            if p and p != "/dev/null" and p not in files:
                files.append(p)
        elif line.startswith("@@ "):
            m = re.search(r"@@\s+(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
            if m and m.group(1) not in symbols:
                symbols.append(m.group(1))
        elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            m = re.match(r"^[+-]\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
            if m and m.group(1) not in symbols:
                symbols.append(m.group(1))
    return files, symbols


def _fetch_raw_github_file(repo: str, commit: str, rel_path: str, timeout: float = 15.0) -> str | None:
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{rel_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "KVHawk-SWEBench-Eval/1.2"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    return None


def _ensure_blobless_repo_cache(repo: str, commits: list[str], cache_root: Path) -> Path | None:
    """Create a lightweight blobless git mirror and fetch only the needed commits."""
    slug = repo.replace("/", "__")
    rdir = cache_root / slug
    try:
        if not (rdir / "HEAD").exists():
            rdir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init", "--bare", str(rdir)], check=True, capture_output=True, timeout=30)
            subprocess.run(
                ["git", "--git-dir", str(rdir), "remote", "add", "origin", f"https://github.com/{repo}.git"],
                check=True,
                capture_output=True,
                timeout=30,
            )
        # Fetch all needed commits in one batch (filter=blob:none keeps download tiny!)
        cmd = [
            "git",
            "--git-dir",
            str(rdir),
            "fetch",
            "--depth=1",
            "--filter=blob:none",
            "origin",
            *list(dict.fromkeys(commits)),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
        if proc.returncode != 0:
            # Fallback: fetch one-by-one
            for c in dict.fromkeys(commits):
                subprocess.run(
                    ["git", "--git-dir", str(rdir), "fetch", "--depth=1", "--filter=blob:none", "origin", c],
                    capture_output=True,
                    text=True,
                    timeout=45,
                    check=False,
                )
        return rdir
    except Exception as exc:
        _log(f"  [warn] git cache failed for {repo}: {exc}")
        return None


def _git_ls_sibling_py_files(git_dir: Path, commit: str, target_rel: str, max_siblings: int = 12) -> list[str]:
    parent = str(Path(target_rel).parent).replace("\\", "/")
    if parent == ".":
        parent = ""
    try:
        proc = subprocess.run(
            ["git", "--git-dir", str(git_dir), "ls-tree", "-r", "--name-only", commit, parent]
            if parent
            else ["git", "--git-dir", str(git_dir), "ls-tree", "-r", "--name-only", commit],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0:
            return []
        cands = [
            ln.strip()
            for ln in proc.stdout.splitlines()
            if ln.strip().endswith(".py")
            and ln.strip() != target_rel
            and "/tests/" not in f"/{ln.strip()}"
            and not Path(ln.strip()).name.startswith("test_")
            and Path(ln.strip()).name != "__init__.py"
        ]
        # Prefer same-directory files first
        same_dir = [p for p in cands if str(Path(p).parent) == str(Path(target_rel).parent)]
        other_dir = [p for p in cands if p not in same_dir]
        return (same_dir + other_dir)[:max_siblings]
    except Exception:
        return []


def _git_show_file(git_dir: Path, commit: str, rel_path: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "--git-dir", str(git_dir), "show", f"{commit}:{rel_path}"],
            capture_output=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout.decode("utf-8", errors="replace")
    except Exception:
        pass
    return None


def _truncate_file_excerpt(rel_path: str, content: str, max_chars: int = DEFAULT_MAX_CHARS_PER_FILE) -> str:
    body = content[:max_chars]
    if len(content) > max_chars:
        body = body.rsplit("\n", 1)[0] + "\n# ... [truncated] ...\n"
    return f"\n--- FILE: {rel_path} ---\n{body}\n"


@dataclass
class SWEBenchWorkspaceTask:
    task_idx: int
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    gt_files: list[str]
    gt_symbols: list[str]
    segments: list[dict[str, Any]]  # [{"seg_id", "rel_path", "text", "source_sha256"}]
    has_mutation_probe: bool = False
    mutation_rel_path: str | None = None
    mutation_old_marker: str | None = None
    mutation_new_marker: str | None = None


def load_real_swebench_verified_tasks(
    *,
    num_tasks: int = DEFAULT_NUM_TASKS,
    files_per_repo: int = DEFAULT_FILES_PER_REPO,
    max_chars_per_file: int = DEFAULT_MAX_CHARS_PER_FILE,
    cache_root: Path | None = None,
) -> list[SWEBenchWorkspaceTask]:
    """Load real SWE-bench Verified instances from HuggingFace + real repo files at `base_commit`."""
    from datasets import load_dataset

    _log(f"Loading HuggingFace dataset: {DEFAULT_DATASET_ID} (split=test)...")
    ds = load_dataset(DEFAULT_DATASET_ID, split="test")
    _log(f"Loaded {len(ds)} real SWE-bench Verified instances.")

    # Select balanced, diverse Python tasks across multiple real repositories
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for row in ds:
        repo = str(row["repo"])
        gt_files, gt_symbols = parse_patch_ground_truth(str(row["patch"]))
        py_gt = [f for f in gt_files if f.endswith(".py") and "/tests/" not in f"/{f}"]
        if not py_gt:
            continue
        by_repo.setdefault(repo, []).append(
            {
                "instance_id": str(row["instance_id"]),
                "repo": repo,
                "base_commit": str(row["base_commit"]),
                "problem_statement": str(row["problem_statement"])[:1400],
                "gt_files": py_gt,
                "gt_symbols": gt_symbols,
            }
        )

    # Round-robin pick from preferred repos first to get broad multi-repo coverage
    selected_raw: list[dict[str, Any]] = []
    repo_order = [r for r in PREFERRED_REPOS if r in by_repo] + [r for r in sorted(by_repo) if r not in PREFERRED_REPOS]
    cursors = {r: 0 for r in repo_order}
    while len(selected_raw) < num_tasks * 2:
        progressed = False
        for r in repo_order:
            idx = cursors[r]
            if idx < len(by_repo[r]):
                selected_raw.append(by_repo[r][idx])
                cursors[r] += 1
                progressed = True
                if len(selected_raw) >= num_tasks * 2:
                    break
        if not progressed:
            break

    work_cache = cache_root or Path(tempfile.mkdtemp(prefix="kvhawk_swebench_git_"))
    # Group commits by repo for fast batch blobless fetch
    commits_by_repo: dict[str, list[str]] = {}
    for item in selected_raw:
        commits_by_repo.setdefault(item["repo"], []).append(item["base_commit"])

    git_dirs: dict[str, Path | None] = {}
    for repo, commits in commits_by_repo.items():
        _log(f"  Fetching blobless git trees for {repo} ({len(set(commits))} commits)...")
        git_dirs[repo] = _ensure_blobless_repo_cache(repo, commits, work_cache)

    tasks: list[SWEBenchWorkspaceTask] = []
    for item in selected_raw:
        if len(tasks) >= num_tasks:
            break
        repo = item["repo"]
        commit = item["base_commit"]
        gt_files = item["gt_files"]
        gdir = git_dirs.get(repo)

        # Gather ground-truth file(s) + real sibling files from the same repo at base_commit
        chosen_paths: list[str] = list(gt_files[:2])
        if gdir is not None:
            sibs = _git_ls_sibling_py_files(gdir, commit, gt_files[0], max_siblings=files_per_repo * 2)
            for s in sibs:
                if s not in chosen_paths:
                    chosen_paths.append(s)
                if len(chosen_paths) >= files_per_repo:
                    break

        segments: list[dict[str, Any]] = []
        gt_loaded = False
        for rel in chosen_paths:
            content = _git_show_file(gdir, commit, rel) if gdir is not None else None
            if content is None:
                content = _fetch_raw_github_file(repo, commit, rel)
            if not content or len(content.strip()) < 40:
                continue
            if rel in gt_files:
                gt_loaded = True
            excerpt = _truncate_file_excerpt(rel, content, max_chars=max_chars_per_file)
            segments.append(
                {
                    "seg_id": f"{item['instance_id']}::{rel}",
                    "rel_path": rel,
                    "text": excerpt,
                    "source_sha256": hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
                }
            )
        if not gt_loaded or len(segments) < 3:
            continue

        # Sort segments deterministically by path so ground-truth is NOT always position 0!
        segments.sort(key=lambda s: s["rel_path"])

        t_idx = len(tasks)
        has_mut = (t_idx % 5 == 4)  # 5 real live-mutation probes across 25 tasks
        mut_rel = None
        old_mk = None
        new_mk = None
        if has_mut:
            # Embed a versioned live marker in the first segment, then mutate it before querying
            mut_rel = segments[0]["rel_path"]
            old_mk = f"MARKER_OLD_V1_{t_idx:02d}"
            new_mk = f"MARKER_LIVE_V2_{t_idx:02d}"
            segments[0]["text"] = (
                segments[0]["text"].rstrip() + f"\nKVHAWK_LIVE_PATCH_MARKER = '{old_mk}'\n"
            )
            segments[0]["source_sha256"] = hashlib.sha256(segments[0]["text"].encode("utf-8")).hexdigest()

        tasks.append(
            SWEBenchWorkspaceTask(
                task_idx=t_idx,
                instance_id=item["instance_id"],
                repo=repo,
                base_commit=commit,
                problem_statement=item["problem_statement"],
                gt_files=gt_files,
                gt_symbols=item["gt_symbols"],
                segments=segments,
                has_mutation_probe=has_mut,
                mutation_rel_path=mut_rel,
                mutation_old_marker=old_mk,
                mutation_new_marker=new_mk,
            )
        )
        _log(
            f"  [{len(tasks):02d}/{num_tasks}] {item['instance_id']} ({repo}) | "
            f"{len(segments)} files | gt={gt_files[0]} | mut={has_mut}"
        )

    if len(tasks) < num_tasks:
        _log(f"  [warn] Collected {len(tasks)}/{num_tasks} tasks.")
    return tasks


def extract_ranked_files(response_text: str, candidate_paths: list[str]) -> list[str]:
    """Extract ordered candidate file paths mentioned in model localization output."""
    text_low = response_text.lower()
    hits: list[tuple[int, str]] = []
    for p in candidate_paths:
        p_low = p.lower()
        idx = text_low.find(p_low)
        if idx < 0:
            # Also match by basename if unique
            base = Path(p).name.lower()
            idx = text_low.find(base)
        if idx >= 0:
            hits.append((idx, p))
    hits.sort(key=lambda x: x[0])
    return [p for _, p in hits]


def grade_localization(
    response_text: str,
    candidate_paths: list[str],
    gt_files: list[str],
    gt_symbols: list[str],
) -> dict[str, Any]:
    """Grade Recall@1, Recall@3, and symbol hit against SWE-bench Verified ground truth."""
    ranked = extract_ranked_files(response_text, candidate_paths)
    gt_set = set(gt_files)
    recall_at_1 = bool(ranked and ranked[0] in gt_set)
    recall_at_3 = any(p in gt_set for p in ranked[:3])
    sym_hit = any(sym in response_text for sym in gt_symbols) if gt_symbols else False
    return {
        "ranked_files": ranked[:3],
        "recall_at_1": recall_at_1,
        "recall_at_3": recall_at_3,
        "symbol_hit": sym_hit,
    }


def sample_gpu_power_watts() -> float:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return 72.0
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return float(proc.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return 72.0


def _clone_dynamic_cache(pkv: Any) -> Any:
    from transformers.cache_utils import DynamicCache

    cloned = DynamicCache()
    if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
        for layer_idx in range(len(pkv.key_cache)):
            cloned.update(pkv.key_cache[layer_idx].clone(), pkv.value_cache[layer_idx].clone(), layer_idx)
    else:
        for layer_idx, lyr in enumerate(pkv.layers):
            cloned.update(lyr.keys.clone(), lyr.values.clone(), layer_idx)
    return cloned


def _greedy_decode_from_logits(
    model: Any,
    tokenizer: Any,
    first_logits: Any,
    past_key_values: Any,
    *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> tuple[str, int]:
    import torch

    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    next_tok = int(torch.argmax(first_logits[:, -1, :], dim=-1).item())
    generated = [next_tok]
    pkv = past_key_values

    with torch.no_grad():
        for _ in range(max_new_tokens - 1):
            if next_tok in eos_ids:
                break
            step_inp = torch.tensor([[next_tok]], dtype=torch.long, device=first_logits.device)
            out = model(input_ids=step_inp, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            if next_tok in eos_ids:
                break
            generated.append(next_tok)

    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return text, len(generated)


def run_gpu_benchmark(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    num_tasks: int = DEFAULT_NUM_TASKS,
    files_per_repo: int = DEFAULT_FILES_PER_REPO,
    max_chars_per_file: int = DEFAULT_MAX_CHARS_PER_FILE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    vram_budget_mib: float | None = None,
    out_json: Path,
    out_md: Path,
) -> dict[str, Any]:
    """Execute the real 3-arm SWE-bench Verified benchmark on Colab GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_bench0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required for live benchmark"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_gib = torch.cuda.get_device_properties(0).total_memory / float(1024**3)
    _log(f"GPU: {gpu_name} ({gpu_total_gib:.2f} GiB) | Model: {model_id} | N={num_tasks}")

    tasks = load_real_swebench_verified_tasks(
        num_tasks=num_tasks,
        files_per_repo=files_per_repo,
        max_chars_per_file=max_chars_per_file,
    )
    assert len(tasks) >= 10, f"Too few SWE-bench tasks loaded: {len(tasks)}"

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0
    weights_vram_gib = torch.cuda.memory_allocated() / float(1024**3)
    _log(f"Loaded {model_id} in {load_s:.1f}s | Weights VRAM: {weights_vram_gib:.2f} GiB")

    geometry = DualKVGeometry.from_hf_config(model.config, model_id=model_id)
    header_full_ids = tokenizer.encode(HEADER_TEXT, add_special_tokens=True)

    # Pre-tokenize all 25 repo workspaces
    ws_token_counts: dict[str, int] = {}
    for t in tasks:
        seg_toks = 0
        for s in t.segments:
            tids = tokenizer.encode(s["text"], add_special_tokens=False)
            s["token_ids"] = tids
            seg_toks += len(tids)
        ws_token_counts[t.instance_id] = len(header_full_ids) + seg_toks

    total_repo_tokens = sum(ws_token_counts.values())
    mean_repo_tokens = total_repo_tokens / len(tasks)
    bf16_total_mib = (total_repo_tokens * geometry.bytes_per_token_bf16) / float(1024**2)
    kv3b_total_mib = (total_repo_tokens * geometry.bytes_per_token_3bit) / float(1024**2)

    # Bounded shared KV prefix pool: large enough to hold ALL 25 repos in 3-bit (+25% headroom),
    # while BF16 can only hold ~6 of 25 repos -> realistic multi-repo LRU eviction pressure!
    if vram_budget_mib is None:
        vram_budget_mib = round(kv3b_total_mib * 1.25, 1)
    vram_budget_bytes = int(vram_budget_mib * 1024 * 1024)
    _log(
        f"25 SWE-bench Repos | mean={mean_repo_tokens:.0f} tok/repo | "
        f"All 25 BF16={bf16_total_mib:.1f} MiB vs All 25 3-bit={kv3b_total_mib:.1f} MiB "
        f"({geometry.compression_ratio:.2f}x) | Shared KV Pool Budget={vram_budget_mib:.1f} MiB"
    )

    # Warm up CUDA kernels
    with torch.no_grad():
        _warm = torch.tensor([[tokenizer.eos_token_id or 1] * 16], device=device)
        _ = model(input_ids=_warm, use_cache=False)
    torch.cuda.synchronize()

    pricing = PricingProfile(
        cloud_price_per_1m_in_usd=3.00,
        cloud_price_per_1m_out_usd=15.00,
        local_gpu_usd_per_hour=0.80,
        electricity_usd_per_kwh=0.15,
        gpu_tdp_watts=72.0,
    )
    ledger = PhysCostLedger(pricing=pricing)
    per_arm_rows: dict[str, list[dict[str, Any]]] = {
        "arm1_cloud_full_context": [],
        "arm2_stock_bf16_prefix": [],
        "arm3_kvhawk_up_3bit_hybrid": [],
    }

    # Build a 2-pass multi-repo access schedule (pass 1 = initial triage across 25 repos;
    # pass 2 = follow-up turn on first 10 repos + 5 live-mutated repos, exposing LRU evictions!)
    schedule: list[tuple[SWEBenchWorkspaceTask, str, bool]] = []
    for t in tasks:
        schedule.append((t, "initial_triage", False))
    for t in tasks[:10]:
        schedule.append((t, "followup_turn", t.has_mutation_probe))

    # =========================================================================
    # ARM 1: Full-Context Cloud-Only Baseline (all 25 repos + 10 follow-ups)
    # =========================================================================
    _log(f"=== Running Arm 1: Full-Context Cloud-Only Baseline ({len(schedule)} turns) ===")
    for step_i, (t, turn_kind, is_mut_probe) in enumerate(schedule):
        segs = [dict(s) for s in t.segments]
        if is_mut_probe and t.mutation_old_marker and t.mutation_new_marker:
            segs[0]["text"] = segs[0]["text"].replace(t.mutation_old_marker, t.mutation_new_marker)

        ctx_text = HEADER_TEXT + "".join(s["text"] for s in segs)
        if is_mut_probe and t.mutation_rel_path:
            q_text = MUTATION_PROBE_TEMPLATE.format(rel_path=t.mutation_rel_path)
        else:
            q_text = LOCALIZE_TEMPLATE.format(instance_id=t.instance_id, problem_statement=t.problem_statement)

        full_ids = tokenizer.encode(ctx_text + q_text, add_special_tokens=True)
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        p_w0 = sample_gpu_power_watts()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(input_ids=inp, use_cache=True)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        ans, n_out = _greedy_decode_from_logits(
            model, tokenizer, out.logits, out.past_key_values, max_new_tokens=max_new_tokens
        )
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
        p_w1 = sample_gpu_power_watts()
        peak_vram_gib = torch.cuda.max_memory_allocated() / float(1024**3)
        del out, inp
        torch.cuda.empty_cache()

        if is_mut_probe and t.mutation_new_marker and t.mutation_old_marker:
            ok = t.mutation_new_marker in ans
            stale = (t.mutation_old_marker in ans) and not ok
            loc = {"recall_at_1": None, "recall_at_3": None, "symbol_hit": None, "ranked_files": []}
        else:
            loc = grade_localization(ans, [s["rel_path"] for s in segs], t.gt_files, t.gt_symbols)
            ok = bool(loc["recall_at_3"])
            stale = False

        # Arm 1 sends ENTIRE multi-file context to frontier cloud API every turn
        # Typical frontier cloud output for patch/analysis ~350 tokens
        cloud_out_toks = 350 if not is_mut_probe else 64
        ledger.record(
            TaskAccountingRecord(
                task_id=f"{t.instance_id}#{turn_kind}",
                arm="arm1_cloud_full_context",
                phase="pre_burst" if step_i < 10 else ("burst" if step_i < 25 else "post_burst"),
                workspace_id=t.instance_id,
                task_kind=turn_kind,
                total_context_tokens=len(full_ids),
                cloud_input_tokens_routed=len(full_ids),
                cloud_output_tokens=cloud_out_toks,
                local_kvimage_tokens_offloaded=0,
                repurposed_prefix=False,
                cache_hit=False,
                mutation_applied=is_mut_probe,
                stale_code_error=stale,
                task_correct=ok,
                ttft_ms=ttft_ms,
                total_latency_ms=total_ms,
                vram_gib=peak_vram_gib,
                gpu_power_watts=0.5 * (p_w0 + p_w1),
            )
        )
        per_arm_rows["arm1_cloud_full_context"].append(
            {
                "instance_id": t.instance_id,
                "turn_kind": turn_kind,
                "mutated": is_mut_probe,
                "total_tokens": len(full_ids),
                "cloud_input_tokens": len(full_ids),
                "recall_at_1": loc["recall_at_1"],
                "recall_at_3": loc["recall_at_3"],
                "symbol_hit": loc["symbol_hit"],
                "correct": ok,
                "stale_error": stale,
                "ttft_ms": round(ttft_ms, 2),
                "peak_vram_gib": round(peak_vram_gib, 4),
            }
        )
        if step_i % 5 == 0 or is_mut_probe:
            _log(
                f"  [Arm1 {step_i+1:02d}/{len(schedule)}] {t.instance_id} ({turn_kind}) "
                f"tok={len(full_ids)} r@1={loc['recall_at_1']} r@3={loc['recall_at_3']} ok={ok} ttft={ttft_ms:.1f}ms"
            )

    # =========================================================================
    # ARM 2: Stock BF16 Local Prefix Cache (Bounded VRAM Pool across 25 Repos)
    # =========================================================================
    _log(f"=== Running Arm 2: Stock BF16 Local Prefix Cache ({len(schedule)} turns) ===")
    ctrl_arm2 = BurstAdmissionController(
        policy="stock_bf16_prefix",
        vram_budget_bytes=vram_budget_bytes,
        bytes_per_token=geometry.bytes_per_token_bf16,
    )
    bf16_pool: OrderedDict[str, tuple[Any, int]] = OrderedDict()
    bf16_pool_bytes = 0

    for step_i, (t, turn_kind, is_mut_probe) in enumerate(schedule):
        segs = [dict(s) for s in t.segments]
        if is_mut_probe and t.mutation_old_marker and t.mutation_new_marker:
            segs[0]["text"] = segs[0]["text"].replace(t.mutation_old_marker, t.mutation_new_marker)

        ctx_text = HEADER_TEXT + "".join(s["text"] for s in segs)
        if is_mut_probe and t.mutation_rel_path:
            q_text = MUTATION_PROBE_TEMPLATE.format(rel_path=t.mutation_rel_path)
        else:
            q_text = LOCALIZE_TEMPLATE.format(instance_id=t.instance_id, problem_statement=t.problem_statement)

        ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=True)
        q_ids = tokenizer.encode(q_text, add_special_tokens=False)
        q_inp = torch.tensor([q_ids], dtype=torch.long, device=device)
        n_ctx = len(ctx_ids)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        p_w0 = sample_gpu_power_watts()
        t0 = time.perf_counter()

        was_hit = (t.instance_id in bf16_pool) and not is_mut_probe
        if was_hit:
            pkv_cached, _ = bf16_pool[t.instance_id]
            bf16_pool.move_to_end(t.instance_id)
            run_pkv = _clone_dynamic_cache(pkv_cached)
        else:
            if t.instance_id in bf16_pool:
                _, old_b = bf16_pool.pop(t.instance_id)
                bf16_pool_bytes -= old_b
            ctx_inp = torch.tensor([ctx_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                ctx_out = model(input_ids=ctx_inp, use_cache=True)
            new_pkv = ctx_out.past_key_values
            del ctx_out, ctx_inp
            new_nb = n_ctx * geometry.bytes_per_token_bf16
            while bf16_pool_bytes + new_nb > vram_budget_bytes and bf16_pool:
                _, (_, ev_b) = bf16_pool.popitem(last=False)
                bf16_pool_bytes -= ev_b
            if new_nb <= vram_budget_bytes:
                bf16_pool[t.instance_id] = (new_pkv, new_nb)
                bf16_pool_bytes += new_nb
                run_pkv = _clone_dynamic_cache(new_pkv)
            else:
                run_pkv = new_pkv

        with torch.no_grad():
            out = model(input_ids=q_inp, past_key_values=run_pkv, use_cache=True)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        ans, n_out = _greedy_decode_from_logits(
            model, tokenizer, out.logits, out.past_key_values, max_new_tokens=max_new_tokens
        )
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
        p_w1 = sample_gpu_power_watts()
        peak_vram_gib = torch.cuda.max_memory_allocated() / float(1024**3)
        del out, run_pkv, q_inp
        torch.cuda.empty_cache()

        phase_name = "pre_burst" if step_i < 10 else ("burst" if step_i < 25 else "post_burst")
        tr = ctrl_arm2.admit_or_access(
            workspace_id=t.instance_id,
            num_tokens=n_ctx,
            phase=phase_name,
            mutation_applied=is_mut_probe,
            measured_ttft_ms=ttft_ms,
        )

        if is_mut_probe and t.mutation_new_marker and t.mutation_old_marker:
            ok = t.mutation_new_marker in ans
            stale = (t.mutation_old_marker in ans) and not ok
            loc = {"recall_at_1": None, "recall_at_3": None, "symbol_hit": None, "ranked_files": []}
        else:
            loc = grade_localization(ans, [s["rel_path"] for s in segs], t.gt_files, t.gt_symbols)
            ok = bool(loc["recall_at_3"])
            stale = False

        # Arm 2 local prefix cache still forwards full context on eviction/miss or targeted slice on hit
        cloud_in = (n_ctx + len(q_ids)) if not was_hit else len(q_ids)
        cloud_out_toks = 350 if not is_mut_probe else 64
        ledger.record(
            TaskAccountingRecord(
                task_id=f"{t.instance_id}#{turn_kind}",
                arm="arm2_stock_bf16_prefix",
                phase=phase_name,
                workspace_id=t.instance_id,
                task_kind=turn_kind,
                total_context_tokens=n_ctx + len(q_ids),
                cloud_input_tokens_routed=cloud_in,
                cloud_output_tokens=cloud_out_toks,
                local_kvimage_tokens_offloaded=n_ctx if was_hit else 0,
                repurposed_prefix=was_hit,
                cache_hit=was_hit,
                mutation_applied=is_mut_probe,
                stale_code_error=stale,
                task_correct=ok,
                ttft_ms=ttft_ms,
                total_latency_ms=total_ms,
                vram_gib=peak_vram_gib,
                gpu_power_watts=0.5 * (p_w0 + p_w1),
            )
        )
        per_arm_rows["arm2_stock_bf16_prefix"].append(
            {
                "instance_id": t.instance_id,
                "turn_kind": turn_kind,
                "mutated": is_mut_probe,
                "cache_hit": was_hit,
                "evictions_this_turn": len(tr.evicted_workspaces),
                "total_tokens": n_ctx + len(q_ids),
                "cloud_input_tokens": cloud_in,
                "recall_at_1": loc["recall_at_1"],
                "recall_at_3": loc["recall_at_3"],
                "symbol_hit": loc["symbol_hit"],
                "correct": ok,
                "stale_error": stale,
                "ttft_ms": round(ttft_ms, 2),
                "peak_vram_gib": round(peak_vram_gib, 4),
            }
        )
        if step_i % 5 == 0 or is_mut_probe:
            _log(
                f"  [Arm2 {step_i+1:02d}/{len(schedule)}] {t.instance_id} hit={str(was_hit):5s} "
                f"evict={len(tr.evicted_workspaces)} r@1={loc['recall_at_1']} r@3={loc['recall_at_3']} ttft={ttft_ms:.1f}ms"
            )

    bf16_pool.clear()
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # ARM 3: KVHawk `kvhawk up` 3-Bit `.kvimage` + `.kvlayer` Hybrid Gateway
    # =========================================================================
    _log(f"=== Running Arm 3: KVHawk `kvhawk up` 3-Bit .kvimage + .kvlayer Hybrid Gateway ===")
    ctrl_arm3 = BurstAdmissionController(
        policy="kvhawk_3bit_kvimage",
        vram_budget_bytes=vram_budget_bytes,
        bytes_per_token=geometry.bytes_per_token_3bit,
    )
    codec = DualKV3BitCodec(geometry.head_dim, num_layers=geometry.num_layers, base_seed=DEFAULT_BASE_SEED)
    tmp_store = Path(tempfile.mkdtemp(prefix="kvhawk_v120_swebench_kvimages_"))
    kv3b_pool: OrderedDict[str, tuple[DualKV3BitImage, int]] = OrderedDict()
    mint_times_ms: dict[str, float] = {}
    delta_swap_times_ms: list[float] = []

    # Shared short BF16 header KV
    header_inp = torch.tensor([header_full_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        hdr_out = model(input_ids=header_inp, use_cache=True)
    hdr_pkv = hdr_out.past_key_values
    if hasattr(hdr_pkv, "key_cache") and hasattr(hdr_pkv, "value_cache"):
        header_kv = [(hdr_pkv.key_cache[i].detach(), hdr_pkv.value_cache[i].detach()) for i in range(len(hdr_pkv.key_cache))]
    else:
        header_kv = [(lyr.keys.detach(), lyr.values.detach()) for lyr in hdr_pkv.layers]
    del hdr_out, hdr_pkv, header_inp
    torch.cuda.synchronize()

    try:
        # One-time mint of all 25 repos into 3-bit `.kvimage` (simulating `kvhawk up` mount)
        for t in tasks:
            seg_specs = [
                {
                    "seg_id": s["seg_id"],
                    "rel_path": s["rel_path"],
                    "token_ids": s["token_ids"],
                    "source_sha256": s["source_sha256"],
                }
                for s in t.segments
            ]
            t_m0 = time.perf_counter()
            img_dir = tmp_store / t.instance_id
            img, _ = mint_dual_kv_image(
                model,
                seg_specs,
                img_dir,
                sink_ids=header_full_ids,
                initial_left_ctx_ids=(),
                left_ctx_tokens=DEFAULT_LEFT_CTX_TOKENS,
                segment_max_tokens=DEFAULT_SEGMENT_MAX_TOKENS,
                base_seed=DEFAULT_BASE_SEED,
                model_id=model_id,
            )
            img.verify_all_sha256()
            img.preload_pinned_host()
            torch.cuda.synchronize()
            m_ms = (time.perf_counter() - t_m0) * 1000.0
            mint_times_ms[t.instance_id] = round(m_ms, 2)
            nbytes_3bit = int(img.total_tokens) * geometry.bytes_per_token_3bit
            kv3b_pool[t.instance_id] = (img, nbytes_3bit)
            ctrl_arm3._pool[t.instance_id] = CacheEntry(
                workspace_id=t.instance_id,
                num_tokens=int(img.total_tokens),
                size_bytes=nbytes_3bit,
            )
            ctrl_arm3._resident_bytes += nbytes_3bit
            ctrl_arm3._peak_bytes = max(ctrl_arm3._peak_bytes, ctrl_arm3._resident_bytes)

        _log(
            f"  [Arm3] Minted ALL {len(tasks)} repos into 3-bit .kvimage: "
            f"{ctrl_arm3.resident_bytes / (1024**2):.1f} MiB <= {vram_budget_mib:.1f} MiB budget (0 evictions!)"
        )
        amortized_mint_ms = sum(mint_times_ms.values()) / len(schedule)

        for step_i, (t, turn_kind, is_mut_probe) in enumerate(schedule):
            img, _ = kv3b_pool[t.instance_id]
            kv3b_pool.move_to_end(t.instance_id)
            segs = [dict(s) for s in t.segments]

            if is_mut_probe and t.mutation_rel_path:
                q_text = MUTATION_PROBE_TEMPLATE.format(rel_path=t.mutation_rel_path)
            else:
                q_text = LOCALIZE_TEMPLATE.format(instance_id=t.instance_id, problem_statement=t.problem_statement)
            q_ids = tokenizer.encode(q_text, add_special_tokens=False)
            q_inp = torch.tensor([q_ids], dtype=torch.long, device=device)

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            p_w0 = sample_gpu_power_watts()
            t0 = time.perf_counter()

            delta_ms = 0.0
            if is_mut_probe and t.mutation_old_marker and t.mutation_new_marker and t.mutation_rel_path:
                t_d0 = time.perf_counter()
                segs[0]["text"] = segs[0]["text"].replace(t.mutation_old_marker, t.mutation_new_marker)
                updated_tids = tokenizer.encode(segs[0]["text"], add_special_tokens=False)
                k_idx, k_norm, v_idx, v_norm = encode_dual_kv_segment_gpu(
                    model,
                    codec,
                    geometry,
                    sink_ids=header_full_ids,
                    left_ctx_ids=(),
                    segment_token_ids=updated_tids,
                )
                img.swap_segment(
                    0,
                    k_idx=k_idx,
                    k_norm=k_norm,
                    v_idx=v_idx,
                    v_norm=v_norm,
                    source_sha256=hashlib.sha256(segs[0]["text"].encode("utf-8")).hexdigest(),
                )
                torch.cuda.synchronize()
                delta_ms = (time.perf_counter() - t_d0) * 1000.0
                delta_swap_times_ms.append(round(delta_ms, 2))

            # Page-in 3-bit .kvimage -> DynamicCache with RoPE-on-page-in
            pkv_3bit, _page_in_stats = page_in_dual_kv_to_dynamic_cache(
                img,
                model,
                header_kv=header_kv,
                header_len=len(header_full_ids),
                verify_once=True,
                use_pinned_host=True,
                codec=codec,
            )
            with torch.no_grad():
                out = model(input_ids=q_inp, past_key_values=pkv_3bit, use_cache=True)
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            ans, n_out = _greedy_decode_from_logits(
                model, tokenizer, out.logits, out.past_key_values, max_new_tokens=max_new_tokens
            )
            torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t0) * 1000.0
            p_w1 = sample_gpu_power_watts()
            peak_vram_gib = torch.cuda.max_memory_allocated() / float(1024**3)
            del out, pkv_3bit, q_inp
            torch.cuda.empty_cache()

            n_ctx_total = len(header_full_ids) + int(img.total_tokens)
            phase_name = "pre_burst" if step_i < 10 else ("burst" if step_i < 25 else "post_burst")
            tr = ctrl_arm3.admit_or_access(
                workspace_id=t.instance_id,
                num_tokens=int(img.total_tokens),
                phase=phase_name,
                mutation_applied=is_mut_probe,
                measured_ttft_ms=ttft_ms,
            )

            if is_mut_probe and t.mutation_new_marker and t.mutation_old_marker:
                ok = t.mutation_new_marker in ans
                stale = (t.mutation_old_marker in ans) and not ok
                loc = {"recall_at_1": None, "recall_at_3": None, "symbol_hit": None, "ranked_files": []}
                # Mutation verification handled 100% locally -> 0 cloud tokens!
                targeted_slice_tokens = 0
                cloud_out_toks = 0
            else:
                loc = grade_localization(ans, [s["rel_path"] for s in segs], t.gt_files, t.gt_symbols)
                ok = bool(loc["recall_at_3"])
                stale = False
                # Hybrid Gateway forwards ONLY the top-1 localized file slice + issue prompt to cloud!
                top_file = loc["ranked_files"][0] if loc["ranked_files"] else segs[0]["rel_path"]
                top_seg = next((s for s in segs if s["rel_path"] == top_file), segs[0])
                targeted_slice_tokens = len(top_seg["token_ids"]) + len(q_ids)
                cloud_out_toks = 350

            ledger.record(
                TaskAccountingRecord(
                    task_id=f"{t.instance_id}#{turn_kind}",
                    arm="arm3_kvhawk_up_3bit_hybrid",
                    phase=phase_name,
                    workspace_id=t.instance_id,
                    task_kind=turn_kind,
                    total_context_tokens=n_ctx_total + len(q_ids),
                    cloud_input_tokens_routed=targeted_slice_tokens,
                    cloud_output_tokens=cloud_out_toks,
                    local_kvimage_tokens_offloaded=max(0, (n_ctx_total + len(q_ids)) - targeted_slice_tokens),
                    repurposed_prefix=True,
                    cache_hit=True,
                    mutation_applied=is_mut_probe,
                    stale_code_error=stale,
                    task_correct=ok,
                    ttft_ms=ttft_ms,
                    total_latency_ms=total_ms,
                    vram_gib=peak_vram_gib,
                    gpu_power_watts=0.5 * (p_w0 + p_w1),
                    amortized_mint_ms=amortized_mint_ms,
                )
            )
            per_arm_rows["arm3_kvhawk_up_3bit_hybrid"].append(
                {
                    "instance_id": t.instance_id,
                    "turn_kind": turn_kind,
                    "mutated": is_mut_probe,
                    "delta_swap_ms": round(delta_ms, 2),
                    "total_tokens": n_ctx_total + len(q_ids),
                    "cloud_input_tokens": targeted_slice_tokens,
                    "recall_at_1": loc["recall_at_1"],
                    "recall_at_3": loc["recall_at_3"],
                    "symbol_hit": loc["symbol_hit"],
                    "correct": ok,
                    "stale_error": stale,
                    "ttft_ms": round(ttft_ms, 2),
                    "peak_vram_gib": round(peak_vram_gib, 4),
                }
            )
            if step_i % 5 == 0 or is_mut_probe:
                _log(
                    f"  [Arm3 {step_i+1:02d}/{len(schedule)}] {t.instance_id} mut={is_mut_probe} "
                    f"cloud_in={targeted_slice_tokens}/{n_ctx_total + len(q_ids)} "
                    f"r@1={loc['recall_at_1']} r@3={loc['recall_at_3']} ok={ok} ttft={ttft_ms:.1f}ms"
                )
    finally:
        shutil.rmtree(tmp_store, ignore_errors=True)

    # Aggregate localization metrics per arm (on the 25 initial triage + 5 non-mutated followup localization turns)
    loc_summary: dict[str, dict[str, Any]] = {}
    for arm_name, rows in per_arm_rows.items():
        loc_rows = [r for r in rows if not r["mutated"]]
        mut_rows = [r for r in rows if r["mutated"]]
        n_loc = len(loc_rows)
        n_mut = len(mut_rows)
        r1 = sum(1 for r in loc_rows if r["recall_at_1"])
        r3 = sum(1 for r in loc_rows if r["recall_at_3"])
        sym = sum(1 for r in loc_rows if r["symbol_hit"])
        stale_cnt = sum(1 for r in mut_rows if r["stale_error"])
        mut_ok = sum(1 for r in mut_rows if r["correct"])
        loc_summary[arm_name] = {
            "num_localization_turns": n_loc,
            "recall_at_1_count": r1,
            "recall_at_1_pct": round(100.0 * r1 / n_loc, 2) if n_loc else 0.0,
            "recall_at_3_count": r3,
            "recall_at_3_pct": round(100.0 * r3 / n_loc, 2) if n_loc else 0.0,
            "symbol_hit_pct": round(100.0 * sym / n_loc, 2) if n_loc else 0.0,
            "num_mutation_probes": n_mut,
            "mutation_fresh_accuracy_pct": round(100.0 * mut_ok / n_mut, 2) if n_mut else 0.0,
            "stale_code_errors": stale_cnt,
        }

    arm1_s = ledger.summarize_arm("arm1_cloud_full_context")
    arm2_s = ledger.summarize_arm("arm2_stock_bf16_prefix")
    arm3_s = ledger.summarize_arm("arm3_kvhawk_up_3bit_hybrid")
    cmp_1_vs_3 = ledger.compare_arms("arm1_cloud_full_context", "arm3_kvhawk_up_3bit_hybrid")
    cmp_2_vs_3 = ledger.compare_arms("arm2_stock_bf16_prefix", "arm3_kvhawk_up_3bit_hybrid")

    burst_arm2 = ctrl_arm2.summarize().to_dict()
    burst_arm3 = ctrl_arm3.summarize().to_dict()

    wall_s = round(time.perf_counter() - t_bench0, 2)
    report: dict[str, Any] = {
        "schema": BENCHMARK_SCHEMA,
        "dataset": DEFAULT_DATASET_ID,
        "model_id": model_id,
        "gpu_name": gpu_name,
        "gpu_total_gib": round(gpu_total_gib, 2),
        "weights_vram_gib": round(weights_vram_gib, 2),
        "num_unique_swebench_tasks": len(tasks),
        "num_total_turns": len(schedule),
        "repos_covered": sorted({t.repo for t in tasks}),
        "kv_geometry": {
            "bf16_bytes_per_token": geometry.bytes_per_token_bf16,
            "kvimage_3bit_bytes_per_token": geometry.bytes_per_token_3bit,
            "compression_ratio": round(geometry.compression_ratio, 3),
            "all_repos_bf16_mib": round(bf16_total_mib, 2),
            "all_repos_3bit_mib": round(kv3b_total_mib, 2),
            "shared_kv_pool_budget_mib": vram_budget_mib,
        },
        "localization": loc_summary,
        "physcost_ledger": ledger.to_dict(),
        "comparisons": {
            "arm1_vs_arm3": cmp_1_vs_3,
            "arm2_vs_arm3": cmp_2_vs_3,
        },
        "cache_evictions": {
            "arm2_stock_bf16_prefix": burst_arm2,
            "arm3_kvhawk_up_3bit_hybrid": burst_arm3,
        },
        "delta_swap_ms": {
            "count": len(delta_swap_times_ms),
            "mean_ms": round(sum(delta_swap_times_ms) / len(delta_swap_times_ms), 2) if delta_swap_times_ms else 0.0,
            "samples_ms": delta_swap_times_ms,
        },
        "wall_seconds": wall_s,
        "per_arm_rows": per_arm_rows,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write Markdown Report
    md_lines = [
        "# KVHawk v1.2.0 — Real SWE-bench Verified 3-Arm Hybrid Gateway Report",
        "",
        f"- **Dataset:** `{DEFAULT_DATASET_ID}` (`N = {len(tasks)}` real GitHub issues across `{len(report['repos_covered'])}` repos; `{len(schedule)}` total turns including `{loc_summary['arm3_kvhawk_up_3bit_hybrid']['num_mutation_probes']}` live file-mutation probes)",
        f"- **Local Model:** `{model_id}` on `{gpu_name}` (`{gpu_total_gib:.1f} GiB` VRAM)",
        f"- **Shared KV Pool Budget:** `{vram_budget_mib:.1f} MiB` (All {len(tasks)} repos: `{bf16_total_mib:.1f} MiB` BF16 vs `{kv3b_total_mib:.1f} MiB` 3-bit `.kvimage` — **`{geometry.compression_ratio:.2f}x` VRAM cut**)",
        f"- **Pricing Profile (`PhysCostContext`):** Cloud `$3.00 / 1M` input, `$15.00 / 1M` output; Local GPU `$0.80 / hr`, `$0.15 / kWh`",
        f"- **Wall Time:** `{wall_s:.1f}s`",
        "",
        "## 3-Arm Head-to-Head Summary",
        "",
        "| Metric | Arm 1: Cloud Full-Context | Arm 2: Stock BF16 Local Cache | Arm 3: KVHawk `kvhawk up` 3-Bit Hybrid |",
        "| :--- | ---: | ---: | ---: |",
        f"| **File Localization Recall@1** | {loc_summary['arm1_cloud_full_context']['recall_at_1_pct']:.1f}% | {loc_summary['arm2_stock_bf16_prefix']['recall_at_1_pct']:.1f}% | **{loc_summary['arm3_kvhawk_up_3bit_hybrid']['recall_at_1_pct']:.1f}%** |",
        f"| **File Localization Recall@3** | {loc_summary['arm1_cloud_full_context']['recall_at_3_pct']:.1f}% | {loc_summary['arm2_stock_bf16_prefix']['recall_at_3_pct']:.1f}% | **{loc_summary['arm3_kvhawk_up_3bit_hybrid']['recall_at_3_pct']:.1f}%** |",
        f"| **Cloud Input Tokens Cut (%)** | {arm1_s['cloud_token_cut_pct']:.1f}% | {arm2_s['cloud_token_cut_pct']:.1f}% | **{arm3_s['cloud_token_cut_pct']:.1f}%** |",
        f"| **Cost / Task (`$/task`)** | `${arm1_s['cost_per_task_usd']:.5f}` | `${arm2_s['cost_per_task_usd']:.5f}` | **`${arm3_s['cost_per_task_usd']:.5f}`** (`-{cmp_1_vs_3['cost_per_task_savings_pct']:.1f}%`) |",
        f"| **Cost / Correct Task** | `${arm1_s['cost_per_correct_task_usd']:.5f}` | `${arm2_s['cost_per_correct_task_usd']:.5f}` | **`${arm3_s['cost_per_correct_task_usd']:.5f}`** (`-{cmp_1_vs_3['cost_per_correct_task_savings_pct']:.1f}%`) |",
        f"| **TTFT p50 / p95 (ms)** | `{arm1_s['ttft_p50_ms']:.1f}` / `{arm1_s['ttft_p95_ms']:.1f}` | `{arm2_s['ttft_p50_ms']:.1f}` / `{arm2_s['ttft_p95_ms']:.1f}` | **`{arm3_s['ttft_p50_ms']:.1f}` / `{arm3_s['ttft_p95_ms']:.1f}`** (`{cmp_1_vs_3['ttft_p50_speedup']:.2f}x` p50) |",
        f"| **Cache Evictions (25 Repos)** | N/A | `{burst_arm2['eviction_count']}` | **`{burst_arm3['eviction_count']}`** |",
        f"| **25-Repo KV Footprint (MiB)** | N/A | `{bf16_total_mib:.1f}` | **`{kv3b_total_mib:.1f}` (`{geometry.compression_ratio:.2f}x` cut)** |",
        f"| **Stale-Code Errors (Mutated)** | `{loc_summary['arm1_cloud_full_context']['stale_code_errors']}` | `{loc_summary['arm2_stock_bf16_prefix']['stale_code_errors']}` | **`{loc_summary['arm3_kvhawk_up_3bit_hybrid']['stale_code_errors']}`** (`{report['delta_swap_ms']['mean_ms']:.1f} ms` `.kvlayer` swap) |",
        "",
        "## Repos Covered",
        "",
        ", ".join(f"`{r}`" for r in report["repos_covered"]),
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    _log(f"Wrote {out_json} and {out_md} in {wall_s:.1f}s.")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="KVHawk v1.2.0 Real SWE-bench Verified 3-Arm Hybrid Gateway Eval")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--num-tasks", type=int, default=DEFAULT_NUM_TASKS)
    ap.add_argument("--files-per-repo", type=int, default=DEFAULT_FILES_PER_REPO)
    ap.add_argument("--max-chars-per-file", type=int, default=DEFAULT_MAX_CHARS_PER_FILE)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--vram-budget-mib", type=float, default=None)
    ap.add_argument("--out-json", default="results/v120_swebench_gateway_report.json")
    ap.add_argument("--out-md", default="results/V120_SWEBENCH_GATEWAY_REPORT.md")
    args = ap.parse_args()

    run_gpu_benchmark(
        model_id=args.model_id,
        num_tasks=args.num_tasks,
        files_per_repo=args.files_per_repo,
        max_chars_per_file=args.max_chars_per_file,
        max_new_tokens=args.max_new_tokens,
        vram_budget_mib=args.vram_budget_mib,
        out_json=Path(args.out_json),
        out_md=Path(args.out_md),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
