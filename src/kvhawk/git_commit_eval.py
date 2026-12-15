"""Git-commit localization evaluation and hard-negative miner (Zero-PyTorch)."""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from .onnx_reranker import format_rerank_candidate, reranker_model_label

_LOCKFILE_BASENAMES = frozenset({
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "cargo.lock",
    "uv.lock",
    "gemfile.lock",
    "composer.lock",
    "go.sum",
    "pipfile.lock",
    "flake.lock",
    "bun.lockb",
    "pubspec.lock",
    "shrinkwrap.yaml",
})

_VERSION_METADATA_FILES = frozenset({
    "changelog.md",
    "changes.md",
    "history.md",
    "version",
    "version.txt",
    "sha256sums.txt",
    "sha256sums_v02.txt",
})

_NON_CODE_ASSET_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".webp", ".pdf",
    ".woff", ".woff2", ".ttf", ".lock", ".bin", ".exe", ".dll", ".so",
})

_MERGE_SUBJECT_RE = re.compile(r"^merge\s+(?:pull\s+request|branch|remote-tracking|tag)\b", re.IGNORECASE)
_VERSION_BUMP_RE = re.compile(
    r"^(?:(?:chore|build|ci)(?:\([^)]*\))?:\s*)?(?:bump(?:\s+version)?|version\s+bump|release(?:\s*\([^)]*\))?)\b|^v?\d+\.\d+\.\d+(?:[-+.\w]*)?$",
    re.IGNORECASE,
)
_HUNK_HDR_RE = re.compile(r"^@@\s+[^\s]+\s+[^\s]+\s+@@\s*(.+)$")
_DIFF_SYM_RE = re.compile(
    r"^[+-]\s*(?:export\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
    r"(?:def|class|fn|func|function|struct|enum|trait|interface|type|impl)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)"
)
_HUNK_SYM_RE = re.compile(
    r"(?:def|class|fn|func|function|struct|enum|trait|interface|impl)\s+([A-Za-z_][A-Za-z0-9_]*)"
)


def _is_noise_file(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").strip()
    low = norm.lower()
    base = low.rsplit("/", 1)[-1]
    if base in _LOCKFILE_BASENAMES or base in _VERSION_METADATA_FILES:
        return True
    suffix = Path(base).suffix.lower()
    if suffix in _NON_CODE_ASSET_EXTS:
        return True
    return False


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    if len(s) == 1:
        return round(s[0], 3)
    pos = (max(0.0, min(100.0, float(pct))) / 100.0) * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 3)


def _extract_commit_modified_symbols(
    repo_root: Path,
    sha: str,
    rel_files: list[str],
    *,
    max_symbols: int = 12,
) -> list[str]:
    if not rel_files:
        return []
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "show", "--unified=0", "--no-color", "--format=", sha, "--", *rel_files],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
        )
    except Exception:
        return []
    if proc.returncode != 0 or not proc.stdout:
        return []

    seen: set[str] = set()
    syms: list[str] = []
    for line in proc.stdout.splitlines():
        if line.startswith(("+++", "---", "diff --git", "index ")):
            continue
        m_hunk = _HUNK_HDR_RE.match(line)
        if m_hunk:
            m_hs = _HUNK_SYM_RE.search(m_hunk.group(1))
            if m_hs:
                sym = m_hs.group(1)
                if sym not in seen:
                    seen.add(sym)
                    syms.append(sym)
            else:
                ident = re.match(r"([A-Za-z_][A-Za-z0-9_]{2,})\s*\(", m_hunk.group(1).strip())
                if ident and ident.group(1) not in seen:
                    seen.add(ident.group(1))
                    syms.append(ident.group(1))
        else:
            m_sym = _DIFF_SYM_RE.match(line)
            if m_sym:
                sym = m_sym.group(1)
                if sym not in seen:
                    seen.add(sym)
                    syms.append(sym)
        if len(syms) >= max_symbols:
            break
    return syms


def mine_git_localization_tasks(
    repo_root: str | Path,
    max_commits: int = 25,
    max_files_per_commit: int = 6,
) -> list[dict[str, Any]]:
    """Mine real `(commit_subject -> modified_files, modified_symbols)` localization tasks from git history."""
    root = Path(repo_root).expanduser().resolve()
    target_n = max(1, int(max_commits))
    max_files = max(1, int(max_files_per_commit))
    scan_limit = max(target_n * 12, 200)

    try:
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "log",
                "--no-merges",
                "--name-status",
                f"-n{scan_limit}",
                "--format=__KVH_COMMIT__%H%x1f%s",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
            check=False,
        )
    except Exception:
        return []
    if proc.returncode != 0 or not proc.stdout:
        return []

    raw_commits: list[tuple[str, str, list[str]]] = []
    cur_sha = ""
    cur_subj = ""
    cur_files: list[str] = []

    def _flush() -> None:
        if cur_sha:
            raw_commits.append((cur_sha, cur_subj, list(cur_files)))

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("__KVH_COMMIT__"):
            _flush()
            payload = line[len("__KVH_COMMIT__") :]
            if "\x1f" in payload:
                cur_sha, cur_subj = payload.split("\x1f", 1)
            else:
                cur_sha, cur_subj = payload, ""
            cur_sha = cur_sha.strip()
            cur_subj = cur_subj.strip()
            cur_files = []
            continue
        parts = raw_line.split("\t")
        if len(parts) < 2:
            continue
        status = parts[0].strip()
        if status.startswith("D"):
            continue
        rel_p = parts[-1].strip().replace("\\", "/").lstrip("./")
        if rel_p and rel_p not in cur_files:
            cur_files.append(rel_p)
    _flush()

    tasks: list[dict[str, Any]] = []
    for sha, subject, changed_files in raw_commits:
        if len(tasks) >= target_n:
            break
        if len(subject) < 6:
            continue
        if _MERGE_SUBJECT_RE.match(subject):
            continue
        if _VERSION_BUMP_RE.match(subject):
            continue
        if not changed_files or len(changed_files) > max_files:
            continue
        if all(_is_noise_file(fp) for fp in changed_files):
            continue

        existing_files = [
            fp for fp in changed_files
            if not _is_noise_file(fp) and (root / fp).is_file()
        ]
        if not existing_files or len(existing_files) > max_files:
            continue

        modified_symbols = _extract_commit_modified_symbols(root, sha, existing_files)
        tasks.append(
            {
                "commit": sha,
                "subject": subject,
                "modified_files": existing_files,
                "modified_symbols": modified_symbols,
            }
        )

    return tasks


def _format_positive_texts(ws: Any, positive_files: list[str], max_chars: int = 960) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rel_p in positive_files:
        bids = list(ws.file_to_bids.get(rel_p, ()))
        chosen_bm = None
        for bid in bids:
            if bid in ws.tombstones or bid not in ws.blocks:
                continue
            bm = ws.blocks[bid]
            if chosen_bm is None or (getattr(bm, "symbol_name", "") and not getattr(chosen_bm, "symbol_name", "")):
                chosen_bm = bm
                if getattr(bm, "symbol_name", ""):
                    break
        if chosen_bm is not None:
            cand = {
                "rel_path": chosen_bm.rel_path,
                "line_start": chosen_bm.line_start,
                "line_end": chosen_bm.line_end,
                "symbol_name": chosen_bm.symbol_name,
                "enclosing_scope": chosen_bm.enclosing_scope,
                "ast_kind": chosen_bm.ast_kind,
                "text": chosen_bm.text,
            }
            out.append(
                {
                    "rel_path": rel_p,
                    "symbol_name": chosen_bm.symbol_name,
                    "text": format_rerank_candidate(cand, max_chars=max_chars),
                }
            )
    return out


def _collect_hard_negative_candidates(
    hits: list[dict[str, Any]],
    pos_set: set[str],
    *,
    max_hard_negatives: int = 20,
    max_chars: int = 960,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build ranked candidate list and extract top-N non-positive hard negatives."""
    candidates: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    overflow_hits: list[dict[str, Any]] = []

    for h in hits:
        rp = str(h.get("rel_path") or "").replace("\\", "/").lstrip("./")
        if not rp:
            continue
        if rp not in seen_files:
            seen_files.add(rp)
            candidates.append(
                {
                    "rank": int(h.get("rank") or (len(candidates) + 1)),
                    "rel_path": rp,
                    "line_start": int(h.get("line_start") or 1),
                    "line_end": int(h.get("line_end") or 1),
                    "symbol_name": str(h.get("symbol_name") or ""),
                    "score": float(h.get("score") or 0.0),
                    "is_positive": rp in pos_set,
                    "text": format_rerank_candidate(h, max_chars=max_chars),
                }
            )
        else:
            overflow_hits.append(h)

    hard_negs = [c for c in candidates if c["rel_path"] not in pos_set][:max_hard_negatives]
    if len(hard_negs) < max_hard_negatives and overflow_hits:
        seen_spans = {(c["rel_path"], c["line_start"], c["line_end"]) for c in candidates}
        for h in overflow_hits:
            rp = str(h.get("rel_path") or "").replace("\\", "/").lstrip("./")
            ls = int(h.get("line_start") or 1)
            le = int(h.get("line_end") or 1)
            if (rp, ls, le) in seen_spans:
                continue
            seen_spans.add((rp, ls, le))
            entry = {
                "rank": int(h.get("rank") or (len(candidates) + 1)),
                "rel_path": rp,
                "line_start": ls,
                "line_end": le,
                "symbol_name": str(h.get("symbol_name") or ""),
                "score": float(h.get("score") or 0.0),
                "is_positive": rp in pos_set,
                "text": format_rerank_candidate(h, max_chars=max_chars),
            }
            candidates.append(entry)
            if rp not in pos_set:
                hard_negs.append(entry)
                if len(hard_negs) >= max_hard_negatives:
                    break

    return hard_negs[:max_hard_negatives], candidates


def run_git_localization_eval(
    repo_root: str | Path = ".",
    max_commits: int = 25,
    top_k: int = 10,
    reranker: Any = None,
    export_hard_negatives: str | Path | None = None,
    *,
    max_files_per_commit: int = 6,
    dense_model: str = "hash_int8_test",
    mode: str = "hybrid_cpu",
    rerank_top_k: int = 16,
    rerank_alpha: float = 0.75,
) -> dict[str, Any]:
    """Evaluate KVHawk localization against real git commits and optionally export hard negatives."""
    from .workspace import KVHawkWorkspace

    root = Path(repo_root).expanduser().resolve()
    t0 = time.perf_counter()
    tasks = mine_git_localization_tasks(
        root,
        max_commits=max_commits,
        max_files_per_commit=max_files_per_commit,
    )

    hn_out_path = Path(export_hard_negatives).expanduser() if export_hard_negatives else None
    if hn_out_path is not None:
        hn_out_path.parent.mkdir(parents=True, exist_ok=True)

    rr_label = reranker_model_label(reranker) if reranker is not None and not isinstance(reranker, str) else reranker
    if not tasks:
        if hn_out_path is not None:
            hn_out_path.write_text("", encoding="utf-8")
        return {
            "ok": True,
            "benchmark": "git_eval",
            "project": str(root),
            "tasks_evaluated": 0,
            "top_k": int(top_k),
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "mrr": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "reranker_model": rr_label,
            "reranker_applied_count": 0,
            "reranker_skipped_count": 0,
            "hard_negatives_path": str(hn_out_path) if hn_out_path else None,
            "hard_negatives_records": 0,
            "per_task": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    eval_k = max(5, int(top_k))
    fetch_k = max(eval_k, 48 if hn_out_path is not None else eval_k * 2)

    ws = KVHawkWorkspace(
        repo_path=root,
        mode=mode,
        dense_model=dense_model,
        persist=False,
        watch=False,
        git_layers=False,
        ast_breadcrumbs=True,
    )
    latencies: list[float] = []
    r1_hits = 0
    r3_hits = 0
    r5_hits = 0
    rr_sum = 0.0
    reranker_applied_count = 0
    reranker_skipped_count = 0
    observed_rr_model = rr_label
    per_task: list[dict[str, Any]] = []
    hn_lines: list[str] = []

    try:
        for task in tasks:
            query = task["subject"]
            pos_files = list(task["modified_files"])
            pos_set = set(pos_files)

            tq0 = time.perf_counter()
            loc = ws.locate(
                query,
                top_k=fetch_k,
                expand_graph=False,
                git_recency_boost=False,
                reranker=reranker,
                rerank_top_k=rerank_top_k,
                rerank_alpha=rerank_alpha,
            )
            q_ms = round((time.perf_counter() - tq0) * 1000.0, 3)
            latencies.append(q_ms)

            if loc.get("reranker_applied"):
                reranker_applied_count += 1
            if loc.get("reranker_skipped"):
                reranker_skipped_count += 1
            if observed_rr_model is None and loc.get("reranker_model"):
                observed_rr_model = loc.get("reranker_model")

            hits = list(loc.get("hits") or [])
            ranked_files: list[str] = []
            for h in hits:
                rp = str(h.get("rel_path") or "").replace("\\", "/").lstrip("./")
                if rp and rp not in ranked_files:
                    ranked_files.append(rp)

            hit1 = bool(ranked_files and ranked_files[0] in pos_set)
            hit3 = any(p in pos_set for p in ranked_files[:3])
            hit5 = any(p in pos_set for p in ranked_files[:5])
            first_rank: int | None = None
            for idx_r, rp in enumerate(ranked_files[:eval_k], start=1):
                if rp in pos_set:
                    first_rank = idx_r
                    break
            rr_val = (1.0 / float(first_rank)) if first_rank is not None else 0.0

            if hit1:
                r1_hits += 1
            if hit3:
                r3_hits += 1
            if hit5:
                r5_hits += 1
            rr_sum += rr_val

            per_task.append(
                {
                    "commit": task["commit"][:12],
                    "query": query,
                    "positives": pos_files,
                    "top_files": ranked_files[:5],
                    "first_hit_rank": first_rank,
                    "hit_at_1": hit1,
                    "hit_at_3": hit3,
                    "hit_at_5": hit5,
                    "rr": round(rr_val, 4),
                    "latency_ms": q_ms,
                    "reranker_applied": bool(loc.get("reranker_applied")),
                    "reranker_status": loc.get("reranker_status"),
                    "reranker_skipped": loc.get("reranker_skipped"),
                }
            )

            if hn_out_path is not None:
                hard_negs, candidates = _collect_hard_negative_candidates(
                    hits,
                    pos_set,
                    max_hard_negatives=20,
                )
                pos_texts = _format_positive_texts(ws, pos_files)
                rec = {
                    "commit": task["commit"],
                    "query": query,
                    "positives": pos_files,
                    "positive_symbols": list(task["modified_symbols"]),
                    "positive_texts": pos_texts,
                    "hard_negatives": hard_negs,
                    "candidates": candidates,
                }
                hn_lines.append(json.dumps(rec, ensure_ascii=True))
    finally:
        ws.close()

    if hn_out_path is not None:
        hn_out_path.write_text("\n".join(hn_lines) + ("\n" if hn_lines else ""), encoding="utf-8")

    n = len(tasks)
    return {
        "ok": True,
        "benchmark": "git_eval",
        "project": str(root),
        "tasks_evaluated": n,
        "top_k": eval_k,
        "recall_at_1": round(r1_hits / n, 4),
        "recall_at_3": round(r3_hits / n, 4),
        "recall_at_5": round(r5_hits / n, 4),
        "mrr": round(rr_sum / n, 4),
        "p50_ms": _percentile(latencies, 50.0),
        "p95_ms": _percentile(latencies, 95.0),
        "reranker_model": observed_rr_model,
        "reranker_applied_count": reranker_applied_count,
        "reranker_skipped_count": reranker_skipped_count,
        "hard_negatives_path": str(hn_out_path) if hn_out_path else None,
        "hard_negatives_records": len(hn_lines),
        "per_task": per_task,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


__all__ = [
    "mine_git_localization_tasks",
    "run_git_localization_eval",
]
