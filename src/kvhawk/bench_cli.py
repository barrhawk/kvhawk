"""`kvhawk bench [path]`: instant personal proof scoreboard (CPU, stdlib only)."""
from __future__ import annotations

import ast
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_SKIP = {".git", ".kvhawk", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".tox"}
RATES = (("Claude", 3.0), ("GPT", 2.5), ("Gemini", 1.25))
BENCH_SHARE_URL = "https://github.com/barrhawk/kvhawk/discussions/2"


def _is_test(rel: str) -> bool:
    n = os.path.basename(rel)
    return n.startswith("test_") or n.endswith("_test.py") or "/tests/" in "/" + rel.replace("\\", "/")


def _scan(root: Path, limit_files: int = 4000) -> tuple[int, int, list[str]]:
    n_files = n_tests = 0
    syms: list[str] = []
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in _SKIP and not d.startswith(".")]
        for fn in fns:
            if not fn.endswith((".py", ".js", ".ts", ".go", ".rs", ".java")):
                continue
            n_files += 1
            rel = os.path.relpath(os.path.join(dp, fn), root)
            if _is_test(rel):
                n_tests += 1
                continue
            if fn.endswith(".py") and len(syms) < 400:
                try:
                    tree = ast.parse(Path(dp, fn).read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if not node.name.startswith("__"):
                            syms.append(node.name)
            if n_files >= limit_files:
                return n_files, n_tests, syms
    return n_files, n_tests, syms


def run_repo_bench(project_dir: str | Path = ".", *, n_queries: int = 5, mode: str = "lexical",
                   max_tokens: int = 600) -> dict[str, Any]:
    from .facade import open_workspace

    root = Path(project_dir).expanduser().resolve()
    n_files, n_tests, syms = _scan(root)
    seen: list[str] = []
    for s in syms:
        if s not in seen:
            seen.append(s)
    step = max(1, len(seen) // max(1, n_queries))
    picked = seen[::step][:n_queries]
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    if picked:
        ws = open_workspace(root, mode=mode)
        try:
            for sym in picked:
                t1 = time.perf_counter()
                try:
                    out = ws.brief(sym, max_tokens=max_tokens)
                except Exception:
                    continue
                ms = (time.perf_counter() - t1) * 1000.0
                sv = (out or {}).get("_kvhawk_savings") or {}
                ret = int(sv.get("returned_tokens_est") or out.get("tokens_brief") or 0)
                base = int(sv.get("baseline_tokens_est") or out.get("tokens_full_files") or ret)
                rows.append({"symbol": sym, "kvhawk_tokens": ret, "naive_tokens": max(base, ret),
                             "elapsed_ms": round(float(out.get("elapsed_ms") or ms), 2)})
        finally:
            ws.close()
    kv = sum(r["kvhawk_tokens"] for r in rows)
    nv = sum(r["naive_tokens"] for r in rows)
    saved = round(100.0 * (nv - kv) / nv, 1) if nv else 0.0
    per_turn_saved = ((nv - kv) / len(rows)) if rows else 0.0
    est = {name: round(per_turn_saved * 100 * rate / 1e6, 2) for name, rate in RATES}
    return {"ok": True, "project": str(root), "mode": mode, "queries": rows, "n_queries": len(rows),
            "kvhawk_tokens": kv, "naive_tokens": nv, "saved_pct": saved,
            "mean_ms": round(sum(r["elapsed_ms"] for r in rows) / len(rows), 2) if rows else 0.0,
            "n_files": n_files, "n_test_files": n_tests,
            "est_usd_saved_per_100_turns": est,
            "est_note": "ESTIMATE: tokens saved/query x 100 turns x $/1M input (Claude $3, GPT $2.50, Gemini $1.25)",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1)}


def _detect_gpu_name() -> str:
    """Detect GPU name via nvidia-smi without importing torch; return CPU-only on fallback."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0:
            names = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            if names:
                return names[0] if len(names) == 1 else ", ".join(names)
    except Exception:
        pass
    return "CPU-only"


def _render_markdown_table(result: dict[str, Any]) -> list[str]:
    est = result.get("est_usd_saved_per_100_turns", {})
    lines = [
        "| Metric | Value |",
        "|---|---|",
        f"| Files / tests | {result['n_files']} / {result['n_test_files']} |",
        f"| KVHawk tokens (measured) | {result['kvhawk_tokens']} |",
        f"| Naive read tokens (measured) | {result['naive_tokens']} |",
        f"| Saved | {result['saved_pct']}% |",
        f"| Mean latency | {result['mean_ms']} ms |",
    ]
    for k, v in est.items():
        lines.append(f"| Est. {k} $ saved / 100 turns (estimate) | ${v} |")
    return lines


def render_bench_share(result: dict[str, Any]) -> str:
    """Render a copy-pasteable Markdown rig benchmark block for GitHub Discussions."""
    from . import __version__

    sys_name = platform.system() or "Unknown"
    machine = platform.machine() or "Unknown"
    py_ver = platform.python_version()
    gpu = _detect_gpu_name()
    mode = result.get("mode", "lexical")
    lines = [
        f"### KVHawk Rig Benchmark (kvhawk v{__version__})",
        "",
        f"- **OS / Arch**: {sys_name} ({machine})",
        f"- **Python**: {py_ver}",
        f"- **GPU**: {gpu}",
        f"- **Mode**: {mode} ({result.get('n_queries', 0)} queries)",
        "",
        *_render_markdown_table(result),
        "",
        f"Post your rig benchmark at: {BENCH_SHARE_URL}",
    ]
    return "\n".join(lines) + "\n"


def render_bench_card(
    result: dict[str, Any],
    *,
    markdown: bool = False,
    share: bool = False,
    color: bool | None = None,
) -> str:
    if share:
        return render_bench_share(result)
    est = result.get("est_usd_saved_per_100_turns", {})
    if markdown:
        return "\n".join(_render_markdown_table(result)) + "\n"
    from . import tui

    pal = tui._Pal(tui._use_color() if color is None else color)
    lines = [f"files {result['n_files']}  tests {result['n_test_files']}  queries {result['n_queries']}",
             f"KVHawk tokens  {result['kvhawk_tokens']}",
             f"Naive tokens   {result['naive_tokens']}",
             f"Saved          {result['saved_pct']}%   mean {result['mean_ms']} ms",
             "est. $ saved/100 turns (ESTIMATE): " + "  ".join(f"{k} ${v}" for k, v in est.items())]
    if not result.get("queries"):
        lines.insert(1, "no symbols found; nothing to benchmark")
    out = "\n".join(tui._box(lines, tui._term_width(), pal, title="KVHawk bench"))
    return out if pal.on else tui._encode_safe(out)


def _collect_retrieval_eval_cases(root: Path, n_queries: int = 12) -> list[dict[str, str]]:
    """Extract deterministic zero-torch ground-truth code and docs queries from `root`."""
    code_cases: list[dict[str, str]] = []
    docs_cases: list[dict[str, str]] = []
    seen_queries: set[str] = set()

    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in _SKIP and not d.startswith("."))
        for fn in sorted(fns):
            fp = Path(dp, fn)
            rel = os.path.relpath(fp, root).replace("\\", "/")
            if _is_test(rel):
                continue
            low = fn.lower()
            if low.endswith(".py") and len(code_cases) < 60:
                try:
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                    tree = ast.parse(txt)
                except Exception:
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        name = node.name
                        if name.startswith("_") or len(name) < 4:
                            continue
                        q = f"how does {name} work in {Path(rel).stem}" if (len(code_cases) % 2 == 1) else name
                        if q not in seen_queries:
                            seen_queries.add(q)
                            code_cases.append({"query": q, "expected_rel_path": rel, "domain": "code"})
                            break
            elif low.endswith((".md", ".rst", ".txt")) and len(docs_cases) < 16:
                try:
                    txt = fp.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                words: list[str] = []
                for line in txt.splitlines():
                    s = line.strip().lstrip("#").strip()
                    if len(s) >= 4:
                        words = [w for w in s.replace("`", " ").split() if len(w) >= 3][:4]
                        if words:
                            break
                if words:
                    q = f"documentation {' '.join(words)}"
                    if q not in seen_queries:
                        seen_queries.add(q)
                        docs_cases.append({"query": q, "expected_rel_path": rel, "domain": "docs"})

    cap = max(1, int(n_queries))
    picked: list[dict[str, str]] = []
    if docs_cases and cap >= 3:
        doc_quota = min(len(docs_cases), max(1, cap // 4))
        code_quota = cap - doc_quota
        picked.extend(code_cases[:code_quota])
        picked.extend(docs_cases[:doc_quota])
    else:
        picked.extend((code_cases + docs_cases)[:cap])
    return picked


def _p50(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(float(s[len(s) // 2]), 2)


def _eval_retrieval_arm(ws: Any, cases: list[dict[str, str]], *, expand_graph: bool) -> dict[str, Any]:
    latencies: list[float] = []
    recall_hits = 0
    rr_sum = 0.0
    per_query: list[dict[str, Any]] = []

    for c in cases:
        t0 = time.perf_counter()
        res = ws.locate(c["query"], top_k=5, expand_graph=expand_graph)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies.append(ms)
        hits = res.get("hits") or []
        exp = c["expected_rel_path"]
        rank: int | None = None
        for idx, h in enumerate(hits[:5], start=1):
            rp = str(h.get("rel_path") or "").replace("\\", "/")
            if rp == exp:
                rank = idx
                break
        if rank is not None:
            recall_hits += 1
            rr_sum += 1.0 / float(rank)
        per_query.append({
            "query": c["query"],
            "domain": c["domain"],
            "expected_rel_path": exp,
            "rank": rank,
            "hit_at_5": rank is not None,
            "elapsed_ms": ms,
        })

    n = max(1, len(cases)) if cases else 0
    return {
        "recall_at_5": round(recall_hits / n, 4) if n else 0.0,
        "mrr": round(rr_sum / n, 4) if n else 0.0,
        "p50_ms": _p50(latencies),
        "hits_at_5": recall_hits,
        "n_queries": len(cases),
        "per_query": per_query,
    }


def run_retrieval_bench(
    project_dir: str | Path = ".",
    *,
    n_queries: int = 12,
    max_tokens: int = 600,
) -> dict[str, Any]:
    """Run a fast, zero-torch retrieval micro-benchmark: baseline lexical vs AST+RRF MoE routing."""
    from .workspace import KVHawkWorkspace

    _ = max_tokens  # reserved for caller parity
    root = Path(project_dir).expanduser().resolve()
    t0 = time.perf_counter()
    cases = _collect_retrieval_eval_cases(root, n_queries=n_queries)

    if not cases:
        empty_arm = {"recall_at_5": 0.0, "mrr": 0.0, "p50_ms": 0.0, "hits_at_5": 0, "n_queries": 0, "per_query": []}
        return {
            "ok": True,
            "benchmark": "retrieval",
            "project": str(root),
            "n_queries": 0,
            "n_code_queries": 0,
            "n_docs_queries": 0,
            "baseline_lexical": dict(empty_arm),
            "routed_ast_rrf": dict(empty_arm),
            "delta_recall_at_5": 0.0,
            "delta_mrr": 0.0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    ws_lex = KVHawkWorkspace(
        repo_path=root,
        mode="lexical",
        persist=False,
        watch=False,
        git_layers=False,
        ast_breadcrumbs=False,
    )
    try:
        base_res = _eval_retrieval_arm(ws_lex, cases, expand_graph=False)
    finally:
        ws_lex.close()

    ws_moe = KVHawkWorkspace(
        repo_path=root,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=False,
        watch=False,
        git_layers=False,
        ast_breadcrumbs=True,
    )
    try:
        routed_res = _eval_retrieval_arm(ws_moe, cases, expand_graph=True)
    finally:
        ws_moe.close()

    return {
        "ok": True,
        "benchmark": "retrieval",
        "project": str(root),
        "n_queries": len(cases),
        "n_code_queries": sum(1 for c in cases if c["domain"] == "code"),
        "n_docs_queries": sum(1 for c in cases if c["domain"] == "docs"),
        "baseline_lexical": base_res,
        "routed_ast_rrf": routed_res,
        "delta_recall_at_5": round(routed_res["recall_at_5"] - base_res["recall_at_5"], 4),
        "delta_mrr": round(routed_res["mrr"] - base_res["mrr"], 4),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def render_retrieval_bench_card(
    result: dict[str, Any],
    *,
    markdown: bool = False,
    color: bool | None = None,
) -> str:
    """Format retrieval micro-benchmark comparison (baseline lexical vs AST+RRF MoE routing)."""
    base = result.get("baseline_lexical") or {}
    routed = result.get("routed_ast_rrf") or {}
    if markdown:
        lines = [
            "| Arm | Recall@5 | MRR | p50 Latency |",
            "|---|---|---|---|",
            f"| Baseline lexical | {base.get('recall_at_5', 0.0):.3f} | {base.get('mrr', 0.0):.3f} | {base.get('p50_ms', 0.0):.2f} ms |",
            f"| Code-routed AST+RRF | {routed.get('recall_at_5', 0.0):.3f} | {routed.get('mrr', 0.0):.3f} | {routed.get('p50_ms', 0.0):.2f} ms |",
        ]
        return "\n".join(lines) + "\n"

    from . import tui

    pal = tui._Pal(tui._use_color() if color is None else color)
    lines = [
        f"queries {result.get('n_queries', 0)} (code={result.get('n_code_queries', 0)}, docs={result.get('n_docs_queries', 0)})",
        f"Baseline lexical     Recall@5={base.get('recall_at_5', 0.0):.3f}  MRR={base.get('mrr', 0.0):.3f}  p50={base.get('p50_ms', 0.0):.2f}ms",
        f"Code-routed AST+RRF  Recall@5={routed.get('recall_at_5', 0.0):.3f}  MRR={routed.get('mrr', 0.0):.3f}  p50={routed.get('p50_ms', 0.0):.2f}ms",
        f"Delta                dRecall@5={result.get('delta_recall_at_5', 0.0):+.3f}  dMRR={result.get('delta_mrr', 0.0):+.3f}",
    ]
    out = "\n".join(tui._box(lines, tui._term_width(), pal, title="KVHawk bench --retrieval"))
    return out if pal.on else tui._encode_safe(out)


def run_vs_raw_bench(
    project_dir: str | Path = ".",
    *,
    n_queries: int = 12,
    max_tokens: int = 600,
) -> dict[str, Any]:
    """Compare raw full-file stuffing vs KVHawk-paged context across real repo queries (zero PyTorch)."""
    from .chief_of_staff import ChiefOfStaffEngine
    from .workspace import KVHawkWorkspace

    root = Path(project_dir).expanduser().resolve()
    t0 = time.perf_counter()
    cases = _collect_retrieval_eval_cases(root, n_queries=n_queries)
    if not cases:
        return {
            "ok": True,
            "benchmark": "vs_raw",
            "project": str(root),
            "n_queries": 0,
            "raw_tokens": 0,
            "paged_tokens": 0,
            "tokens_cut_pct": 0.0,
            "est_ttft_speedup": 1.0,
            "raw_recall_at_5": 0.0,
            "paged_recall_at_5": 0.0,
            "raw_p50_ms": 0.0,
            "paged_p50_ms": 0.0,
            "per_query": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Pre-compute full-file token sizes for accurate raw-stuffing measurement
    file_tokens_cache: dict[str, int] = {}

    def _file_toks(rel_path: str) -> int:
        if rel_path not in file_tokens_cache:
            try:
                sz = (root / rel_path).stat().st_size
                file_tokens_cache[rel_path] = max(1, sz // 4)
            except OSError:
                file_tokens_cache[rel_path] = 0
        return file_tokens_cache[rel_path]

    ws_raw = KVHawkWorkspace(
        repo_path=root,
        mode="lexical",
        persist=False,
        watch=False,
        git_layers=False,
        ast_breadcrumbs=False,
    )
    ws_paged = KVHawkWorkspace(
        repo_path=root,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=False,
        watch=False,
        git_layers=False,
        ast_breadcrumbs=True,
    )
    cos = ChiefOfStaffEngine(ws_paged)
    try:
        raw_total = 0
        paged_total = 0
        raw_hits_at_5 = 0
        paged_hits_at_5 = 0
        raw_latencies: list[float] = []
        paged_latencies: list[float] = []
        per_query: list[dict[str, Any]] = []

        for c in cases:
            q = c["query"]
            exp = c["expected_rel_path"]

            tr0 = time.perf_counter()
            raw_loc = ws_raw.locate(q, top_k=5, expand_graph=False)
            raw_ms = round((time.perf_counter() - tr0) * 1000.0, 2)
            raw_latencies.append(raw_ms)
            raw_paths: list[str] = []
            for h in (raw_loc.get("hits") or [])[:5]:
                rp = str(h.get("rel_path") or "").replace("\\", "/")
                if rp and rp not in raw_paths:
                    raw_paths.append(rp)
            raw_hit = exp in raw_paths
            if raw_hit:
                raw_hits_at_5 += 1
            raw_q_toks = sum(_file_toks(rp) for rp in raw_paths)

            tp0 = time.perf_counter()
            brief_res = cos.brief(task=q, max_tokens=max_tokens, top_k=5)
            paged_ms = round((time.perf_counter() - tp0) * 1000.0, 2)
            paged_latencies.append(paged_ms)
            paged_paths: list[str] = []
            for h in (brief_res.get("citations") or brief_res.get("snippets") or [])[:5]:
                rp = str((h.get("rel_path") or h.get("file") or "")).replace("\\", "/")
                if rp and rp not in paged_paths:
                    paged_paths.append(rp)
            paged_hit = exp in paged_paths
            if paged_hit:
                paged_hits_at_5 += 1
            paged_q_toks = max(1, int(brief_res.get("tokens_brief") or 0))
            full_from_brief = int(brief_res.get("tokens_full_files") or 0)
            raw_q_toks = max(raw_q_toks, full_from_brief, paged_q_toks)

            raw_total += raw_q_toks
            paged_total += paged_q_toks
            cut_q = round(100.0 * (raw_q_toks - paged_q_toks) / max(1, raw_q_toks), 1)
            per_query.append({
                "query": q,
                "expected_rel_path": exp,
                "raw_tokens": raw_q_toks,
                "paged_tokens": paged_q_toks,
                "tokens_cut_pct": cut_q,
                "raw_hit_at_5": raw_hit,
                "paged_hit_at_5": paged_hit,
                "raw_ms": raw_ms,
                "paged_ms": paged_ms,
            })
    finally:
        ws_raw.close()
        ws_paged.close()

    n = len(cases)
    cut_pct = round(100.0 * (raw_total - paged_total) / raw_total, 1) if raw_total > 0 else 0.0
    ttft_speedup = round(raw_total / max(1, paged_total), 2) if raw_total > 0 else 1.0
    return {
        "ok": True,
        "benchmark": "vs_raw",
        "project": str(root),
        "n_queries": n,
        "raw_tokens": raw_total,
        "paged_tokens": paged_total,
        "tokens_cut_pct": cut_pct,
        "est_ttft_speedup": ttft_speedup,
        "raw_recall_at_5": round(raw_hits_at_5 / n, 4),
        "paged_recall_at_5": round(paged_hits_at_5 / n, 4),
        "raw_p50_ms": _p50(raw_latencies),
        "paged_p50_ms": _p50(paged_latencies),
        "per_query": per_query,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def render_vs_raw_bench_card(
    result: dict[str, Any],
    *,
    markdown: bool = False,
    color: bool | None = None,
) -> str:
    """Format side-by-side raw full-file stuffing vs KVHawk-paged context comparison (ASCII-safe)."""
    raw_tok = int(result.get("raw_tokens") or 0)
    paged_tok = int(result.get("paged_tokens") or 0)
    cut_pct = float(result.get("tokens_cut_pct") or 0.0)
    speedup = float(result.get("est_ttft_speedup") or 1.0)
    raw_rec = float(result.get("raw_recall_at_5") or 0.0)
    paged_rec = float(result.get("paged_recall_at_5") or 0.0)

    if markdown:
        lines = [
            "| Strategy | Tokens | % Cut | Est. TTFT Speedup | Recall@5 |",
            "|---|---|---|---|---|",
            f"| Raw full-file stuffing | {raw_tok:,} | 0.0% | 1.00x | {raw_rec:.3f} |",
            f"| KVHawk paged context | {paged_tok:,} | {cut_pct:.1f}% | {speedup:.2f}x | {paged_rec:.3f} |",
        ]
        return "\n".join(lines) + "\n"

    from . import tui

    pal = tui._Pal(tui._use_color() if color is None else color)
    lines = [
        f"queries {result.get('n_queries', 0)} | Raw={raw_tok:,} tok vs Paged={paged_tok:,} tok ({cut_pct:.1f}% cut)",
        f"Raw full-file stuffing  tokens={raw_tok:<8,}  cut=0.0%    ttft=1.00x   Recall@5={raw_rec:.3f}",
        f"KVHawk paged context    tokens={paged_tok:<8,}  cut={cut_pct:>4.1f}%   ttft={speedup:>4.2f}x   Recall@5={paged_rec:.3f}",
        f"Est. TTFT speedup: {speedup:.2f}x (prefill token reduction {raw_tok:,} -> {paged_tok:,})",
    ]
    out = "\n".join(tui._box(lines, tui._term_width(), pal, title="KVHawk bench --vs-raw"))
    if not pal.on or not tui._supports_unicode(sys.stdout):
        out = "".join(tui._ASCII_MAP.get(c, c) for c in out)
    return tui._encode_safe(out)


def run_git_eval_bench(
    project_dir: str | Path = ".",
    *,
    max_commits: int = 25,
    top_k: int = 10,
    reranker: Any = None,
    export_hard_negatives: str | Path | None = None,
) -> dict[str, Any]:
    """Run git-commit localization benchmark and optional hard-negative mining."""
    from .git_commit_eval import run_git_localization_eval

    return run_git_localization_eval(
        project_dir,
        max_commits=max_commits,
        top_k=top_k,
        reranker=reranker,
        export_hard_negatives=export_hard_negatives,
    )


def render_git_eval_bench_card(
    result: dict[str, Any],
    *,
    markdown: bool = False,
    color: bool | None = None,
) -> str:
    """Format git-commit localization eval metrics cleanly (ASCII-safe on cp1252)."""
    n = int(result.get("tasks_evaluated") or 0)
    r1 = float(result.get("recall_at_1") or 0.0)
    r3 = float(result.get("recall_at_3") or 0.0)
    r5 = float(result.get("recall_at_5") or 0.0)
    mrr = float(result.get("mrr") or 0.0)
    p50 = float(result.get("p50_ms") or 0.0)
    p95 = float(result.get("p95_ms") or 0.0)
    rr_model = result.get("reranker_model") or "none"
    hn_path = result.get("hard_negatives_path")
    hn_cnt = int(result.get("hard_negatives_records") or 0)

    if markdown:
        lines = [
            "| Tasks | Recall@1 | Recall@3 | Recall@5 | MRR | p50 | p95 | Reranker |",
            "|---|---|---|---|---|---|---|---|",
            f"| {n} | {r1:.4f} | {r3:.4f} | {r5:.4f} | {mrr:.4f} | {p50:.2f} ms | {p95:.2f} ms | {rr_model} |",
        ]
        if hn_path:
            lines.append("")
            lines.append(f"Hard negatives exported: {hn_cnt} records -> `{hn_path}`")
        return "\n".join(lines) + "\n"

    from . import tui

    pal = tui._Pal(tui._use_color() if color is None else color)
    lines = [
        f"tasks {n} | reranker={rr_model} (applied={result.get('reranker_applied_count', 0)}, skipped={result.get('reranker_skipped_count', 0)})",
        f"Recall@1={r1:.4f}  Recall@3={r3:.4f}  Recall@5={r5:.4f}  MRR={mrr:.4f}",
        f"Latency  p50={p50:.2f}ms  p95={p95:.2f}ms  total={float(result.get('elapsed_ms') or 0.0):.1f}ms",
    ]
    if hn_path:
        lines.append(f"Hard negatives: {hn_cnt} records -> {hn_path}")
    out = "\n".join(tui._box(lines, tui._term_width(), pal, title="KVHawk bench --git-eval"))
    if not pal.on or not tui._supports_unicode(sys.stdout):
        out = "".join(tui._ASCII_MAP.get(c, c) for c in out)
    return tui._encode_safe(out)


def run_soak_bench(
    *,
    days: int = 7,
    ticks_per_day: int = 288,
    cow_rollbacks: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the synthetic 7-day LSM compaction, sticky-taint, and CoW rollback soak."""
    from .soak_bench import run_compaction_soak_bench

    return run_compaction_soak_bench(
        days=days,
        ticks_per_day=ticks_per_day,
        cow_rollbacks=cow_rollbacks,
        seed=seed,
    )


def render_soak_bench_card(
    result: dict[str, Any],
    *,
    markdown: bool = False,
    color: bool | None = None,
) -> str:
    """Format 7-day compaction soak & CoW isolation results (ASCII-safe on cp1252)."""
    days = int(result.get("days") or 0)
    ticks = int(result.get("total_ticks") or 0)
    comps = int(result.get("compactions") or 0)
    max_gen = int(result.get("max_compaction_gen") or 0)
    rbs = int(result.get("cow_rollbacks") or 0)
    t_chk = int(result.get("taint_checks") or 0)
    t_rate = float(result.get("taint_preserved_rate") or 0.0)
    leaks = int(result.get("slab_leak_count") or 0)
    leak_mib = float(result.get("leak_mib") or 0.0)
    d1_ms = float(result.get("day1_mean_tick_ms") or 0.0)
    dn_ms = float(result.get("dayN_mean_tick_ms") or 0.0)
    verdict = "PASS" if result.get("passed") else "FAIL"

    if markdown:
        lines = [
            "| Metric | Value |",
            "|---|---|",
            f"| Verdict | {verdict} |",
            f"| Duration | {days} days ({ticks} ticks) |",
            f"| Compactions / Max Gen | {comps} / {max_gen} |",
            f"| CoW Rollbacks | {rbs} |",
            f"| Taint Preserved | {t_rate:.4f} ({t_chk} checks) |",
            f"| Slab Leaks / Mem Delta | {leaks} / {leak_mib:.4f} MiB |",
            f"| Day1 vs Day{days} Tick Mean | {d1_ms:.4f} ms -> {dn_ms:.4f} ms |",
        ]
        return "\n".join(lines) + "\n"

    from . import tui

    pal = tui._Pal(tui._use_color() if color is None else color)
    lines = [
        f"verdict={verdict} | {days} days ({ticks} ticks) | total={float(result.get('elapsed_ms') or 0.0):.1f}ms",
        f"compactions={comps} (max_gen={max_gen}) | cow_rollbacks={rbs} | slab_leaks={leaks} | leak_mib={leak_mib:.4f}",
        f"taint_checks={t_chk} | taint_preserved_rate={t_rate:.4f} | day1={d1_ms:.4f}ms -> day{days}={dn_ms:.4f}ms",
    ]
    out = "\n".join(tui._box(lines, tui._term_width(), pal, title="KVHawk bench --soak"))
    if not pal.on or not tui._supports_unicode(sys.stdout):
        out = "".join(tui._ASCII_MAP.get(c, c) for c in out)
    return tui._encode_safe(out)
