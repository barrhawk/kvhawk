"""Daily-driver CLI subcommands (setup/brief/handoff/pickup/remember/recall/test/prompt/install-skills/stats/calibrate).

Thin human layer over the exact MCP tool handlers (via ``kvhawk.facade``). Pure stdlib, zero PyTorch.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

DAILY_COMMANDS = (
    "setup", "brief", "handoff", "pickup", "remember", "recall", "test", "prompt", "install-skills", "stats",
    "statusline", "scope", "bench", "check", "relay", "algebra", "audit", "ollama",
    "calibrate", "watch", "update", "/update", "feedback", "logs",
)
_SIZES = ["small", "big", "offline"]
_PERSONAS = ["coding_agents", "local_llm", "kv_research"]
_MODES = ["hybrid_cpu", "lexical"]


def _jprint(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _common(p: Any, *, path: bool = True, mode: bool = True) -> None:
    if path:
        p.add_argument("--path", dest="opt_path", default=None, help="Repository root (default: .)")
    if mode:
        p.add_argument("--mode", default="hybrid_cpu", choices=_MODES)
    p.add_argument("--json", action="store_true", dest="json")


def add_daily_parsers(sub: Any) -> None:
    p = sub.add_parser("setup", help="Guided setup: workflow persona, model tier, MCP wiring, agent skills, live proof")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--skipcutscene", action="store_true", dest="skipcutscene", default=False)
    p.add_argument("--democutscene", action="store_true", dest="democutscene", default=False)
    p.add_argument("--persona", choices=_PERSONAS, default=None)
    p.add_argument("--size", choices=_SIZES, default=None)
    p.add_argument("--wire", action="store_true")
    p.add_argument("--install-skills", action="store_true", dest="install_skills")
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("brief", help="Compact verified context pack for a task (+ token savings)")
    p.add_argument("query")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--max-tokens", type=int, default=600)
    p.add_argument("--mode", default="hybrid_cpu", choices=_MODES)
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("handoff", help="Hand work to another agent (signed, secret-scrubbed)")
    p.add_argument("note_pos", nargs="?", default=None, metavar="note")
    p.add_argument("--from", dest="from_agent", default=None)
    p.add_argument("--to", dest="to_agent", default=None)
    p.add_argument("--task", default=None)
    p.add_argument("--note", default=None)
    _common(p)

    p = sub.add_parser("pickup", help="Pick up a handoff from an agent inbox")
    p.add_argument("handoff_id", nargs="?", default=None)
    p.add_argument("--agent", default=None)
    _common(p)

    p = sub.add_parser("remember", help="Persist a durable repo invariant")
    p.add_argument("fact")
    p.add_argument("--key", default=None)
    p.add_argument("--tags", default=None, help="Comma-separated tags")
    _common(p)

    p = sub.add_parser("recall", help="Recall stored repo invariants")
    p.add_argument("query", nargs="?", default="")
    _common(p)

    p = sub.add_parser("test", help="Select the tests affected by your change (optionally run them)")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--base", "--base-ref", dest="base", default=None)
    p.add_argument("--run", action="store_true")
    p.add_argument("--mode", default="hybrid_cpu", choices=_MODES)
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("prompt", help="Print a local-LLM system prompt or an agent setup prompt")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--local", action="store_true", help="System prompt for Ollama / LM Studio / llama.cpp")
    g.add_argument("--agent", action="store_true", help="Setup prompt to paste into your AI agent (default)")
    p.add_argument("--size", choices=_SIZES, default="small")
    p.add_argument("--path", dest="opt_path", default=".")
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("install-skills", help="Install KVHawk skill/rules for Claude, Cursor, Antigravity, Hermes, Codex...")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--client", action="append", dest="clients", default=None)
    p.add_argument("--scope", choices=["project", "user", "both"], default="project")
    p.add_argument("--no-repo-rules", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="Preview exact target file paths and action (create/update/unchanged) without writing")
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("stats", help="Repo index and token-savings stats")
    p.add_argument("path", nargs="?", default=None)
    p.add_argument("--savings", action="store_true")
    p.add_argument(
        "--since",
        default=None,
        metavar="WINDOW",
        help="Trend window (e.g. 7d, 14d, 30d) showing a Unicode daily savings sparkline",
    )
    p.add_argument(
        "--probe",
        action="store_true",
        help="Force running a live brief savings probe even when the repo has no warm .kvhawk cache",
    )
    p.add_argument("--mode", default="hybrid_cpu", choices=_MODES)
    p.add_argument(
        "--card",
        nargs="?",
        const="__AUTO__",
        default=None,
        metavar="OUT_HTML",
        help="Export a self-contained dark-mode HTML/SVG Weekly Savings Card from dogfood.jsonl",
    )
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("statusline", help="Compact 1-line live token-receipt ticker for Claude Code / tmux / Starship")
    p.add_argument(
        "--format",
        default="plain",
        choices=["claude", "tmux", "starship", "plain", "json"],
        dest="status_format",
        help="Output widget format (default: plain)",
    )
    p.add_argument("--since", default="24h", metavar="WINDOW", help="Lookback window (e.g. 24h, 7d, all)")
    p.add_argument("--log", default=None, dest="log_path", help="Optional path to dogfood.jsonl")
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("scope", help="Self-contained HTML map of your repo or manage pinned monorepo scopes (add|rm|list)")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("target", nargs="?", default=None, help="Scope subdirectory path for add/rm")
    p.add_argument("--repo", default=".", help="Repository root for `scope add|rm|list` (default: '.')")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--max-files", type=int, default=120)
    p.add_argument("--open", action="store_true", dest="open_browser")
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("bench", help="Token-savings or retrieval benchmark on your own repo")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("-n", "--queries", type=int, default=None)
    p.add_argument("--mode", default="lexical", choices=_MODES)
    p.add_argument("--max-tokens", type=int, default=600)
    p.add_argument("--retrieval", action="store_true", help="Run zero-torch retrieval benchmark (lexical vs AST+RRF routing: Recall@5, MRR, p50)")
    p.add_argument("--vs-raw", action="store_true", dest="vs_raw", help="Compare raw full-file stuffing vs KVHawk-paged context (tokens cut, TTFT speedup, Recall@5)")
    p.add_argument("--git-eval", action="store_true", dest="git_eval", help="Evaluate retrieval on real git commit localization tasks (Recall@1/3/5, MRR, latency)")
    p.add_argument("--commits", type=int, default=25, help="Max git commits to mine for --git-eval (default: 25)")
    p.add_argument("--reranker", default=None, help="Optional cross-encoder / ColBERT reranker preset (minilm, bge-base, hawk-code, hawk-colbert-code, hawk-colbert-lean) or .onnx path for --git-eval")
    p.add_argument("--export-hard-negatives", default=None, dest="export_hard_negatives", help="Write hard-negative mining JSONL for --git-eval")
    p.add_argument("--soak", action="store_true", help="Run multi-day LSM compaction, sticky-taint & CoW slab-isolation soak benchmark")
    p.add_argument("--days", type=int, default=7, help="Simulated days for --soak (default: 7)")
    p.add_argument("--ticks-per-day", type=int, default=288, dest="ticks_per_day", help="Ticks per simulated day for --soak (default: 288)")
    p.add_argument("--rollbacks", type=int, default=40, help="CoW fork/compact/rollback cycles for --soak (default: 40)")
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--share", action="store_true", help="Print copy-pasteable Markdown rig benchmark block for GitHub Discussions")
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("check", help="Pre-push bodyguard: secrets + critical .kvnot (exit 1 if blocked)")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--base", "--base-ref", dest="base_ref", default="HEAD")
    p.add_argument("--staged", action="store_true")
    p.add_argument("--mode", default="lexical", choices=_MODES)
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("relay", help="Quota relay: hand work to another agent with a resume prompt")
    p.add_argument("task", nargs="?", default="")
    p.add_argument("--from", dest="from_agent", default="claude")
    p.add_argument("--to", dest="to_agent", default="codex")
    p.add_argument("--note", default="")
    p.add_argument("--path", dest="opt_path", default=None)
    p.add_argument("--max-tokens", type=int, default=800)
    p.add_argument("--mode", default="lexical", choices=_MODES)
    p.add_argument("--copy", action="store_true")
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("algebra", help="KV cartridge algebra: inspect | compose")
    asub = p.add_subparsers(dest="algebra_cmd", required=True)
    q = asub.add_parser("inspect")
    q.add_argument("file")
    q.add_argument("--json", action="store_true", dest="json")
    q = asub.add_parser("compose")
    q.add_argument("specs", nargs="+")
    q.add_argument("-o", "--out", required=True)
    q.add_argument("--model", default="google/gemma-4-E2B-it")
    q.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("audit", help="Skeptic audit of SHA-256 receipts")
    p.add_argument("paths", nargs="*")
    p.add_argument("--repo-root", default=".")
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("ollama", help="Ollama integration: wrap <base_model>")
    osub = p.add_subparsers(dest="ollama_cmd", required=True)
    q = osub.add_parser("wrap")
    q.add_argument("base_model")
    q.add_argument("--name", default=None)
    q.add_argument("-o", "--out", default=None)
    q.add_argument("--proxy-url", default=None)
    q.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("calibrate", help="Measure real repo token savings and give a GO / CONDITIONAL / NO-GO verdict")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--mode", default="lexical", choices=_MODES)
    p.add_argument("--max-queries", type=int, default=3)
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("watch", help="Tail KVHAWK_HOME/dogfood.jsonl live in a terminal tab (--silent / --once)")
    p.add_argument("--silent", action="store_true", help="Suppress stdout while keeping local dogfood.jsonl logging active")
    p.add_argument("--once", action="store_true", help="Print recent entries and exit")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--interval", type=float, default=0.5)

    p = sub.add_parser("update", aliases=["/update"], help="Check for updates, show inline What's New notes, and upgrade")
    p.add_argument("--check", action="store_true", help="Check only (do not run pip install -U kvhawk)")
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("feedback", help="Build strictly sanitized feedback / bug report + pre-filled GitHub issue URL")
    p.add_argument("message", nargs="?", default="", help="Optional summary message")
    p.add_argument("--bug", action="store_true", help="Tag as bug report")
    p.add_argument("--dry-run", action="store_true", help="Preview sanitized payload and issue URL without submitting")
    p.add_argument("--path", dest="opt_path", default=".")
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("logs", help="Agentic Log Internalizer: ingest, search, and inspect AI agent logs")
    lsub = p.add_subparsers(dest="logs_cmd", required=True)
    li = lsub.add_parser("ingest", help="Incrementally distill agent logs into secret-scrubbed EpisodeCards")
    li.add_argument("--sources", default=None, help="Comma-separated sources (pi,claude,agy,codex,colab)")
    li.add_argument("--path", action="extend", nargs="+", dest="extra_paths", default=None, metavar="PATH",
                    help="Explicit log file(s) or directory(ies) to ingest")
    li.add_argument("--out-dir", default=None, dest="out_dir", help="Store directory (default: KVHAWK_HOME/agent_logs)")
    li.add_argument("--limit-files", type=int, default=200, dest="limit_files",
                    help="Maximum new/changed log files to process (default: 200)")
    li.add_argument("--json", action="store_true", dest="json")

    ls = lsub.add_parser("search", help="Fast BM25 log-to-log search over distilled EpisodeCards")
    ls.add_argument("query", help="Error signature, symbol, file path, command, or natural-language query")
    ls.add_argument("--agent", default=None, help="Filter by agent (pi, claude, agy, codex, colab_queue, generic)")
    ls.add_argument("--verdict", default=None, help="Filter by verdict (PASS, FAIL, ERROR, INFO)")
    ls.add_argument("--host", default=None, help="Filter by host name")
    ls.add_argument("--repo", default=None, help="Filter by repository path or name")
    ls.add_argument("--top-k", type=int, default=8, dest="top_k", help="Maximum hits to return (default: 8)")
    ls.add_argument("--store-dir", default=None, dest="store_dir", help="Store directory override")
    ls.add_argument("--json", action="store_true", dest="json")

    lst = lsub.add_parser("status", help="Show EpisodeCard counts, watermarks, and raw-vs-distilled compression ratio")
    lst.add_argument("--store-dir", default=None, dest="store_dir", help="Store directory override")
    lst.add_argument("--json", action="store_true", dest="json")


def _ascii_print(line: str) -> None:
    safe = str(line).encode("ascii", errors="replace").decode("ascii")
    print(safe)


def _parse_since_days(raw: str | None) -> int:
    s = str(raw or "7d").strip().lower()
    if s.endswith("d") and s[:-1].isdigit():
        return max(1, min(31, int(s[:-1])))
    if s.endswith("w") and s[:-1].isdigit():
        return max(1, min(31, int(s[:-1]) * 7))
    if s.endswith("h") and s[:-1].isdigit():
        return max(1, min(31, (int(s[:-1]) + 23) // 24))
    if s.isdigit():
        return max(1, min(31, int(s)))
    return 7


def _build_weekly_trend(days: int) -> dict[str, Any]:
    from .top.snapshot_card import summarize_weekly_dogfood

    s = summarize_weekly_dogfood(days=days)
    return {
        "days": int(s["days"]),
        "window_start": s["window_start"],
        "window_end": s["window_end"],
        "sparkline": s["sparkline"],
        "weekly_calls": int(s["weekly_calls"]),
        "weekly_calibrated_tokens_saved": int(s["weekly_calibrated_tokens_saved"]),
        "prev_weekly_calibrated_tokens_saved": int(s["prev_weekly_calibrated_tokens_saved"]),
        "weekly_delta_tokens": int(s["weekly_delta_tokens"]),
        "weekly_delta_pct": s["weekly_delta_pct"],
        "weekly_delta_label": s["weekly_delta_label"],
        "daily_buckets": s["daily_buckets"],
    }


def _safe_print(line: str) -> None:
    enc = getattr(sys.stdout, "encoding", None) or sys.getpreferredencoding(False) or "utf-8"
    try:
        str(line).encode(enc, errors="strict")
        print(line)
    except (UnicodeEncodeError, LookupError):
        safe = str(line).encode(enc, errors="replace").decode(enc, errors="replace")
        print(safe)


def _print_trend_line(trend: dict[str, Any], *, ascii_only: bool = False) -> None:
    from .top.snapshot_card import can_encode_text, sparkline_to_ascii

    spark = str(trend.get("sparkline") or "")
    if spark and (ascii_only or not can_encode_text(spark, stream=sys.stdout)):
        spark = sparkline_to_ascii(spark)
    _safe_print(
        f"  {trend['days']}d trend: {spark}  "
        f"{trend['weekly_delta_label']} [{trend['window_start']}..{trend['window_end']}]"
    )


def _ws(path: str, mode: str):
    from .facade import open_workspace

    return open_workspace(path, mode=mode, profile="daily")


def _detect_warm_repo_cache(repo_path: str | Path) -> tuple[bool, str | None]:
    """Return (is_warm, cached_mode) when .kvhawk/manifest.json or .kvhawk/cache_manifest.json exists."""
    try:
        p = Path(repo_path).expanduser().resolve()
    except (OSError, RuntimeError):
        return False, None
    if p.is_file():
        if p.name == "image_manifest.json" or p.suffix.lower() == ".kvimage":
            return True, None
        return False, None
    for cand in (p / ".kvhawk" / "manifest.json", p / ".kvhawk" / "cache_manifest.json", p / "image_manifest.json"):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                cm = data.get("mode") if isinstance(data, dict) else None
                return True, (str(cm) if isinstance(cm, str) and cm else None)
            except Exception:
                return True, None
    return False, None


def _footer(out: dict[str, Any]) -> str:
    sv = out.get("_kvhawk_savings") if isinstance(out, dict) else None
    if isinstance(sv, dict):
        pct = sv.get("saved_pct", sv.get("saved_percent"))
        if pct is None:
            return f"[kvhawk] ~{sv.get('returned_tokens_est')} tokens (baseline unmeasured)"
        return (f"[kvhawk] ~{sv.get('returned_tokens_est')} tokens vs ~{sv.get('baseline_tokens_est')} reading files "
                f"({pct}% saved)")
    if isinstance(out, dict) and "tokens_brief" in out:
        pct = out.get("token_savings_pct")
        if pct is None:
            return f"[kvhawk] ~{out['tokens_brief']} tokens (baseline unmeasured)"
        full = int(out.get("tokens_full_files") or 0)
        return (f"[kvhawk] ~{out['tokens_brief']} tokens vs ~{full} reading files "
                f"({pct}% saved)")
    return ""


def _run_v270(args: Any) -> int | None:
    cmd = args.cmd
    if cmd == "statusline":
        from .dogfood import format_statusline, summarize_statusline

        fmt = "json" if getattr(args, "json", False) else str(getattr(args, "status_format", "plain") or "plain")
        summary = summarize_statusline(
            since=str(getattr(args, "since", "24h") or "24h"),
            log_path=getattr(args, "log_path", None),
        )
        ticker = format_statusline(summary, fmt=("plain" if fmt == "json" else fmt))
        summary["ticker"] = ticker
        if fmt == "json":
            _jprint(summary)
        else:
            _safe_print(ticker)
        return 0
    if cmd == "scope":
        sub_action = str(getattr(args, "path", "") or "").strip().lower()
        target_arg = getattr(args, "target", None)
        repo_arg = getattr(args, "repo", ".") or "."
        if (
            getattr(args, "out", None) is None
            and (
                (sub_action in ("add", "rm", "remove") and target_arg is not None)
                or (sub_action in ("list", "ls") and not Path(args.path).is_dir())
            )
        ):
            from .scopes import add_repo_scope, list_repo_scopes, remove_repo_scope

            if sub_action == "add":
                res = add_repo_scope(repo_arg, target_arg)
                if args.json:
                    _jprint(res)
                else:
                    print(f"Pinned scope: {res['scope']} ({len(res['scopes'])} total)")
                return 0
            if sub_action in ("rm", "remove"):
                res = remove_repo_scope(repo_arg, target_arg)
                if args.json:
                    _jprint(res)
                else:
                    status_lbl = "removed" if res["removed"] else "not found"
                    print(f"Scope {res['scope']}: {status_lbl} ({len(res['scopes'])} remaining)")
                return 0
            res = list_repo_scopes(repo_arg)
            if args.json:
                _jprint(res)
            else:
                if res["scopes"]:
                    print(f"Pinned scopes ({len(res['scopes'])}):")
                    for sc in res["scopes"]:
                        print(f"  - {sc}")
                else:
                    print("No pinned scopes configured (add with `kvhawk scope add <subdir>`).")
            return 0

        from .scope_viz import run_scope

        res = run_scope(args.path, out_path=args.out, max_files=args.max_files,
                        open_browser=args.open_browser, json_out=args.json)
        if args.json:
            _jprint(res)
        else:
            print(f"kvhawk scope: wrote {res['out_path']}")
            print(f"  {res.get('summary')}")
        return 0
    if cmd == "bench":
        from .bench_cli import (
            render_bench_card,
            render_git_eval_bench_card,
            render_retrieval_bench_card,
            render_soak_bench_card,
            render_vs_raw_bench_card,
            run_git_eval_bench,
            run_repo_bench,
            run_retrieval_bench,
            run_soak_bench,
            run_vs_raw_bench,
        )

        if getattr(args, "soak", False):
            res = run_soak_bench(
                days=args.days,
                ticks_per_day=args.ticks_per_day,
                cow_rollbacks=args.rollbacks,
            )
            if args.json:
                _jprint(res)
            else:
                _safe_print(render_soak_bench_card(res, markdown=args.markdown))
            return 0 if res.get("passed", False) else 1

        if getattr(args, "git_eval", False):
            res = run_git_eval_bench(
                args.path,
                max_commits=args.commits,
                reranker=args.reranker,
                export_hard_negatives=args.export_hard_negatives,
            )
            if args.json:
                _jprint(res)
            else:
                _safe_print(render_git_eval_bench_card(res, markdown=args.markdown))
            return 0 if res.get("ok", True) else 1

        if getattr(args, "vs_raw", False):
            res = run_vs_raw_bench(
                args.path,
                n_queries=(args.queries if args.queries is not None else 12),
                max_tokens=args.max_tokens,
            )
            if args.json:
                _jprint(res)
            else:
                _safe_print(render_vs_raw_bench_card(res, markdown=args.markdown))
            return 0 if res.get("ok", True) else 1

        if getattr(args, "retrieval", False):
            res = run_retrieval_bench(
                args.path,
                n_queries=(args.queries if args.queries is not None else 12),
                max_tokens=args.max_tokens,
            )
            if args.json:
                _jprint(res)
            else:
                print(render_retrieval_bench_card(res, markdown=args.markdown))
            return 0 if res.get("ok", True) else 1

        res = run_repo_bench(
            args.path,
            n_queries=(args.queries if args.queries is not None else 5),
            mode=args.mode,
            max_tokens=args.max_tokens,
        )
        if args.json:
            _jprint(res)
        else:
            print(render_bench_card(res, markdown=args.markdown, share=getattr(args, "share", False)))
        return 0 if res.get("ok", True) else 1
    if cmd == "check":
        from .precommit_check import render_check_card, run_precommit_check

        res = run_precommit_check(args.path, base_ref=args.base_ref, staged=args.staged, mode=args.mode)
        if args.json:
            _jprint(res)
        else:
            print(render_check_card(res))
        return 0 if res.get("ok") else 1
    if cmd == "relay":
        from .precommit_check import run_quota_relay

        res = run_quota_relay(args.opt_path or ".", from_agent=args.from_agent, to_agent=args.to_agent,
                              task=args.task, note=args.note, max_tokens=args.max_tokens,
                              mode=args.mode, copy=args.copy)
        if args.json:
            _jprint(res)
        else:
            print(f"kvhawk relay: {res['from_agent']} -> {res['to_agent']} packet={res.get('packet_id')}")
            print(res.get("resume_prompt", ""))
        return 0 if res.get("ok", True) else 1
    if cmd == "algebra":
        from . import kv_algebra

        try:
            if args.algebra_cmd == "inspect":
                res = kv_algebra.inspect_cartridge(args.file)
            else:
                res = kv_algebra.compose_primitives(args.specs, args.out, target_model=args.model)
        except (FileNotFoundError, ValueError, OSError) as e:
            print(f"kvhawk algebra: {e}", file=sys.stderr)
            return 1
        if args.json:
            _jprint(res)
        else:
            for k, v in res.items():
                if not isinstance(v, (dict, list)):
                    print(f"  {k}: {v}")
        return 0
    if cmd == "audit":
        from .kv_algebra import run_skeptic_audit

        res = run_skeptic_audit(args.repo_root, jsonl_paths=args.paths or None)
        if args.json:
            _jprint(res)
        else:
            print(f"kvhawk audit: records={res.get('records')} verified={res.get('verified')} failed={res.get('failed')}")
        return 0 if res.get("ok") else 1
    if cmd == "ollama":
        from .kv_algebra import build_ollama_modelfile

        res = build_ollama_modelfile(args.base_model, name=args.name, out_path=args.out, proxy_url=args.proxy_url)
        if args.json:
            _jprint(res)
        else:
            print(res["modelfile"] if not res.get("out_path") else f"wrote {res['out_path']}")
        return 0
    if cmd == "logs":
        from .episode_ingest import agent_logs_status, ingest_agent_logs, search_episode_logs

        sub_cmd = getattr(args, "logs_cmd", "")
        if sub_cmd == "ingest":
            res = ingest_agent_logs(
                out_dir=args.out_dir,
                sources=args.sources,
                extra_paths=args.extra_paths,
                limit_files=args.limit_files,
            )
            if args.json:
                _jprint(res)
            else:
                _ascii_print(f"kvhawk logs ingest: {res['store_dir']}")
                _ascii_print(
                    f"  files: processed={res['files_processed']} "
                    f"skipped_watermark={res['files_skipped_watermark']} "
                    f"discovered={res['files_discovered']}"
                )
                _ascii_print(
                    f"  episodes: +{res['episodes_added']} added "
                    f"(~{res['episodes_updated']} updated) | total={res['total_episodes']}"
                )
                _ascii_print(
                    f"  compression: raw={res['total_raw_bytes']} B -> "
                    f"distilled={res['total_distilled_bytes']} B "
                    f"({res['compression_ratio']}x, {res['compression_pct_saved']}% saved) | "
                    f"{res['elapsed_ms']} ms"
                )
            return 0
        if sub_cmd == "search":
            res = search_episode_logs(
                args.query,
                store_dir=args.store_dir,
                agent=args.agent,
                verdict=args.verdict,
                host=args.host,
                repo=args.repo,
                top_k=args.top_k,
            )
            if args.json:
                _jprint(res)
            else:
                hits = res.get("hits") or []
                _ascii_print(
                    f"kvhawk logs search: \"{res['query']}\" -> {len(hits)} hit(s) / "
                    f"{res['total_episodes']} episodes "
                    f"(compression={res['compression_ratio']}x, {res['elapsed_ms']} ms)"
                )
                for h in hits:
                    _ascii_print(
                        f"  {h['rank']}. [{h['agent']}|{h['verdict']}] score={h['score']} "
                        f"id={h['episode_id']} host={h['host']} repo={h['repo'] or '-'}"
                    )
                    if h.get("goal"):
                        _ascii_print(f"     goal: {h['goal']}")
                    if h.get("error_sig"):
                        _ascii_print(f"     error: {h['error_sig']}")
                    if h.get("files_touched"):
                        _ascii_print(f"     files: {', '.join(h['files_touched'][:6])}")
                    if h.get("commands_run"):
                        _ascii_print(f"     cmds: {'; '.join(h['commands_run'][:3])}")
                    if h.get("summary"):
                        _ascii_print(f"     summary: {h['summary']}")
                    if h.get("source_ref"):
                        _ascii_print(f"     ref: {h['source_ref']}")
            return 0
        if sub_cmd == "status":
            res = agent_logs_status(store_dir=args.store_dir)
            if args.json:
                _jprint(res)
            else:
                _ascii_print(f"kvhawk logs status: {res['store_dir']}")
                _ascii_print(
                    f"  episodes: {res['total_episodes']} | watermarks: {res['watermark_count']}"
                )
                ag_s = ", ".join(f"{k}={v}" for k, v in (res.get("by_agent") or {}).items()) or "none"
                vd_s = ", ".join(f"{k}={v}" for k, v in (res.get("by_verdict") or {}).items()) or "none"
                hs_s = ", ".join(f"{k}={v}" for k, v in (res.get("by_host") or {}).items()) or "none"
                _ascii_print(f"  by_agent: {ag_s}")
                _ascii_print(f"  by_verdict: {vd_s}")
                _ascii_print(f"  by_host: {hs_s}")
                _ascii_print(
                    f"  compression: raw={res['total_raw_bytes']} B -> "
                    f"distilled={res['total_distilled_bytes']} B "
                    f"({res['compression_ratio']}x, {res['compression_pct_saved']}% saved)"
                )
            return 0
    return None


def run_daily(args: Any) -> int:
    cmd = args.cmd
    _rc = _run_v270(args)
    if _rc is not None:
        return _rc
    if cmd == "setup":
        from . import tui

        if getattr(args, "democutscene", False):
            return int(tui.run_walkthrough(args.path, persona=args.persona) or 0)
        if args.skipcutscene or args.json or args.wire or args.size or args.install_skills or args.persona:
            return int(tui.run_skipcutscene(args.path, size=args.size, wire=args.wire,
                                            install_skills=args.install_skills, persona=args.persona,
                                            json_out=args.json) or 0)
        return int(tui.run_walkthrough(args.path, persona=args.persona) or 0)

    if cmd == "prompt":
        from .agent_kits import render_agent_setup_prompt, render_local_system_prompt

        if args.local:
            text, kind = render_local_system_prompt(), "local"
        else:
            text, kind = render_agent_setup_prompt(size=args.size, project_dir=args.opt_path), "agent"
        if args.json:
            _jprint({"kind": kind, "size": args.size, "prompt": text})
        else:
            print(text.rstrip("\n"))
        return 0

    if cmd == "watch":
        from .dogfood import watch_dogfood_log

        return watch_dogfood_log(
            silent=bool(args.silent),
            once=bool(args.once),
            limit=int(args.limit),
            interval=float(args.interval),
        )

    if cmd in ("update", "/update"):
        from .updater import run_update

        res = run_update(check_only=bool(args.check))
        if args.json:
            _jprint(res)
        else:
            status = "update available" if res.get("update_available") else "up to date"
            if res.get("offline"):
                status = "offline (showing cached/local notes)"
            print(f"kvhawk update: current=v{res['current_version']} latest=v{res['latest_version']} ({status})")
            notes = res.get("release_notes") or []
            if notes:
                print("What's New:")
                for item in notes:
                    print(f"  - {item}")
            if res.get("check_only"):
                print(f"Dry-run (--check): run '{res.get('pip_command')}' to upgrade.")
            elif res.get("ran_upgrade"):
                print(f"pip exit_code={res.get('pip_returncode')}")
        return 0 if res.get("ok", True) else 1

    if cmd == "feedback":
        from .dogfood import build_sanitized_feedback_report

        res = build_sanitized_feedback_report(
            args.message,
            is_bug=bool(args.bug),
            repo_path=args.opt_path,
        )
        if args.json:
            _jprint(res)
        else:
            print("Sanitized feedback preview (zero file paths, zero code, zero secrets):")
            print(json.dumps(res["payload"], indent=2))
            print(f"\nOpen GitHub issue URL:\n{res['issue_url']}")
            print(f"\nGitHub Discussions:\n{res['discussions_url']}")
        return 0

    if cmd == "calibrate":
        from .dogfood import calibrate_repo

        res = calibrate_repo(args.path, mode=args.mode, max_queries=getattr(args, "max_queries", 3))
        if args.json:
            _jprint(res)
        else:
            print(f"kvhawk calibrate: {res['repo_path']}")
            print(f"  verdict: {res['verdict']} — {res['advice']}")
            print(
                f"  repo: {res['code_files']} code files (~{res['repo_est_tokens']:,} est tokens), mode={res['mode']}"
            )
            print(
                f"  measured: brief ~{res['total_brief_toks']:,} tok vs ~{res['total_full_toks']:,} tok baseline "
                f"({res['measured_pct_saved']}% saved across {res['queries_run']} queries, avg {res['avg_elapsed_ms']} ms)"
            )
            print(f"  calibration_factor: {res['calibration_factor']} (saved to {res['config_path']})")
        return 0

    if cmd == "install-skills":
        from .agent_kits import install_agent_kits

        res = install_agent_kits(args.path, clients=args.clients, scope=args.scope,
                                 include_repo_rules=not args.no_repo_rules,
                                 write=not args.dry_run, dry_run=args.dry_run)
        if args.json:
            _jprint(res)
        else:
            tag = "dry-run " if res.get("dry_run") else ""
            print(f"kvhawk install-skills ({tag}scope={res.get('scope')}, clients={','.join(res.get('clients') or []) or 'none'})")
            actions = res.get("actions") or []
            if actions:
                for item in actions:
                    print(f"  [{item.get('action')}] {item.get('path')}")
            else:
                for w in res.get("written", []):
                    print(f"  + {w.get('path') if isinstance(w, dict) else w}")
            for s in res.get("skipped", []):
                if s.get("reason") != "unchanged" or not actions:
                    print(f"  - {s.get('path')} ({s.get('reason')})")
        return 0

    # ---- pure-ledger fast path for `stats` outside a repo ($HOME / non-repo guard) or cold repos ----
    stats_effective_mode = getattr(args, "mode", "hybrid_cpu")
    if cmd == "stats":
        if getattr(args, "card", None) is not None:
            from .top.snapshot_card import export_weekly_savings_card

            out_arg = None if args.card == "__AUTO__" else args.card
            repo_lbl = str(Path(args.path).expanduser().resolve()) if getattr(args, "path", None) else None
            card_res = export_weekly_savings_card(out_path=out_arg, repo_label=repo_lbl)
            if args.json:
                _jprint({"ok": True, "card": card_res})
            else:
                print(
                    f"Exported dark-mode weekly savings card -> {card_res['path']} "
                    f"({card_res['weekly_calls']} calls, {card_res['calibrated_tokens_saved']:,} tok saved, "
                    f"${card_res['usd_saved_sonnet']:.2f} Sonnet)"
                )
            return 0
        from .dogfood import (
            get_repo_calibration,
            is_indexable_repo_dir,
            maybe_star_prompt,
            summarize_dogfood,
        )
        from .updater import format_inline_update_notice

        since_raw = getattr(args, "since", None)
        want_trend = since_raw is not None or bool(args.savings)
        since_days = _parse_since_days(since_raw)
        explicit_path = getattr(args, "path", None) is not None
        raw_root = getattr(args, "path", None) or "."
        if not is_indexable_repo_dir(raw_root, explicit=explicit_path):
            ledger = summarize_dogfood()
            trend = _build_weekly_trend(since_days) if want_trend else None
            notice = format_inline_update_notice()
            star = maybe_star_prompt(ledger.get("calibrated_tokens_saved", 0)) if args.savings else None
            res: dict[str, Any] = {
                "ok": True,
                "in_repo": False,
                "scope": "global_ledger",
                "repo_path": None,
                "mode": "ledger_only",
                "n_files": 0,
                "n_blocks": 0,
                "dense_backend": None,
                "savings_probe": None,
                "session_savings": None,
                "dogfood_ledger": ledger,
                "weekly_trend": trend,
                "calibration": None,
                "update_notice": notice,
                "star_prompt": star,
            }
            if args.json:
                _jprint(res)
            else:
                print(f"kvhawk stats: global ledger ({ledger['log_path']}) [outside repo; workspace not indexed]")
                if ledger.get("total_calls", 0) > 0:
                    usd = ledger.get("simulated_usd_saved") or {}
                    print(
                        f"  dogfood ledger: {ledger['total_calls']} calls | "
                        f"raw saved ~{ledger['raw_tokens_saved']:,} tok | "
                        f"calibrated ({ledger['calibration_factor']}x) ~{ledger['calibrated_tokens_saved']:,} tok | "
                        f"p50={ledger['p50_ms']}ms p95={ledger['p95_ms']}ms"
                    )
                    print(
                        f"  simulated $ saved: Claude Sonnet ${usd.get('claude_sonnet_3usd_per_1m', 0.0):.4f} | "
                        f"Claude Opus ${usd.get('claude_opus_15usd_per_1m', 0.0):.4f} | "
                        f"Gemini Pro ${usd.get('gemini_pro_2.5usd_per_1m', 0.0):.4f} | "
                        f"GPT-5/Codex ${usd.get('gpt5_codex_2.5usd_per_1m', 0.0):.4f}"
                    )
                else:
                    print("  dogfood ledger: 0 calls recorded yet (run inside a repo or pass a repo path)")
                if trend is not None:
                    _print_trend_line(trend, ascii_only=(since_raw is None))
                if notice:
                    print(f"  {notice}")
                if star:
                    print(f"\n{star}")
            return 0

        is_warm, cached_mode = _detect_warm_repo_cache(raw_root)
        force_probe = bool(getattr(args, "probe", False))
        if (args.savings or since_raw is not None) and not is_warm and not force_probe:
            repo_dir = Path(raw_root).expanduser().resolve()
            ledger = summarize_dogfood()
            trend = _build_weekly_trend(since_days)
            cal = get_repo_calibration(repo_dir)
            notice = format_inline_update_notice()
            star = maybe_star_prompt(ledger.get("calibrated_tokens_saved", 0)) if args.savings else None
            res = {
                "ok": True,
                "in_repo": True,
                "warm_cache": False,
                "probed": False,
                "repo_path": str(repo_dir),
                "mode": "cold_ledger",
                "n_files": int(cal["code_files"]) if isinstance(cal, dict) and cal.get("code_files") is not None else 0,
                "n_blocks": 0,
                "dense_backend": None,
                "savings_probe": None,
                "session_savings": None,
                "dogfood_ledger": ledger,
                "weekly_trend": trend,
                "calibration": cal,
                "update_notice": notice,
                "star_prompt": star,
            }
            if args.json:
                _jprint(res)
            else:
                print(f"kvhawk stats: {res['repo_path']} [cold cache; live probe skipped - pass --probe to index]")
                if ledger.get("total_calls", 0) > 0:
                    usd = ledger.get("simulated_usd_saved") or {}
                    print(
                        f"  dogfood ledger: {ledger['total_calls']} calls | "
                        f"raw saved ~{ledger['raw_tokens_saved']:,} tok | "
                        f"calibrated ({ledger['calibration_factor']}x) ~{ledger['calibrated_tokens_saved']:,} tok | "
                        f"p50={ledger['p50_ms']}ms p95={ledger['p95_ms']}ms"
                    )
                    print(
                        f"  simulated $ saved: "
                        f"Sonnet ${usd.get('claude_sonnet_3usd_per_1m', 0.0):.4f} | "
                        f"Opus ${usd.get('claude_opus_15usd_per_1m', 0.0):.4f} | "
                        f"Gemini Pro ${usd.get('gemini_pro_2.5usd_per_1m', 0.0):.4f} | "
                        f"GPT-5 Codex ${usd.get('gpt5_codex_2.5usd_per_1m', 0.0):.4f}"
                    )
                else:
                    print("  dogfood ledger: 0 calls recorded yet")
                _print_trend_line(trend, ascii_only=(since_raw is None))
                if isinstance(cal, dict):
                    print(
                        f"  calibration: {cal.get('verdict')} "
                        f"({cal.get('code_files')} code files, {cal.get('measured_pct_saved')}% measured saved, "
                        f"factor={cal.get('calibration_factor')}) - {cal.get('advice')}"
                    )
                else:
                    print("  calibration: not calibrated (Run 'kvhawk calibrate' to measure GO/NO-GO on this repo)")
                if notice:
                    print(f"  {notice}")
                if star:
                    print(f"  * {star}")
            return 0

        if (
            is_warm
            and not force_probe
            and cached_mode == "lexical"
            and stats_effective_mode == "hybrid_cpu"
            and not (Path(raw_root).expanduser().resolve() / ".kvhawk" / "dense_i8.bin").is_file()
        ):
            stats_effective_mode = "lexical"

    # ---- engine-backed commands ----
    root = getattr(args, "path", None) if cmd in ("brief", "test", "stats") else None
    root = root or getattr(args, "opt_path", None) or "."
    ws = _ws(root, stats_effective_mode if cmd == "stats" else args.mode)
    try:
        if cmd == "brief":
            out = ws.brief(args.query, max_tokens=args.max_tokens)
            if args.json:
                _jprint(out)
            else:
                print(str(out.get("context_packet") or out.get("summary") or "").rstrip())
                foot = _footer(out)
                if foot:
                    print(foot)
            return 0

        if cmd == "handoff":
            note = args.note if args.note is not None else (args.note_pos or "")
            out = ws.handoff(
                note,
                from_agent=args.from_agent or "agent",
                to_agent=args.to_agent or "next-agent",
                task=args.task or note or "continue",
            )
            if args.json:
                _jprint(out)
            else:
                print(f"handoff {out.get('packet_id')}: {out.get('from_agent')} -> {out.get('to_agent')} "
                      f"(hmac ok, {out.get('packet_wire_bytes')} B)")
                print(f"  inbox: {out.get('inbox_path')}")
                print(f"  pickup: kvhawk pickup --agent {out.get('to_agent')}")
            return 0

        if cmd == "pickup":
            agent = args.agent or args.handoff_id or "next-agent"
            out = ws.pickup(agent_id=agent)
            if args.json:
                _jprint(out)
            else:
                pk = out.get("packets") or []
                print(f"pickup for '{agent}': {len(pk)} packet(s), {out.get('rejected_count', 0)} rejected")
                for p in pk:
                    print(f"  [{p.get('packet_id')}] from {p.get('from_agent')}: {p.get('task')}")
                    if p.get("note"):
                        print(f"    note: {p['note']}")
                    brief = p.get("brief") or {}
                    if brief.get("context_packet"):
                        print("    " + str(brief["context_packet"]).replace("\n", "\n    "))
            return 0

        if cmd == "remember":
            tags = [t.strip() for t in args.tags.split(",") if t.strip()] if args.tags else None
            out = ws.remember(args.fact, key=args.key, tags=tags)
            if args.json:
                _jprint(out)
            else:
                print(f"remembered [{out.get('key')}] ({out.get('total_entries')} total, "
                      f"{out.get('secrets_redacted', 0)} secrets redacted)")
            return 0

        if cmd == "recall":
            out = ws.recall(args.query)
            if args.json:
                _jprint(out)
            else:
                ms = out.get("matches") or []
                print(f"recall: {len(ms)} of {out.get('total_entries', 0)} invariants")
                for m in ms:
                    print(f"  [{m.get('key')}] {m.get('fact')}")
            return 0

        if cmd == "test":
            changed: list[str] = []
            try:
                r = subprocess.run(["git", "-C", str(ws.path), "diff", "--name-only", args.base or "HEAD"],
                                   capture_output=True, text=True, timeout=15)
                if r.returncode == 0:
                    changed = [x for x in r.stdout.splitlines() if x.strip()]
            except (OSError, subprocess.SubprocessError):
                pass
            if not changed and args.base:
                try:
                    imp = ws.impact(base_ref=args.base)
                    changed = list(imp.get("changed_files") or [])
                except Exception:
                    pass
            if not changed:
                out = {"ok": True, "changed_files": [], "selected_tests": [], "pytest_command": "",
                       "note": "no changed files (pass --base <ref> or edit something)"}
                from .dogfood import log_dogfood_event

                log_dogfood_event("test", ws.path, args.mode, 0.0, hits=0)
            else:
                out = ws.select_tests(changed_files=changed)
            files = [t["test_file"] for t in out.get("selected_tests", []) if isinstance(t, dict) and t.get("test_file")]
            cmdline = out.get("pytest_command") or (("pytest -q " + " ".join(files)) if files else "")
            rc = 0
            if args.run and files:
                if not args.json:
                    print(f"$ {sys.executable} -m pytest -q {' '.join(files)}")
                rc = subprocess.run([sys.executable, "-m", "pytest", "-q", *files], cwd=str(ws.path)).returncode
                out = dict(out, ran=True, exit_code=rc)
            if args.json:
                _jprint(out)
            elif not (args.run and files):
                print(f"changed: {', '.join(changed) or '(none)'}")
                for t in out.get("selected_tests", []):
                    print(f"  {t.get('test_file')}  score={t.get('score')}")
                print(cmdline or out.get("note", "no tests selected"))
            return rc

        if cmd == "stats":
            st = ws.status()
            res: dict[str, Any] = {"repo_path": st.get("repo_path"), "mode": st.get("mode"),
                                   "n_files": st.get("n_files"), "n_blocks": st.get("n_blocks"),
                                   "dense_backend": st.get("dense_backend")}
            since_raw = getattr(args, "since", None)
            since_days = _parse_since_days(since_raw)
            if args.savings:
                from .dogfood import get_repo_calibration, maybe_star_prompt, summarize_dogfood
                from .updater import format_inline_update_notice

                res["warm_cache"] = bool(st.get("loaded_from_mmap")) or _detect_warm_repo_cache(ws.path)[0]
                res["probed"] = True
                prev_log = ws.log_dogfood
                ws.log_dogfood = False
                try:
                    probe = ws.brief("project overview main entry points", max_tokens=400)
                finally:
                    ws.log_dogfood = prev_log
                res["savings_probe"] = {"tokens_brief": probe.get("tokens_brief"),
                                        "tokens_full_files": probe.get("tokens_full_files"),
                                        "token_savings_pct": probe.get("token_savings_pct")}
                res["session_savings"] = st.get("session_savings")
                ledger = summarize_dogfood()
                cal = get_repo_calibration(res.get("repo_path") or ws.path)
                res["dogfood_ledger"] = ledger
                res["weekly_trend"] = _build_weekly_trend(since_days)
                res["calibration"] = cal
                res["update_notice"] = format_inline_update_notice()
                res["star_prompt"] = maybe_star_prompt(ledger.get("calibrated_tokens_saved", 0))
            elif since_raw is not None:
                res["weekly_trend"] = _build_weekly_trend(since_days)
            if args.json:
                _jprint(res)
            else:
                print(f"kvhawk stats: {res['repo_path']}")
                print(f"  mode={res['mode']} files={res['n_files']} blocks={res['n_blocks']} dense={res['dense_backend']}")
                if args.savings:
                    sp = res["savings_probe"]
                    if sp.get("token_savings_pct") is None:
                        print(f"  savings probe: brief ~{sp['tokens_brief']} tok (baseline unmeasured)")
                    else:
                        print(f"  savings probe: brief ~{sp['tokens_brief']} tok vs ~{sp['tokens_full_files']} tok full files "
                              f"({sp['token_savings_pct']}% saved)")
                    ledger = res.get("dogfood_ledger") or {}
                    if ledger.get("total_calls", 0) > 0:
                        usd = ledger.get("simulated_usd_saved") or {}
                        print(
                            f"  dogfood ledger: {ledger['total_calls']} calls | "
                            f"raw saved ~{ledger['raw_tokens_saved']:,} tok | "
                            f"calibrated ({ledger['calibration_factor']}x) ~{ledger['calibrated_tokens_saved']:,} tok | "
                            f"p50={ledger['p50_ms']}ms p95={ledger['p95_ms']}ms"
                        )
                        print(
                            f"  simulated $ saved: "
                            f"Sonnet ${usd.get('claude_sonnet_3usd_per_1m', 0.0):.4f} | "
                            f"Opus ${usd.get('claude_opus_15usd_per_1m', 0.0):.4f} | "
                            f"Gemini Pro ${usd.get('gemini_pro_2.5usd_per_1m', 0.0):.4f} | "
                            f"GPT-5 Codex ${usd.get('gpt5_codex_2.5usd_per_1m', 0.0):.4f}"
                        )
                    if res.get("weekly_trend"):
                        _print_trend_line(res["weekly_trend"], ascii_only=(since_raw is None))
                    cal = res.get("calibration")
                    if isinstance(cal, dict):
                        _safe_print(
                            f"  calibration: {cal.get('verdict')} "
                            f"({cal.get('code_files')} code files, {cal.get('measured_pct_saved')}% measured saved, "
                            f"factor={cal.get('calibration_factor')}) - {cal.get('advice')}"
                        )
                    else:
                        print("  calibration: not calibrated (Run 'kvhawk calibrate' to measure GO/NO-GO on this repo)")
                    if res.get("update_notice"):
                        print(f"  {res['update_notice']}")
                    if res.get("star_prompt"):
                        print(f"  * {res['star_prompt']}")
                elif res.get("weekly_trend"):
                    _print_trend_line(res["weekly_trend"])
            return 0
    finally:
        ws.close()
    return 0
