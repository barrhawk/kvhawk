"""Daily-driver CLI subcommands (setup/brief/handoff/pickup/remember/recall/test/prompt/install-skills/stats/calibrate).

Thin human layer over the exact MCP tool handlers (via ``kvhawk.facade``). Pure stdlib, zero PyTorch.
"""
from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

DAILY_COMMANDS = (
    "setup", "brief", "handoff", "pickup", "remember", "recall", "test", "prompt", "install-skills", "stats",
    "scope", "bench", "check", "relay", "algebra", "audit", "ollama",
    "calibrate", "watch", "update", "/update", "feedback",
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
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--savings", action="store_true")
    p.add_argument("--mode", default="hybrid_cpu", choices=_MODES)
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("scope", help="Self-contained HTML map of your repo (offline)")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--max-files", type=int, default=120)
    p.add_argument("--open", action="store_true", dest="open_browser")
    p.add_argument("--json", action="store_true", dest="json")

    p = sub.add_parser("bench", help="Token-savings benchmark on your own repo")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("-n", "--queries", type=int, default=5)
    p.add_argument("--mode", default="lexical", choices=_MODES)
    p.add_argument("--max-tokens", type=int, default=600)
    p.add_argument("--markdown", action="store_true")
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


def _ws(path: str, mode: str):
    from .facade import open_workspace

    return open_workspace(path, mode=mode, profile="daily")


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
    if cmd == "scope":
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
        from .bench_cli import render_bench_card, run_repo_bench

        res = run_repo_bench(args.path, n_queries=args.queries, mode=args.mode, max_tokens=args.max_tokens)
        if args.json:
            _jprint(res)
        else:
            print(render_bench_card(res, markdown=args.markdown))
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

    # ---- engine-backed commands ----
    root = getattr(args, "path", None) if cmd in ("brief", "test", "stats") else None
    root = root or getattr(args, "opt_path", None) or "."
    ws = _ws(root, args.mode)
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
            if args.savings:
                from .dogfood import get_repo_calibration, maybe_star_prompt, summarize_dogfood
                from .updater import format_inline_update_notice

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
                res["calibration"] = cal
                res["update_notice"] = format_inline_update_notice()
                res["star_prompt"] = maybe_star_prompt(ledger.get("calibrated_tokens_saved", 0))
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
                    cal = res.get("calibration")
                    if isinstance(cal, dict):
                        print(
                            f"  calibration: {cal.get('verdict')} "
                            f"({cal.get('code_files')} code files, {cal.get('measured_pct_saved')}% measured saved, "
                            f"factor={cal.get('calibration_factor')}) — {cal.get('advice')}"
                        )
                    else:
                        print("  calibration: not calibrated (Run 'kvhawk calibrate' to measure GO/NO-GO on this repo)")
                    if res.get("update_notice"):
                        print(f"  {res['update_notice']}")
                    if res.get("star_prompt"):
                        print(f"  * {res['star_prompt']}")
            return 0
    finally:
        ws.close()
    return 0
