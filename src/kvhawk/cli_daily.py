"""Daily-driver CLI subcommands (setup/brief/handoff/pickup/remember/recall/test/prompt/install-skills/stats).

Thin human layer over the exact MCP tool handlers (via ``kvhawk.facade``). Pure stdlib, zero PyTorch.
"""
from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

DAILY_COMMANDS = (
    "setup", "brief", "handoff", "pickup", "remember", "recall", "test", "prompt", "install-skills", "stats",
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


def _ws(path: str, mode: str):
    from .facade import open_workspace

    return open_workspace(path, mode=mode, profile="daily")


def _footer(out: dict[str, Any]) -> str:
    sv = out.get("_kvhawk_savings") if isinstance(out, dict) else None
    if isinstance(sv, dict):
        return (f"[kvhawk] ~{sv.get('returned_tokens_est')} tokens vs ~{sv.get('baseline_tokens_est')} reading files "
                f"({sv.get('saved_pct', sv.get('saved_percent', 0))}% saved)")
    if isinstance(out, dict) and "tokens_brief" in out:
        full = int(out.get("tokens_full_files") or 0)
        return (f"[kvhawk] ~{out['tokens_brief']} tokens vs ~{full} reading files "
                f"({out.get('token_savings_pct', 0)}% saved)")
    return ""


def run_daily(args: Any) -> int:
    cmd = args.cmd
    if cmd == "setup":
        from . import tui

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
                probe = ws.brief("project overview main entry points", max_tokens=400)
                res["savings_probe"] = {"tokens_brief": probe.get("tokens_brief"),
                                        "tokens_full_files": probe.get("tokens_full_files"),
                                        "token_savings_pct": probe.get("token_savings_pct")}
                res["session_savings"] = st.get("session_savings")
            if args.json:
                _jprint(res)
            else:
                print(f"kvhawk stats: {res['repo_path']}")
                print(f"  mode={res['mode']} files={res['n_files']} blocks={res['n_blocks']} dense={res['dense_backend']}")
                if args.savings:
                    sp = res["savings_probe"]
                    print(f"  savings probe: brief ~{sp['tokens_brief']} tok vs ~{sp['tokens_full_files']} tok full files "
                          f"({sp['token_savings_pct']}% saved)")
            return 0
    finally:
        ws.close()
    return 0
