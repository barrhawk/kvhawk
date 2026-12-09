"""`kvhawk check` (pre-push bodyguard) and `kvhawk relay` (quota relay). CPU, stdlib only."""
from __future__ import annotations

import fnmatch
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any


def _git(root: Path, *args: str) -> str:
    try:
        r = subprocess.run(["git", *args], cwd=str(root), capture_output=True, timeout=15)
        return r.stdout.decode("utf-8", "replace")
    except Exception:
        return ""


def _is_test(p: str) -> bool:
    n = p.replace("\\", "/").rsplit("/", 1)[-1]
    return n.startswith("test_") or n.endswith("_test.py") or "/tests/" in "/" + p.replace("\\", "/")


def _diff(root: Path, base_ref: str, staged: bool) -> tuple[list[str], list[tuple[str, int, str]]]:
    args = ["diff", "--cached"] if staged else ["diff", base_ref]
    names = [n for n in _git(root, *args, "--name-only").splitlines() if n.strip()]
    if not staged:
        names += [n for n in _git(root, "ls-files", "--others", "--exclude-standard").splitlines() if n.strip()]
    added: list[tuple[str, int, str]] = []
    cur, ln = "", 0
    for line in _git(root, *args, "-U0").splitlines():
        if line.startswith("+++ b/"):
            cur = line[6:]
        elif line.startswith("@@"):
            m = re.search(r"\+(\d+)", line)
            ln = int(m.group(1)) if m else 0
        elif line.startswith("+") and not line.startswith("+++"):
            added.append((cur, ln, line[1:]))
            ln += 1
    for n in names:
        if not staged and not any(a[0] == n for a in added) and n in _git(root, "ls-files", "--others", "--exclude-standard").splitlines():
            try:
                for i, t in enumerate((root / n).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    added.append((n, i, t))
            except Exception:
                pass
    return sorted(set(names)), added


def run_precommit_check(project_dir: str | Path = ".", *, base_ref: str = "HEAD", staged: bool = False,
                        mode: str = "lexical") -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(project_dir).expanduser().resolve()
    changed, added = _diff(root, base_ref, staged)
    blocked: list[str] = []
    warnings: list[str] = []
    secrets: list[dict[str, Any]] = []
    from .firewall import InlineSecretScanner

    sc = InlineSecretScanner()
    for f, ln, text in added:
        ok, _r, kinds = sc.scan_chunk(text, "block")
        if not ok:
            for k in kinds:
                secrets.append({"file": f, "line": ln, "rule": k})
                blocked.append(f"secret:{k} at {f}:{ln}")
    # footguns
    rules: list[str] = []
    mem = root / ".kvhawk" / "memory_errata.json"
    if mem.is_file():
        try:
            data = json.loads(mem.read_text(encoding="utf-8"))
            items = data.get("entries", data) if isinstance(data, dict) else data
            items = items.values() if isinstance(items, dict) else items
            rules += [str(i.get("fact", "")) for i in items if isinstance(i, dict)]
        except Exception:
            pass
    kn = root / ".kvhawk" / "kvnots.json"
    if kn.is_file():
        try:
            d = json.loads(kn.read_text(encoding="utf-8"))
            for i in (d if isinstance(d, list) else d.get("rules", [])):
                rules.append(i if isinstance(i, str) else str(i.get("rule") or i.get("pattern") or ""))
        except Exception:
            pass
    for rule in filter(None, rules):
        m = re.match(r"\s*never\s+(?:edit|modify|touch|change)\s+(\S+)", rule, re.I)
        if m:
            pat = m.group(1).strip(".,;:`'\"")
            for f in changed:
                if f == pat or fnmatch.fnmatch(f, pat) or f.endswith("/" + pat):
                    blocked.append(f"footgun: {rule[:100]} ({f})")
    # tests
    affected: list[str] = []
    cmd = ""
    code = [c for c in changed if not _is_test(c) and (root / c).is_file()]
    if code:
        try:
            from .facade import open_workspace

            ws = open_workspace(root, mode=mode)
            try:
                sel = ws.select_tests(changed_files=code)
            finally:
                ws.close()
            affected = [t["test_file"] for t in sel.get("selected_tests", [])]
            missing = [t for t in affected if t not in changed]
            if missing:
                cmd = "pytest -q " + " ".join(missing)
                warnings.append(f"{len(missing)} affected test file(s) not modified: run `{cmd}`")
        except Exception as e:
            warnings.append(f"test selection unavailable: {type(e).__name__}")
    return {"ok": not blocked, "blocked_reasons": blocked, "warnings": warnings, "secrets_found": secrets,
            "affected_tests": affected, "pytest_command": cmd, "changed_files": changed,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1)}


def render_check_card(res: dict[str, Any], *, color: bool | None = None) -> str:
    from . import tui

    pal = tui._Pal(tui._use_color() if color is None else color)
    lines = [("PASS" if res["ok"] else "BLOCKED") + f"  files {len(res['changed_files'])}  {res['elapsed_ms']} ms"]
    lines += ["x " + r for r in res["blocked_reasons"]]
    lines += ["! " + w for w in res["warnings"]]
    out = "\n".join(tui._box(lines, tui._term_width(), pal, title="KVHawk check"))
    return out if pal.on else tui._encode_safe(out)


def run_quota_relay(project_dir: str | Path = ".", *, from_agent: str = "claude", to_agent: str = "codex",
                    task: str = "", note: str = "", max_tokens: int = 800, mode: str = "lexical",
                    copy: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    from .facade import open_workspace
    from .firewall import redact_secrets

    root = Path(project_dir).expanduser().resolve()
    stat = _git(root, "diff", "--stat").strip()
    changed = [n for n in _git(root, "diff", "--name-only").splitlines() if n.strip()]
    ws = open_workspace(root, mode=mode)
    try:
        ho = ws.handoff(note, from_agent=from_agent, to_agent=to_agent, task=task or note or "continue")
        brief = ws.brief(task or note or "current work", max_tokens=int(max_tokens))
        inv = ws.recall("")
        code = [c for c in changed if (root / c).is_file()]
        sel = ws.select_tests(changed_files=code) if code else {}
    finally:
        ws.close()
    facts = [m.get("fact", "") for m in (inv or {}).get("matches", [])]
    parts = [f"# Resume from {from_agent} -> {to_agent}", f"TASK: {task or '(none)'}"]
    if note:
        parts.append(f"NOTE: {note}")
    if facts:
        parts.append("INVARIANTS:\n" + "\n".join(f"- {f}" for f in facts))
    parts.append("DIFF:\n" + (stat or "(clean)"))
    parts.append("CONTEXT:\n" + str((brief or {}).get("summary", "")))
    if (sel or {}).get("pytest_command"):
        parts.append("TESTS: " + sel["pytest_command"])
    parts.append(f"Packet {ho.get('packet_id')} signed; pick up via kvhawk_pickup(agent_id='{to_agent}').")
    prompt, _n = redact_secrets("\n\n".join(parts))
    via = None
    if copy:
        try:
            from . import tui

            via = tui._copy_to_clipboard(prompt)
        except Exception:
            via = None
    return {"ok": bool(ho.get("ok", True)), "from_agent": from_agent, "to_agent": to_agent,
            "packet_id": ho.get("packet_id"), "inbox_path": ho.get("inbox_path"),
            "resume_prompt": prompt, "copied_via": via,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
