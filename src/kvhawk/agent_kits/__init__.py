"""Wheel-packaged agent skills & system-instruction kit for KVHawk (pure stdlib, zero PyTorch).

Teaches cloud agent CLIs (Claude Code, Cursor, Antigravity ``agy``, Hermes, Codex, Windsurf) and local AIs
(Ollama, llama.cpp, LM Studio, Open WebUI) to drive KVHawk instead of brute-force grep / whole-file reads.
Everything is rendered from in-module strings so it ships inside the wheel with no data-file plumbing.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Sequence

KVHAWK_FENCE_START = "<!-- kvhawk:start -->"
KVHAWK_FENCE_END = "<!-- kvhawk:end -->"

MCP_INSTRUCTIONS = (
    "KVHawk = local AST/symbol-graph code retrieval. Spend tokens on exact blocks, not whole files.\n"
    "1. Locate: call kvhawk_search (or kvhawk_brief with a task) BEFORE grep/find/cat or reading whole files; "
    "use kvhawk_graph for callers/callees and kvhawk_read for an exact line span.\n"
    "2. Edit-ready context: kvhawk_brief(task, max_tokens) returns verified citations + snippets in a small budget.\n"
    "3. Before finishing any refactor: kvhawk_impact (blast radius) then kvhawk_select_tests, "
    "or kvhawk_preflight for both in one call; run only those tests first.\n"
    "4. Memory: kvhawk_remember(fact, key) for durable repo invariants, kvhawk_recall(query) at session start.\n"
    "5. Switching agent/session: kvhawk_handoff(from_agent, to_agent, task, note) then kvhawk_pickup(agent_id).\n"
    "6. Post-compaction recall: after any context compaction/summary, NEVER guess exact commands, file paths, "
    "error strings, or numbers from summary prose—call kvhawk_locate / kvhawk_read_many first to ground exact details.\n"
    "Prefer small top_k/max_tokens, re-search instead of re-reading, and cite file:line from results."
)

_CLIENT_TABLE: tuple[dict[str, Any], ...] = (
    {"id": "claude", "name": "Claude Code", "kind": "cloud", "dir": ".claude", "bin": "claude",
     "skill": True, "mcp": True},
    {"id": "cursor", "name": "Cursor", "kind": "cloud", "dir": ".cursor", "bin": "cursor",
     "skill": False, "mcp": True},
    {"id": "antigravity", "name": "Antigravity (agy)", "kind": "cloud", "dir": ".gemini/antigravity-cli",
     "bin": "agy", "skill": True, "mcp": True},
    {"id": "hermes", "name": "Hermes Agent", "kind": "cloud", "dir": ".hermes", "bin": "hermes",
     "skill": True, "mcp": True},
    {"id": "codex", "name": "Codex CLI", "kind": "cloud", "dir": ".codex", "bin": "codex",
     "skill": True, "mcp": True},
    {"id": "opencode", "name": "OpenCode", "kind": "cloud", "dir": ".config/opencode", "bin": "opencode",
     "skill": False, "mcp": True},
    {"id": "windsurf", "name": "Windsurf", "kind": "cloud", "dir": ".codeium/windsurf", "bin": "windsurf",
     "skill": False, "mcp": True},
    {"id": "ollama", "name": "Ollama / Local AI", "kind": "local", "dir": ".ollama", "bin": "ollama",
     "skill": False, "mcp": False},
)

_CLIENT_ALIASES: dict[str, str] = {
    "claude_code": "claude",
    "claude-code": "claude",
    "claude_desktop": "claude",
    "agy": "antigravity",
    "gemini": "antigravity",
    "antigravity-cli": "antigravity",
    "hermes-agent": "hermes",
    "codex-cli": "codex",
    "local": "ollama",
    "lmstudio": "ollama",
    "llamacpp": "ollama",
}

# Per-client user-scope skill roots (relative to home) for clients that load AgentSkills.
_USER_SKILL_ROOTS: dict[str, str] = {
    "claude": ".claude/skills",
    "antigravity": ".gemini/config/skills",
    "codex": ".codex/skills",
    "hermes": ".hermes/skills",
}

_KNOWN_IDS = tuple(c["id"] for c in _CLIENT_TABLE)


# ---------------------------------------------------------------------------
# Detection (existence checks only: never opens or reads any client config/secret file)
# ---------------------------------------------------------------------------
def detect_installed_clients(home_dir: Path | None = None) -> list[dict[str, Any]]:
    """Report which agent clients appear installed (dir presence or executable on PATH)."""
    home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    out: list[dict[str, Any]] = []
    for c in _CLIENT_TABLE:
        found: str | None = None
        cand = home / str(c["dir"])
        try:
            if cand.exists():
                found = str(cand)
        except OSError:
            found = None
        if found is None:
            which = shutil.which(str(c["bin"]))
            if which:
                found = which
        out.append(
            {
                "id": c["id"],
                "name": c["name"],
                "kind": c["kind"],
                "detected": found is not None,
                "path": found,
                "supports_skill": bool(c["skill"]),
                "supports_mcp": bool(c["mcp"]),
            }
        )
    return out


def _normalize_clients(clients: Sequence[str] | str | None) -> list[str] | None:
    if clients is None:
        return None
    raw = (clients,) if isinstance(clients, str) else tuple(clients)
    seen: list[str] = []
    for item in raw:
        key = str(item).strip().lower()
        if not key:
            continue
        key = _CLIENT_ALIASES.get(key, key)
        if key not in _KNOWN_IDS:
            raise ValueError(f"Unknown agent client {item!r}; expected one of {sorted(_KNOWN_IDS)}.")
        if key not in seen:
            seen.append(key)
    return seen


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------
_WORKFLOW_BODY = """\
## Core rule

KVHawk indexes the repo into AST blocks plus a symbol graph. Ask it for the exact blocks you need instead of
running `grep`/`find`, `cat`-ing whole files, or re-reading files you already saw. Every call is local, sub-15 ms
and returns `file:line` citations you can quote.

## MCP tool workflow (when the `kvhawk` MCP server is connected)

1. `kvhawk_search(query, top_k=6)` - locate symbols, errors, concepts. Filters: `path_glob`, `exclude_glob`, `ast_kind`.
2. `kvhawk_graph(symbol=..., direction="both", depth=1)` - callers/callees/imports around a symbol or `rel_path`.
3. `kvhawk_read(rel_path, line_start, line_end)` - read only the span you will edit or quote.
4. `kvhawk_brief(task, max_tokens=600)` - one-shot edit-ready packet: verified citations + verbatim snippets.
5. `kvhawk_impact(base_ref="HEAD")` (or `changed_files` / `diff_text`) - blast radius of your change.
6. `kvhawk_select_tests(changed_files=[...])` - minimal test set; `kvhawk_preflight` does impact + tests in one call.

Run steps 5-6 (or `kvhawk_preflight`) before declaring any refactor done, then run the selected tests first.

## Persistent memory

- `kvhawk_remember(fact, key=..., tags=[...])` stores a durable repo invariant ("money is Decimal, never float").
  Secrets are redacted automatically; still never store credentials.
- `kvhawk_recall(query)` at session start and before touching an unfamiliar subsystem.
- `kvhawk_forget(key)` removes a stale invariant.

## Cross-agent handoff

- Ending a session or passing work to another agent: `kvhawk_handoff(from_agent, to_agent, task, note)`.
- Starting a session or receiving work: `kvhawk_pickup(agent_id)` restores pinned blocks, citations and the note.

## CLI fallback (no MCP, shell only)

```bash
kvhawk brief "what the task is" --max-tokens 600   # edit-ready context packet
kvhawk search "symbol or error text" --top-k 6      # hybrid + graph search
kvhawk graph --symbol compute_total                 # callers / callees
kvhawk impact --base-ref HEAD                       # blast radius of the working tree
kvhawk test --base-ref HEAD                         # selected tests for the diff
kvhawk handoff --from me --to other --task "..."    # pass context to another agent
kvhawk doctor                                       # health / setup check
```

## Token-budget discipline

- Start narrow: `top_k` 4-8, `max_tokens` 400-800. Widen only if the citations are insufficient.
- Prefer `kvhawk_read` spans (tens of lines) over whole files; prefer `kvhawk_brief` over many reads.
- Do not paste search output back into the conversation; cite `path:line` and move on.
- Results marked `_kvhawk_savings` report tokens saved versus reading the whole files - keep that number high.
- If KVHawk returns nothing, say so, then fall back to `grep` as a last resort.
"""


def render_skill_md() -> str:
    """Return a valid AgentSkills ``SKILL.md`` (YAML frontmatter + workflow body)."""
    return (
        "---\n"
        "name: kvhawk\n"
        "description: Use KVHawk (local AST + symbol-graph code retrieval, impact analysis, test selection, "
        "persistent memory, cross-agent handoff) before grep/find or whole-file reads, and before finishing "
        "any refactor. Triggers on code search, understanding a repo, blast-radius checks, picking tests, "
        "saving repo invariants, or handing work to another agent.\n"
        "---\n\n"
        "# KVHawk daily driver\n\n" + _WORKFLOW_BODY
    )


def render_cursor_mdc() -> str:
    """Return ``.cursor/rules/kvhawk.mdc`` (always-applied Cursor rule)."""
    return (
        "---\n"
        "description: Use KVHawk MCP tools (search/graph/read/brief/impact/select_tests) instead of brute-force "
        "grep and whole-file reads\n"
        "globs:\n"
        "alwaysApply: true\n"
        "---\n\n" + _compact_rules_body() + "\n"
    )


def _compact_rules_body() -> str:
    return (
        "## KVHawk (local code retrieval)\n\n"
        "- Locate code with `kvhawk_search` / `kvhawk_brief` / `kvhawk_graph`, then read exact spans with "
        "`kvhawk_read`. Do NOT start with `grep`/`find` or whole-file reads.\n"
        "- Before finishing a refactor run `kvhawk_impact` + `kvhawk_select_tests` (or `kvhawk_preflight`) "
        "and run the selected tests first.\n"
        "- Persist repo invariants with `kvhawk_remember`; check `kvhawk_recall` at session start.\n"
        "- Switching agents or sessions: `kvhawk_handoff` then `kvhawk_pickup`.\n"
        "- No MCP? Use the CLI: `kvhawk brief \"<task>\"`, `kvhawk impact`, `kvhawk test`, `kvhawk handoff`.\n"
        "- Keep budgets small (`top_k` 4-8, `max_tokens` 400-800) and cite `path:line`."
    )


_CLIENT_RULE_FILES = {"claude": "CLAUDE.md", "antigravity": "GEMINI.md"}


def render_repo_rules_block(client: str = "generic") -> str:
    """Return the fenced markdown block for ``CLAUDE.md`` / ``AGENTS.md`` / ``GEMINI.md``."""
    key = _CLIENT_ALIASES.get(str(client or "generic").strip().lower(), str(client or "generic").strip().lower())
    label = {
        "claude": "Claude Code",
        "antigravity": "Antigravity",
        "cursor": "Cursor",
        "hermes": "Hermes",
        "codex": "Codex",
        "windsurf": "Windsurf",
        "ollama": "local AI",
    }.get(key, "any agent")
    return (
        f"{KVHAWK_FENCE_START}\n"
        f"{_compact_rules_body().replace('## KVHawk (local code retrieval)', f'## KVHawk (local code retrieval, {label})', 1)}\n"
        f"{KVHAWK_FENCE_END}\n"
    )


def render_local_system_prompt() -> str:
    """Return a <350-token system prompt for local models (Ollama SYSTEM, LM Studio, llama.cpp, Open WebUI)."""
    return (
        "You are a coding assistant with a small context window. Never ask for or paste whole files. "
        "KVHawk, a local code index, gives you the exact AST blocks and facts you need.\n"
        "Workflow:\n"
        "1. To find code, call kvhawk_search(query, top_k=4) or kvhawk_brief(task, max_tokens=500). "
        "Without tool calling, run in a shell: kvhawk brief \"<task>\" --max-tokens 500.\n"
        "2. For callers/callees call kvhawk_graph(symbol); for a precise span call "
        "kvhawk_read(rel_path, line_start, line_end).\n"
        "3. Answer only from returned blocks and cite path:line. If nothing matches, say so; do not guess.\n"
        "4. After changing code run kvhawk_impact then kvhawk_select_tests (CLI: kvhawk impact, kvhawk test) "
        "and report which tests to run.\n"
        "5. Save durable facts with kvhawk_remember(fact, key); recall them with kvhawk_recall(query).\n"
        "6. To pass work to another agent use kvhawk_handoff, then kvhawk_pickup.\n"
        "7. After context compaction/summary, never guess commands, paths, errors, or numbers—call kvhawk_locate / kvhawk_read_many first.\n"
        "Keep every retrieval small: top_k 4, max_tokens 500. Re-search rather than re-reading."
    )


_SIZE_PLANS: dict[str, tuple[str, str]] = {
    "small": (
        "kvhawk model pull bge-small",
        "small = bge-small INT8 (33.1 MiB / ~33 MB, 0 GPU, <15ms search — fast laptop & cloud CLI companion).",
    ),
    "big": (
        "kvhawk model pull bge-small && kvhawk model pull Xenova/ms-marco-MiniLM-L-6-v2",
        "big = bge-small INT8 (33.1 MiB) + ms-marco-MiniLM-L-6 INT8 reranker (22.8 MiB) = ~56 MB total + local gateway hook (deep monorepos & local AI stacks).",
    ),
    "offline": (
        "# offline: no model download; KVHawk runs lexical BM25 + AST graph with zero model weights\n"
        "   # (step 3 below already passes `--mode lexical`)",
        "offline = air-gapped / no network: 0 MB download, lexical + AST symbol graph only.",
    ),
}


def render_agent_setup_prompt(
    *,
    size: str = "small",
    project_dir: str = ".",
    clients: Sequence[str] | None = None,
) -> str:
    """Return a ready-to-paste prompt that makes any agent configure KVHawk end-to-end."""
    size_key = str(size or "small").strip().lower()
    if size_key not in _SIZE_PLANS:
        raise ValueError(f"size must be one of {sorted(_SIZE_PLANS)}; got {size!r}.")
    model_cmd, model_note = _SIZE_PLANS[size_key]
    norm = _normalize_clients(clients)
    client_flags = " ".join(f"--client {c}" for c in (norm or []) if c in ("claude", "cursor", "antigravity"))
    skills_flags = f" --client {' --client '.join(norm)}" if norm else ""
    mode = "lexical" if size_key == "offline" else "hybrid_cpu"
    target = norm and ", ".join(norm) or "every client you can detect"
    proj = str(project_dir or ".")
    init_cmd = f'kvhawk init "{proj}" --project-dir "{proj}" --mode {mode}'
    if client_flags:
        init_cmd += f" {client_flags}"
    init_cmd += " --write"
    return (
        "You are setting up KVHawk (local AST/symbol-graph code retrieval) for this machine and project.\n"
        f"Project: {proj}    Model size: {size_key} ({model_note})    Target agents: {target}\n"
        "Do the steps in order, run each command, and stop and report the exact error if a step fails. "
        "Never print or read secret/API-key files.\n\n"
        "1. Install / first run:  `pip install -U kvhawk` (skip if `kvhawk --version` works), "
        "then `kvhawk --skipcutscene` to skip the intro and print the quickstart.\n"
        f"2. Model preset ({size_key}):\n   {model_cmd}\n"
        f"3. Register the MCP server (writes project MCP config; merges, never clobbers existing servers):\n"
        f"   {init_cmd}\n"
        "4. Install the agent skill + rules so agents use KVHawk automatically:\n"
        f"   kvhawk install-skills \"{proj}\" --scope both{skills_flags}\n"
        "5. Verify:\n"
        "   kvhawk doctor\n"
        "   kvhawk brief \"summarize the main entry points of this repo\" --max-tokens 400\n"
        "6. Restart this agent / reload MCP servers so `kvhawk_*` tools appear. Confirm `kvhawk_status` answers.\n\n"
        "From now on: use kvhawk_search / kvhawk_brief / kvhawk_graph / kvhawk_read before grep or whole-file reads; "
        "run kvhawk_impact + kvhawk_select_tests (or kvhawk_preflight) before finishing refactors; "
        "use kvhawk_remember / kvhawk_recall for repo invariants and kvhawk_handoff / kvhawk_pickup when switching agents.\n"
        "For a local model with no tool calling, add this to its system prompt instead (Ollama `SYSTEM`, LM Studio, "
        "llama.cpp `--system-prompt`, Open WebUI):\n\n" + render_local_system_prompt() + "\n"
    )


# ---------------------------------------------------------------------------
# Filesystem writers
# ---------------------------------------------------------------------------
def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
        try:
            os.chmod(tmp, path.stat().st_mode & 0o777 if path.exists() else 0o644)
        except OSError:
            pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_text_exact(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def _ensure_fenced(block: str) -> str:
    body = block.strip("\n")
    if KVHAWK_FENCE_START in body and KVHAWK_FENCE_END in body:
        s = body.index(KVHAWK_FENCE_START)
        e = body.index(KVHAWK_FENCE_END, s) + len(KVHAWK_FENCE_END)
        return body[s:e]
    return f"{KVHAWK_FENCE_START}\n{body}\n{KVHAWK_FENCE_END}"


def upsert_fenced_block(path: Path, block: str, *, write: bool = True) -> dict[str, Any]:
    """Insert or replace ONLY the kvhawk fenced section of ``path``; all other bytes are preserved verbatim."""
    p = Path(path)
    fenced = _ensure_fenced(block)
    existed = p.is_file()
    original = _read_text_exact(p) if existed else ""

    s = original.find(KVHAWK_FENCE_START)
    e = original.find(KVHAWK_FENCE_END, s + len(KVHAWK_FENCE_START)) if s != -1 else -1
    if s != -1 and e != -1:
        end_idx = e + len(KVHAWK_FENCE_END)
        new_text = original[:s] + fenced + original[end_idx:]
        action = "unchanged" if new_text == original else "updated"
    elif not original.strip():
        new_text = fenced + "\n"
        action = "created" if not existed else "updated"
    else:
        sep = "" if original.endswith("\n\n") else ("\n" if original.endswith("\n") else "\n\n")
        new_text = original + sep + fenced + "\n"
        action = "appended"

    changed = new_text != original or not existed
    if write and changed:
        _atomic_write_text(p, new_text)
    return {
        "path": str(p),
        "action": action,
        "changed": bool(changed),
        "written": bool(write and changed),
        "existed": existed,
    }


def _write_owned_file(path: Path, text: str, write: bool) -> dict[str, Any]:
    existed = path.is_file()
    same = existed and _read_text_exact(path).replace("\r\n", "\n") == text.replace("\r\n", "\n")
    if write and not same:
        _atomic_write_text(path, text)
    return {
        "path": str(path),
        "action": "unchanged" if same else ("updated" if existed else "created"),
        "changed": not same,
        "written": bool(write and not same),
        "existed": existed,
    }


_ACTION_PREVIEW = {
    "created": "create",
    "updated": "update",
    "appended": "update",
    "unchanged": "unchanged",
}


def install_agent_kits(
    project_dir: str | Path = ".",
    *,
    clients: Sequence[str] | None = None,
    scope: str = "project",
    include_repo_rules: bool = True,
    write: bool = True,
    dry_run: bool = False,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Install (or preview with ``dry_run=True`` / ``write=False``) the KVHawk skill, Cursor rule and fenced repo-rules blocks."""
    scope_key = str(scope or "project").strip().lower()
    if scope_key not in ("project", "user", "both"):
        raise ValueError("scope must be one of 'project', 'user', 'both'.")
    selected = _normalize_clients(clients)
    project = Path(project_dir).expanduser()
    home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    do_write = bool(write) and not bool(dry_run)

    written: list[str] = []
    skipped: list[dict[str, str]] = []
    actions: list[dict[str, Any]] = []

    def _record(res: dict[str, Any]) -> None:
        act = _ACTION_PREVIEW.get(str(res.get("action") or ""), str(res.get("action") or "unchanged"))
        actions.append({
            "path": res["path"],
            "action": act,
            "written": bool(res.get("written")),
        })
        if res["changed"]:
            written.append(res["path"])
        else:
            skipped.append({"path": res["path"], "reason": "unchanged"})

    if scope_key in ("project", "both"):
        _record(_write_owned_file(project / ".agents" / "skills" / "kvhawk" / "SKILL.md", render_skill_md(), do_write))
        if selected is None or "cursor" in selected:
            _record(_write_owned_file(project / ".cursor" / "rules" / "kvhawk.mdc", render_cursor_mdc(), do_write))
        else:
            skipped.append({"path": str(project / ".cursor" / "rules" / "kvhawk.mdc"), "reason": "cursor_not_selected"})
        if include_repo_rules:
            _record(upsert_fenced_block(project / "AGENTS.md", render_repo_rules_block("generic"), write=do_write))
            for cid, fname in _CLIENT_RULE_FILES.items():
                fp = project / fname
                if (selected is not None and cid in selected) or fp.exists():
                    _record(upsert_fenced_block(fp, render_repo_rules_block(cid), write=do_write))
                else:
                    skipped.append({"path": str(fp), "reason": f"{cid}_not_selected_and_absent"})
        else:
            skipped.append({"path": str(project / "AGENTS.md"), "reason": "repo_rules_disabled"})

    if scope_key in ("user", "both"):
        if selected is not None:
            targets = [c for c in selected if c in _USER_SKILL_ROOTS]
            for c in selected:
                if c not in _USER_SKILL_ROOTS:
                    skipped.append({"path": f"<{c}>", "reason": "client_has_no_user_skill_dir"})
        else:
            detected = {d["id"] for d in detect_installed_clients(home) if d["detected"]}
            targets = [c for c in _USER_SKILL_ROOTS if c in detected]
            if not targets:
                skipped.append({"path": str(home), "reason": "no_skill_capable_clients_detected"})
        skill_text = render_skill_md()
        for c in targets:
            _record(_write_owned_file(home / _USER_SKILL_ROOTS[c] / "kvhawk" / "SKILL.md", skill_text, do_write))

    if selected is not None:
        out_clients = list(selected)
    else:
        out_clients = [d["id"] for d in detect_installed_clients(home) if d["detected"]]

    return {
        "scope": scope_key,
        "clients": out_clients,
        "written": written,
        "skipped": skipped,
        "actions": actions,
        "dry_run": not do_write,
    }


__all__ = [
    "KVHAWK_FENCE_START",
    "KVHAWK_FENCE_END",
    "MCP_INSTRUCTIONS",
    "detect_installed_clients",
    "render_skill_md",
    "render_cursor_mdc",
    "render_repo_rules_block",
    "render_local_system_prompt",
    "render_agent_setup_prompt",
    "upsert_fenced_block",
    "install_agent_kits",
]
