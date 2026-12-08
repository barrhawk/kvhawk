# Agent Rules & Prompts (`v2.6.0`)

Coding agents default to recursive `grep` out of habit unless told once. In `v2.6.0` you usually don't have to paste anything.

## Zero-effort (recommended)

```bash
kvhawk install-skills        # writes the KVHawk skill/rules for detected clients (Claude, Cursor, Antigravity, Hermes, Codex...)
kvhawk prompt --local        # <350-token system prompt for Ollama / LM Studio / llama.cpp
kvhawk prompt --agent        # setup prompt to paste into your AI agent (default)
```

Over MCP it is automatic: `kvhawk run` serves `initialize.instructions` (the workflow rules) and `prompts/list` (brief, impact, handoff, pickup, onboard). See [MCP_TOOLS_REFERENCE.md](MCP_TOOLS_REFERENCE.md) and [CLI_REFERENCE.md](CLI_REFERENCE.md).

## Manual copy-paste snippets

These mirror `src/kvhawk/agent_kits/__init__.py`. Use them only if you don't run `install-skills`.

### Claude Code (`CLAUDE.md`) / Antigravity (`GEMINI.md`) / Codex, Windsurf, Cline (`AGENTS.md`)

```markdown
## KVHawk (local code retrieval)

- Locate code with `kvhawk_search` / `kvhawk_brief` / `kvhawk_graph`, then read exact spans with `kvhawk_read`. Do NOT start with `grep`/`find` or whole-file reads.
- Before finishing a refactor run `kvhawk_impact` + `kvhawk_select_tests` (or `kvhawk_preflight`) and run the selected tests first.
- Persist repo invariants with `kvhawk_remember`; check `kvhawk_recall` at session start.
- Switching agents or sessions: `kvhawk_handoff` then `kvhawk_pickup`.
- No MCP? Use the CLI: `kvhawk brief "<task>"`, `kvhawk impact`, `kvhawk test`, `kvhawk handoff`.
- Keep budgets small (`top_k` 4-8, `max_tokens` 400-800) and cite `path:line`.
```

### Cursor (`.cursor/rules/kvhawk.mdc`)

```markdown
---
description: Use KVHawk MCP tools first for repo search, caller/callee tracing, impact and test selection.
alwaysApply: true
---
## KVHawk (local code retrieval)

- Locate code with `kvhawk_search` / `kvhawk_brief` / `kvhawk_graph`, then `kvhawk_read` exact spans. No grep/find first.
- Before finishing a refactor run `kvhawk_impact` + `kvhawk_select_tests` (or `kvhawk_preflight`).
- Persist invariants with `kvhawk_remember`; `kvhawk_recall` at session start.
- Switching agents: `kvhawk_handoff` then `kvhawk_pickup`.
```

### Local AI: Ollama / LM Studio / llama.cpp

Generate it with `kvhawk prompt --local`, or paste:

```text
You are a coding assistant with a small context window. Never ask for or paste whole files. KVHawk, a local code index, gives you the exact AST blocks and facts you need.
Workflow:
1. To find code, call kvhawk_search(query, top_k=4) or kvhawk_brief(task, max_tokens=500). Without tool calling, run in a shell: kvhawk brief "<task>" --max-tokens 500.
2. For callers/callees call kvhawk_graph(symbol); for a precise span call kvhawk_read(rel_path, line_start, line_end).
3. Answer only from returned blocks and cite path:line. If nothing matches, say so; do not guess.
4. After changing code run kvhawk_impact then kvhawk_select_tests (CLI: kvhawk impact, kvhawk test) and report which tests to run.
5. Save durable facts with kvhawk_remember(fact, key); recall them with kvhawk_recall(query).
6. To pass work to another agent use kvhawk_handoff, then kvhawk_pickup.
Keep every retrieval small: top_k 4, max_tokens 500. Re-search rather than re-reading.
```

Ollama: put it in a `Modelfile` as `SYSTEM """..."""`.

---

## Quick Tester Onboarding Note (Slack / Signal / Email)

> Hey — test out **KVHawk** (`Apache-2.0`, Zero-PyTorch virtual-memory & Tree-sitter AST graph engine — runs natively offline on macOS/Linux/Windows + plugs cleanly into Claude Code / Cursor / Antigravity / Codex over MCP).
>
> **3-step test (~60s):**
> 1. Check `docs/MACOS_QUICKSTART.md` (`Python 3.11–3.13`, `uv pip install -e ".[dev]"`, `kvhawk doctor`, `kvhawk model pull bge-small`).
> 2. Build a `.kvimage` on a real repo (`kvhawk build /path/to/repo -t test:v1 --dense-model bge-small`) and test `kvhawk search` / `kvhawk graph` / `kvhawk impact`.
> 3. Run `kvhawk init ... --resolve-python --write` (`docs/AI_INTEROP_GUIDE.md`) and paste the 4-line nudge from `docs/AGENT_PROMPT_SNIPPETS.md` into `CLAUDE.md` or `.cursorrules` so your agent calls KVHawk first instead of grepping out of habit.
