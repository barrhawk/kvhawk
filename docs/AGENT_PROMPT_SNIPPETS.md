# Drop-In Agent Rules (`CLAUDE.md`, `.cursorrules`, `AGENTS.md`)

Coding agents default to recursive `grep`/`ripgrep` out of habit unless explicitly instructed once. Paste the appropriate snippet below into your project root so your agent uses KVHawk's virtual-memory & AST graph tools first.

---

## 1. Claude Code (`CLAUDE.md`)

```markdown
## Code Navigation & Context Retrieval (KVHawk MCP)
- When KVHawk MCP tools are connected, call `kvhawk_search`, `kvhawk_graph`, `kvhawk_impact`, and `kvhawk_read` BEFORE falling back to broad `grep`/`find` sweeps.
- Keep `kvhawk_graph` calls slim (`include_text: false` default) to map callers/callees/imports under 10 KB, then use `kvhawk_read` on exact line spans before editing.
- For uncommitted changes or refactors, run `kvhawk_impact` to identify transitive callers and affected tests first, and use `kvhawk_status` if results seem out of sync with a recent branch switch.
```

---

## 2. Cursor (`.cursorrules` or `.cursor/rules/kvhawk.mdc`)

```markdown
---
description: Use KVHawk virtual memory and AST graph MCP tools first for repo search, caller/callee tracing, and diff impact analysis.
alwaysApply: true
---

# KVHawk MCP Workflow
1. For symbol, architecture, or error lookups across the repository (or mounted `.kvimage` cartridges), start with `kvhawk_search` (`strategy: "locate"` or `"auto"`).
2. To trace dependencies, `#include`/import chains, or callers/callees across files, use `kvhawk_graph` with `include_text: false` first, then `kvhawk_read` for verbatim source lines.
3. Before modifying shared interfaces or opening a PR, run `kvhawk_impact` on changed files to surface affected callers and tests.
4. Only fall back to shell grep for literal regex patterns after `kvhawk_search` / `kvhawk_graph`.
```

---

## 3. Codex CLI / Antigravity / Windsurf / Cline (`AGENTS.md`)

```markdown
## Repository Virtual Memory & AST Graph (`kvhawk`)
- Prefer KVHawk MCP (`kvhawk_search` -> `kvhawk_graph` -> `kvhawk_read` -> `kvhawk_impact`) over brute-force text grepping for unfamiliar modules, cross-file tracing, or impact analysis.
- Pass `namespace` / `namespaces` when multiple cartridges are mounted, and cap large lookups with `max_tokens` on `kvhawk_search`.
- Check `kvhawk_status` if you suspect a branch switch or `.kvlayer` watcher issue.
```

---

## 4. Quick Tester Onboarding Note (Slack / Signal / Email)

> Hey — test out **KVHawk** (`Apache-2.0`, Zero-PyTorch virtual-memory & Tree-sitter AST graph engine — runs natively offline on macOS/Linux/Windows + plugs cleanly into Claude Code / Cursor / Antigravity / Codex over MCP).
>
> **3-step test (~60s):**
> 1. Check `docs/MACOS_QUICKSTART.md` (`Python 3.11–3.13`, `uv pip install -e ".[dev]"`, `kvhawk doctor`, `kvhawk model pull bge-small`).
> 2. Build a `.kvimage` on a real repo (`kvhawk build /path/to/repo -t test:v1 --dense-model bge-small`) and test `kvhawk search` / `kvhawk graph` / `kvhawk impact`.
> 3. Run `kvhawk init ... --resolve-python --write` (`docs/AI_INTEROP_GUIDE.md`) and paste the 4-line nudge from `docs/AGENT_PROMPT_SNIPPETS.md` into `CLAUDE.md` or `.cursorrules` so your agent calls KVHawk first instead of grepping out of habit.
