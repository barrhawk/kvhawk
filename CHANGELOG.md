# Changelog

All notable verified releases of **KVHawk** are documented in this file. Every benchmark metric below corresponds directly to checked-in JSON/Markdown reports under [`results/`](results/).

---

## [2.9.1] - 2026-12-24

**Kernel-Scale AST (5.49×), Exact-Anchor Fastpath (29×), Relevance-Ranked C Headers & Compact Locate** — Zero-PyTorch performance and retrieval upgrade tuned on the 486M-token Linux 7.4 kernel while preserving conceptual and Lean 4 tactic accuracy.

- **`5.49×` Faster C/Non-OOP AST Reference & Inheritance Extraction (`ast_chunker.py`):** Skips class-inheritance walks on non-OOP languages (C, Rust, Go, Lean) and replaces repeated per-chunk subtree traversals with a single-pass `QueryCursor`/`bisect` span index (`_AstFileSpanIndex`) with automatic `tree-sitter 0.23/0.24` fallback (`2.00×` end-to-end wall speedup and `3.53×` fewer calls on large C trees).
- **`29×` Faster Exact-Anchor `/locate` Fastpath (`colbert_reranker.py`, `lean_colbert_reranker.py`, `workspace.py`):** Skips redundant ColBERT chunk encoding when rare `ALL_CAPS_MACRO` / `multi_underscore_ident` anchors already match Stage-1 top-3 (`2,012 ms → 68.9 ms` on the 486M-token Linux 7.4 kernel), while keeping warm ColBERT MaxSim (`~10 ms`) and full ColBERT reranking on conceptual/blind and Lean 4 tactic queries.
- **Relevance-Ranked 1-Hop C/C++ `#include` Header Discovery (`workspace.py`):** `expand_graph=True` parses `#include` edges and ranks domain headers (`swapops.h`, `blk_types.h`, etc.) above generic boilerplate with path-traversal and Windows-path safety.
- **Compact-First `kvhawk_locate` & `kvhawk search --compact` (`mcp_server.py`, `server.py`, `cli.py`, `workspace.py`):** Defaults `kvhawk_locate` to compact payloads (`4.0×` smaller search payloads, opt-out via `compact=False`) and adds `--compact` to `kvhawk search`.

## [2.9.0] - 2026-12-23

**CPU-Native Retrieval Trio + Stratum / Contexture / CtrlB-Recall** — Native zero-PyTorch ColBERT & Lean 4 retrieval trio ([`hawktalktech/cpu-native-retrieval`](https://huggingface.co/collections/hawktalktech/cpu-native-retrieval-6b25759d78c9aad0a97a063a)), git co-change graph edges, deterministic proxy tool-supersession pruning, and offline cache / security hardening.

- **CPU-Native Retrieval Trio (`hawktalktech/cpu-native-retrieval`):**
  - **[`hawk-colbert-code-lite-v4`](https://huggingface.co/hawktalktech/hawk-colbert-code-lite-v4) (`--reranker hawk-colbert-code`, `colbert_reranker.py`):** `43.6 MiB` FP16 ONNX late-interaction code reranker with 4-view (`[SIG]`/`[DOC]`/`[IMP]`/`[BODY]`) chunk representations, `1 KB/chunk` lazy LRU `.npz` cache, and Platt-calibrated adaptive fusion: **`80.0%` R@1 / `0.8524` MRR@10** at **`9.80 ms`** CPU rerank (`+24.0 pp` vs BM25, `+8.0 pp` & `64.5×` faster vs `ms-marco-MiniLM-L-6-v2`).
  - **[`hawk-embed-lean4-32m-v2`](https://huggingface.co/hawktalktech/hawk-embed-lean4-32m-v2) (`--dense-model lean` / `lean-v2`, `onnx_embedder.py`):** `512`-token Lean 4 / Mathlib4 embedder with `0% [UNK]`, Matryoshka `--dense-dim 384|256|128` support, and `lean-v1` fallback: **`90.0%` R@1 / `97.5%` R@10 / `0.9292` MRR@10**, **`1.94×`** faster indexing vs `v1`, **`+71%`** on LeanExplore & **`+121%`** on MathlibQR.
  - **[`hawk-colbert-lean4-32m-v2`](https://huggingface.co/hawktalktech/hawk-colbert-lean4-32m-v2) (`--reranker hawk-colbert-lean`, `lean_colbert_reranker.py`):** Token-level weighted ColBERT reranker for Lean 4 / Mathlib4 with lossless SQ8 (`1.97×` smaller) token cache and `z50` fusion: **`92.5%` R@1 / `97.5%` R@5 / `0.9458` MRR@10**, ranking **`#1` overall** on LeanExplore (`0.7138`) & MathlibQR (`0.3340`).
- **Context Engine & Proxy (`cochange_graph.py`, `context_pruner.py`, `agent_kits/`):**
  - **Git Co-Change Graph Edges (`Stratum`):** Temporal git co-change edges (`relation="co_change"`) wired into 1-hop AST symbol stubs with `.kvhawkignore`, `.env`, lockfile, and git-worktree safety guards.
  - **Tool-Supersession Context Pruner (`Contexture`):** Deterministic tool-output supersession pruner in `kvhawk proxy` emitting `X-KVHawk-Superseded-Pruned` telemetry headers.
  - **Post-Compaction Recall Rule (`CtrlB-Recall`):** Standing post-compaction memory recall instructions (`kvhawk_recall`) wired into MCP `initialize` and local agent system prompts.
- **CLI, Offline Cache, Security & CI Hardening:**
  - Wired `--dense-dim` across `cli`, `mcp`, `server`, `local_daemon`, and `images`; added `kvhawk model pull` support for all embedder and reranker presets; forwarded `search --use-daemon --reranker`; unified offline model cache (`KVHAWK_MODEL_CACHE` / `KVHAWK_ONNX_CACHE`); hardened read-only `.kvhawk/` & `NaN`/`Inf` numeric safety, outbound `secret_scrubber` edge cases, and Linux/macOS/Windows CI stability.

## [2.8.1] - 2026-12-22

**DrinkingLean** — Native Lean 4 / Mathlib4 MCP support + custom 32M zero-torch CPU ONNX embedder (`hawktalktech/hawk-embed-lean4-32m`).

- **Native Lean 4 / Mathlib4 MCP Engine (`lean_parser.py`):** Zero-dependency Lean 4 parser (`theorem`, `lemma`, `def`, `abbrev`, `structure`, `class`, `instance`, `inductive`, `axiom`, `opaque`, `import`, `open`, `namespace ... end`, `section ... end`) wired across `ast_chunker`, `ast_skeleton` (collapsing `:= by` / `:=` / `where` proof bodies to signatures with `L<n>:` + `collapsed_symbols`), `symbol_graph` (dotted `import` + 1-hop theorem stubs), and `symbol_edit` (`kvhawk_read_many(symbol="Ns.my_thm")`, `kvhawk_find_references`, `kvhawk_edit_symbol`).
- **Live `"lean"` ONNX Embedder Preset (`hawktalktech/hawk-embed-lean4-32m`):** Registered `"lean"` / `"lean4"` / `"mathlib"` / `"hawk-lean"` (`onnx/model_dense_fp16.onnx`, `384d` / `256d` MRL, `0.000% [UNK]` on Lean 4 Unicode), dedicated `"lean4"` RRF routing profile (`w_lex=1.40, w_den=1.00, rrf_k=10.0`), `kvhawk init --dense-model`, and `KVHAWK_DENSE_MODEL`. Live CPU benchmark on 100 LeanDojo `novel_premises` queries: `60.0% R@1`, `88.0% R@5`, `91.0% R@10`, `0.7124 MRR@10`, `56.1 ms` p50, `0.00% [UNK]`.
- **Universal Offline HF Cache, Windows CRLF Secret Scrubbing & Cross-Platform CI Fixes:** Fixed `has_local_onnx_model()` so Hugging Face `org/repo` IDs resolve cleanly from local HF cache under `HF_HUB_OFFLINE=1` + `mode="auto"`, populated `emb.domain` & `emb.quant_dtype`, fixed Windows `\r\n` CRLF regex handling in `secret_scrubber.py`, and updated `DAILY_TOOL_NAMES` / `TOOLS_SPEC` test counts (`30 -> 32`).

## [2.8.0] - 2026-12-17

- **Surgical Symbol Editing & Cross-File References (`kvhawk_edit_symbol`, `kvhawk_find_references`):** AST-backed atomic replace/insert/delete with `ast.parse` rollback guard + cross-file reference lookup (`POST /v1/edit_symbol`, `POST /v1/find_references`).
- **Outbound Secret Scrubbing & `kvhawk pack [--copy]`:** Automatic redaction of AWS, GitHub, OpenAI/Anthropic, Slack, Stripe, PEM, JWT, and `.env` secrets on outbound `read_many` and `proxy` (`X-KVHawk-Secrets-Redacted`), plus 1-command token-budgeted repo packing (`kvhawk pack --copy`).
- **Silent Git Hooks & Zero-Install `uvx` 1-Liner:** Non-destructive marker-wrapped `post-commit` / `post-checkout` auto-warm hooks (`kvhawk init --git-hooks`) and verified `claude mcp add kvhawk -- uvx kvhawk mcp`.
- **2.92× Faster Cold Boot & Agent-DX Upgrades:** Vectorized `NumpyTokenTLB._build()` (`3.25×` faster), automatic `>256 KB` non-code blob skipping, offline-safe `mode="auto"` fallback, fixed `include_graph_stubs=True` with `path:line_start`, Markdown/YAML/TOML skeletons, `L<n>:` line numbers + `collapsed_symbols`, and direct `kvhawk_read_many(symbol="ClassName.method")`.
- **ONNX Reranker Caching, Platt Calibration & `tokenizers>=1.0.0` Compatibility:** Cached `Step1OnnxReranker` sessions on `KVHawkWorkspace`, `platt_T`/`platt_b` calibration + `rank_rrf` fusion, dual-compat `_load_hf_tokenizer()` for `tokenizers>=1.0.0`, `proxy_server.py` metrics race fix, and `.github/workflows/release.yml` Trusted Publishing workflow.

## [2.7.8] - 2026-12-16

- **Gemma-4 Native Tool-Call GBNF Compiler & Argument Healer (`kvhawk gbnf`):** Zero-torch schema-to-GBNF compiler (`compile_gemma4_tools_to_gbnf`, `Gemma4ToolPrefixAcceptor`), parser, and Levenshtein `<= 2` key/enum argument healer (`kvhawk gbnf compile` / `kvhawk gbnf heal`, `src/kvhawk/gemma4_gbnf.py`).
- **Cryptographic Sticky-Taint Provenance Guard (`taint_guard.py`):** AES-256-GCM AAD `taint_bit` binding (`seal_tainted_block` / `open_tainted_block`) rejecting taint-laundering & bit flips (`InvalidTag`), plus sticky merge invariant (`tainted |= any(src.tainted)`) wired through `kv_lsm_compactor.py`.
- **7-Day Compaction Soak & CoW Slab-Isolation Gate (`kvhawk bench --soak`):** Defensive `dict(...)` shallow-copy isolation across `CoWKVTree` fork/commit/rollback/evict/compact plus a fast deterministic 7-day soak (`2,016` ticks, `40` CoW rollbacks, `0` slab leaks, `100%` taint preserved; `src/kvhawk/soak_bench.py`).
- **HTTP Concurrency Race Fix (`server.py`):** Released `concurrency_sem` immediately before `end_headers()` to eliminate sequential-client `503` races under `max_concurrent_requests=1`.
- **Refreshed `README.md` & Hardened `.gitignore`:** Added PyPI downloads badge, refreshed 3-Persona hero/workflows for `v2.7.8`, and expanded `.gitignore` for secrets, model weights, local DBs, logs, and agent dirs.

## [2.7.7] - 2026-12-15

- **1-Hop AST Symbol & Call-Graph Stubs:** Added `LightweightSymbolGraph` and `SymbolGraphIndex.pack_1hop_stubs(...)` wired into `kvhawk_locate` and `kvhawk_read_many` (`include_graph_stubs=True`) to pack zero-body signature stubs of imported types, callees, and callers in a single round trip.
- **3-Tier Token-Budgeted AST Skeletonizer:** `kvhawk_read_many` now supports `detail="full" | "focused" | "skeleton"` and `max_tokens` (Tier 0 full body, Tier 1 collapsed signatures/docstrings, Tier 2 1-line outline) with exact token-savings telemetry (`src/kvhawk/ast_skeleton.py`).
- **3-Lane Query Router & Git-Diff Recency Prior:** Sub-2 ms `lane1_exact` stacktrace/symbol fast path alongside code and docs lanes, plus zero-subprocess index-warmed `git_recency_boost` scoring.
- **Session-Aware Merkle Delta/Dedup Cursor & Local Miss-Logging:** Per-session `[UNCHANGED]` and unified-diff delta responses in `kvhawk_read_many` and `POST /v1/read_many` (`src/kvhawk/session_delta.py`), plus local `.kvhawk/retrieval_misses.jsonl` weight calibration.
- **Zero-Torch ONNX Cross-Encoder Reranker & `kvhawk bench --git-eval`:** Plug-and-play `onnx_reranker.py` (`minilm`, `bge-base`, `hawk-code`, or local `.onnx` path with `lane1_exact` bypass) plus real git-commit localization benchmarking (`Recall@1/3/5`, `MRR`, `p50`/`p95` ms, and `--export-hard-negatives`).
- **Cross-Platform CI Stability:** Hardened three timing-sensitive CPU tests against GitHub-runner CPU jitter (`test_v211_mvcc_ipc_cpu.py`, `test_v076_hardening_cpu.py`, `test_v205_intra_agentic_env_cpu.py`).

## [2.7.6] - 2026-12-14

- **Cross-Platform CI & Windows/macOS Polish:** ASCII sparkline fallback on non-UTF-8 (`cp1252`) terminals, rebalanced code/docs retrieval routing (Recall@5 `1.00`, MRR `0.80`), and short macOS-safe UDS socket test paths.
- **`kvhawk up --auto` One-Command Onboarding:** Auto-detects installed coding agents (Claude Code, OpenCode, Codex, Cursor), wires MCP idempotently, warms the repo index, and starts the gateway.
- **`kvhawk statusline` Live Token-Receipt Widget:** Compact 1-line savings ticker for Claude Code, tmux, Starship, plain text, and JSON (`--since 24h|7d`).
- **Smart `.kvhawkignore` & Monorepo Scopes (`kvhawk scope add|rm|list`):** Auto-skips lockfiles, `*_pb2.py`, and minified/dist artifacts while pinning hot subdirs in `.kvhawk/scopes.json` (`1.35x` retrieval boost).
- **`kvhawk proxy` Transparent Local-LLM Proxy (`--upstream`, `--port 8421`, `--max-ctx 8192`):** Zero-dependency OpenAI/Ollama/`llama-server` proxy with `--max-ctx` middle-compaction guardrails, `X-KVHawk-Tokens-Saved` headers, and live `kvhawk top` SSE telemetry.
- **`kvhawk bench --vs-raw`:** Side-by-side local proof benchmark comparing raw full-file stuffing vs. KVHawk-paged context (tokens cut, estimated TTFT speedup, Recall@5).

## [2.7.5] - 2026-12-13

- **Green Cross-Platform CI:** Fixed `eval_live_repo_drift_l4.py` truncation ceiling for `GitLayerManager`, isolated xdist `sys.modules` checks in `test_mcp_and_server_cpu.py`, and hardened `GitLayerManager.sync_git_state()` against concurrent `.git/index.lock` races.
- **MoE-Lite Retrieval Routing & `kvhawk bench --retrieval`:** Added domain-aware code vs. docs routing (`classify_retrieval_domain`, `route_retrieval_experts`) wired into `workspace.locate()` with graceful lexical+AST fallback, plus a fast self-contained `kvhawk bench --retrieval` micro-benchmark (`Recall@5`, `MRR`, `p50 ms`, `--markdown`, `--json`).
- **`kvhawk top` Multi-Agent Tab Switcher & 7-Day Savings Sparkline:** Press `Tab` in `kvhawk top` to cycle live MCP client filters (`all`, `claude`, `opencode`, `codex`, `cursor`, `llama-server`) with header badge, plus `--since 7d` Unicode sparkline (`▁▂▃▄▅▆▇█`) in `kvhawk stats` and weekly delta sparkline in `kvhawk stats --card`.
- **`kvhawk doctor --fix` One-Command Self-Heal:** Auto-repairs stale dead UDS sockets, missing cache dirs, port `:8420` collisions, and broken MCP client configs (with backups and `--dry-run`/`--json` support).

## [2.7.4] - 2026-12-12

- **Live Daemon Telemetry (`KVFrameRingEmitter`):** Wired `KVFrameRingEmitter` into `kvhawkd` and `kvhawk up`, exposing `/v1/kv/snapshot` and `/v1/kv/stream` (SSE) for real-time KV frame streaming.
- **Code-Native Retrieval:** Added AST breadcrumbs (`KVHAWK_AST_BREADCRUMBS`), the `"code"` ONNX preset (`jinaai/jina-embeddings-v2-base-code`), and domain-aware Reciprocal Rank Fusion (RRF) across code, symbol, and semantic results.
- **Prosumer UX:** Added zero-flag `kvhawk top` auto-attach (with interactive demo menu fallback), `kvhawk stats --card [out.html]` dark-mode savings SVG/HTML card generator, and `kvhawk init --client opencode --client codex`.
- **AOT Repo Token Shortlist:** Added `kvhawk build --shortlist [--shortlist-k 1024]` to emit `shortlist.json` and manifest metadata for ahead-of-time repository token pruning.

## [2.7.3] - 2026-12-11

- **`kvhawk top --attach`:** Zero-config live auto-discovery and tailing of `~/.kvhawk/dogfood.jsonl`, `kvhawkd` (UDS/`:8420`), `Whisker-Live` (`:8792`), `kvhawk up` (`:8742`), `llama-server` (`:8080`/`:8799`), Ollama, vLLM, and `--host`.
- **Live Savings & Taint Header Ticker:** Real-time `Saved: ... | Tainted: ... | Skew: ...` readout across Utility and Max modes (`cp1252`-safe).
- **`D` Frame Delta Overlay:** Live `t-1 -> t` diff view showing `+mounted`, `-evicted`, `+/-Δattn`, `taint` flips, and `Self-Jev` delta.
- **`E` / `--export-card` Dark-Mode Share Card:** Self-contained dark-mode SVG/HTML snapshot card exporter (zero external CDN links) plus an updated `F1`/`?` cheatsheet.

## [2.7.2] - 2026-12-10

- **`kvhawk bench --share`:** Zero-PyTorch GPU/CPU rig benchmark Markdown card linking to the Community Benchmarks Discussion (`#2`).
- **Community & Feedback Hooks (`kvhawk feedback`, `kvhawk demo`, `kvhawk up`):** Added GitHub Discussions links and `.github/ISSUE_TEMPLATE/backend_request.yml` for requesting inference backend support.
- **Self-Hosted Docker Compose (`docker-compose.yml`):** 1-command self-hosted container setup for running `kvhawkd` / `kvhawk up` in front of Ollama, `llama.cpp`, Open WebUI, or vLLM.

## v2.7.1 — 2026-12-09

- **Agentic Log Internalizer (`kvhawk logs`):** Incremental `kvhawk logs ingest|search|status` CLI and MCP `agent-logs` search with secret scrubbing (`src/kvhawk/episode_ingest.py`).
- **MCP Ergonomics:** `git_head_sha` daemon skew warnings, compact `kvhawk_search`, batch `kvhawk_read_many`, and safe global-ledger `kvhawk stats --savings` outside repos.
- **CI Stability:** De-flaked shared-runner wall-clock assertion in `tests/test_v211_mvcc_ipc_cpu.py`.

## `v2.7.0` — `kvhawk top` KV-Space IDE (`--demo3` `KV_GREP` / `IRQ_ACK`), Daily-Driver Showstoppers, Dogfood Calibration & Public Silicon Receipts — 2026-12-09

### Added
- **`kvhawk top` / `kvhawk-top` v0.4.0 AI-Native KV-Space IDE (`src/kvhawk/top/`, `examples/kvhawk_top/`):**
  - Unified zero-PyTorch dual-mode TUI (`utility` + 24-bit TrueColor Braille `max`), `--popthehood` zero-config discovery, CoW speculative preview, conditional latent breakpoints, cartridge explorer, workshop, RSI trends, and a 16-tool AI-Scientist stdio MCP server (`--mcp`).
  - Added native `KV_GREP`, `KV_WAIT`, and `IRQ_ACK` strace opcodes, Zone-1 IRQ status badge, critical-path pause latency (`< 5 ms`) vs background micro-encode latency readout, and **Demo 3** (`--demo3` + `examples/kvhawk_top/demo3_kv_grep_irq_bridge.jsonl`) showcasing `t=32` `<KV_EXEC_ASYNC>` -> `KV_GREP` (`< 1.5 ms`, `20,764×` HeadMem Sonar) -> silent `KV_WAIT` / `25 µs` `CoWKVTree` spec fork -> Zone-1 `3.8 ms` splice + `0.075 ms` `IRQ_ACK` -> `t=33` zero-restart resume.
  - Added `python -m kvhawk` entry point and Windows-safe `termios`/`tty`/`msvcrt` + `cp1252` guards.
- **Daily-Driver Showstoppers, Dogfood Ledger & Integrations (`src/kvhawk/{scope_viz,bench_cli,precommit_check,kv_algebra,dogfood,updater}.py`, `integrations/`):**
  - Added `kvhawk scope` (interactive HTML brain scan), `kvhawk bench`, `kvhawk check`, `kvhawk relay`, `kvhawk algebra`, `kvhawk audit`, `kvhawk ollama wrap`, `kvhawk calibrate` (`GO`/`CONDITIONAL`/`NO-GO` repo calibration), `kvhawk watch`, `kvhawk update`, and `kvhawk feedback`.
  - Added live UDS-MCP dogfood logging (`~/.kvhawk/dogfood.jsonl`) with `flock` rotation, pytest silence guards, ASCII-safe CLI output, and Hermes / Open WebUI integrations.
- **Native Streamable HTTP `/mcp`, `/health` Skew Fields & Accurate Remote Savings (`src/kvhawk/{server,mcp_server,workspace,chief_of_staff}.py`):**
  - Added native Streamable HTTP `/mcp` directly on `kvhawkd` (`POST` single/batch JSON-RPC 2.0, `Mcp-Session-Id` bounded LRU sessions, `202 Accepted` on notifications, SSE support, per-tool `read_token` RBAC, `GET /mcp -> 405`, `DELETE /mcp -> 204`).
  - Added startup-resolved `commit_sha` alongside `version` and `started_at` on `/health` (`/healthz`, `/v1/health`) with remote proxy skew hydration.
  - Added server-side `baseline_tokens_est` (supporting live repos, `.kvlayer`, and diskless `.kvimage` mounts) so remote proxy clients report accurate token savings instead of `0`.
- **Safe Global Ledger `kvhawk stats --savings` (`src/kvhawk/{dogfood,cli_daily}.py`):**
  - Added `is_indexable_repo_dir()` guard so running `kvhawk stats --savings` outside a repository (e.g., in `$HOME`) reads `~/.kvhawk/dogfood.jsonl` directly without indexing `$HOME` or colliding with `KVHAWK_HOME`.
- **Verified Public Silicon Receipt Highlights:**
  - `#17b`: **`82–95×`** fused Triton SRAM `Spoke+RoPE`.
  - `#L1`: **`7.05×`** `DEREF` `<CODEWRITE>` + `K=6` Spec with **`100%`** greedy parity.
  - `#S3`: **`100%`** 12B `.kvcritic` / `.kvcontrast` / `.kvexpert` SealKV 4-bit cartridges.
  - `#M4b`: **`95.8%`** 12B SealKV 4-bit graft.
  - `#K1c`: **`100%`** modular 4-bit hot-swap with **`20,764×`** HeadMem Sonar.
  - `#W2-v2`: **`100%`** whitened `.kvnots` suppression with **`0/200`** false positives.
  - `#W1c-v3`: **`13/13`** open-vocab closed-loop relay with **`0.074 ms`** `IRQ-ACK`.

### Fixed
- **Cross-Platform & CI Stability:** Restored `_UnixMCPClient.close/_req` indentation, fixed CLI token accounting, accepted `cp1252` ASCII box borders in TUI help tests, and de-flaked `ThreeStreamScheduler` turn-overlap on Windows.

---

## `v2.6.0` — Daily Driver Walkthrough (`--skipcutscene`), Step 0 Persona Selector, Agent Skills & Native MCP Instructions — 2026-12-08

### Added
- **Pure-Stdlib Walkthrough (Step 0 Persona + Steps 1–3) & `--skipcutscene` (`src/kvhawk/tui.py`, `src/kvhawk/cli.py`, `src/kvhawk/cli_daily.py`):**
  - Bare `kvhawk` (TTY) and `kvhawk setup` launch a zero-dependency Hermes/Rook-style TUI: **Step 0** 1-keypress persona selector (`[1] Coding Agents (0 GPU)`, `[2] Local LLM Builder`, `[3] KV-Native / Research`, persisted in `~/.kvhawk/config.json` with `'coding_agents'` default); **Step 1** hardware probe + **Small** (`~33 MB` / `33.1 MiB` `bge-small` INT8) / **Big** (`~56 MB` `bge-small` + `ms-marco-MiniLM-L-6` INT8 `22.8 MiB`) / **Offline** (`0 MB`) model choice; **Step 2** primitives & research card + auto-detected Cloud & Local AI wiring or copy-pasteable agent setup prompt; **Step 3** live diagnostics + real AST compile/query token-savings receipt + tailored 3-command cheat sheet per persona.
  - `kvhawk --skipcutscene` (and `--persona {coding_agents,local_llm,kv_research}`) jumps straight to the compact diagnostic & proof card using the persisted persona (zero prompts; also used automatically on non-TTY / agent / pipe calls so AI agents never hang).
  - Fancy non-blocking top-level `kvhawk -h` / `--help` with grouped commands and automatic `NO_COLOR` / non-TTY ANSI stripping.
- **Wheel-Bundled Agent Skills, `--dry-run` Previews & Native MCP System Instructions (`src/kvhawk/agent_kits/__init__.py`, `src/kvhawk/mcp_server.py`, `src/kvhawk/ops.py`):**
  - MCP `initialize` now emits `instructions` and `capabilities.prompts` (`prompts/list` + `prompts/get` for `kvhawk_brief`, `kvhawk_impact`, `kvhawk_handoff`, `kvhawk_pickup`, `kvhawk_onboard`) plus lean `--profile daily` and per-call `_kvhawk_savings` telemetry.
  - Packaged universal `SKILL.md` (Claude Code, Antigravity `agy`, Hermes, Codex, repo `.agents/skills/`), `.cursor/rules/kvhawk.mdc`, idempotent fenced `CLAUDE.md`/`AGENTS.md`/`GEMINI.md` injector, and `<350`-token local-LLM system prompt (`kvhawk prompt --local` / `--agent`, `kvhawk install-skills`).
  - Added `dry_run: bool = False` across `install_agent_kits`, `DailyWorkspace.install_skills`, and `kvhawk install-skills --dry-run`, reporting exact target paths + `create` / `update` / `unchanged` actions with zero disk writes.
  - Expanded `kvhawk init` to support `hermes`, `codex`, `windsurf`, `--profile daily`, `--skills`, and `--auto` client detection.
- **First-Class Daily CLI & 3-Line Python Facade (`src/kvhawk/cli_daily.py`, `src/kvhawk/facade.py`, `src/kvhawk/__init__.py`):**
  - Exposed `kvhawk brief`, `handoff`, `pickup`, `remember`, `recall`, `test`, `prompt`, `install-skills`, `setup`, and `stats --savings`.
  - Added lazy, Zero-PyTorch `kvhawk.open(".")` (`DailyWorkspace`) facade right at the top level.
- **Daily Driver CPU Suite (`tests/test_v260_daily_driver_tui_cpu.py`, `tests/test_v260_edge_cases_cpu.py`):** Pure-CPU tests covering Step 0 persona selection & persistence, tailored 3-command cheat sheets, exact ONNX MB labels, `--skipcutscene`, non-blocking `--help`, `agent_kits` + `--dry-run`, MCP instructions/prompts, daily CLI subcommands, `kvhawk.open()`, nasty filesystem/encoding edge cases, and strict Zero-PyTorch purity.

### Fixed
- **CI Wallclock Scheduling Flake (`tests/test_v120_kvmark_isonomy_cpu.py`):** Hardened `test_isonomy_wallclock_side_channel_elimination` against oversubscribed CI runner pauses without loosening security thresholds (`AUC < 0.65`, `KS p > 0.05`, `MI < 0.15`) and added a deterministic synthetic-clock side-channel invariant test.

---

## `v2.4.7` — First Public PyPI Release (`pip install kvhawk`), `transformers >= 5.23` Gemma-4 Rotary Fix & Parallel Cross-Platform CI — 2026-12-07

### Added
- **Official PyPI Package (`pip install kvhawk`):** Published clean pure-CPU wheel (`Zero-PyTorch`) and minimal source distribution (`MANIFEST.in`) with full PyPI metadata, classifiers, project URLs, and SPDX `Apache-2.0` license metadata.
- **README & DEMO Quickstart:** Promoted 1-command `pip install kvhawk && kvhawk demo` + live PyPI version badge.

### Fixed
- **`transformers >= 5.23` Gemma-4 Rotary Compatibility (`src/kvhawk/gemma4_26b_engine.py`, `tests/test_w4a16_26b_cpu.py`):** Handled removal of the deprecated `device=` kwarg on `Gemma4TextRotaryEmbedding.__init__` across both W4A16 loaders and CPU tests.
- **Windows Minimal-Env & Winsock Portability (`src/kvhawk/native_ingest.py`, `src/kvhawk/onnx_embedder.py`, `tests/test_v074/v075/v076/v084`):** Hardened all remaining `Path.home()` cache lookups and preserved `SYSTEMROOT` for Winsock in `PATH`-stripped subprocess tests.
- **Parallel CI & macOS Flake Guard (`.github/workflows/ci.yml`, `tests/test_v120_kvmark_isonomy_cpu.py`):** Parallelized tests with `pytest-xdist` (`-n 2` on macOS 3-core VMs, `-n auto` on Linux/Windows), split `TRITON_INTERPRET` into a dedicated parallel job (`256/256` green), and cut CI wall-clock by `>2×`.

---

## `v2.4.6` — `tree-sitter-language-pack v2` Fix, Secret-Firewall Redact Hardening, Full Cross-Platform Green CI & `CITATION.cff` — 2026-12-07

### Fixed
- **`tree-sitter-language-pack >= 2.0.0` Compatibility (`src/kvhawk/ast_chunker.py`, `src/kvhawk/ops.py`):** Restored Tree-sitter AST parsing (`tree_sitter.Parser(get_language(lang))` when `get_parser()` is removed in v2.0+) and `kvhawk doctor` language reporting (`manifest_languages()` fallback).
- **Secret Firewall Redact Metadata Scrubbing (`src/kvhawk/workspace.py`):** Hardened `secret_policy="redact"` across all CPU, GPU, and live-patch ingestion paths so redacted inline secrets are also stripped from AST symbol/reference metadata before persisting `symbol_graph.bin`.
- **Cross-Platform Windows & macOS Portability (`src/kvhawk/mmap_store.py`, `src/kvhawk/tlb.py`, `src/kvhawk/range_stripe_transfer.py`, `src/kvhawk/images.py`, `src/kvhawk/local_daemon.py`, `src/kvhawk/cli.py`, `benchmarks/v050/build_omarchy_kvimage.py`, `benchmarks/v083/eval_reasoningpic_faskv.py`):**
  - Released numpy/mmap buffer views before closing file mappings so Windows atomic `os.replace` and `TemporaryDirectory` cleanup never hit `WinError 5` / `WinError 32`.
  - Added lock-protected `lseek` + `O_BINARY` fallbacks when `os.pwrite`/`os.pread` are absent on Windows.
  - Added safe `KVHAWK_HOME` / `tempfile.gettempdir()` fallback when `HOME`/`USERPROFILE` is unset in minimal subprocess environments.
  - Hardened CI across Linux, macOS, and Windows (`fetch-depth: 0`, short POSIX `AF_UNIX` paths, BLAS FP64 tolerance, `.dockerignore` parity, and dynamic version checks).

### Added
- **`CITATION.cff`:** Enables GitHub's native **Cite this repository** sidebar BibTeX entry.
- **`DEMO.md`:** Added the 30-second zero-GPU, zero-dependency Plato's Light SHA-256 skeptic audit block alongside the 60-second CPU `.kvimage` demo.
- **`README.md`:** Added live GitHub Actions CI status badge.

---

## `v2.4.5` — Bidirectional Cross-Family Plato's Light (`E4B ↔ Qwen3-8B` GREEN Both Ways), Qualia Blackwell `Qwen3-8B` `32K` Triton Mount (`18.28×` / `61.43×`), Frozen-Hub Star-Topology (`Qwen3 ↔ Llama-3.1`), One-Command Skeptic Auditor & `Whisker-Live` — 2026-12-07

### Added
- **Simultaneous Bidirectional Cross-Family 3-Bit KV Swap (`Google Gemma-4-E4B ↔ Alibaba Qwen3-8B`, `src/kvhawk/light/hub_lock.py`, `results/v245_stage1/`, `results/platos_light_qualia_blackwell/v243b_fix/`):**
  - Cured `v2.4.0`'s reverse-hop (`Qwen3-8B → E4B`) `0.0%` collapse and `v2.4.3b-fix`'s uncapped `2.0 * coord_rms` residual-scale blowup (`safe_residual_out_scale <= 1.0` + `HubLockConfig` gauge-lock & moment tether).
  - **`v2.4.5 Stage 1` (Hub-Locked single checkpoint, `NVIDIA A100-SXM4-40GB`, `SHA-256: 56452657...`, `1,820` locked `eval-rev5` records):**
    - **`Qwen3-8B → 3-bit .kvlight → Gemma-4-E4B`:** **`64.0%` (`16/25`)** Track A SemCF, **`56.0%` (`14/25`)** counterfactual swaps, **`9/25` verbatim dual-directional flips (`Binom p = 7.52e-18`, `Fisher p = 3.55e-05`)**, **`20.0%` (`4/20`)** MultiTurn, **`15.0%` (`3/20`)** CodeQA, **`OracleCont KL = 1.151`** (`+2.407 nats` vs `wrong_cartridge`, `+8.502 nats` vs `seam_only`).
    - **`Gemma-4-E4B → 3-bit .kvlight → Qwen3-8B` (same checkpoint):** **`56.0%` (`14/25`)** Track A SemCF, **`28.0%` (`7/25`)** counterfactual swaps, **`7/25` dual-directional flips (`Binom p = 2.82e-13`, `Fisher p = 5.10e-05`)**, **`OracleCont KL = 2.104`** (`+3.164 nats` vs `wrong_cartridge`).
  - **Qualia Blackwell `v2.4.3b-fix` (`NVIDIA RTX PRO 6000 Blackwell`, `SHA-256: de794e66...`, `1,820` records):** **`Qwen3-8B → 3-bit → E4B`** hits **`60.0%` (`15/25`)** SemCF, **`52.0%` (`13/25`)** cf-swap, **`8/25` dual flips (`Binom p = 1.59e-15`)**, **`30.0%` (`6/20`, `p = 0.0101`)** CodeQA, **`20.0%`** MultiTurn; `E4B → Qwen3` hits `28.0%` (`7/25`, `p = 0.0048`) before the `v2.4.5` residual-scale cap restored `56.0%`.
- **Real `Qwen3-8B` `32K` Fused Triton 6-Band 3-Bit `.kvlight` Mount Benchmark (`v2.3.5b`, `benchmarks/v235/bench_triton_mount_qwen3_32k.py`, `src/kvhawk/light/triton_mount.py`, `results/platos_light_qualia_blackwell/v235b_triton_mount_qwen3_32k.json`):**
  - Measured on `NVIDIA RTX PRO 6000 Blackwell` against live single-shot `Qwen/Qwen3-8B` BF16 SDPA prefill (`36` GQA layers, `H_kv=8, D=128`) and per-context real `48`-token seam prefill (`15.91–16.27 ms`):
  - **`32,768` tokens:** **`123.736 ms` total TTFT** (`123.429 ms` GPU mount, **`0.424 ms` Triton 3-bit unpack = `6,083.72×` faster than eager**, `0.34%` of TTFT, FP32 parity `1.43e-6`) vs **`2,261.473 ms`** real native prefill -> **`18.28×` end-to-end TTFT speedup (`18.32×` GPU speedup)** (`6.38×` @ 4K, `8.86×` @ 8K, `12.73×` @ 16K).
  - **Wire Compression:** **`61.43×` total (`61.44×` payload)** — **`75.014 MiB`** `.kvlight` 3-bit wire file vs **`4.50 GiB`** native `Qwen3-8B` BF16 KV cache (`2,400 B/tok` vs `147,456 B/tok`).
- **Frozen-Hub 3-Way Star-Topology (`Alibaba Qwen3-8B ↔ Meta Llama-3.1-8B`, `0%` Pairwise Training, `benchmarks/v244/`, `benchmarks/v245/`, `results/platos_light_qualia_blackwell/v244_star/`):**
  - Trained `Llama-3.1-8B` spoke exclusively against the cryptographically frozen `Gemma-4-E4B` PLS hub (`qwen3_loaded_during_training=False`, bit-exact E4B SHA-256 unchanged), then evaluated zero-shot 2-hop `Qwen3-8B ↔ Llama-3.1-8B` (`SHA-256: 32eac121...`, `1,820` records).
  - **2-Hop Zero-Shot KL Proof (statistically significant both ways):** `Llama-3.1-8B → 3-bit → Qwen3-8B` **`+0.871 nats`** vs `wrong_cartridge` (`95% CI [+0.573, +1.159]`) & `+1.177 nats` vs `seam_only`; `Qwen3-8B → 3-bit → Llama-3.1-8B` **`+0.379 nats`** vs `wrong_cartridge` (`95% CI [+0.270, +0.480]`) & `+0.164 nats` vs `seam_only`.
- **One-Command Zero-Dependency Public Skeptic Auditor (`scripts/audit_platos_light_receipts.py`, `tests/test_audit_platos_light_receipts.py`, `results/PLATOS_LIGHT_AUDIT_PACK.md`):**
  - Pure Python stdlib (`0` PyTorch/SciPy/NumPy) verifier computing SHA-256 digests, Fisher exact tests (`math.comb`), exact binomial dual-flip p-values, 1,000-resample paired bootstrap CIs (`seed=228`), Triton arithmetic verification (`max_sum_err <= 0.01 ms`, zero synthetic constants), and automatic honesty red flags across all `9,100` checked-in `eval-rev5` records (`Cryptographic & Arithmetic Integrity: PASS`).
- **Early Previews Included (`benchmarks/v250/`, `results/v250_inkling_lb2/`, `src/kvhawk/live/`):**
  - **`v2.5.0` `Inkling-2-Mini` `256K` 3-Bit `.kvimage` LongBench-v2 Native Thinking (`benchmarks/v250/eval_inkling2_v250_longbench_thinking_cow.py`):** Preliminary `N=20` stratified checkpoint reaches **`85.0%` (`17/20`)** under Native Thinking (`effort=0.9`) over 3-bit `.kvimage` vs `55.0%` (`11/20`) single-pass and `60.0%` (`12/20`) 4-cyclic (`N=50` full run in progress).
  - **`v2.6.0` `Whisker-Live` Reactive Voice + O(1) World-State Daemon (`src/kvhawk/live/`):** Combines 121M `Whisker-Zero v2` + `KVHawkPagedRuntime` + local Ollama + `Kokoro-82M` INT8 ONNX speculative CoW slot pre-rendering with strict `ZERO_TORCH_OK` lazy import.

### Honest Caveats
- **2-Hop Frozen-Hub Zero-Shot Greedy EM (`v2.4.4`):** While 2-hop zero-shot `Qwen3-8B ↔ Llama-3.1-8B` achieves statistically significant `OracleCont KL` reduction in both directions, greedy `SemCF` EM remains **`0–4%` (`0/25`–`1/25`, `DualFlips = 0/25`)**; hub-locked `v2.4.5 Stage 2` (`hub_lock.py`) is running live to test whether gauge-locked hubs lift zero-shot 2-hop EM.
- **Negative Control Hits Flagged Automatically in `v2.4.5 Stage 1`:** Common default ops values caused `wrong_cartridge` to score `1/25` (`4%`, `8443`) on `E4B → Qwen3-8B` and `2/25` (`8%`, `us-west-2`, `DENY_ALL`) on `Qwen3-8B → E4B`; both remain overwhelmingly separated from `mounted` (`14/25` `p=5.10e-05` and `16/25` `p=3.55e-05`) and are surfaced verbatim by the public skeptic auditor.
- **`Inkling-2-Mini` LongBench-v2 `85.0%` Is Preliminary (`N=20`):** Checked-in `results/v250_inkling_lb2/` covers the first `N=20` stratified slice (`p = 0.0625` vs `C1(4)`); the full `N=50` run is actively in progress.

---

## `v2.4.0` — Plato's Light: Cross-Model & Cross-Family 3-Bit KV-Cache Swapping (`.kvlight`), Span-Aligned PLS Hub, Fused Triton 3-Bit Mount & Locked `eval-rev5` — 2026-12-06

### Added
- **Cross-Family, Cross-Tokenizer 3-Bit KV-Cache Transfer (`src/kvhawk/light/pls_hub.py`, `benchmarks/v243/train_eval_v243b_pls_e4b_qwen3.py`, `results/v243b/v243b_pls_train_summary.json`):**
  - Replaced private-subspace-smuggling stacked SVD with a **Span-Aligned Cross-Covariance PLS Hub** (`6` canonical bands = `3,072d`), `Q/W_O`-weighted attention readout loss, attention-weighted V concentration, and contrastive wrong-cartridge KL margin.
  - **`Google Gemma-4-E4B` (SentencePiece, 4 global layers) → 3-bit `.kvlight` → `Alibaba Qwen3-8B` (151K BPE, 36 GQA layers)** under locked **`v2.2.8-eval-rev5`** (`ZeroPrefixLeakageGuard` active; receiver never sees prefix text): **`64.0%` (`16/25`)** Track A Semantic Counterfactuals (`1,760–1,807` Qwen3 BPE tokens / `1,916–1,958` Gemma-4 tokens, target fact buried `6,511–6,628` chars before query), **`56.0%` (`14/25`)** counterfactual swaps (`10/25` verbatim paired double-flips), **`20.0%` (`4/20`)** Track B unseen-repo CodeQA, **`OracleCont KL = 1.778`** (`-3.05 nats` vs `wrong_cartridge = 4.826`), and **`0.0%` (`0/25`)** Track A across all 4 negative controls (`no_context`, `seam_only`, `wrong_cartridge`, `random_or_shuffled_spoke`).
- **Same-Family Cross-Size 3-Bit KV Swap (`Gemma-4-E2B ↔ E4B`, `results/v234/V234_EVAL_REV5_STRICT_REPORT.md`):**
  - Locked `v2.2.8-eval-rev5` (`G4` Blackwell 96GB): **`E2B → 3-bit → E4B`** hits **`52.0%`** Track A SemCF (`40.0%` cf-swap, `7/25` paired double-flips e.g. `8443 → 5432` at `1,942` tokens), **`60.0%`** long `>=500`-tok MultiTurn (`35.0%` cf-swap, `7/20` double-flips), and **`15.0%`** CodeQA + unmemorizable counterfactual hex nonces (`kvh_a7d3`, `kvh_26a4`, `kvh_49e2` verbatim `1,135–3,882` chars before end of prefix) vs **`0.0%`** across all 4 negative controls (`OracleCont KL = 1.082` vs `3.481` `wrong_cartridge`, `9.669` `seam_only`).
  - Reverse **`E4B → 3-bit → E2B`**: **`36.0%`** Track A SemCF (`28.0%` cf-swap, `4/25` paired double-flips e.g. `ca-central-1 → eu-west-2`), **`25.0%`** MultiTurn, `5.0%` CodeQA (`kvh_7442` cf-swap) vs **`0.0%`** across all 4 controls.
- **Fused Triton 3-Bit `.kvlight` Mount (`src/kvhawk/light/triton_mount.py`, `benchmarks/v228/bench_triton_mount_modal.py`, `results/v235/triton_mount_a100_real_prefill_bench.json`):**
  - 100% real-denominator `NVIDIA A100-40GB` benchmark (`google/gemma-4-E2B-it` BF16 SDPA, `torch.cuda.synchronize()`): **`32K`** mount in **`116.81 ms` total (`30.41×`) / `92.36 ms` GPU (`38.46×`)** vs **`3,552.12 ms`** real native prefill, with **`0.536 ms`** Triton unpack (`2,406×` faster than Python, `0.46%` of TTFT, FP32 parity `< 1.5e-6`) and real `58.94 ms` `48`-token seam.
- **SHA-256 Locked Evaluator `v2.2.8-eval-rev5` (`benchmarks/v228/eval_kvlight_strict.py`, `benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256`):**
  - Hardened with `N=20` unique `>=500`-tok MultiTurn + counterfactual swaps, `N=25` Track A Cross-Tokenizer Semantic Counterfactuals, structured `Answer: <exact_token>` role-swap-proof grading, and teacher-forced `OracleCont KL / NLL` on `native_oracle`'s own greedy continuation.
- **Repository & CI Hygiene Fixes:**
  - Exported `triton_mount` cleanly from `kvhawk.light` while preserving strict `ZERO_TORCH_OK` import purity.
  - Eliminated all hardcoded local-home paths across benchmark runners and docs, made zero-torch purity assertions order-independent across `tests/test_triton_mount_cpu.py`, `tests/test_v120_kvhawk_up_cpu.py`, and `tests/test_v220_kvlight_cpu.py`, and updated `.github/workflows/ci.yml` to verify `EVAL_KVLIGHT_STRICT.sha256`, `kvhawk.light` zero-GPU import, and the full Plato's Light test suite.

### Honest Caveats
- **Reverse Cross-Family Asymmetry (`Qwen3-8B → E4B`):** Phase-0 PLS angle is `35.91°` (vs `24.26°` forward), yielding `0.0%` EM (`OracleCont KL = 5.077` BF16 / `4.984` 3-bit; reverse receive-path debug active).
- **Qwen3-8B MultiTurn Single-Token Grading:** On `E4B → Qwen3-8B`, Qwen3-8B echoed the field name before the value even in `native_oracle` (e.g. `Answer: write_back 256` instead of `Answer: 256`), yielding `1/20` (`5.0%`) under strict single-token grading; all 1,820 rows are preserved raw in `results/v243b/v243b_pls_strict_examples.jsonl`.
- **Cross-Tokenizer Spelling vs. Meaning (`Track B` vs. `Track A`):** On `E4B → 3-bit → Qwen3-8B`, Track A meaning counterfactuals hit `64%` (`56%` cf-swap) and real repo identifiers hit `20%`, while random cross-tokenizer hex nonces (`kvh_XXXX`) hit `0%` — indicating semantic content transfers across tokenizers while arbitrary subword spelling remains tokenizer-bound under pointwise spokes.
- **3-Band vs. 6-Band Mount Latency:** The `116.81 ms` (`30.41×`) A100 receipt measures the 3-band same-family wire format; 6-band cross-family doubles wire bytes (`~+35–50 ms` H2D/parse/spoke, still `~20×+` at `32K`).

---

## `v1.2.0` — Ultra-Kernels (`KVH-027` + `#2`), 5th-Archetype Looped MoE (`Inkling-2`), In-Softmax MMU, Sub-3-Bit, `AbridgeKV`, Teleport 2.0, `SpecStream`, Cotigo Edge 3/3, Deep Security & Whitepaper v2 — 2026-12-03

### Added
- **Ultra-Kernels & Offline Zero-ALU Folding (`src/kvhawk/triton_hopper_warp_kv.py`, `src/kvhawk/triton_nope_3bit_flashdecode.py`, `src/kvhawk/vfold_wush_offline.py`, `results/V120_HOPPER_WARP_KV_REPORT.md`, `results/V120_NOPE_FLASHDECODE_REPORT.md`):**
  - **`KVH-027` Fused Register-Fed Tensor-Core 3b/4b Decode (L4):** Beats CUTLASS BF16 SDPA by **`3.71×`** (3-bit, `277.37 µs`, **`63.01%`** peak HBM) and **`3.55×`** (4-bit, `289.72 µs`, **`79.62%`** peak HBM) at `S=65K, D=128`, and **`8.22×`** on Gemma-4 `D=512` (`cos = 0.999998–0.999999`).
  - **`#2` Fused 3-Bit Global NoPE Flash-Decoding (A100-40GB):** Beats BF16 SDPA across all `S >= 32K` (`1.17×–1.19×` Ergo `B=1`, `1.13×–1.16×` `B=8`, **`12.96×–16.77×`** Gemma-4 `D=512`) and legacy LUT 3-bit by `2.75×–3.03×`.
  - **Offline `WUSH-KV` (`KVH-283`):** Zero-runtime-ALU weight folding (`BF16 KL = 0.0014`) cuts K outlier ratio `17.01× → 5.51×`, V kurtosis `4.28 → 2.95`, lifts 3-bit K/V SNR `+0.91/+1.50 dB`, and cuts KL `-12.4%`.
- **5th Archetype — Native Looped Transformer MoE (`thinkingmachines/Inkling-2-Mini`, `results/V110_INKLING2_LOOPED_KV_REPORT.md`):**
  - Verified all `48` virtual KV layers (`3` recurrent passes, NoPE): **`5.05×`** compression, **`12.09×`** `B=16` `.kvskill` CoW (`14.79×` broadcast, `15/15` recall, `0/15` leaks), and **`4/4` (`100%`)** integer inter-loop `.kvimage` page-in (`1.35–2.95 ms`, `37.5%` virtual prefill skipped).
- **In-Softmax Centroid MMU (`src/kvhawk/insoftmax_mmu.py`, `results/V120_INSOFTMAX_MMU_REPORT.md`):**
  - Combines `GatingKVEvict` (`KVH-272`) + `VestigeKV` (`KVH-281`) + `ShelfKV` (`KVH-246`, **`0.132–0.134 ms`** GPU slab park, `0` CoT evicted) + `CompAbstain` (`KVH-279`): **`87.5%`** R@1 (`0%` false page-in, `3.70×` TTFT) on `gemma-4-E4B-it` (`L5` 75% NoPE) and **`100.0%`** R@1 (`81.25%` EM, `5.15×` TTFT) on `Qwen2.5-Coder-7B` (`L0` Pre-RoPE).
- **Play 1 `PhysCostContext` + `KV-Repurpose` + `BurstsOutlast` (`results/V120_PHYSCOST_BURSTS_REPORT.md`):**
  - `18/18` (`100%`) coding QA + 4 live mutations (`0` stale leaks), **`0`** evictions (vs `6` BF16 thrash & `16.81×` tail degradation), **`7.61×` p50 / `8.19×` p95** burst TTFT, and **`$0.000319/correct-task`** (**`97.57%`** savings vs full context, `95.60%` vs Stock BF16).
- **Play 2 `AbridgeKV` + `RIPE-Negative` + `ScaleRLT` (`src/kvhawk/abridge_kv.py`, `results/V120_ABRIDGEKV_SCALERLT_REPORT.md`):**
  - `P=16` pause slots + deepest-25% plane preservation (`RIPE-Negative`) scores **`29/30` (`96.67%`)** on unseen 3-hop tasks at **`16.04×`** compression (`0%` if RIPE violated); `ScaleRLT` `N=32` deferred CoW hits **`121.50×`** VRAM cut, `25.58 µs` fork, and **`0.0`** max log-prob diff.
- **Play 3 Cotigo Edge Blueprint 3/3 (`src/kvhawk/cache_reforge.py`, `src/kvhawk/systemx_kvdisk.py`, `results/V120_CACHEREFORGE_REPORT.md`, `results/V120_SYSTEMX_KVDISK_REPORT.md`):**
  - `CacheReforge` (`KVH-261`): **`2.28×–5.06×`** real SFT speedup (`100%` EM parity), `+32.0%` KL cut at `rel=0.06`, two-gate fallback at `rel >= 0.12`.
  - `StaticNPU-TreeKV` (`KVH-256`): **`6.87–8.32 ms`** 36-layer 3-bit repair (`596K–984K tok/s`) with **`0 B`** CUDA allocation delta (`0` dynamic reallocations).
  - `SystemX-KVDisk` (`KVH-259`): `K=9` `CoWKVTree.fork()` (`149.47 µs`, `0` base bytes copied) 1-step routing in **`28.27 ms`** (**`18.84×`** vs JSON), **`46.83 MiB`** KV (**`45.97×`** cut vs BF16), `90.6%` overall accuracy, **`100%` (`8/8`)** OOD recall, `65.62%` cloud token savings.
- **Play 4 Sub-3-Bit (`src/kvhawk/sub3bit_trq.py`, `results/V120_SUB3BIT_TRQ_REPORT.md`):**
  - `TRQ-2Bit` (`KVH-236`) + `GaugeRoPE` (`KVH-266`) rescues naive 2-bit (`0/16`) to `15/16` (`7.53×`), while **Hybrid 3b K / 2b V** hits **`16/16` (`100%`, `KL=0.074`)** at **`6.10×`** (`9,408 B/tok`). Cuts MLA wire footprint **`2.08×`** (`324 → 156 B/L/tok`, `7.11×` `k_pe` cut).
- **Play 5 Deep Security (`src/kvhawk/kvmark_isonomy.py`, `results/V120_KVMARK_ISONOMY_REPORT.md`):**
  - `KVMark` (`KVH-253`): zero-sidecar 64-bit in-tensor watermark with `16/16` QA parity (`cos = 0.99995`), **`500/500` (`100%` TPR)** tamper/splice detection, **`0/500` (`0%` FPR)**, `0.1177 ms` p50 per-block verify.
  - `Isonomy` (`KVH-239`): collapses timing-attack ROC-AUC **`1.0000 → 0.5589`** (KS `p: 1.55e-45 → 0.1930`, `I(Hit;Time): 1.000 → 0.0270 bits`) at **`+6.06%`** `B=16` throughput overhead.
- **Cross-Model Teleportation 2.0 & Overlapped DMA (`src/kvhawk/cachebridge_rarecache.py`, `src/kvhawk/specstream_dma.py`, `results/V120_CACHEBRIDGE_RARECACHE_REPORT.md`, `results/V120_SPECSTREAM_DMA_REPORT.md`):**
  - `CacheBridge` (`KVH-292`) + `RaReCache` (`KVH-291`) across `13.74×` gap (`Qwen3-0.6B → 8B`): **`7.95×`** mapper VRAM cut (`19.02 MB`, `1.095 s` fit), **`0% → 87.5%`** overall / **`100.0%` @ 8K** (`KL=0.0014`) at `20.01%` recompute and **`2.28×–2.56×`** TTFT speedup.
  - `SpecStream` (`KVH-249`): zero-malloc 4-slot pinned DMA ring (`12.19 GB/s`, `5.49×` wire speedup) hiding **`98.8%`** of 16K PCIe H2D behind online-LSE verification (`gamma=6`).
- **Whitepaper v2 & State of the Union (`paper/kvhawk_whitepaper.md`, `paper/kvhawk_whitepaper.tex`, `paper/kvhawk_whitepaper.pdf`, `docs/KVHAWK_STATE_OF_THE_UNION_v120.md`):**
  - Compiled 20-page Whitepaper v2 (`0` LaTeX errors, `7/7` parity tests passing) and synced `39` empirically integrated papers to `Integrated` (`40` total) in `KVHawk_AI_Whitepaper_Tracker_v120_updated.xlsx`.

### Honest Caveats
- **`KVH-027` Hopper/Blackwell TMA (`cc_major >= 9`):** Live-verified on L4 (`SM89`); H100/G4 TMA profiling pending Colab capacity.
- **Offline `VFold` (`KVH-276`):** Zero-shot 6-pair stacking degrades QA (`3/4 → 1/4`, `KL=1.103`); gate to `1–2` pairs (`cos >= 0.95`) or post-fold LoRA recovery.
- **Gemma-4 `KVSharingDict` Spliced EM (`25.0%` vs `87.5%` R@1):** Raw completion-framed splices into Gemma-4's 18-layer `KVSharingDict` degrade readout EM without seam refresh.
- **Sub-3-Bit Pure 2-Bit & Eager Butterfly:** Pure 2-bit misses `1/16` (`KL=0.295`) vs `16/16` Hybrid 3bK/2bV; eager PyTorch Givens (`658.1 ms`) awaits Triton fusion.
- **`SpecStream` Eager Python Drafting:** Eager `0.5B` draft loop (`25.9 ms/tok`) reduces steady-state `tok/s` by `-6.4%` (`8K`) to `-11.8%` (`16K`) until CUDAGraph-captured (`~4 ms/tok`).
- **`CacheBridge` 0%-Recompute Wall & `RaReCache` 20% Clips:** Pure linear projection across `13.74×` hits `0.0%` EM; both 4K misses were `20%`-budget partial-span clips (`14/14` whenever coverage `>= 90%`).
- **`PhysCostContext` Short-Horizon Energy, `AbridgeKV` Synthetic Dossiers & `Isonomy` Solo-Probe TTFT:** 18-task mint amortization leaves energy `+6.3%` above Arm 2 (`flips <= Arm 2` at `>= 10` turns/workspace); `AbridgeKV` trained on synthetic 3-hop dossiers; `Isonomy` adds `+86.23%` solo-probe TTFT before amortizing to `+6.06%` at `B=16`.

---

## `v1.1.0` — 8× Blackwell 1.1T Ergo (`N=50` + Live `N=32` 128K CoW), Cross-Family `B=16` Cartridges, Live Mid-Sentence DTR, Play 3 Multimodal `.kvimage` & Live `vLLM 0.34.0` Paged Offload — 2026-12-02

### Added
- **8× RTX PRO 6000 `TP8 + EP8` 1.1T `Amazon-FMR/Ergo` (`results/qualia_ergo/KVHAWK_ERGO_1T_LONGBENCH_8X_RECEIPT.md`):**
  - Full 64-layer `N=50` `LongBench-v2` (`32K–64K` tokens, zero truncation): KVHawk 3-bit Global NoPE scored **`66.00%` (`33/50`) vs Stock BF16 `62.00%` (`31/50`)** (`100%` `4/4` hard Code Repo, `5/5` online-cascading parity) at **`26.95×` p50 / `27.64×` p95 TTFT speedup** (`2.29 s` vs `61.81 s`, `4.5–6.3 ms` hydration).
  - **Live 8-GPU `N=32` concurrent `128K` CoW branch proof:** Stock BF16 hit `OutOfMemoryError` at branch `#21` (`32.37 GiB/GPU` required vs `21.61 GiB/GPU` headroom); KVHawk allocated **all `32/32` branches simultaneously in `0.9037 GiB/GPU` (`35.82×` KV cut)**.
- **Cross-Family `B=16` Action Cartridges (`src/kvhawk/gemma4_parallel_cartridges.py`, `results/V110_GEMMA4_ACTION_CARTRIDGES_REPORT.md`, `results/V110_MULTIMODEL_ACTION_CARTRIDGES_REPORT.md`):**
  - Generalized `ParallelPrompting` Single-Read Broadcast + signed `.kvskill` across **4 distinct transformer families**: `Qwen2.5-Coder-7B`, **`Qwen3-8B`** (QK-RMSNorm), **`DeepSeek-R1-Distill-Llama-8B`** (Llama-3.1 RoPE), and **`google/gemma-4-E4B-it`** (hybrid sliding + `D=512` global).
  - `Gemma-4-E4B` (`A100-40GB`): **`75.76×`** Dual-KV / **`120.47×`** `K==V` Single-Row VRAM cut (`54.48` / `34.26 MiB` vs `4,127.58 MiB`), **`5.38×` faster than BF16 SDPA**, **`10.61×`** (`11.56×` `K==V`) over non-broadcast CoW, **`1.03×`** of `B=1` E2E (`166.42 agg tok/s`), `cos = 0.999999`, **`0.000000`** hostile perturbation bleed, **`0/15` red-team leaks**.
- **Live Mid-Sentence Decode-Time Retrieval, `LOCKS-SVD` & Silent 2-Hop (`src/kvhawk/decode_time_retrieval.py`, `results/V110_DECODE_TIME_RETRIEVAL_REPORT.md`, `results/V110_SPRINT3_DEPTHSPLIT_REPORT.md`):**
  - **`16/16` (`100%`)** exact recall & parity vs full BF16 re-prefill at **`4.23×`** median Blackwell / **`8.49×`** L4 speedup (`93.08 ms` vs `393.49 ms`), `0` runaway loops.
  - **`LOCKS-SVD` (`KVH-231`):** **`100.0%` R@1/R@4/R@8** on **unseen external domains** (vs `0.0%` fixed PCA) in **`0.289 ms`** CPU with zero retraining.
  - **Silent 2-hop multi-file retrieval (`0` extra output tokens):** **`4/4` (`100%`)** unseen external domains / `6/8` (`75%`) overall at **`7.52×`** speedup (`729.0 ms` vs `5,481.2 ms`).
- **Play 3 Multimodal `.kvimage` Cartridges (`src/kvhawk/multimodal_kvimage.py`, `results/V110_PLAY3_MULTIMODAL_KVIMAGE_REPORT.md`):**
  - Completes Frontier Trifecta (Play 1 + 2 + 3) on `Qwen2.5-VL-7B-Instruct` (`b"KVMM"` 2D/M-RoPE decoupled vision + code state): **`0.000 ms` ViT re-encode** (`0` vision calls on 12 reloads vs `63.0 ms`), **`12/12` (`100%`)** BF16 parity across live code edits shifting `t_offset`, **`6.48×`** E2E TTFT (`122.81 ms` vs `795.85 ms`), **`5.12×`** KV cut, `12/12` BlockJack tamper catch.
- **Track 1 Live `vLLM 0.34.0` Paged 3-Bit Offload/Reload (`src/kvhawk/vllm_connector.py`, `results/V090_VLLM_PAGED_OFFLOAD_RECEIPT.md`):**
  - Per-block channel mean-centering + `request_finished_all_groups delay_free=False` resolved post-mutation handoff → **`12/12`** grounded accuracy, **`0`** stale leaks, **`14.50×`** post-eviction TTFT (`352.08 ms` vs `5,103.42 ms`), **`99.6%`** FA-2 decode retention, **`4.72×`** host RAM cut, `1024/1024` BlockJack MACs.

### Honest Misses
- **Zero-Training `CoMem-DepthSplit [j:L]` Cliff:** Skipping lower layers `[0:j)` without LoRA fusion drops 1-hop recall from `16/16` (`j=0`) to `11/16` (`j=7`) and `2/16` (`j=14`). Keep `j=0` for zero-training production deployments; LoRA fusion adapters target `v1.2.0`.

---

## `v1.0.0` — Parallel Action Cartridges (`.kvskill`), 1.1T Ergo AirLLM & Blackwell `SM120`, Cross-Model Teleportation & vLLM V1 Connector — 2026-12-02

### Added
- **ParallelPrompting Single-Read `B=16` Action Cartridges + Signed `.kvskill` (`src/kvhawk/kvskill.py`, `src/kvhawk/triton_dual_kv_attn.py`, `results/V100_PARALLEL_ACTION_CARTRIDGES_REPORT.md`):**
  - Fused `uint32` `stream_id` broadcast Triton kernel running `B=16` specialist personas over one shared 16K repo `.kvimage` in **`193.9 MiB`** KV HBM (**`74.4×`** vs `14.09 GiB` BF16 OOM) at **`207.6 tok/s`** (**`77.06 ms/step` = `1.02×` of `B=1` latency**, **`6.79×`** over non-broadcast CoW), with **`16/16` zero cross-slot bleed**, **`100%`** BlockJack/Isonomy/HMAC tamper rejection, and **`0.0000 MiB`** unmount leak.
  - Adversarial & E2E KV-Space Agentic Organization verification (`5/5` invariants PASS on A100: `0/15` red-team exfil, `500/500` supply-chain, `0.0000 MiB` 50-cycle soak) plus interactive local HTML Latent Memory OS control deck (`benchmarks/v100/serve_latent_os_deck.py`).
- **1.1T `Amazon-FMR/Ergo` Single-GPU L4 64-Layer AirLLM & Blackwell `SM120` 128K Swarm (`src/kvhawk/ergo_airllm_streamer.py`, `results/V090_ERGO_1T_AIRLLM_LONGBENCH_REPORT.md`, `results/qualia_ergo/`):**
  - Streamed all `64/64` layers in **`19.71 GiB` VRAM / `13.04 GiB` disk** on a single 22 GiB L4 with **`8/8` (`100%`)** `LongBench-v2` MCQ & 262K top-1 agreement (`KL = 0.066`, `94.87%` peak 1-layer-ahead router lookahead).
  - Verified Blackwell `SM120` real-weights Global NoPE zero-rotation pointer-splice in **`1.78–1.82 µs`**, **`108 B`** A2A handoff in **`46.4 µs`**, and `8× RTX PRO 6000` swarm scaling from `21 → 966` concurrent agents (`46×`).
- **Play 2 Cross-Model KV Teleportation (`src/kvhawk/cross_model_teleport.py`, `results/V090_PLAY2_CROSS_MODEL_TELEPORT_REPORT.md`):**
  - `Qwen2.5-Coder-1.5B → 7B` multi-layer Pre-RoPE Key-routed sparse escalation breaking the `0.0%` linear projection wall to **`93.8%` overall / `100.0%` @ 8K** at **`3.88×–5.56×`** speedup.
- **Gate 2 Contrastive `L-8` + Int8 MaxSim + MVCC & Gate 3 Live `vLLM 0.34.0` (`src/kvhawk/mvcc_swarm.py`, `src/kvhawk/vllm_connector.py`):**
  - Held-out `L-8` Recall@8 lifted `46.88% → 100.00%`, **`0.2825 ms`** Int8 CPU MaxSim (**`121.4×`**), `MVCCSwarmCoordinator(max_rebase_depth=3)`, `MLA_3B_FP16KPE` default, and native `KVHawkVLLMConnectorV1` (`5.12×` KV HBM, `1.51×` post-eviction TTFT, `1024/1024` BlockJack).
- **`v0.8.x` Consolidation (`CoWKVTree`, Pointer-Splice, 3-Archetype Matrix, `uint32` Triton, Live Repo Drift & `kvhawk up`):**
  - POSIX `CoWKVTree` `fork()`/`rollback()` (`25–44 µs`, `19.46×` VRAM cut at `N=32`, `0.0000 MiB` rollback leak), FSM Pointer-Splice (`100%` apply, `65.2%` token cut), 3-archetype `100/100` `LongBench-v2` matrix + `uint32` CUDAGraph (`47.06 tok/s`, `1.47×` vs BF16), 25-commit live repo drift (`85.0%` vs `75.0%` BF16, `0/50` stale leaks), and `kvhawk up` local gateway + MCP/CLI turbo surface.
- **Release Packaging & Whitepaper Sync:**
  - Bumped `pyproject.toml`, `kvhawk.__version__`, and MCP `serverInfo.version` to **`1.0.0`**, committed compiled 15-page [`paper/kvhawk_whitepaper.pdf`](paper/kvhawk_whitepaper.pdf), scrubbed internal ops docs from `docs/`, and fixed `.dockerignore` + CI hygiene checks.

---

## `v0.7.1` — HYPIC Seam Repair (`KVH-042`), Ridge-KV + `KVH-045` FCD Gate, BlockJack MAC + KVGuard & RefineKV — 2026-11-29

### Added
- **Unified `v0.7.1` Release Consolidation (`release/v0.7.1`):** `--no-ff` merge of `feat/v070-unified-rc` (whitepaper `paper/` + `block_speculation.py` `keep_bf16_live`/6-tuple `shared_kv` fix), `feat/v071-hypic-longbench`, and `feat/v071-ridge-fcd-security` onto `v0.7.0`; `pyproject.toml` / `kvhawk.__version__` / MCP `serverInfo.version` → `0.7.1`.
- **HYPIC `KVH-042` Seam-Window Recompute (`hypic_seam_recompute.py`, `benchmarks/v071/`, `results/HYPIC_LONGBENCH_V2_REPORT.md`):** `100/100` `THUDM/LongBench-v2` on Blackwell `G4`: **`53.0%`** overall (vs `128K` BF16 `50.0%` at **`46.95×`** TTFT, `p = 0.6776`), **`1.92×`** online TTFT vs `8K` RAG (`441.31 ms` vs `845.91 ms`), `17.99%` median / `20.69%` max recompute (`0/100` violations of the `<= 25%` cap).
- **Ridge-KV Bridge + `KVH-045` FCD Gate (`ridge_kv_bridge.py`):** `E2B` PT→IT needle reuse `62.5% → 87.5%` (`100%` mid+late depth); FCD caught a cross-size `E2B → 26B-A4B` transfer whose `93.75%` continuation agreement masked `0/16` needle recall.
- **BlockJack MAC + KVGuard (`kv_block_guard.py`):** `5/5` live CUDA fault classes detected, `0/2,010` clean false positives, `0.016108%` shadow overhead, `5.027 µs` combined p50.
- **RefineKV (`refine_kv.py`):** `2.943×` / `2.868×` faster than SDPA at `32K` with `16/16` needles preserved.
- **Whitepaper §6.3–6.4 + §7 honest misses**, with `tests/test_whitepaper_parity_cpu.py` asserting every new number against the committed JSON reports.

### Honest Misses
- HYPIC trails `8K` Flat RAG: `53.0%` vs `58.0%` (`-5.0 pp`, McNemar `p = 0.3833`); Code Repo tie `60.0%` = `60.0%` (`p = 1.0`); Multi-Doc QA `46.0%` vs `56.0%` (`p = 0.2266`). The primary run was collected before the `tail <= 1024` cap fix (median tail `1026`).
- Ridge-KV's strict FCD verdict remains `BLOCKED_FCD_ROT` (continuation top-1 agreement `20.83%` < `50%`).
- RefineKV trails our custom full Triton Split-K kernel (`0.4716 ms`).

---

## `v0.7.0` — Frontier Silicon (`KVH-025`/`027`/`028`, Zero-Token `L-8` Paging, Live KV-LSM Compactor & Merkle Attestation) — 2026-11-28

### Added
- **Unified `v0.7.0` Release Consolidation (`pyproject.toml`, `kvhawk.__version__ == "0.7.0"`):**
  - Consolidated `v0.5.0`, `v0.5.1`, `v0.5.2` (full `100/100` LongBench-v2), `v0.6.0` (Local `26B-A4B` System-1 + Gateway), `v0.6.1` (L4 Kernel Polish), and `v0.7.0` Frontier Silicon onto `main` with full `Zero-PyTorch` + `TRITON_INTERPRET=1` CI coverage (`26/26` frozen SHA-256 checksums untouched).
- **Track 1 — `KVH-025` Single-Row `K=V`, `KVH-027` 4-Token BF16 Sink Guard & `KVH-028` FCA Stair (`src/kvhawk/keqv_single_row.py`, `results/V070_FRONTIER_SILICON_REPORT.md`, `6/6` Live L4 `sm_89` PASS):**
  - **1A (`KVH-025`):** Fused 2-launch Split-K single-row Triton kernel cutting KV VRAM **`1.60×`** (`1.83×–3.49×` faster than Dual-SDPA and beating Dual-Triton across `32K–131K`).
  - **1B (`KVH-027`):** Partial-128 3-bit + 4-token exact BF16 attention-sink guard achieving **`8.39×`** compression vs dual BF16, **`0.0`** sink error, and **`0.9999`** vs `0.8615` cosine fidelity.
  - **1C (`KVH-028`):** Parallel FCA stair schedule (`M=16` concurrent spans over `32K` Pool 0) with **`0.0`** cross-span bleed.
- **Track 2 — Zero-Token Latent `L-8` Hop Projector (`src/kvhawk/latent_hop_projector.py`):**
  - **`0.338 MiB`** latent projector triggering Hop-2 block fetches directly from `L-8` hidden states with **`0` decode tokens**, **`0.2666 ms`** latency vs `2,494.6 ms` text re-read (**`9,358.7×` faster**), and **`1.67×`** Recall@5 lift over random on held-out `click`/`requests` repos.
- **Track 3 — Live CUDA KV-LSM Compactor (`src/kvhawk/kv_lsm_compactor.py`):**
  - Double-buffered lock-free slab compaction executing **`13.4 µs`** p50 generation swaps across `500` concurrent mutations with **`0` stale reads** and **`0` lost writes**.
- **Track 4 — `KVPoisoningSentinel` & RFC-6962 Merkle `.kvimage` Attestation (`src/kvhawk/kv_attestation.py`):**
  - **`AUROC 1.000000`** (**`40/40` TPR**, **`0/64` FPR**) catching **`5/5`** real KV poisoning & NaN/Inf attacks in **`0.23 ms`** per 64 blocks.

---

## `v0.6.1` — NVIDIA L4 `sm_89` Kernel Polish (`60.93 tok/s` `1×1`, `412.6 tok/s` Adaptive-`K`, `57 ms` Judge) — 2026-11-28

### Added
- **L4 Kernel Polish (`src/kvhawk/gemma4_26b_engine.py`, `benchmarks/v061/`, `results/V061_L4_KERNEL_POLISH_REPORT.md`, `3.02 CU` Colab L4):**
  - Zero-extra-VRAM fused `QKV`/`gate_up` projections, Split-K W4A16 GEMV, full-group `BK=128` MoE (`2.21×` faster), zero-cat Triton sliding judge FlashAttention, and `331`-instance fused Triton RMSNorm.
  - **`1×1` single-`L4` decode:** **`60.93 tok/s`** (`cfg_C_untied`, `+16.02 tok/s` over `v0.6.0`'s `44.91 tok/s`).
  - **`0`-drift CUDA-Graph Adaptive-`K` across `4/4` configs:** **`332.29–412.57 tok/s` (`7.315×`)** on ONE `22 GiB` L4 with **`32/32` `MH32`** across all 4 configs.
  - **System-1 `/v1/judge` @ `32K` Pool 0:** **`57.093 ms`** `1q` (`<= 70 ms` PASS, `2.348×` vs eager+full) and **`218.197 ms`** `16q` (**`13.637 ms/q`**, `0.0` bleed, `< 220 ms` PASS; `5.481×` faster than `v0.6.0` Pass 1).

---

## `v0.6.0` — Local `26B-A4B` on One `22 GiB` L4, Open System-1 `/v1/judge`, Hybrid Gateway & Salient `.kvlayer` Errata — 2026-11-28

### Added
- **Streaming `W4A16`/`W8A16` `Gemma 4 26B-A4B` Engine (`src/kvhawk/gemma4_26b_engine.py`, `results/LOCAL_26B_SYSTEM1_REPORT.md`, `6.07 CU` L4):**
  - Fits full `26B-A4B` + `32K` KV in **`12.84–15.61 GiB`** (`13.20–15.96 GiB` @ `128K`) on ONE `22.034 GiB` L4 with single shared `torch.cuda.graph_pool_handle()`, **`32/32` `MH32`**, and **`0`-drift `commit_kv=True` Gate A3** across all 4 quant configs.
  - **`LowRAM` pure 3-bit no-QJL PASS:** `8/8` `E2B` strict incl. `HTTP_100_CONTINUE`, `1.55×` faster `128K` repack (`3.82 ms`), `26B` `64K` needle `HAWK-7391-ZETA` found.
- **Open System-1 `/v1/judge`, Gear-1 DMA & Unified 3-Mode AI Gateway (`system1_contracts.py`, `system1_judge.py`, `gateway.py`, `docs/SYSTEM1_JUDGE_GUIDE.md`):**
  - Single-pass `Bool`/`Choice`/`Score`/`Batch` judging via `lm_head[answer_ids]` slice: **`95.50%` (`191/200`)** accuracy, **`0.02906` ECE**, cutting managed API tokens **`99.793%`** (`834,008 → 1,728` tok) at **`1.000`** parity across 100-turn hybrid OpenAI/Anthropic gateway runs.
  - **Zero-CoT Salient `.kvlayer` Errata (`arXiv:2606.17107`):** Lifted single-token judge overrides from **`0% → 100.0%`** (**`64/64` `unseen64`**, **`60/60` `conflict60`**, `0` stale leaks vs `7.8–25%` dry restatements).
  - Expanded `--profile full` MCP admin surface to `22` tools with Gear-1 zero-copy DMA mount & arena freshness guards.

---

## `v0.5.2` — Full `100 / 100` `THUDM/LongBench-v2` Kill-Shot (`49.0%` vs `50.0%` `128K` BF16, `p = 1.0`, `74.99×` TTFT) — 2026-11-28

### Added
- **Full `100 / 100` 4-Arm `THUDM/LongBench-v2` Kill-Shot (`benchmarks/v052/`, `results/LONGBENCH_V2_KILLSHOT_REPORT.md`, `30.00 CU` across 2 Colab `A100-SXM4-80GB` sessions, `197` live A100 evals, `0` Modal):**
  - Fixed `v0.5.1`'s `640`-token decode cap (`max_new_tokens=1024`), added `left_ctx=256` local-window offline `.kvimage` extraction + `pure3b_lloyd_max` + `KVH-027` exact BF16 header sinks & live tail + 30-layer Arm 3 CUDAGraph (`step0_max_abs_diff = 0.0`, `cudagraph_vs_ref_step1_cosine = 0.999989`), fixed missing `final_logit_softcapping`, and stripped synthetic `"Retrieved chunk k: "` separator attention-sink loops (`+10.0 pp`, `5×` fewer parse fails on paired-20).
  - **Official `100/100` (`compensated=False`, verbatim upstream `result.py` verified):** Arm 3 v2 doubled accuracy (`28.0% →` **`49.0%`**, **`+21.00 pp`**, McNemar **`p = 0.000324`**; **`55.7%`** parsed-only; **`52.0%`** Code Repo) — matching Full `128K` BF16 Arm 1 (`50.0%`, `55.6%` parsed, `48.0%` Code Repo) in a **1-question dead tie (`-1.00 pp`, `15` vs `16` discordant, McNemar `p = 1.000000`)** and tying exact BF16 `arm3_bf16` dead even (**`55.0%` vs `55.0%`, `p = 1.000000`**) on paired-20.
  - **Same-GPU `A100-SXM4-80GB` speedup:** **`74.99×`** TTFT (`747.92 ms` vs `56,085.57 ms`) and **`3.72×`** E2E total latency vs Arm 1 `128K` BF16; **`3.78×`** TTFT and **`1.07×`** E2E vs Arm 2 `8K` RAG; **`3.81×`** TTFT vs exact BF16 `arm3_bf16`; **`4.36 ms`** p50 fused RoPE page-in; **`0.78 ms`** p50 Hop-2 lookup.

---

## `v0.5.1` — Initial `100 / 100` `THUDM/LongBench-v2` 4-Arm Shootout — 2026-11-28

### Added
- **Full `100/100` `THUDM/LongBench-v2` Baseline & `<bos>` Sink Fix (`benchmarks/v051/`, `results/LONGBENCH_V2_REPORT.md`, `30.61 CU` Blackwell `G4`, `490` live CUDA evals):**
  - Delivered **`97.56×`** steady-state TTFT speedup (`206.62 ms` vs `20,156.85 ms` Arm 1 `128K`), `<bos>` sink fix lifting Code verbatim citations `76% → 94%`, `0` parsed losses from 3-bit `K==V` vs exact BF16, and isolated the `41/100` `max_new_tokens=640` truncation root cause resolved in `v0.5.2`.

---

## `v0.5.0` (`v0.5.0-rc1`) — 2026-11-27

### Added
- **Cartridge-Backed Block Speculation (`src/kvhawk/block_speculation.py`):**
  - `ActiveCartridgeSuffixDrafter` (`3.265 μs` p50 lookup) drafting candidate suffixes directly from mounted `.kvimage`/`.kvlayer` blocks with tombstone precedence (`stale_tombstone_drafts == 0`) and `O(1)` zero-replay rollback (`recomputed_lower_tokens == 0`).
  - Live Blackwell `G4` (`sm_120`) Gate A3 proof on frozen `google/gemma-4-E2B-it`: **`9.94×`** (`9.9395×`) mean speedup across 3 prompts (`2.63× / 21.61× / 5.59×`), peaking at **`21.61×` (`617.91 tok/s`)** on unified diff synthesis with **`0` token drift (`640/640` exact tokens across 3 prompts + `K in {16, 64}`)**.
  - Deterministic MoE batched verify (`patch_gemma4_moe_fast_decode` replacing `index_add_` with permutation inversion) delivering **`3.25×`** (`3.2457×`) mean decode speedup on `google/gemma-4-26B-A4B-it` (`220/220` exact on Track B3 dogfood synthesis). Fixed Gate A3 `26B-A4B` late-sequence BF16 drift root cause via `commit_kv=True` in `_eval_exact_c1_fp32_logits_at_step` (CPU + `TRITON_INTERPRET=1` verified; live CUDA re-verification slated for `v0.5.1`).
- **Unified 5-Layer `omarchy-kernel.kvimage` & Dogfood Kernel Patch Pipeline (`benchmarks/v050/`, `docs/OMARCHY_QUICKSTART.md`):**
  - Compiled `omarchy-kernel:v0.5.0` (`5,778` blocks, `719` deduped files, `27.01 MB`, `24,112 B` `sidecar_v1/`, `109.5 ms` CPU mount, `3/3` cross-layer `kvhawk-mcp` queries in `61.74–87.91 ms`, `zero_pytorch_ok = true`).
  - Synthesized and locally verified Linux `v7.3.6` `brcmfmac` patch `T1` (`0681-wifi-brcmfmac-pcie-require-d3-ack-and-valid-intmask-on-resume.patch`, `git apply --check rc=0`, Kbuild `pcie.o rc=0` `39,440 B` ELF64, `checkpatch --strict`: `0 errors / 0 warnings / 0 checks`, C unit test `5/5 PASSED`, staged locally with zero auto-PRs).
- **Release Consolidation, Version Sync & Hygiene:**
  - Bumped package metadata (`pyproject.toml`, `kvhawk.__version__`) to `0.5.0`, wired `kvhawk-mcp` `serverInfo.version` dynamically to `__version__`, and added `--version` to `kvhawk`, `kvhawk-mcp`, and `kvhawkd`.
  - Folded verified `19/19` Arm 3 + `L-8` `6/6` PASS hop probe addendum into `results/SELF_EDITING_KV_REPORT.{md,json}`.
  - Scrubbed all hardcoded local paths and peer IP strings across editable reports/tests while keeping `26/26` frozen SHA-256 files untouched.

---

## `v0.4.2` — Multi-Cartridge `< 1 MiB` Retrieval Expert Sidecars & `v0.4.1` Completion

### Added
- **Cartridge-Bundled `< 1 MiB` Retrieval Expert Sidecars (`src/kvhawk/cartridge_sidecar.py`, `results/CARTRIDGE_SIDECAR_REPORT.md`):**
  - Passed **`9/9`** live Colab `L4` gates on disjoint real `redis` and `linux-core` C/H corpora (`0` file/symbol/verbatim-name leaks, frozen `BAAI/bge-small-en-v1.5` + `google/gemma-4-E2B-it`).
  - **`0.1521 MiB`** (`159,436 B` / `159,475 B`) serialized `sidecar_v1/` footprint per cartridge with `tenant_salt` isolation.
  - Held-out Recall@5 lift of **`+10.00 pp`** (`redis`, `79.38% -> 89.38%`) and **`+7.50 pp`** (`linux-core`, `78.75% -> 86.25%`) with **`0.00%`** simultaneous-mount interference (`min cos(q_c, q_0) = 0.940001`, `max_ood_delta_mu = -0.1460`).
  - Simultaneous multi-cartridge `L-8` arbitration reached **`91.00%`** (`364/400`) vs **`68.50%`** (`274/400`) single `P_global` (`+22.50 pp`), `0/12 (0.0%)` stale `.kvlayer` reads, **`0.17906 ms`** combined CPU overhead, and **`0.0`** logit drift.
- **v0.4.1 Completion Addendum (`results/SELF_EDITING_KV_REPORT.{md,json}`):**
  - Resumed Arm 3 to full **`19/19` (`2.26 CU` G4 Blackwell)**: **`19/19 (100%)`** `#![forbid(unsafe_code)]` compile, `12/19 (63.16%)` `clippy -D warnings`, `5/19 (26.32%)` strict `pass@3`, **`1,758/2,652 (66.29%)`** byte-exact `gcc` vectors (**`881/1,206 = 73.05%` `cJSON`**, **`877/1,446 = 60.65%` Track B2**), `0` borrow errors, `0` weight updates, `0` recomputed tokens.
  - Val-selected **`L-8__mlp_b32_adamw__wd1`** WSM hop probe (`0.1882 MiB`, `0.055 ms`, `0.0` drift) cleared **`6/6` held-out heads `>= 0.82`** (`KVShareArena` mean **`0.8977`** / `p_hop_flips = 0.8442`; `Axis B` mean **`0.9074`** / `p_hop_flips = 0.8624`, zero test-set leakage).

---

## `v0.4.1` — Self-Editing Pre-RoPE `.kvlayer` Runtime & WSM Hop Probe

### Added
- **Two-Pointer Zero-Copy `.kvlayer` Swap Kernel (`src/kvhawk/triton_twoptr_attn.py`):** Separated read-only Pool 0 `.kvlayer` slabs from mutable Pool 1 active tails with **`0.0` exact diff** vs single-slab Split-K, **`410–420 ns`** median swap latency on Blackwell `sm_120`, `0.0` rollback diff, and `2.40×` packed / `2.65×` hybrid BF16 speedup at `D=512 K==V`.
- **Self-Editing KV Context & Control (`kv_context_api.py`, `phase_contract_gate.py`, `bandit_router.py`, `hop_probe.py`):** NVIDIA-`NOOA`-aligned `.kvlayer` mount/pin/drop/rollback API (`--enable-kv-edit` MCP verbs), deterministic `(α, β, γ)` monotonic gates, shared `.kvlayer` blackboard, discounted-Thompson bandit router, and read-only WSM 3-head hop probe (`results/SELF_EDITING_KV_REPORT.md`).

---

## `v0.4.0` — Native `Gemma 4 26B-A4B` (`K==V`), `KVShareArena` & Operation RustHawk

### Added
- **Single-Buffer `K==V` 3-Bit Pre-RoPE Engine (`src/kvhawk/gemma4_26b_engine.py`, `results/GEMMA4_26B_RUSTHAWK_REPORT.md`):** Exploited `Gemma 4 26B-A4B` global `K==V` condition-number parity (`min_cos = 0.98258 >= 0.965`) for `1,940 B/tok` single-buffer `V`-only 3-bit storage (`2.01×` smaller I/O).
- **TTFT Crossover & Zero-Shot Reuse:** **`16.46×`** on `A100-80GB` (`31,924 -> 1,939 ms`) and **`39.66×`** on Blackwell `G4` (`23,262 -> 586.6 ms`) at `128K`; zero-shot **`32/32 (100%)` `MH32`**, **`7/8 (87.5%)` Gate B**, **`18/24 (75.0%)` `KVShareArena`** (`19/24 = 79.2%` post-`stitch-v1`), plus `HijackKV` `tenant_salt` hashing and deterministic `2,652`-vector C-to-Rust harness (`rust_port_loop.py`).

---

## `v0.3.0` (`v0.3.0-rc1`) — `1.522B` Routing Scale, Incumbent Dynamometer, Active `4K` Multi-Hop & `ΔW*` Falsification

### Added
- **Operation Trillion Stage 1 (`results/OP_TRILLION_STAGE1_REPORT.md`):** **`1.522B` live unique tokens** (`1.02B` code + `502M` FineWeb-Edu) in **`573 MiB` (`0.5594 GiB`) Zero-PyTorch RSS**, `1.1773 B/tok` Voronoi+Q4 (`1.071 TiB` @ `1.0T`), `913K–930K tok/s` ingest speedometer (`TPU v5e-1` / `G4`).
- **Whole-Picture Kill Suite (`results/WHOLE_PICTURE_KILL_SUITE_REPORT.md`):** **`10.00×–10.62×`** L4 post-route speedup vs `FAISS+BM25+BGE-M3+BF16`; **`32/32 (100% EM)`** active `4K` multi-hop (`+90.62 pts` vs one-shot `32K`, `p = 3.73e-9`); leak-free falsification of `ΔW*` context-in-weights hypernetworks (`-13.33 pp`, `p = 0.000402`).
- **Production Storage, Security & Packaging:** Lazy zero-copy `.kvimage` multi-mount (`65.02 ms` verified / `7.97 ms` pre-verified), Ed25519/HMAC signing, OCI v2/`file://` `push`/`pull`, `IvfInt8Index`, binary CSR `symbol_graph.bin`, `kvhawkd` RBAC/TLS/`/metrics`, UDS `local_daemon.py`, `kvhawk doctor`/`model pull`/`init`, multi-OS CI matrix, and non-root CPU `Dockerfile`.

---

## `v0.2.0` — Fused 3-Bit Pre-RoPE Triton Paging, `1M` Active VRAM & Mutable `.kvlayer`

### Added
- **Fused Pre-RoPE Triton RoPE Paging (`fused_rope_paging.py`):** **`35.16×`** A100 / **`46.90×`** T4 isolated kernel (`0.0` exact diff) and **`15.92×` cold / `20.67×` warm** `128K` TTFT speedup on `Gemma 4 E2B`.
- **Dense `1M` Active 3-Bit VRAM (`A10G 24 GB`):** `4/4` single-needle & `4/4` multi-needle recall in `1,175.82 MiB` KV (`26.47×` decode speedup, `cos = 0.99998`).
- **Mutable `.kvlayer` Git Patch & Router v4 (`results/KVHAWK_UPGRADE_V1_REPORT.md`):** `41.06 ms` full `511`-token Linux `v6.12` replacement (`0%` stale reads, `100%` patched recall) + frozen SHA-256 verification ledger (`results/SHA256SUMS.txt`, `results/SHA256SUMS_v02.txt`).
