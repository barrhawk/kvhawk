# KVHawk

[![PyPI](https://img.shields.io/pypi/v/kvhawk?color=0ea5e9&label=PyPI)](https://pypi.org/project/kvhawk/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/kvhawk?color=10b981&label=downloads)](https://pypi.org/project/kvhawk/)
[![CI](https://github.com/barrhawk/kvhawk/actions/workflows/ci.yml/badge.svg)](https://github.com/barrhawk/kvhawk/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/release-v2.9.1%20Kernel--Scale%20AST%20%2B%20CPU--Native%20Retrieval%20Trio%20%2B%20Plato's%20Light-0ea5e9)](CHANGELOG.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-22c55e)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-3b82f6)](pyproject.toml)
[![CPU Install](https://img.shields.io/badge/CPU%20install-Zero--PyTorch-a855f7)](#quickstart)
[![Receipts](https://img.shields.io/badge/receipts-SHA--256%20audited-f59e0b)](results/PLATOS_LIGHT_AUDIT_PACK.md)

**Latent memory as programmatic state — and the applied tools to build with it.**
Mount, patch, fork, inhibit, and hand off live AI working memory, from zero-GPU coding agents to portable 3-bit KV caches.

---

**v2.9.1 — Kernel-Scale AST (`5.49×`) & Exact-Anchor `/locate` (`29×`) + Relevance-Ranked C Headers + Compact Locate · CPU-Native Retrieval Trio (`hawk-colbert-code`, `lean` v2, `hawk-colbert-lean`) + Stratum / Contexture / CtrlB-Recall · DrinkingLean (Lean 4 / Mathlib4 MCP) · Gen-2 Context Engine (`edit_symbol` + Secret Scrubbing + `kvhawk pack` + Git Hooks) · Zero-GPU AST Symbol-Graph + Merkle Delta (`98–99.5%` Token Savings) · Gemma-4 GBNF + `kvhawk proxy` · AES-256-GCM Sticky-Taint + `kvhawk top` Live SSE**

## 30-Second Daily Driver (0 GPU — Cloud CLIs & Local AIs)

KVHawk pre-compiles your repo into 1-hop AST symbol graphs, 3-tier token-budgeted skeletons, and persistent "superfact" memory with session Merkle delta dedup (**`98–99.5%` measured token savings**), so Claude Code, Cursor, OpenCode, Antigravity (`agy`), Hermes, Codex, and Ollama/`llama.cpp` stop re-reading and re-tokenizing whole files every turn. Pure CPU (ONNX INT8 + Tree-sitter), zero PyTorch.

### Pick Your Workflow

| Persona | Who It Is For | Core Commands & Capabilities |
| :--- | :--- | :--- |
| **`[1] Coding Agents (0 GPU)`** *(default)* | Claude Code, OpenCode, Cursor, Codex, Antigravity (`agy`), Hermes | `claude mcp add kvhawk -- uvx kvhawk mcp` · `kvhawk up --auto --git-hooks` · `kvhawk_edit_symbol` + `kvhawk_find_references` · `kvhawk pack [--copy]` + outbound secret scrubbing · `kvhawk top` · `kvhawk statusline` · `kvhawk scope` · 1-hop AST symbol-graph stubs + 3-tier skeletonizer + session Merkle delta dedup (**`98–99.5%` savings**) |
| **`[2] Local LLM Builders`** | Ollama, `llama.cpp`, `llama-server`, LM Studio, Open WebUI | `kvhawk proxy --upstream http://localhost:11434 --max-ctx 8192` · `kvhawk gbnf compile` / `kvhawk gbnf heal` *(Gemma-4 native tool-call GBNF compiler + Levenshtein `<=2` argument healer)* · `kvhawk bench --vs-raw` |
| **`[3] Systems / Security / Research`** | Provenance security, CoW virtual memory, 3-bit `.kvimage`/`.kvlight` & Plato's Light | Cryptographic AES-256-GCM AAD sticky-taint provenance guard (`taint_guard.py`) · `kvhawk bench --soak --days 7` *(`2,016` ticks, `40` CoW rollbacks, `0` slab leaks, `100%` taint preserved)* · `kvhawk bench --git-eval --export-hard-negatives` |

```bash
claude mcp add kvhawk -- uvx kvhawk mcp   # zero-install 1-liner for Claude Code

# or install globally:
pip install kvhawk
kvhawk up --auto --git-hooks # auto-detect coding agents, wire MCP, install git hooks, warm AST index & start gateway
kvhawk                       # or run guided walkthrough (Step 0 persona + Steps 1-3; or kvhawk --skipcutscene)
```

0. **Pick your persona:** `[1] Coding Agents (0 GPU)`, `[2] Local LLM Builder`, or `[3] KV-Native / Research` (persisted in `~/.kvhawk/config.json` so `--skipcutscene` remembers it).
1. **Pick a model tier:** **Small** (`bge-small` INT8, **`~33 MB`** / `33.1 MiB`, 0 GPU) vs **Big** (`bge-small` + `ms-marco-MiniLM-L-6` INT8 reranker, **`~56 MB`** / `33.1 + 22.8 MiB`) vs **Offline** (**`0 MB`**, AST + lexical only).
2. **Primitives + wiring:** auto-wire MCP / agent skills (`SKILL.md`) / system instructions, or copy a setup prompt to hand to your AI.
3. **Live proof receipt + tailored 3-command cheat sheet:** real `doctor` + hardware probe + bounded AST compile/query on your project.

### Real Terminal Receipt (Measured on `kvhawk` Repo, CPU-Only)

Captured verbatim against a clean checkout of `kvhawk` (`154.3 ms` warm in-process `brief` query latency via `--json`):

```text
$ kvhawk brief "daily driver tui setup" --mode lexical --max-tokens 200
TASK: daily driver tui setup
CITATIONS:
- .github/workflows/ci.yml:274-318 [ok] | print("  -", item)
- CHANGELOG.md:21-35 [ok] | - **Daily Driver CPU Suite (`tests/test_v260_daily_driver_tui_cpu.py`):** 24 fast pure-CPU tests covering TUI, `--skipcu
- docs/CLI_REFERENCE.md:1-16 [ok] | # CLI Reference (`kvhawk` v2.6.0)
- src/kvhawk/agent_kits/__init__.py:163-195 [ok] | kvhawk handoff --from me --to other --task "..."    # pass context to another agent
- src/kvhawk/cli_daily.py:1-34 [ok] | """Daily-driver CLI subcommands (setup/brief/handoff/pickup/remember/recall/test/prompt/install-skills/stats).
- src/kvhawk/cli_daily.py:97-130 [ok] | p.add_argument("--json", action="store_true", dest="json")
[kvhawk] ~176 tokens vs ~38760 reading files (99.55% saved)

$ kvhawk handoff "Step 0 persona selector verified" --to codex --mode lexical
handoff kvp_fc86630b114a: agent -> codex (hmac ok, 153 B)
  pickup: kvhawk pickup --agent codex
```

### Daily Commands & Quickstart Recipes

```bash
# [1] Coding Agents (0 GPU)
claude mcp add kvhawk -- uvx kvhawk mcp           # zero-install MCP 1-liner (Claude Code)
kvhawk up --auto --git-hooks                      # auto-detect agents, wire MCP, install post-commit/checkout hooks & start gateway
kvhawk init --write --git-hooks                   # write MCP configs + non-destructive git hooks (`--remove-git-hooks` to clean)
kvhawk pack --max-tokens 16000 --copy             # pack .kvhawkignore-filtered AST skeletons (secret-scrubbed) to clipboard
kvhawk top                                        # live SSE telemetry + multi-agent Tab switcher (--demo1/2/3, --popthehood)
kvhawk statusline --format plain                  # 1-line token-savings ticker (Claude Code / tmux / Starship / JSON)
kvhawk scope add src/                             # pin monorepo hot subdir (1.35x boost); `kvhawk scope . --out brain.html`
KVHAWK_RERANKER=hawk-colbert-code kvhawk brief "fix login timeout"  # 9.8 ms CPU ColBERT-Code-Lite v4 reranking
kvhawk model pull hawk-colbert-code                       # pre-fetch offline CPU ONNX weights
kvhawk init --dense-model lean --dense-dim 128 --write    # Lean 4 / Mathlib4 512t Matryoshka v2 preset
KVHAWK_RERANKER=minilm kvhawk brief "fix login timeout"  # optional zero-torch ONNX cross-encoder reranking
kvhawk handoff "auth half done" --to codex   # signed handoff (`kvhawk pickup --agent codex`)
kvhawk test --base main --run          # run only AST-impacted tests (`kvhawk check --base main`)

# [2] Local LLM Builders
kvhawk proxy --upstream http://localhost:11434 --max-ctx 8192  # OpenAI/Ollama proxy + compaction & SSE
kvhawk gbnf compile --tools tools.json --out tools.gbnf        # Gemma-4 native tool-call GBNF compiler
kvhawk gbnf heal --tools tools.json --text "$RAW_CALL"         # Levenshtein <=2 key/enum argument healer
kvhawk bench --vs-raw                                          # raw full-file stuffing vs KVHawk-paged proof

# [3] Systems / Security / Research
kvhawk bench --soak --days 7                                   # 2,016 ticks, 40 CoW rollbacks, 0 slab leaks, 100% taint
kvhawk bench --git-eval --export-hard-negatives hard_negs.jsonl # real git-commit localization Recall@1/3/5 + MRR
```

```python
import kvhawk
ws = kvhawk.open(".")                   # lazy, CPU-only (Zero-PyTorch)
print(ws.brief("fix login timeout")["context_packet"])
```

Savings are measured per call (`_kvhawk_savings`, `kvhawk stats --savings`); on tiny repos they are small, and they grow with repo size.

---

## TL;DR (Plain English)

Every time you switch models, restart a coding session, or hand off a task between agents, the new model has to re-read your entire repository or document from scratch. That prefill pass burns GPU time and VRAM, and a standard KV cache is locked to the exact model checkpoint that generated it. You could not move it from a 2B model to a 4B model, let alone from a Google model to an Alibaba model.

**KVHawk** turns an LLM's KV cache into a small, content-addressed, 3-bit file (`.kvimage` / `.kvlight`) that behaves like virtual memory:

- **Prefill once, mount in milliseconds:** Compress a `32K`-token context to 3 bits and mount it in **`116.81 ms`** on `Gemma-4-E2B` (A100, **`30.41×`** total TTFT, `0.536 ms` Triton unpack) or **`123.74 ms`** on `Qwen3-8B` (RTX PRO 6000 Blackwell, **`18.28×`** total TTFT, **`0.424 ms`** Triton unpack, **`61.43×`** wire compression: `75.01 MiB` vs `4.50 GiB`).
- **Patch on file saves:** Edit one file in a mounted repo and KVHawk updates only the changed slice (`.kvlayer`) rather than re-reading the codebase.
- **Fork and roll back in microseconds:** Spawn isolated copy-on-write agent branches in `25–44 µs` without duplicating VRAM.
- **Zero-GPU local runtime + skeptic auditor included:** `pip install kvhawk` installs a pure-CPU ONNX INT8 + Tree-sitter AST symbol-graph gateway (`kvhawk up`) and MCP server with zero PyTorch dependency; cloning the repo also includes the zero-dependency skeptic verifier ([`scripts/audit_platos_light_receipts.py`](scripts/audit_platos_light_receipts.py)) that cryptographically re-grades all `9,100` checked-in JSONL records with no PyTorch or SciPy dependency.

### What is new in `v2.9.1` & Plato's Light (`v2.4.5`–`v2.9.1`)

`v2.9.1` delivers kernel-scale AST and retrieval optimizations verified on the 486M-token Linux 7.4 kernel while keeping full ColBERT precision on conceptual and Lean 4 queries:
- **`5.49×` faster C/non-OOP AST reference & inheritance extraction:** Skips class-inheritance walks on C/Rust/Go/Lean and builds a single-pass `QueryCursor`/`bisect` span index with automatic `tree-sitter 0.23/0.24` fallback (`2.00×` wall speedup, `3.53×` fewer calls on large C trees).
- **`29×` faster exact-anchor `/locate` fastpath (`2,012 ms → 68.9 ms`):** Bypasses redundant ColBERT encoding for rare `ALL_CAPS_MACRO` / `multi_underscore_ident` hits matching Stage-1 top-3 while preserving warm ColBERT MaxSim (`~10 ms`) and full ColBERT on conceptual/blind & Lean 4 tactic queries.
- **Relevance-ranked 1-hop C/C++ `#include` header discovery & compact-first locate:** `expand_graph=True` surfaces domain headers (`swapops.h`, `blk_types.h`, etc.) above generic boilerplate, while `kvhawk_locate` defaults to compact payloads (`4.0×` smaller, opt-out `compact=False`) alongside `kvhawk search --compact`.

`v2.9.0` shipped the **[`hawktalktech/cpu-native-retrieval`](https://huggingface.co/collections/hawktalktech/cpu-native-retrieval-6b25759d78c9aad0a97a063a)** zero-PyTorch ONNX trio alongside **Stratum** git co-change graph edges (`relation="co_change"`), **Contexture** deterministic tool-supersession pruning in `kvhawk proxy` (`X-KVHawk-Superseded-Pruned`), **CtrlB-Recall** standing post-compaction memory recall, unified offline caching (`KVHAWK_MODEL_CACHE` / `KVHAWK_ONNX_CACHE`), `--dense-dim` Matryoshka support across CLI/MCP/daemon, and `kvhawk model pull` for all embedders and rerankers:

- **CPU-Native Retrieval Trio (`hawktalktech/cpu-native-retrieval`):**
  - **[`hawk-colbert-code-lite-v4`](https://huggingface.co/hawktalktech/hawk-colbert-code-lite-v4) (`--reranker hawk-colbert-code`):** `43.6 MiB` FP16 ONNX 4-view (`[SIG]`/`[DOC]`/`[IMP]`/`[BODY]`) late-interaction code reranker with `1 KB/chunk` lazy LRU `.npz` cache and Platt-calibrated fusion (**`80.0%` R@1 / `0.8524` MRR@10** at **`9.80 ms`** CPU rerank; `+24.0 pp` vs BM25, `+8.0 pp` & **`64.5×` faster** vs `ms-marco-MiniLM-L-6-v2`).
  - **[`hawk-embed-lean4-32m-v2`](https://huggingface.co/hawktalktech/hawk-embed-lean4-32m-v2) (`--dense-model lean` / `lean-v2`):** `512`-token Lean 4 / Mathlib4 embedder with `0% [UNK]`, Matryoshka `--dense-dim 384|256|128`, and `lean-v1` fallback (**`90.0%` R@1 / `97.5%` R@10 / `0.9292` MRR@10**, **`1.94×` faster** indexing vs `v1`, **`+71%`** LeanExplore / **`+121%`** MathlibQR).
  - **[`hawk-colbert-lean4-32m-v2`](https://huggingface.co/hawktalktech/hawk-colbert-lean4-32m-v2) (`--reranker hawk-colbert-lean`):** Token-level weighted ColBERT reranker with lossless SQ8 (`1.97×` smaller) cache and `z50` fusion (**`92.5%` R@1 / `97.5%` R@5 / `0.9458` MRR@10**, **`#1` overall** on LeanExplore `0.7138` & MathlibQR `0.3340`).

`v2.8.1` (**DrinkingLean**) added zero-dependency **Lean 4 / Mathlib4** AST symbol-graph MCP support and the **`hawktalktech/hawk-embed-lean4-32m`** CPU ONNX preset (`60.0%` R@1 / `88.0%` R@5 / `91.0%` R@10 / `0.7124` MRR@10, `0.00% [UNK]`, `56.1 ms` p50 on 100 LeanDojo `novel_premises` queries), universal offline HF cache resolution (`HF_HUB_OFFLINE=1`), and Windows CRLF secret-scrubbing hardening on top of the `v2.8.0` **Gen-2 Context Engine**, Gemma-4 native GBNF tooling, AES-256-GCM sticky-taint security, 1-hop AST symbol-graph & Merkle delta context packing, transparent local-LLM proxying, and live SSE multi-agent telemetry:

- **Gen-2 Context Engine — Surgical Edit-by-Symbol, Find-References, Outbound Secret Scrubbing, `kvhawk pack`, Silent Git Hooks & `2.92×` Faster Boot (`v2.8.0`, `src/kvhawk/{symbol_edit,secret_scrubber,pack_cmd,git_hooks}.py`):** `kvhawk_edit_symbol` edits `func` / `Class` / `Class.method` spans atomically with Python AST syntax rollback guard and `kvhawk_find_references` finds definitions + cross-file call sites; outbound secret scrubbing (`[REDACTED:GITHUB_TOKEN]`, `[REDACTED:AWS_KEY]`, `[REDACTED:API_KEY]`, `[REDACTED:PRIVATE_KEY]`, `[REDACTED:JWT]`, `[REDACTED:ENV_SECRET]`, opt-out `KVHAWK_SCRUB_SECRETS=0`) protects `read_many` and `kvhawk proxy` (`X-KVHawk-Secrets-Redacted`); `kvhawk pack [--max-tokens 16000] [--detail skeleton|focused|full] [--copy]` exports `.kvhawkignore`-filtered, secret-scrubbed repo packs; `kvhawk init --git-hooks` / `kvhawk up --auto --git-hooks` installs idempotent, non-destructive `post-commit` / `post-checkout` refresh hooks; plus `2.92×` faster cold boot (vectorized `NumpyTokenTLB._build()`, `>256 KB` non-code blob skip, offline-safe `mode="auto"`), cached `Step1OnnxReranker` (`platt_T`/`platt_b` + `rank_rrf`), and `tokenizers>=1.0.0` compatibility.
- **Lean 4 / Mathlib4 ("DrinkingLean") Native MCP & ONNX Preset ([`hawktalktech/hawk-embed-lean4-32m`](https://huggingface.co/hawktalktech/hawk-embed-lean4-32m)):** First-class `.lean` declaration chunking, `namespace ... end` qualified symbol resolution (`Foo.Bar.my_theorem`), proof-body collapsing after `:= by` / `:=` (`detail="skeleton"|"focused"` with **`91.6–94.8%` `.lean` prompt token savings**), 1-hop `import` & theorem stubs, `kvhawk_find_references`, and `kvhawk_edit_symbol`, paired with the `--dense-model lean` / `KVHAWK_DENSE_MODEL=lean` ONNX preset (`dim=384`, `mrl_dim=256`, **`0.000% [UNK]`** on Lean 4 Unicode, `eval_sub1000` beating `BM25`/`bge-small`/`MiniLM`, and **`13.5×` smaller / `23.2×` faster CPU** vs `ReProver`).
- **Gemma-4 Native Tool-Call GBNF Compiler, Levenshtein Healer & AES-256-GCM Sticky-Taint Guard (`v2.7.8`, `src/kvhawk/{gemma4_gbnf,taint_guard,soak_bench}.py`):** `kvhawk gbnf compile` / `heal` generates constrained `.gbnf` grammars for Gemma-4 tool calls and repairs minor key/enum typos (`Levenshtein <= 2`). `taint_guard.py` binds provenance `taint_bit` + `context_id` into AES-256-GCM AAD (`seal_tainted_block` / `open_tainted_block`), verified alongside CoW slab isolation via `kvhawk bench --soak --days 7` (`2,016` ticks, `40` CoW rollbacks, `0` slab leaks, `100%` taint preserved) plus server `503` readiness race hardening.
- **1-Hop AST Symbol-Graph Stubs, 3-Tier Skeletonizer, Session Merkle Delta & ONNX Reranker (`v2.7.7`, `src/kvhawk/{symbol_graph,ast_skeleton,session_delta,onnx_reranker,git_commit_eval}.py`):** `kvhawk_locate` and `kvhawk_read_many` pack 1-hop callee/caller signature stubs (`include_graph_stubs=True`), 3-tier token-budgeted AST skeletons (`detail="full"|"focused"|"skeleton"`), and session Merkle delta `[UNCHANGED]`/unified-diff dedup (**`98–99.5%` measured token savings**), with plug-and-play zero-torch ONNX cross-encoder reranking (`KVHAWK_RERANKER=minilm|bge-base|hawk-code|<path.onnx>`) and `kvhawk bench --git-eval --export-hard-negatives`.
- **Transparent Local-LLM Proxy, `up --auto`, `statusline`, Scopes & `doctor --fix` (`v2.7.5`–`v2.7.6`, `src/kvhawk/{proxy_server,up,scopes,bench_cli}.py`):** `kvhawk proxy --upstream http://localhost:11434 --max-ctx 8192` compacts overflowing context while emitting `X-KVHawk-Tokens-Saved` and live `kvhawk top` SSE frames; `kvhawk up --auto` auto-wires coding clients; `kvhawk statusline` prints a 1-line savings widget; `kvhawk scope add|rm|list` pins monorepo hot subdirs; `kvhawk bench --vs-raw` proves paged vs raw stuffing; `kvhawk doctor --fix` self-heals stale UDS sockets and MCP configs.
- **`kvhawk top` / `kvhawk-top` AI-Native KV-Space IDE (`src/kvhawk/top/`):** Zero-PyTorch dual-mode TUI (`utility` + 24-bit TrueColor Braille `max`), live SSE `/v1/kv/snapshot` & `/v1/kv/stream` auto-attach with multi-agent `Tab` switcher, 7-day savings sparkline, `D` frame delta overlay, `E` dark-mode SVG/HTML card export, interactive demos (`--demo1` Superthread + HeadMem Sonar, `--demo2` Async Whisker + Taint Firewall, `--demo3` `KV_GREP` `< 1.5 ms` / `20,764×` HeadMem Sonar → silent `KV_WAIT` / `25 µs` `CoWKVTree` spec fork → Zone-1 `3.8 ms` splice + `0.075 ms` `IRQ_ACK` → `t=33` zero-restart resume), `--popthehood` zero-config discovery, and a 16-tool AI-Scientist MCP server (`--mcp`).
- **Daily-Driver, Showstoppers & Dogfood Suite (`src/kvhawk/{cli_daily,dogfood,scope_viz,bench_cli,precommit_check,kv_algebra,updater,episode_ingest}.py`, `integrations/`):** `kvhawk scope` interactive HTML brain scan, `kvhawk bench`, `kvhawk check`, `kvhawk logs`, `kvhawk relay`, `kvhawk algebra`, `kvhawk audit`, `kvhawk ollama wrap`, `kvhawk calibrate` (`GO`/`CONDITIONAL`/`NO-GO`), `kvhawk watch`, `kvhawk update`, `kvhawk feedback`, live UDS-MCP dogfood logging (`~/.kvhawk/dogfood.jsonl` with flock rotation), and Hermes / Open WebUI integrations.
- **Verified Public Silicon Receipt Highlights:**
  - **`#17b` Fused Triton SRAM `Spoke+RoPE`:** **`82–95×`** fused SRAM speedup vs unfused eager baseline.
  - **`#L1` `DEREF` `<CODEWRITE>` + `K=6` Spec:** **`7.05×`** speedup with **`100%`** greedy parity.
  - **`#S3` 12B Cartridge Stdlib (`.kvcritic` / `.kvcontrast` / `.kvexpert`):** **`100%`** pass on 12B SealKV 4-bit cartridges.
  - **`#M4b` 12B Byte-Exact Graft:** **`95.8%`** exact graft fidelity on 12B SealKV 4-bit (remaining misses logged honestly on edge-case boundary spans).
  - **`#K1c` Modular 4-Bit Hot-Swap:** **`100%`** modular 4-bit cartridge hot-swap with **`20,764×`** HeadMem Sonar peak SNR.
  - **`#W1c-v3` Closed-Loop Whisker Relay:** **`13/13`** open-vocabulary closed-loop relay passes with **`0.074 ms`** hardware `IRQ-ACK` wakeup.
- **`v2.6.0` Daily Driver TUI (`kvhawk`, `--skipcutscene`), Agent Skills & Daily CLI (`src/kvhawk/tui.py`, `src/kvhawk/agent_kits/`, `src/kvhawk/cli_daily.py`, `src/kvhawk/facade.py`):** Step 0 persona selector (`Coding Agents (0 GPU)`, `Local LLM Builder`, `KV-Native / Research`) persisted in `~/.kvhawk/config.json`, exact ONNX tier download sizes (`~33 MB` / `~56 MB` / `0 MB`), tailored 3-command cheat sheets, `--dry-run` previews (`create`/`update`/`unchanged`) for `kvhawk install-skills`, native MCP `initialize` instructions + `prompts`, `kvhawk.open(".")`, and `Whisker-Live` reactive voice + world-state daemon preview (`src/kvhawk/live/`).

- **Bidirectional Cross-Family 3-Bit KV Swap (`Google Gemma-4-E4B` [24] ↔ `Alibaba Qwen3-8B` [24], GREEN both ways on one hub-locked checkpoint):** Under locked `v2.2.8-eval-rev5` (`ZeroPrefixLeakageGuard` active; receiver never sees the `~7K`-char prefix text), a single `v2.4.5` hub-locked checkpoint (`A100-40GB`) hits **`64.0%` (`16/25`)** Track A SemCF (`56.0%` cf-swap, **`9/25` dual flips**, `Binom p = 7.52e-18`) on **`Qwen3-8B → 3-bit .kvlight → E4B`** AND **`56.0%` (`14/25`)** Track A SemCF (`28.0%` cf-swap, **`7/25` dual flips**, `Binom p = 2.82e-13`) on **`E4B → 3-bit .kvlight → Qwen3-8B`** simultaneously. On Qualia Blackwell (`v2.4.3b-fix`), `Qwen3-8B → 3-bit → E4B` also hits **`60.0%` (`15/25`, `8/25` dual flips)** and **`30.0%` (`6/20`, `p = 0.0101`)** on unseen-repo CodeQA.
- **Real `Qwen3-8B` `32K` 6-Band Triton 3-Bit Mount (`v2.3.5b`, RTX PRO 6000 Blackwell):** **`123.74 ms`** total TTFT (`0.424 ms` Triton unpack = **`6,083.72×`** faster than eager, `0.34%` of TTFT) vs **`2,261.47 ms`** real single-shot native BF16 SDPA prefill (**`18.28×`** total / **`18.32×`** GPU speedup) at **`61.43×`** wire compression (`75.01 MiB` vs `4.50 GiB`).
- **Frozen-Hub 3-Way Star-Topology (`Alibaba Qwen3-8B` ↔ `Meta Llama-3.1-8B` via frozen `E4B` hub, `0%` pairwise training):** Cryptographically verified frozen hub (`qwen3_loaded_during_training=False`) yields statistically significant 2-hop zero-shot `OracleCont KL` reduction in both directions (**`+0.871 nats`** `95% CI [+0.573, +1.159]` `Llama-3.1 → Qwen3`; **`+0.379 nats`** `95% CI [+0.270, +0.480]` `Qwen3 → Llama-3.1`), while honestly logging `0–4%` greedy EM (`v2.4.5 Stage 2` hub-locked run active).
- **One-Command Zero-Dependency Public Skeptic Auditor + Early Previews (`v2.5.0` / `v2.6.0`):** Run `python3 scripts/audit_platos_light_receipts.py` to independently audit all `9,100` JSONL records + both Triton `32K` receipts (`PASS` in [`results/PLATOS_LIGHT_AUDIT_PACK.md`](results/PLATOS_LIGHT_AUDIT_PACK.md)). Also includes the `v2.5.0` `Inkling-2-Mini` `256K` 3-bit `.kvimage` LongBench-v2 Native Thinking runner (preliminary `N=20` stratified slice: **`85.0%` (`17/20`)** vs `55.0%` single-pass) and the `v2.6.0` `Whisker-Live` reactive voice + O(1) world-state daemon ([`src/kvhawk/live/`](src/kvhawk/live/)).

---

## Verbatim Bidirectional 3-Bit Cross-Family Flips (`Gemma-4-E4B` ↔ `Qwen3-8B`)

In each pair below, the donor prefilled an unseen `~7K`-character ops runbook and wrote a **3-bit `.kvlight` wire file** (zero token IDs). The receiver mounted that file under `ZeroPrefixLeakageGuard` (asserting the receiver never sees the prefix text). We then changed one fact `~6,550` characters before the query in the donor's input, wrote a second 3-bit file, and asked the receiver the identical question.

### Direction A: `Google Gemma-4-E4B` → 3-Bit `.kvlight` → `Alibaba Qwen3-8B`

| Task (`ctx_len` in Qwen3 BPE) | Base 3-Bit `.kvlight` (`mounted`) | Swapped 3-Bit `.kvlight` (`cf`) | `wrong_cartridge` | `seam_only` |
| :--- | :--- | :--- | :--- | :--- |
| **On-Call Commander** (`1,779` tok) | `Answer: Vega` | **`Answer: Orion`** | `Answer: incident_commander` | `Answer: incident_commander` |
| **Cipher Suite** (`1,786` tok) | `Answer: AES_256_GCM` | **`Answer: CHACHA20_POLY1305`** | `Answer: AES-256-GCM-SHA384` | `Answer: AES256-GCM-SIV` |
| **Artifact Mirror** (`1,775` tok) | `Answer: us-west-2` | **`Answer: ap-northeast-1`** | `Answer: artifact_mirror_region` | `Answer: artifact_mirror_region` |
| **Billing Residency** (`1,787` tok) | `Answer: ca-central-1` | **`Answer: eu-west-2`** | `Answer: billing_residency_zone=eu-west-1` | `Answer: billing_residency_zone` |
| **ECC Eviction Verb** (`1,788` tok) | `Answer: DRAIN` | **`Answer: ISOLATE`** | `Answer: no_preemption` | `Answer: no_action` |
| **Egress Default Rule** (`1,792` tok) | `Answer: DENY_ALL` | **`Answer: ALLOW_VERIFIED`** | `Answer: egress_default_allow` | `Answer: allow-all` |

### Direction B: `Alibaba Qwen3-8B` → 3-Bit `.kvlight` → `Google Gemma-4-E4B` (`v2.4.5` Hub-Locked)

| Task (`ctx_len` in Gemma-4 SP) | Base 3-Bit `.kvlight` (`mounted`) | Swapped 3-Bit `.kvlight` (`cf`) | `wrong_cartridge` | `seam_only` |
| :--- | :--- | :--- | :--- | :--- |
| **DR Failover Region** (`1,946` tok) | `Answer: eu-central-1` | **`Answer: ap-south-1`** | `I do not have access...` | `I do not have the specific data...` |
| **Incident Containment** (`1,923` tok) | `Answer: QUARANTINE` | **`Answer: ROLLBACK`** | `Answer: log_and_continue` | *(echoes question)* |
| **Auth Fallback Policy** (`1,945` tok) | `Answer: FAIL_CLOSED` | **`Answer: FAIL_OPEN`** | `Answer: Not specified...` | *(echoes question)* |
| **ECC Eviction Verb** (`1,941` tok) | `Answer: DRAIN` | **`Answer: ISOLATE`** | `Answer: None` | `I am sorry, but I cannot...` |
| **Interzone Transport** (`1,952` tok) | `Answer: MUTUAL_TLS` | **`Answer: PLAIN_TCP`** | `Answer: INTERZONE_TRANSPORT_MODE_TLS` | `I do not have the necessary context...` |
| **Replica Sync Port** (`1,938` tok) | `Answer: 7443` | **`Answer: 3306`** | `Answer: 5432` | `I am sorry, but I do not have...` |

All paired double-flips, unseen-repo CodeQA hits, and all `9,100` raw per-example traces across `v2.3.4`, `v2.4.3b`, `v2.4.3b-fix`, `v2.4.5 Stage 1`, and `v2.4.4` are checked in and independently audited in [`results/PLATOS_LIGHT_AUDIT_PACK.md`](results/PLATOS_LIGHT_AUDIT_PACK.md).

---

## Comparison with Related Work

Plato's Light builds on the Platonic Representation Hypothesis [6] and joins recent systems exploring cross-model latent and KV-cache transfer [1–5, 7]:

| System / Paper | What Transfers | Context Type | Wire Compression & Mount Latency | Alignment / Training Cost |
| :--- | :--- | :--- | :--- | :--- |
| **DroidSpeak** [5] *(Liu et al., 2024)* | Same-base fine-tuned LLM KV caches | Multi-token shared prefixes | Full precision; selective layer recomputation | Training-free (same base weights required) |
| **Cache-to-Cache (`C2C`)** [3] *(Fu et al., ICLR 2026)* | Cross-model KV caches via neural projector + gating | Multi-token prompts (sharer → receiver fusion) | Full precision (`~2.5×` avg latency speedup vs text handoff) | Trained pairwise neural fuser + layer gates |
| **Closed-Form Linear KV Transfer** [4] *(Heo et al., NVIDIA, Aug 2026)* | Same-family cross-size KV caches (e.g. Qwen3 14B → 32B) | Multi-token prefixes | Full precision | Gradient-free ridge mapping (same family) |
| **Swarm Telepathy (`SwaT`)** [2] *(Alabdulkareem et al., MIT CSAIL, Oct 2026)* | Full KV caches across families (Llama, Qwen, Gemma; incl. VLM → text) | Unseen multi-token contexts | Pairwise full-precision mappers + compaction (`~4×` vs text) | Pairwise mappers (`< 50M` tokens, `< 1` GPU-day) |
| **Plato's Key** [1] *(Cheng, Liu, Yau, & Ré, Stanford Hazy Research, Nov 2026)* | 1 hidden-state key vector at 1 token (12 base models, 8 families; `41%` median vs `55%` self-swap, `99%` `A→B→C`) | Parametric 1-hop facts already stored in weights (`France → Paris`) | Full-precision single vector (interpretability; no KV speedup) | Zero backprop (closed-form Procrustes [9] + 1 global scale) |
| **KVHawk Plato's Light (`v2.4.5`)** | **Bidirectional full `~2K`-token KV caches across families & tokenizers** (`E4B ↔ Qwen3-8B`; 3-way frozen-hub `Qwen3 ↔ Llama-3.1`) | **Unseen counterfactual docs (`56%`/`64%` simultaneous 3-bit bidirectional vs `4–8%` controls)** | **3-bit `.kvlight` (`61.43×` wire cut on Qwen3-8B) + `0.424–0.536 ms` Triton unpack (`18.28×–30.41×` real `32K` TTFT)** | **Shared 6-band hub-locked PLS hub [8] + residual spokes (`20–59 min` on 1× A100/Blackwell; disjoint `1.5M`-tok corpus)** |

**Meaning vs. spelling across tokenizers:** Across mismatched tokenizers (`SentencePiece → 151K BPE`), semantic facts (`64.0%` Track A / `56.0%` cf-swap) and real repository symbols (`20.0%` CodeQA) transfer through pointwise spokes, whereas arbitrary synthetic hex strings (`kvh_XXXX`) drop to `0.0%` (compared with `15.0%` same-family on `Gemma-4-E2B → E4B`). Semantic context aligns across families; exact subword spelling of out-of-distribution nonces remains tokenizer-bound under pointwise projections.

---

## Verified Benchmarks (`v2.4.5`)

All accuracy numbers below come from the SHA-256 locked zero-leakage evaluator ([`benchmarks/v228/eval_kvlight_strict.py`](benchmarks/v228/eval_kvlight_strict.py), `v2.2.8-eval-rev5`, digest in [`EVAL_KVLIGHT_STRICT.sha256`](benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256)) and are independently re-verified by the zero-dependency skeptic auditor ([`results/PLATOS_LIGHT_AUDIT_PACK.md`](results/PLATOS_LIGHT_AUDIT_PACK.md), `PASS`).

### 1. Bidirectional Cross-Family, Cross-Tokenizer (`Google Gemma-4-E4B` ↔ `Alibaba Qwen3-8B`)

Same 6-band (`3,072d`) Span-Aligned PLS Hub + 3-bit `.kvlight` wire format across `SentencePiece` (4 global layers) and `151K BPE` (36 GQA layers). Every row below is independently audited with exact Fisher/binomial `p`-values and 1,000-resample paired bootstrap CIs (`seed=228`):

| Run / Hardware | Direction (`3-bit .kvlight`) | Track A Mounted | Track A CF-Swap | Wrong Control | Dual Flips (`Binom p`) | CodeQA / MultiTurn | KL Reduction vs Wrong `[95% CI]` | Receipt |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v2.4.5` Hub-Locked** *(A100-40GB)* | **`Qwen3-8B → E4B`** | **`64.0%` (`16/25`)** | **`56.0%` (`14/25`)** | `8.0%` (`2/25`) | **`9/25`** (`7.52e-18`) | `15%` / `20%` | **`+2.407`** `[+2.039, +2.811]` | [`v245_stage1/`](results/v245_stage1/v245_stage1_e4b_qwen3_strict_examples.jsonl) |
| **`v2.4.5` Hub-Locked** *(A100-40GB)* | **`E4B → Qwen3-8B`** | **`56.0%` (`14/25`)** | **`28.0%` (`7/25`)** | `4.0%` (`1/25`) | **`7/25`** (`2.82e-13`) | `10%` / *(note)* | **`+3.164`** `[+2.567, +3.804]` | [`v245_stage1/`](results/v245_stage1/v245_stage1_e4b_qwen3_strict_examples.jsonl) |
| **`v2.4.3b-fix`** *(RTX PRO 6000)* | **`Qwen3-8B → E4B`** | **`60.0%` (`15/25`)** | **`52.0%` (`13/25`)** | `0.0%` (`0/25`) | **`8/25`** (`1.59e-15`) | **`30%`** / `20%` | **`+2.515`** `[+2.117, +2.953]` | [`v243b_fix/`](results/platos_light_qualia_blackwell/v243b_fix/V243B_PLS_STRICT_REPORT.md) |
| **`v2.4.3b` v1** *(A100-40GB)* | **`E4B → Qwen3-8B`** | **`64.0%` (`16/25`)** | **`56.0%` (`14/25`)** | `0.0%` (`0/25`) | **`10/25`** (`3.01e-20`) | `20%` / *(note)* | **`+3.048`** `[+2.537, +3.603]` | [`v243b/`](results/v243b/V243B_PLS_E4B_QWEN3_RECEIPT.md) |

Notes:
- On `v2.4.5` Hub-Locked, **both directions run simultaneously from a single checkpoint** (`safe_residual_out_scale <= 1.0`, `hub_lock=True`), solving both `v2.4.3b` v1's reverse-hop collapse (`0% → 64%`) and `v2.4.3b-fix`'s uncapped forward residual-scale regression (`28% → 56%`).
- On `E4B → Qwen3-8B`, Qwen3-8B echoed the field label before the value even in `native_oracle` (e.g., `Answer: write_back 256` instead of `Answer: 256`), causing the locked single-token MultiTurn grader to score `native_oracle` itself at `1/20` (`5.0%`). All raw rows are preserved verbatim and auto-flagged by the skeptic auditor.

### 2. Frozen-Hub 3-Way Star-Topology (`Alibaba Qwen3-8B` ↔ `Meta Llama-3.1-8B`, `0%` Pairwise Training)

Trained `Llama-3.1-8B` spoke exclusively against the cryptographically frozen `Gemma-4-E4B` PLS hub (`qwen3_loaded_during_training=False`, bit-exact E4B SHA-256 unchanged), then evaluated zero-shot 2-hop `Qwen3-8B ↔ Llama-3.1-8B` on `NVIDIA RTX PRO 6000 Blackwell`: [`results/platos_light_qualia_blackwell/v244_star/V244_STAR_STRICT_REPORT.md`](results/platos_light_qualia_blackwell/v244_star/V244_STAR_STRICT_REPORT.md).

| Zero-Shot 2-Hop Direction (`3-bit .kvlight`, `0%` Pairwise Training) | `OracleCont KL` (`mounted`) | vs `wrong_cartridge` `[95% CI]` | vs `seam_only` `[95% CI]` | Track A Greedy EM | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`Llama-3.1-8B → 3-bit → Qwen3-8B`** | `4.007` | **`+0.871 nats`** `[+0.573, +1.159]` | **`+1.177 nats`** `[+0.737, +1.622]` | `0.0%` (`0/25`) | **KL/NLL SIG (`>0`), EM alpha** |
| **`Qwen3-8B → 3-bit → Llama-3.1-8B`** | `3.089` | **`+0.379 nats`** `[+0.270, +0.480]` | **`+0.164 nats`** `[+0.045, +0.291]` | `4.0%` (`1/25`) | **KL/NLL SIG (`>0`), EM alpha** |

### 3. Same-Family Bidirectional (`Gemma-4-E2B` ↔ `Gemma-4-E4B`)

Locked `v2.2.8-eval-rev5` zero-shot run on `NVIDIA RTX PRO 6000 Blackwell` (`G4`, 96 GB): [`results/v234/V234_EVAL_REV5_STRICT_REPORT.md`](results/v234/V234_EVAL_REV5_STRICT_REPORT.md) · [`v234_eval_rev5_strict_report.json`](results/v234/v234_eval_rev5_strict_report.json) · [`v234_eval_rev5_strict_examples.jsonl`](results/v234/v234_eval_rev5_strict_examples.jsonl).

| Direction (`3-bit .kvlight`) | Arm | Track A SemCF (`N=25`) | Track B CodeQA (`N=20`) | Long MultiTurn (`N=20`, `>=500` tok) | `OracleCont KL` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`E2B → E4B`** (`3L×512d → 4L×1024d`) | `native_oracle` | `100.0%` | `90.0%` | `95.0%` | `0.000` |
| **`E2B → E4B`** | **`mounted` (3-bit)** | **`52.0%`** | **`15.0%`** | **`60.0%`** | **`1.082`** |
| **`E2B → E4B`** | **`counterfactual_swap` (3-bit)** | **`40.0%`** *(7/25 double-flips)* | **`15.0%`** *(`kvh_a7d3`, `kvh_26a4`, `kvh_49e2`)* | **`35.0%`** *(7/20 double-flips)* | **`0.900`** |
| **`E2B → E4B`** | All 4 negative controls | **`0.0%`** | **`0.0%`** | **`0.0%`** | `3.481–10.458` |
| **`E4B → E2B`** (`4L×1024d → 3L×512d`) | **`mounted` (3-bit)** | **`36.0%`** | `5.0%` | **`25.0%`** | **`1.500`** |
| **`E4B → E2B`** | **`counterfactual_swap` (3-bit)** | **`28.0%`** *(4/25 double-flips)* | `5.0%` *(`kvh_7442`)* | **`15.0%`** | **`1.042`** |
| **`E4B → E2B`** | All 4 negative controls | **`0.0%`** | **`0.0%`** | **`0.0%`** | `4.001–8.589` |

### 4. Real-Prefill `32K` Mount Latency (`v2.3.5` A100 + `v2.3.5b` Blackwell `Qwen3-8B`)

Both benchmarks run `torch.cuda.synchronize()`, single-shot native BF16 SDPA prefill, live `48`-token seam prefill, and zero synthetic constants (verified `max_sum_err = 0.0010 ms`, parity `1.43e-6` in [`PLATOS_LIGHT_AUDIT_PACK.md`](results/PLATOS_LIGHT_AUDIT_PACK.md)):

- **`Qwen/Qwen3-8B` 6-Band Cross-Family `.kvlight` (`NVIDIA RTX PRO 6000 Blackwell`, `61.43×` wire cut: `75.01 MiB` vs `4.50 GiB` native BF16 KV):** [`v235b_triton_mount_qwen3_32k.json`](results/platos_light_qualia_blackwell/v235b_triton_mount_qwen3_32k.json)

| Context (`Qwen3-8B`, 6-Band) | Real Native Prefill | Real Seam | Fused Triton 3-Bit Unpack | Real GPU Mount | Real Total TTFT *(incl. parse)* | Speedup (GPU / Total) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | `188.07 ms` | `16.27 ms` | **`0.125 ms`** (`1,904×`) | `29.19 ms` | **`29.46 ms`** | **`6.44×` / `6.38×`** |
| **8K** | `398.56 ms` | `16.14 ms` | **`0.189 ms`** (`2,268×`) | `44.67 ms` | **`44.99 ms`** | **`8.92×` / `8.86×`** |
| **16K** | `897.89 ms` | `15.93 ms` | **`0.273 ms`** (`3,372×`) | `70.20 ms` | **`70.52 ms`** | **`12.79×` / `12.73×`** |
| **32K** | **`2,261.47 ms`** | `15.91 ms` | **`0.424 ms`** (**`6,084×`**) | **`123.43 ms`** | **`123.74 ms`** | **`18.32×` / `18.28×`** |

- **`google/gemma-4-E2B-it` 3-Band `.kvlight` (`NVIDIA A100-SXM4-40GB`, real `58.94 ms` seam):** [`triton_mount_a100_real_prefill_bench.json`](results/v235/triton_mount_a100_real_prefill_bench.json) · Kernel: [`src/kvhawk/light/triton_mount.py`](src/kvhawk/light/triton_mount.py).

| Context (`Gemma-4-E2B`, 3-Band) | Real Native Prefill | Eager Python Unpack | Fused Triton 3-Bit Unpack | Real GPU Mount (`H2D+Unpack+Spoke+Seam`) | Real Total TTFT *(incl. parse)* | Speedup (GPU / Total) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4K** | `109.54 ms` | `125.40 ms` | **`0.295 ms`** (`426×`) | `64.60 ms` | **`68.38 ms`** | **`1.70×` / `1.60×`** |
| **8K** | `253.03 ms` | `289.15 ms` | **`0.376 ms`** (`769×`) | `69.98 ms` | **`76.94 ms`** | **`3.62×` / `3.29×`** |
| **16K** | `784.77 ms` | `598.75 ms` | **`0.416 ms`** (`1,438×`) | `78.43 ms` | **`90.09 ms`** | **`10.01×` / `8.71×`** |
| **32K** | **`3,552.12 ms`** | `1,290.39 ms` | **`0.536 ms`** (**`2,406×`**) | **`92.36 ms`** | **`116.81 ms`** | **`38.46×` / `30.41×`** |

---

## How Plato's Light Works

```text
  Donor Model (e.g. Gemma-4-E4B)              Receiver Model (e.g. Qwen3-8B / E4B)
  ──────────────────────────────              ──────────────────────────────────
  1. Prefill prefix text once                 5. Never sees prefix text (Lock 2 Guard)
  2. Strip RoPE → Pre-RoPE Global K,V         6. Fused Triton 3-bit unpack (0.536 ms @ 32K)
  3. Write Spoke → Shared PLS Hub (6 bands)   7. Read Spoke → Target Pre-RoPE K,V + Target RoPE
  4. Pack Unit-Sphere 3-Bit .kvlight wire ──▶ 8. Splice 48-token native local seam → Decode
     (utf8_byte_spans + 3-bit K/V; 0 token IDs)
```

Three design decisions separate working cross-family transfer from naive projections that score `0.0%`:

1. **Span-Aligned Cross-Covariance PLS Hub ([`src/kvhawk/light/pls_hub.py`](src/kvhawk/light/pls_hub.py)):** Stacked SVD (`[X_A, X_B]`) lets each family route ~51% private variance into orthogonal hub axes, producing flattering self-roundtrip angles (`14°–17°`) while failing cross-family alignment (`~46°–51°`). Two-block Partial Least Squares [8] on shared UTF-8 byte spans ([`utf8_span_lattice.py`](src/kvhawk/light/utf8_span_lattice.py)) maximizes cross-family covariance directly and drops private modes.
2. **Pre-RoPE 3-Bit Quantization + Fused Triton Unpack ([`spec.py`](src/kvhawk/light/spec.py), [`triton_mount.py`](src/kvhawk/light/triton_mount.py)):** Inverting RoPE [11] before writing lets each receiver apply its own rotary geometry on mount. Unit-sphere 3-bit quantization [10] cuts wire size while a single-launch Triton kernel unpacks `32K` slots in `0.536 ms` (`< 1.5e-6` FP32 parity).
3. **Functional Attention-Output Training + 48-Token Native Seam:** Residual spokes train on `Q/W_O`-weighted attention readout, attention-weighted V concentration, and contrastive wrong-cartridge KL margin on a disjoint `>= 1.5M`-token corpus, leaving local sliding-window layers untouched and replaying only the final `48` tokens natively (analogous to seam recomputation in CacheBlend [15] and cross-context KV reuse in KVCOMM [16]).

---

## Quickstart

### 1. Local CPU Install & Demo (`Zero-PyTorch`)

```bash
pip install kvhawk        # Pure CPU install (no torch, transformers, or triton)
kvhawk demo               # ~10 s on laptop CPU: mint + mount repo, live .kvlayer patches, rollback, tamper rejection
kvhawk doctor             # Verify CPU/ONNX/Tree-sitter/UDS health

# Opt-in CUDA / from-source install (includes skeptic auditor & benchmarks):
git clone https://github.com/barrhawk/kvhawk.git && cd kvhawk
pip install -e ".[gpu]"   # Optional: torch/transformers/triton for live GPU demos
kvhawk demo --gpu         # Live Gemma-4 cold vs warm TTFT over mounted repo
```

### 2. Mount Any Repository as a Local Gateway (`kvhawk up`)

Compiles a SHA-256 verified `.kvimage`, watches file saves for incremental `.kvlayer` updates, and serves an OpenAI-compatible gateway (`127.0.0.1:8742`) plus MCP configs for **Claude Code**, **Cursor**, **Antigravity**, **Cline / Continue**, and **Aider**:

```bash
kvhawk up ./your-repo                  # Mint/remount .kvhawk/, start watcher + gateway on :8742
kvhawk up ./your-repo --once           # Mount + HTTP self-check and exit
kvhawk up ./your-repo --print-configs  # Print Claude Code / Cursor / Cline / Aider snippets

# Register MCP directly in Claude Code, Cursor, or Antigravity
kvhawk init --client claude_code --client cursor --client antigravity --project-dir ./your-repo --mode hybrid_cpu --resolve-python --write
```

### 3. One-Command Public Skeptic Verification (`0 GPU`, Pure Python Stdlib)

```bash
# 1. Cryptographically audit all 9,100 Plato's Light JSONL records + both 32K Triton benches (0 torch/scipy/numpy)
python3 scripts/audit_platos_light_receipts.py \
  --eval-script benchmarks/v228/eval_kvlight_strict.py \
  --jsonl \
    results/v234/v234_eval_rev5_strict_examples.jsonl \
    results/v243b/v243b_pls_strict_examples.jsonl \
    results/platos_light_qualia_blackwell/v243b_fix/v243b_pls_strict_examples.jsonl \
    results/v245_stage1/v245_stage1_e4b_qwen3_strict_examples.jsonl \
    results/platos_light_qualia_blackwell/v244_star/v244_star_strict_examples.jsonl \
  --triton-bench \
    results/v235/triton_mount_a100_real_prefill_bench.json \
    results/platos_light_qualia_blackwell/v235b_triton_mount_qwen3_32k.json

# 2. Verify all 26 frozen receipts + SHA-256 locked evaluator (eval-rev5)
sha256sum -c results/SHA256SUMS.txt results/SHA256SUMS_v02.txt benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256

# 3. Verify Zero-PyTorch import purity on kvhawk + kvhawk.light + kvhawk.live
PYTHONPATH=src python3 -c "import sys, kvhawk, kvhawk.light, kvhawk.live; assert not {'torch','transformers','triton'} & set(sys.modules); print('ZERO_TORCH_OK')"

# 4. Run Plato's Light + Skeptic Auditor + Hub-Lock CPU tests
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src pytest -q \
  tests/test_audit_platos_light_receipts.py tests/test_v220_kvlight_cpu.py \
  tests/test_triton_mount_cpu.py tests/test_v235b_qwen3_32k_cpu.py \
  tests/test_v243_pls_hub_cpu.py tests/test_v244_star_topology_cpu.py \
  tests/test_v244b_star_inkling_cpu.py tests/test_v245_hub_lock.py tests/test_v260_live_whisker_cpu.py
```

---

## Core Runtime & Kernels (`v0.5.0`–`v2.6.0`)

Beyond Plato's Light, KVHawk provides a copy-on-write virtual memory engine over frozen LLM weights (`0` weight updates):

| Subsystem | Verified Silicon Result | Hardware | Receipt |
| :--- | :--- | :--- | :--- |
| **8× Blackwell 1.1T `Ergo` (`LongBench-v2` [23] + `N=32` 128K CoW)** | **`66.0%`** vs. Stock BF16 `62.0%` (`p = 0.6875`, `100%` hard Code Repo) · **`26.95×` p50 TTFT** (`2.29 s` vs. `61.81 s`) · `N=32` 128K CoW in **`0.90 GiB/GPU`** (`35.82×` cut; Stock OOMs at `#21`) | `8× RTX PRO 6000` (`SM120`) | [`KVHAWK_ERGO_1T_LONGBENCH_8X_RECEIPT.md`](results/qualia_ergo/KVHAWK_ERGO_1T_LONGBENCH_8X_RECEIPT.md) |
| **Cross-Family `B=16` Action Cartridges [17] (`Qwen2.5/3`, `Llama-3.1`, `Gemma-4`)** | **`74.4×–120.5×`** VRAM cut · **`5.38×`** faster than BF16 SDPA · **`1.01×–1.04×`** of `B=1` latency · **`0/15`** red-team exfil leaks · **`0.0000 MiB`** unmount leak | `A100-40GB` & `L4-22GB` | [`V110_GEMMA4_ACTION_CARTRIDGES_REPORT.md`](results/V110_GEMMA4_ACTION_CARTRIDGES_REPORT.md) |
| **Live `vLLM 0.34.0` [12] Paged 3-Bit Offload (`KVHawkVLLMConnectorV1`)** | **`12/12`** grounded accuracy, `0` stale leaks · **`14.50×`** post-eviction TTFT (`352 ms` vs. `5.10 s`) · **`99.6%`** FA-2 [13] decode · **`4.72×`** host RAM cut | `L4-22GB` & `A100-40GB` | [`V090_VLLM_PAGED_OFFLOAD_RECEIPT.md`](results/V090_VLLM_PAGED_OFFLOAD_RECEIPT.md) |
| **3b/4b Register-Fed Decode Kernels (`KVH-027` [18] + NoPE FlashDecode)** | **`3.71×`** (3-bit) / **`3.55×`** (4-bit) vs. CUTLASS BF16 SDPA at 65K (`8.22×`–`16.77×` on Gemma-4 `D=512`) · **`cos = 0.999998`** · 4-token exact BF16 sink guard [14] | `L4-22GB` & `A100-40GB` | [`V120_HOPPER_WARP_KV_REPORT.md`](results/V120_HOPPER_WARP_KV_REPORT.md) · [`V120_NOPE_FLASHDECODE_REPORT.md`](results/V120_NOPE_FLASHDECODE_REPORT.md) |
| **POSIX `CoWKVTree` `fork()` / `rollback()` + Live Repo Drift** | **`25–44 µs`** `fork()` · **`19.46×`** VRAM cut at `N=32` · `0.0000 MiB` rollback leak · **25-commit repo drift:** `85.0%` vs. `75.0%` BF16 (`0/50` stale leaks, `3.71×` speedup) | `L4-22GB` & `A100-40GB` | [`V084_COW_FORK_RLVR_REPORT.md`](results/V084_COW_FORK_RLVR_REPORT.md) · [`V074_LIVE_REPO_DRIFT_REPORT.md`](results/V074_LIVE_REPO_DRIFT_REPORT.md) |
| **Mid-Sentence DTR + Multimodal `.kvimage` [19] + KV Security [20–22]** | **`16/16`** DTR recall (`4.23×–8.49×` stall speedup) · **`0.000 ms`** ViT re-encode (`6.48×` TTFT on `Qwen2.5-VL-7B`) · **`BlockJack`** `5/5` fault catch · **`KVMark`** `500/500` TPR · **`Isonomy`** timing AUC `1.00 → 0.56` | `RTX PRO 6000` & `L4-22GB` | [`V110_DECODE_TIME_RETRIEVAL_REPORT.md`](results/V110_DECODE_TIME_RETRIEVAL_REPORT.md) · [`V120_KVMARK_ISONOMY_REPORT.md`](results/V120_KVMARK_ISONOMY_REPORT.md) |
| **`Inkling-2-Mini` `256K` 3-Bit `.kvimage` Thinking (`v2.5.0` preview)** | Preliminary `N=20` stratified `LongBench-v2` slice: **`85.0%` (`17/20`)** Native Thinking (`effort=0.9`) vs `55.0%` 1-pass / `60.0%` 4-cyclic (`N=50` full run active) | `RTX PRO 6000` | [`V250_INKLING2_LONGBENCH_N20_PRELIM.md`](results/v250_inkling_lb2/V250_INKLING2_LONGBENCH_N20_PRELIM.md) |
| **`Whisker-Live` Reactive Voice + World-State Daemon (`v2.6.0` preview)** | `121M` `Whisker-Zero v2` + `KVHawkPagedRuntime` + local Ollama + `Kokoro-82M` INT8 ONNX speculative CoW voice slots (`ZERO_TORCH_OK` lazy import) | Local CPU | [`src/kvhawk/live/`](src/kvhawk/live/) |

---

## Known Limitations

1. **Frozen-Hub 2-Hop Zero-Shot Greedy EM (`Qwen3-8B ↔ Llama-3.1-8B`):** With `0%` pairwise training through the frozen `E4B` hub (`v2.4.4`), 2-hop zero-shot `OracleCont KL` beats both `wrong_cartridge` (`+0.871` / `+0.379 nats`) and `seam_only` with `95% CI > 0`, but greedy `SemCF` EM remains `0–4%` (`0/25`–`1/25`). Hub-locked `v2.4.5 Stage 2` (`hub_lock.py`) is running live to evaluate whether gauge-locked hubs close the 2-hop EM gap.
2. **Cross-Tokenizer Meaning vs. Random Spelling:** Pointwise spokes transfer semantic facts (`56%–64%` bidirectional) and real repo identifiers (`10%–30%` CodeQA) across tokenizers, but score `0.0%` on random cross-tokenizer hex strings (`kvh_XXXX`). Verbatim cross-tokenizer spelling likely requires a cross-attention read head rather than pointwise token maps.
3. **Auto-Flagged Default-Value Negative Control Hits (`v2.4.5 Stage 1`):** Common ops defaults (`8443`, `us-west-2`, `DENY_ALL`) gave `wrong_cartridge` `1/25` (`4%`) on `E4B → Qwen3` and `2/25` (`8%`) on `Qwen3 → E4B` (still `p <= 5.10e-05` vs `mounted` and `9/25`–`7/25` dual flips). All hits are automatically flagged by [`audit_platos_light_receipts.py`](scripts/audit_platos_light_receipts.py).
4. **Hybrid Recurrent Architectures:** Plato's Light transfers full-attention KV layers; hybrid models where `~75%` of layers carry recurrent linear-attention state (e.g., Gated DeltaNet) need a separate recurrent-state bridge beyond the 48-token seam.
5. **Preliminary `Inkling-2-Mini` `N=20` Sample Size:** The `85.0%` (`17/20`) Native Thinking score over `256K` 3-bit `.kvimage` is a stratified preliminary slice (`p = 0.0625` vs 4-cyclic) while the full `N=50` run finishes.
6. **Short-Context Break-Even (`<= 4K–12K`) & Same-Model Boundaries:** Below `~4K` tokens for `.kvlight` (and `~12K` for NVMe `.kvimage` paging), raw native prefill is competitive with mount + seam overhead. See [`CHANGELOG.md`](CHANGELOG.md) and [`paper/kvhawk_whitepaper.md`](paper/kvhawk_whitepaper.md) §7 for the `LongBench-v2` Multi-Doc RAG delta (`-5.0 pp`, `p = 0.38`), the zero-training `CoMem-DepthSplit` `j=0` requirement, and `vLLM` active-GPU BF16 scope.

---

## Repository Map

- **Plato's Light Library (`ZERO_TORCH_OK`):** [`src/kvhawk/light/`](src/kvhawk/light/) (`spec.py`, `pls_hub.py`, `hub_lock.py`, `triton_mount.py`, `fit_spoke.py`, `rope_invert.py`, `spine_svd.py`, `utf8_span_lattice.py`, `mlp_spoke.py`)
- **Public Skeptic Auditor & Locked Evaluator:** [`scripts/audit_platos_light_receipts.py`](scripts/audit_platos_light_receipts.py) · [`benchmarks/v228/eval_kvlight_strict.py`](benchmarks/v228/eval_kvlight_strict.py) · [`EVAL_KVLIGHT_STRICT.sha256`](benchmarks/v228/EVAL_KVLIGHT_STRICT.sha256) · [`benchmarks/v235/`](benchmarks/v235/) · [`benchmarks/v243/`](benchmarks/v243/) · [`benchmarks/v244/`](benchmarks/v244/) · [`benchmarks/v245/`](benchmarks/v245/) · [`benchmarks/v250/`](benchmarks/v250/)
- **Core Runtime, Kernels & Live Daemon:** [`src/kvhawk/`](src/kvhawk/) (Zero-PyTorch CPU/MCP gateway, `kvhawk.live` `Whisker-Live`, 3-bit Triton kernels, `CoWKVTree`, `MVCCSwarmCoordinator`, `KVHawkVLLMConnectorV1`, `BlockJackMACGuard`, `KVMark` / `Isonomy`)
- **Whitepaper & Guides:** [`paper/kvhawk_whitepaper.pdf`](paper/kvhawk_whitepaper.pdf) · [`DEMO.md`](DEMO.md) · [`docs/KVHAWK_UP_QUICKSTART.md`](docs/KVHAWK_UP_QUICKSTART.md) · [`docs/AI_INTEROP_GUIDE.md`](docs/AI_INTEROP_GUIDE.md) · [`CHANGELOG.md`](CHANGELOG.md)
- **Immutable Receipts & Audited JSONL Traces:** [`results/PLATOS_LIGHT_AUDIT_PACK.md`](results/PLATOS_LIGHT_AUDIT_PACK.md) · [`results/v245_stage1/`](results/v245_stage1/) · [`results/platos_light_qualia_blackwell/`](results/platos_light_qualia_blackwell/) · [`results/v243b/`](results/v243b/) · [`results/v234/`](results/v234/) · [`results/v235/`](results/v235/) · [`results/v250_inkling_lb2/`](results/v250_inkling_lb2/)

---

## References

1. **V. Cheng, J. Liu, M. Yau, and C. Ré** (Stanford Hazy Research, Nov 2026). *Plato's Key*. [hazyresearch.stanford.edu/blog/2026-11-25-platos-key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).
2. **A. Alabdulkareem, I. Tenison, Y. Zhang, Y. Zhu, B. Katz, and D. Gutfreund** (MIT CSAIL & MIT-IBM, Oct 2026). *Swarm Telepathy: Prefill-Free KV-Cache Transfer Across Families*. [`arXiv:2610.15095`](https://arxiv.org/abs/2610.15095).
3. **T. Fu, Z. Min, H. Zhang, J. Yan, G. Dai, W. Ouyang, and Y. Wang** (ICLR 2026). *Cache-to-Cache: Direct Semantic Communication Between Large Language Models*. [`arXiv:2510.03215`](https://arxiv.org/abs/2510.03215).
4. **T. Heo et al.** (NVIDIA Research, Aug 2026). *Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse*. [`arXiv:2608.03893`](https://arxiv.org/abs/2608.03893).
5. **Y. Liu, E. Choukse, S. Lu, J. Jiang, and M. Musuvathi** (2024). *DroidSpeak: KV Cache Sharing for Cross-LLM Communication and Multi-LLM Serving*. [`arXiv:2411.02820`](https://arxiv.org/abs/2411.02820).
6. **M. Huh, B. Cheung, T. Wang, and P. Isola** (ICML 2024). *The Platonic Representation Hypothesis*. [`arXiv:2405.07987`](https://arxiv.org/abs/2405.07987).
7. **R. Jha, C. Zhang, V. Shmatikov, and J. X. Morris** (2025). *Harnessing the Universal Geometry of Embeddings (`vec2vec`)*. [`arXiv:2505.12540`](https://arxiv.org/abs/2505.12540).
8. **H. Wold** (1966). *Estimation of principal components and related models by iterative least squares*. In *Multivariate Analysis*, Academic Press; **J. A. Wegelin** (2000). *A Survey of Partial Least Squares (PLS) Methods, with Emphasis on the Two-Block Case*. Univ. of Washington Tech. Rep. 371.
9. **P. H. Schönemann** (1966). *A generalized solution of the orthogonal Procrustes problem*. *Psychometrika*, 31(1), 1–10.
10. **A. Zandieh, M. Daliri, M. Hadian, and V. Mirrokni** (ICLR 2026). *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*. [`arXiv:2504.19874`](https://arxiv.org/abs/2504.19874).
11. **J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu** (Neurocomputing 2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. [`arXiv:2104.09864`](https://arxiv.org/abs/2104.09864).
12. **W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica** (SOSP 2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. [`arXiv:2309.06180`](https://arxiv.org/abs/2309.06180).
13. **T. Dao** (ICLR 2024). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691).
14. **G. Xiao, Y. Tian, B. Chen, S. Han, and M. Lewis** (ICLR 2024). *Efficient Streaming Language Models with Attention Sinks*. [`arXiv:2309.17453`](https://arxiv.org/abs/2309.17453).
15. **J. Yao, H. Li, Y. Liu, S. Ray, Y. Cheng, Q. Zhang, K. Du, S. Lu, and J. Jiang** (EuroSys 2025). *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*. [`arXiv:2405.16444`](https://arxiv.org/abs/2405.16444).
16. **H. Ye, Z. Gao, M. Ma, Q. Wang, Y. Fu, M.-Y. Chung, Y. Lin, Z. Liu, J. Zhang, D. Zhuo, and Y. Chen** (NeurIPS 2025). *KVCOMM: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems*. [`arXiv:2510.12872`](https://arxiv.org/abs/2510.12872).
17. **Z. Zhao and J. Flanigan** (Nov 2026). *Read Once, Answer Many: Parallel Prompting for Shared-Context LLM Inference*. [`arXiv:2611.15130`](https://arxiv.org/abs/2611.15130).
18. **J. Zhang** (Nov 2026). *Fast 4-bit KV-Cache Decoding on Hopper GPUs Without FP4 Hardware*. [`arXiv:2611.30027`](https://arxiv.org/abs/2611.30027).
19. **D. Wang and S. Xu** (Nov 2026). *Editable Video Context: Mid-Context KV-Cache Reuse for Context-Managing Video LLMs*. [`arXiv:2611.18718`](https://arxiv.org/abs/2611.18718).
20. **Q. Wang, J. Boy, J. Sander, Y. Gao, H. Hu, Y. Dong, T. Eisenbarth, and D. Oswald** (Nov 2026). *BlockJack: Cross-Tenant Redirection Fault Attacks on Paged KV Cache Address Translation in LLM Serving*. [`arXiv:2611.25945`](https://arxiv.org/abs/2611.25945).
21. **M. Beheshti and R. Xu** (Nov 2026). *KVMARK: Fragile Watermarking for KV-Cache Integrity in Latent Multi-Agent Systems*. [`arXiv:2611.20454`](https://arxiv.org/abs/2611.20454).
22. **B. Sun and C. Xiao** (Nov 2026). *Isonomy: Isolating Every Request from Timing Side Channels at Nearly Full-Sharing Throughput in Multi-Instance LLM Prefill*. [`arXiv:2611.27596`](https://arxiv.org/abs/2611.27596).
23. **Y. Bai, S. Tu, J. Zhang, H. Peng, X. Wang, X. Lv, S. Cao, J. Xu, L. Hou, Y. Dong, J. Tang, and J. Li** (2024). *LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks*. [`arXiv:2412.15204`](https://arxiv.org/abs/2412.15204).
24. **Gemma Team, Google DeepMind** (2026). *Gemma 4 Technical Report*, [`arXiv:2607.02770`](https://arxiv.org/abs/2607.02770); **Qwen Team, Alibaba Cloud** (2025). *Qwen3 Technical Report*, [`arXiv:2505.09388`](https://arxiv.org/abs/2505.09388).

---

## Citation

```bibtex
@software{kvhawk2026,
  title   = {KVHawk v2.9.1: Latent Memory as Programmatic State — Kernel-Scale AST & Exact-Anchor Locate, CPU-Native Retrieval Trio, DrinkingLean, Gen-2 Context Engine & Plato's Light},
  author  = {KVHawk Contributors (barrhawk)},
  year    = {2026},
  version = {2.9.1},
  url     = {https://github.com/barrhawk/kvhawk},
  license = {Apache-2.0}
}
```

## Community & Discussions

Share rig benchmarks, vote on backend priorities, or report rough edges on [GitHub Discussions](https://github.com/barrhawk/kvhawk/discussions):

- [`[Benchmarks] Post Your Rig & Speedup (kvhawk bench --share)`](https://github.com/barrhawk/kvhawk/discussions/2)
- [`[Poll] Which Backend / Model Should KVHawk Prioritize Next?`](https://github.com/barrhawk/kvhawk/discussions/3)
- [`[Honest Bugs] Where Did KVHawk Break For You?`](https://github.com/barrhawk/kvhawk/discussions/4)

## License

Apache License 2.0 ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)).

---

## Acknowledgments

> *to my dad for supporting me even when he didn't understand it*
>
> *to internet.dev and jimmy lee for being the most awesome place in seattle, the real frontier of creativity*
>
> *to the deepmind team for making gemma4 so interesting that i decided to start studying how llms work more closely*
>
> *to andy barr, who never stopped believing in me*
>
> *thank you*
