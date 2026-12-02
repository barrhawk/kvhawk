# KVHawk — Apple Silicon / macOS Quickstart

Run KVHawk's full **Tier-3 + Tier-1.5 Zero-PyTorch Virtual-Memory Engine** natively on Apple Silicon (`M1` / `M2` / `M3` / `M4`) with **zero CUDA, zero PyTorch, and zero Triton dependencies**, and wire it directly into **Claude Code, Cursor, Antigravity, or Codex CLI**.

> **Related Guides:**
> - [**`AI_INTEROP_GUIDE.md`**](AI_INTEROP_GUIDE.md) — `MCP 2024-11-05` client wiring, shared `kvhawkd` UDS/HTTP daemon, multi-repo mounting, and exact tool schemas (including opt-in `--enable-kv-edit`).
> - [**`AGENT_PROMPT_SNIPPETS.md`**](AGENT_PROMPT_SNIPPETS.md) — drop-in rules for `CLAUDE.md`, `.cursorrules`, and `AGENTS.md` so coding agents check KVHawk before blind `grep`.
> - [**`RESEARCH_ROADMAP_V05.md`**](RESEARCH_ROADMAP_V05.md) — next-gen GPU/Metal roadmap (`26B-A4B` experts-only NVFP4 + Apple Silicon MLX/Metal `.kvlayer` swap).

---

## 1. Prerequisites

- **Hardware:** Apple Silicon Mac (`M1` / `M2` / `M3` / `M4`) or Linux/Windows CPU host
- **Python:** **`3.11`, `3.12`, or `3.13`** *(recommended: pin Python `3.12` or `3.13` via `uv` or `brew` — `onnxruntime` prebuilt wheels can lag on Python `3.14`)*
- **Runtime footprint:** Lightweight CPU/ONNX/Tree-sitter dependencies only (`numpy`, `onnxruntime`, `tokenizers`, `watchdog`, `huggingface_hub`, `tree-sitter`, `tree-sitter-language-pack`).

---

## 2. Install & Verify (`~30s`)

```bash
# Clone repository (or install directly once PyPI release is published: pip install kvhawk)
git clone https://github.com/barrhawk/kvhawk.git && cd kvhawk

# Option A: uv (recommended — pins Python 3.12 automatically)
uv venv .venv-kvhawk --python 3.12 && source .venv-kvhawk/bin/activate
uv pip install -e ".[dev,crypto]"

# Option B: standard venv + pip (Python 3.11–3.13)
python3 -m venv .venv-kvhawk && source .venv-kvhawk/bin/activate
pip install -e ".[dev,crypto]"

# Verify host health & pull local 512-tok INT8 ONNX embedder (cached once in HF cache)
kvhawk doctor
kvhawk model pull bge-small
```

*(Default `--accelerator auto` runs fast multi-core ARM64 CPU via `onnxruntime` with zero PyTorch. You can also pass `--use-coreml` or `--accelerator coreml` on `build` / `search` / `run` to test CoreML EP.)*

---

## 3. Build, Search, AST Graph & Live `.kvlayer` Git Impact

Compile any local repository into a SHA-256-verified `.kvimage` cartridge (with built-in secret firewall and Tree-sitter AST CSR symbol graph):

```bash
# 1. Build a portable SHA-256 verified .kvimage cartridge
kvhawk build /path/to/your-repo -t myrepo:v1 --dense-model bge-small

# 2. Sub-second virtual-memory search across the built cartridge (or live repo)
kvhawk search myrepo:v1 "where is token rotation or auth handled?"

# 3. Traverse deterministic caller/callee & symbol dependencies via AST CSR graph
kvhawk graph myrepo:v1 --symbol verify_token --direction both --depth 2

# 4. Analyze caller/test blast radius of your current uncommitted git diff
kvhawk impact /path/to/your-repo
```

---

## 4. Wire Into Claude Code, Cursor, Antigravity, or Any MCP AI

Generate a clean read-only **5-tool `--profile agent` MCP config** (`kvhawk_search`, `kvhawk_graph`, `kvhawk_read`, `kvhawk_impact`, `kvhawk_status`) wired directly to your `.venv-kvhawk` executable:

```bash
kvhawk init \
  --client claude_code \
  --client cursor \
  --client antigravity \
  --project-dir /abs/path/to/your-repo \
  --mode hybrid_cpu \
  --resolve-python \
  --write
```

- Using **Codex CLI, Windsurf, Cline, Zed**, or running a **shared `kvhawkd` daemon** across multiple parallel agents? See [`AI_INTEROP_GUIDE.md`](AI_INTEROP_GUIDE.md).
- Paste the matching snippet from [`AGENT_PROMPT_SNIPPETS.md`](AGENT_PROMPT_SNIPPETS.md) into `CLAUDE.md`, `.cursorrules`, or `AGENTS.md` so your coding agent checks `kvhawk_search` / `kvhawk_graph` / `kvhawk_impact` before reflexively grepping.

Or test the stdio MCP server directly from your shell:

```bash
kvhawk run /abs/path/to/your-repo --mode hybrid_cpu --dense-model bge-small
```

---

## 5. Platform Scope on macOS vs. Linux CUDA

- **Runs natively on Apple Silicon today:**
  - Full **Tier-3 + Tier-1.5 Zero-PyTorch Virtual-Memory Engine** (`kvhawk`, `kvhawkd`, `kvhawk-mcp`)
  - Bounded `np.memmap` cartridge pools, QR-rotated Q4 / IVF / Level-0 token-bitset routing, Tree-sitter AST CSR symbol graphs, `.kvlayer` live git-diff overlays (`O(1)` tombstones, `0%` stale reads), secret firewall, Ed25519/HMAC `.kvimage` signing, and `MCP 2024-11-05` agent interoperability.
- **Currently Linux/NVIDIA CUDA (`sm_80` / `sm_89` / `sm_120`) — Colab notebook ready:**
  - The GPU **Tier-2 / Tier-1 fused 3-bit Pre-RoPE KV tensor pager & two-pointer `.kvlayer` swap** (`fused_rope_paging.py`, `triton_turboquant_attn.py`, `triton_twoptr_attn.py`) runs on NVIDIA CUDA Triton or CPU `TRITON_INTERPRET=1`. Native Apple Silicon `MLX` / `metal_kernel` ports + `26B-A4B` experts-only `NVFP4` (`~16.4 GiB`) are tracked in [`RESEARCH_ROADMAP_V05.md`](RESEARCH_ROADMAP_V05.md).
