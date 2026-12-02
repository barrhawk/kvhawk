# KVHawk AI Interoperability Guide (`MCP 2024-11-05` & `kvhawkd`)

KVHawk exposes a deterministic, Zero-PyTorch virtual-memory & Tree-sitter AST graph backend over **`MCP 2024-11-05` stdio** and **Unix-socket / HTTP `kvhawkd`** so frontier coding agents (`Claude Code`, `Cursor`, `Antigravity`, `Codex CLI`, `Windsurf`, `Cline`, `Zed`, or custom agent harnesses) can query massive codebases with minimal context bloat and `0%` stale reads across live edits.

---

## 1. Quick Client Wiring

### A. One-Command Setup (`Claude Code`, `Claude Desktop`, `Cursor`, `Antigravity`)

Activate your `.venv-kvhawk` environment first, then run `kvhawk init` with `--resolve-python` so GUI/IDE apps don't lose your virtualenv `PATH`:

```bash
kvhawk init \
  --client claude_code \
  --client claude_desktop \
  --client cursor \
  --client antigravity \
  --project-dir /abs/path/to/your-repo \
  --mode hybrid_cpu \
  --resolve-python \
  --write
```

Omit `--write` first if you want to preview the generated JSON configs before writing atomically.

### B. Universal `mcpServers` JSON (`Codex CLI`, `Windsurf`, `Cline`, `Zed`, Custom Hosts)

For any host speaking standard MCP `2024-11-05` stdio, point directly to the `kvhawk` binary inside your virtualenv:

```json
{
  "mcpServers": {
    "kvhawk": {
      "command": "/abs/path/to/.venv-kvhawk/bin/kvhawk",
      "args": [
        "run",
        "/abs/path/to/your-repo",
        "--mode",
        "hybrid_cpu",
        "--dense-model",
        "bge-small"
      ]
    }
  }
}
```

### C. Shared Multi-Agent Daemon (`kvhawkd` — UDS or Localhost HTTP)

When running multiple agents or subagents against the same repository, run **one** warm `kvhawkd` process instead of duplicating indices in RAM:

1. **Unix Domain Socket (recommended locally on macOS / Linux):**
   ```bash
   mkdir -p ~/.kvhawk
   kvhawk daemon \
     --unix-socket ~/.kvhawk/kvhawk.sock \
     --repo /abs/path/to/your-repo \
     --mode hybrid_cpu \
     --dense-model bge-small \
     --watch \
     --git-layers
   ```
   Then wire clients via stdio proxy (`--unix-socket` accepts `~`-relative or exact socket paths):
   ```json
   {
     "mcpServers": {
       "kvhawk": {
         "command": "/abs/path/to/.venv-kvhawk/bin/kvhawk",
         "args": [
           "run",
           "--use-daemon",
           "--unix-socket",
           "~/.kvhawk/kvhawk.sock"
         ]
       }
     }
   }
   ```

2. **Authenticated Localhost HTTP (`127.0.0.1`):**
   ```bash
   kvhawk daemon \
     --host 127.0.0.1 \
     --port 8420 \
     --token "replace-with-random-secret" \
     --repo /abs/path/to/your-repo \
     --mode hybrid_cpu \
     --dense-model bge-small \
     --watch \
     --git-layers
   ```
   Generate a matching thin-proxy MCP config with:
   ```bash
   kvhawk init --remote-url http://127.0.0.1:8420 --token "replace-with-random-secret" --resolve-python --write
   ```

### D. Multi-Repo / Pre-Built `.kvimage` Mounting

Mount frozen dependency cartridges alongside a live working repository (supports `notifications/roots/list_changed` when `--multi-workspace` is enabled):

```bash
kvhawk run /abs/path/to/app-repo \
  --mount corelib=corelib:v1 \
  --mount infra=infra:v1 \
  --multi-workspace \
  --mode hybrid_cpu \
  --dense-model bge-small
```

---

## 2. Exact `--profile agent` Tool Reference (`MCP 2024-11-05`)

By default, `kvhawk run` / `kvhawk-mcp` exposes the lean, read-only **5-tool `--profile agent` surface** verified to keep model tool selection sharp and bounded *(pass `--admin-tools` / `--profile full` only if you explicitly want mutating admin tools like `kvhawk_index`, `kvhawk_stats`, or `kvhawk_locate` exposed)*:

| Tool | Purpose | Key Arguments | Safety / Wire Limits |
| :--- | :--- | :--- | :--- |
| **`kvhawk_search`** | Fused BM25 + ONNX INT8 dense + optional cross-encoder rerank + 1-hop AST dependency expansion | `query` *(required)*, `top_k=8`, `namespace` / `namespaces`, `expand_graph=true`, `strategy` (`"auto" \| "locate" \| "brief" \| "select"`), `path_glob`, `exclude_glob`, `include_tests`, `ast_kind`, `max_tokens`, `rerank` | Secret-firewalled; supports hard `max_tokens` packet budget |
| **`kvhawk_graph`** | Exact/prefix AST symbol lookup + caller/callee/`#include`/import/test graph traversal | `symbol` / `rel_path` / `block_id`, `direction` (`"out" \| "in" \| "both"`, default `"both"`), `depth=1`, `max_nodes=16`, `namespace` / `namespaces`, `include_text=false` | Enforces hard **`< 10 KB`** MCP wire cap when `include_text=false` (default) |
| **`kvhawk_read`** | Read verbatim line spans straight from mmap / `.kvimage` / `.kvlayer` without needing local git checkouts | `rel_path` *(required)*, `line_start=1`, `line_end`, `namespace` / `namespaces` | Span defaults to `120` lines, hard-capped at **`400` lines** per call |
| **`kvhawk_impact`** | Compute transitive callers/importers and affected test targets for uncommitted git diffs or listed files | `base_ref`, `changed_files`, `depth=2`, `max_nodes=32`, `namespace` / `namespaces`, `include_text=false` | Fast pre-edit / pre-PR blast-radius audit |
| **`kvhawk_status`** | Inspect active git branch/HEAD SHA, indexed files/blocks/symbols/edges, watcher health, and mounted `.kvimage`/`.kvlayer` layers | *(none)* | Instant health & staleness sanity check |

---

## 3. Opt-In Self-Editing Pre-RoPE `.kvlayer` MCP Verbs (`--enable-kv-edit`, `v0.4.1`)

When launching `kvhawk-mcp --enable-kv-edit` for model-managed KV context experiments (aligned with NVIDIA `NOOA`, `arXiv:2611.34147`, and backed by [`src/kvhawk/kv_context_api.py`](../src/kvhawk/kv_context_api.py)), five additional O(1) `.kvlayer` verbs are exposed alongside `--profile agent`:

| Opt-In Tool | Purpose | Key Arguments | Zero-Recompute Guarantee |
| :--- | :--- | :--- | :--- |
| **`kvhawk_mount_kvlayer`** | Mount or replace a Pre-RoPE `.kvlayer` overlay in O(1) | `layer_id`, `blocks` (`block_id`, `text`, optional `metadata`), `tenant_salt`, `checkpoint_id`, `scoped_checkpoint` | Preserves pinned `.kvimage` prefix & active tail (`0` token recompute) |
| **`kvhawk_pin_block`** | Pin a KV block into the immutable prefix set | `block_id`, optional `block`, `reason="pinned"`, `tenant_salt` | Protected against `.kvlayer` drops & sibling rollbacks |
| **`kvhawk_drop_kvlayer`** | Drop a mounted `.kvlayer` overlay in O(1) | `layer_id`, optional `tenant_salt` | Leaves pinned prefix and active tail untouched |
| **`kvhawk_rollback_kvlayer`** | Restore a prior checkpoint in O(1) | `checkpoint_id` | Strictly asserts `recomputed_tokens == 0`; pairs with `(α, β, γ)` monotonic gates |
| **`kvhawk_page_from_kvimage`** | Page top-K Pre-RoPE blocks from a `.kvimage` into an overlay `.kvlayer` | `image_id`, `query`, `top_k=4`, `tenant_salt`, `mount_as_layer` | Salted cross-tenant isolation (`HijackKV` defense) |

---

## 4. Recommended 4-Step Agent Retrieval Pattern

1. **Orient (`kvhawk_status`):** Confirm the right repo/branch/namespaces are mounted.
2. **Locate (`kvhawk_search`):** Query symbols, error strings, or architecture concepts with `strategy="locate"` (or `"auto"`) and `max_tokens` bounded to keep prompt bloat near zero.
3. **Trace (`kvhawk_graph` / `kvhawk_impact`):** Leave `include_text=false` (default) so you get a crisp `< 10 KB` structural caller/callee/test map across files instead of flooding context.
4. **Verify (`kvhawk_read`):** Fetch only the exact verbatim line spans needed before editing, then re-run `kvhawk_impact` on changed files before running tests.

---

## 5. Security & Interop Architecture Boundaries

- **Secret Firewall (`--secret-policy block`):** Automatically blocks/skips `.env`, key files, and secret tokens during cartridge indexing and overlays (`--secret-policy redact` available if redacted indexing is preferred).
- **Signed Cartridges:** Share verified snapshots across teams with:
  ```bash
  kvhawk keygen --scheme ed25519 --out-dir ./keys
  kvhawk sign myrepo:v1 --key ./keys/kvhawk_ed25519.key
  kvhawk run myrepo:v1 --require-signature --key ./keys/kvhawk_ed25519.pub
  ```
- **MCP Virtual Memory vs. GPU 3-Bit KV Paging:** Cloud API models (`Claude`, `GPT`, `Gemini`) do not accept external KV tensors, so KVHawk operates as their external virtual-memory + AST graph engine (slashing grep loops and stale reads). Direct **3-bit Pre-RoPE KV tensor paging** applies to open-weight local models (CUDA Triton today; Apple Silicon `MLX` / `metal_kernel` port on the `v0.5` roadmap).
