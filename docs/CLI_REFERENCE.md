# CLI Reference (`kvhawk` v2.7.0)

Derived from `src/kvhawk/cli.py`, `cli_daily.py`, `tui.py`, and `top/cli.py`. Run `kvhawk <cmd> --help` for the authoritative list.
`_MODES` = `hybrid_cpu | lexical`; `_SIZES` = `small | big | offline`.

## Walkthrough & Diagnostics

| Command | Notes |
| :-- | :-- |
| `kvhawk` | No args: guided keyboard walkthrough (Step 0 persona + Steps 1–3; falls back to diagnostics when piped). |
| `kvhawk --skipcutscene` | Zero-prompt diagnostics card, never reads stdin. Top-level companions: `--json`, `--persona {coding_agents,local_llm,kv_research}`, `--size {small,big,offline}`, `--wire`, `--install-skills`. |
| `kvhawk --version` | Print version. |
| `kvhawk setup [path]` | Guided setup: workflow persona, model tier, MCP wiring, skills, live proof. Flags: `--skipcutscene`, `--persona {coding_agents,local_llm,kv_research}`, `--size {small,big,offline}`, `--wire`, `--install-skills`, `--json`. |
| `kvhawk doctor` | CPU/ONNX/Tree-sitter/KVImage/UDS health. Flags: `--store`, `--unix-socket`, `--json`. |
| `kvhawk demo [path]` | 60-second demo (see [DEMO.md](../DEMO.md)). Flags include `--gpu`, `--backend`, `--dry-run`, `--symbol`, `--callers-of`, `--rename`, `--ask`, `--repeats`, `--mode`, `--json`, `--keep`, `--store`. |

## Daily Driver

| Command | Positionals | Flags |
| :-- | :-- | :-- |
| `brief` | `query [path=.]` | `--max-tokens` (600), `--mode`, `--json` |
| `search` | `target query` | `--top-k` (8), `--no-expand-graph`, `--namespace`, `--path-glob`, `--exclude-glob`, `--include-tests`, `--exclude-tests`, `--ast-kind`, `--max-tokens`, `--reranker [name]`, `--mode {lexical,hybrid_cpu}`, `--dense-model`, `--accelerator {auto,cpu,openvino,coreml}`, `--iris-xe`, `--openvino-device`, `--require-signature`, `--key`, `--use-daemon`, `--unix-socket`, `--token`, `--store` |
| `graph` | `target` | `--symbol`, `--file`, `--direction {out,in,both}` (both), `--depth` (1), `--namespace`, `--store` |
| `impact` | `repo` | `--base`, `--depth` (2), `--file` (repeatable) |
| `test` | `[path=.]` | `--base`/`--base-ref`, `--run`, `--mode`, `--json` |
| `handoff` | `[note]` | `--from`, `--to`, `--task`, `--note` |
| `pickup` | `[handoff_id]` | `--agent` |
| `remember` | `fact` | `--key`, `--tags` (comma-separated) |
| `recall` | `[query]` | |
| `stats` | `[path]` | `--savings`, `--mode`, `--json` (reads global `~/.kvhawk/dogfood.jsonl` directly outside a repo without indexing `$HOME`) |
| `calibrate` | `[path=.]` | `--mode`, `--max-queries` (3), `--json` (`GO` / `CONDITIONAL` / `NO-GO` repo savings verdict) |
| `watch` | | `--silent`, `--once`, `--limit` (20), `--interval` (0.5) (live tail of `dogfood.jsonl`) |
| `update` | | `--check`, `--json` (check/install newest release + inline release notes) |
| `feedback` | `[message]` | `--bug`, `--dry-run`, `--path`, `--json` (sanitized feedback + GitHub issue URL) |
| `top` | | `--demo1`, `--demo2`, `--demo3` (`KV_GREP`/`KV_WAIT`/`IRQ_ACK`), `--popthehood`, `--max`, `--mcp`, `--snapshot`, `--benchmark`, `--json` |
| `scope` | `[path=.]` | `-o/--out`, `--max-files` (120), `--open`, `--json` |
| `bench` | `[path=.]` | `-n/--queries` (5), `--mode {lexical,hybrid_cpu}` (lexical), `--max-tokens` (600), `--markdown`, `--json` |
| `check` | `[path=.]` | `--base`/`--base-ref` (HEAD), `--staged`, `--mode`, `--json` (exit 1 when blocked) |
| `relay` | `[task]` | `--from` (claude), `--to` (codex), `--note`, `--path`, `--max-tokens` (800), `--mode`, `--copy`, `--json` |
| `algebra inspect` | `file` | `--json` |
| `algebra compose` | `spec...` | `-o/--out` (required), `--model`, `--json` |
| `audit` | `[paths...]` | `--repo-root` (.), `--json` |
| `ollama wrap` | `base_model` | `--name`, `-o/--out`, `--proxy-url`, `--json` |
| `verify` | `target` | `--symbol` (rep.), `--file` (rep.), `--namespace`, `--store` |

## Agent Skills & MCP

| Command | Flags |
| :-- | :-- |
| `init [target=.]` | `--client` (claude, claude_code, claude_desktop, cursor, antigravity, hermes, codex, windsurf), `--profile {agent,daily,full}`, `--daily`, `--skills`/`--install-skills`, `--skills-scope {project,user,both}`, `--auto`, `--project-dir`, `--mode`, `--resolve-python`, `--remote-url`, `--token`, `--write` |
| `install-skills [path=.]` | `--client` (repeatable), `--scope {project,user,both}`, `--no-repo-rules`, `--dry-run`, `--json` |
| `prompt` | `--local` (Ollama/LM Studio/llama.cpp prompt) or `--agent` (default), `--size`, `--path`, `--json` |
| `up` | Local hybrid gateway (OpenAI HTTP + MCP). See `kvhawk up --help`. |
| `run [target=.]` | MCP stdio server. `--mount`, `--mode`, `--dense-model`, `--dense-max-tokens`, `--reranker`, `--multi-workspace`, `--profile {agent,daily,full}`, `--admin-tools`, `--no-watch`, `--no-git-layers`, `--no-ast`, `--accelerator`, `--iris-xe`, `--openvino-device`, `--require-signature`, `--key`, `--use-daemon`, `--unix-socket`, `--token`, `--store` |
| `daemon ...` | Forwards all remaining args to `kvhawkd`. |

## Portable Memory

| Command | Flags |
| :-- | :-- |
| `build path -t name[:tag]` | `--mode`, `--dense-model`, `--dense-max-tokens`, `--no-ast`, `--use-coreml`, `--accelerator`, `--iris-xe`, `--openvino-device`, `--max-blocks` (50000), `--secret-policy {block,redact}`, `--no-secret-firewall`, `-o/--out`, `--store` |
| `images` | `--store`, `--json` |
| `inspect ref` | `--store` |
| `verify-image ref` | `--require-signature`, `--key`, `--store` |
| `keygen` | `--scheme {auto,ed25519,hmac-sha256}` |
| `sign ref` | `--key`, `--store` |
| `push ref registry` | `--remote-ref`, `--token`, `--store` |
| `pull remote_ref registry` | `-t/--tag`, `--token`, `--require-signature`, `--key`, `--no-verify`, `--store` |
| `export ref -o file` | `--store` |
| `import source` | `-t/--tag`, `--require-signature`, `--key`, `--no-verify`, `--store` |
| `rm ref` | `--store` |
| `model pull preset_or_id` | `--cache-dir` (presets: minilm, arctic-xs, arctic-s, bge-small) |

## Python API

```python
import kvhawk
ws = kvhawk.open(".")                 # DailyWorkspace (mode="hybrid_cpu", profile="daily")
print(ws.brief("how does auth work"))  # also: search, graph, impact, select_tests, remember, recall, handoff, pickup, status
```
