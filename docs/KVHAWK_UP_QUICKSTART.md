# KVHawk v1.2.0 `kvhawk up` Quickstart (< 10 Min Cold Start)

`kvhawk up` is a single-command local hybrid AI gateway that mints your repository into a verified 3-bit `.kvimage`, keeps edits live with incremental `.kvlayer` deltas (re-encoding **only** modified files), exposes an OpenAI-compatible HTTP endpoint + 4-tool MCP server, and routes only the targeted code slice to your frontier cloud model.

---

## 1. Hardware Auto-Detection Tiers (`ZERO_TORCH_OK` CLI)

`kvhawk up` probes your CPU and NVIDIA GPU via `nvidia-smi` without importing `torch` at CLI startup and automatically picks the optimal local model tier:

| Detected Hardware | VRAM | Auto-Selected Tier | Default Model ID |
| :--- | :--- | :--- | :--- |
| macOS / Linux CPU or `< 8 GiB` | `< 8 GiB` | `tier_a_edge_2b` | `Gemma-4-E2B` (`google/gemma-4-E2B-it`) |
| RTX 4090 / NVIDIA L4 / A10G | `8–28 GiB` | `tier_b_7b_3bit` | `Qwen2.5-Coder-7B` (`Qwen/Qwen2.5-Coder-7B-Instruct`) |
| A100 40/80 GiB / H100 / RTX 5090 | `>= 28 GiB` | `tier_b_moe_w4a16` | `Gemma-4-26B-A4B W4A16` (`google/gemma-4-26B-A4B-it-W4A16`) |

Override at any time with `--tier gemma-4-e2b | qwen2.5-coder-7b | gemma-4-26b-a4b-w4a16`.

---

## 2. Cold-Start Install (< 3 Minutes)

### Option A: macOS / Linux CPU (Zero PyTorch)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .
kvhawk up /path/to/your/repo --local-first
```

### Option B: NVIDIA RTX 4090 / L4 / A100 (Native Python)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[gpu,crypto]"
kvhawk up /path/to/your/repo \
  --gpu \
  --local-first \
  --upstream https://api.openai.com/v1 \
  --upstream-model gpt-4o \
  --install-git-hooks
```

### Option C: Docker + NVIDIA Container Toolkit

```bash
cd docker
KVHAWK_REPO_PATH=/path/to/your/repo OPENAI_API_KEY=$OPENAI_API_KEY \
  docker compose up --build -d
curl -fsS http://127.0.0.1:8742/healthz
```

---

## 3. Connect Your Coding Agent (< 1 Minute)

Print ready-to-paste snippets for **Claude Code, Cursor, Cline, Continue, and Aider**:

```bash
kvhawk up /path/to/your/repo --print-client-configs
```

### Endpoints Exposed

- `GET  http://127.0.0.1:8742/healthz` — Liveness & mounted `.kvimage` health
- `GET  http://127.0.0.1:8742/metrics` — Prometheus / JSON telemetry (`?format=json`)
- `GET  http://127.0.0.1:8742/v1/models` — OpenAI-compatible model catalog
- `POST http://127.0.0.1:8742/v1/chat/completions` — OpenAI-compatible hybrid chat/triage endpoint
- `kvhawk up /path/to/your/repo --mcp-stdio` — 4-tool MCP server (`kvhawk_query`, `kvhawk_patch`, `kvhawk_status`, `kvhawk_economics`)

---

## 4. Verify in 5 Seconds

```bash
kvhawk up /path/to/your/repo --once --json
```

Expected: `self_check.ok == true`, `health_status == 200`, `models_count >= 1`, and zero `torch` imports in CPU mode.
