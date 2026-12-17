"""KVHawk v1.2.0 `kvhawk up` One-Command Local Hybrid Gateway (`ZERO_TORCH_OK`).

Strict `ZERO_TORCH_OK`:
    Importing or running this module MUST NEVER import `torch`, `triton`, or `transformers`.
    Hardware detection uses `nvidia-smi` (or injected probe output for testing) and maps
    available CPU / NVIDIA GPU VRAM to the optimal local model tier:
      - CPU / < 8 GiB VRAM   -> `Gemma-4-E2B` (`google/gemma-4-E2B-it`)
      - 8–28 GiB VRAM        -> `Qwen2.5-Coder-7B` (`Qwen/Qwen2.5-Coder-7B-Instruct`)
      - >= 28 GiB VRAM       -> `Gemma-4-26B-A4B W4A16` (`google/gemma-4-26B-A4B-it-W4A16`)

Capabilities:
  1. Hardware auto-detection + optimal model tier selection.
  2. Repo minting into verified `.kvimage` + background file-watcher & optional git-hook
     incremental `.kvlayer` delta updater (re-encodes ONLY modified files).
  3. OpenAI-compatible HTTP endpoint (`/v1/chat/completions`, `/v1/models`, `/healthz`, `/metrics`).
  4. Built-in MCP server tool registry (`kvhawk_query`, `kvhawk_patch`, `kvhawk_status`,
     `kvhawk_economics`) usable in-process or over JSON-RPC 2.0 stdio.
  5. Ready-to-paste client config generator (`kvhawk up --print-client-configs`) for
     Claude Code, Cursor, Cline, Continue, and Aider.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import signal
import stat
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .hybrid_gateway_economics import (
    DEFAULT_KVIMAGE_3BIT_BYTES_PER_TOKEN,
    BurstAdmissionController,
    PhysCostLedger,
    PricingProfile,
    _parse_gpu_memory_mib,
)
from .up import (
    DEFAULT_UP_HOST,
    DEFAULT_UP_PORT,
    DEFAULT_UPSTREAM_API_KEY_ENV,
    DEFAULT_UPSTREAM_PRICE_IN,
    DEFAULT_UPSTREAM_PRICE_OUT,
    KVHawkUpRuntime,
    _print_banner,
    _read_text_safe,
    _scan_repo_hashes,
    add_up_arguments,
    build_client_configs,
    detect_and_wire_agents,
    detect_environment,
    format_up_auto_banner,
)

UP_GATEWAY_SCHEMA = "kvhawk.v120.up_gateway/v1"

# Optimal model tiers selected by VRAM / hardware probe
MODEL_TIERS: dict[str, dict[str, Any]] = {
    "gemma-4-e2b": {
        "tier_id": "tier_a_edge_2b",
        "display_name": "Gemma-4-E2B",
        "model_id": "google/gemma-4-E2B-it",
        "min_vram_gib": 0.0,
        "recommended_kv_bits": 3,
        "default_kv_budget_gib": 0.50,
    },
    "qwen2.5-coder-7b": {
        "tier_id": "tier_b_7b_3bit",
        "display_name": "Qwen2.5-Coder-7B",
        "model_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "min_vram_gib": 8.0,
        "recommended_kv_bits": 3,
        "default_kv_budget_gib": 1.50,
    },
    "gemma-4-26b-a4b-w4a16": {
        "tier_id": "tier_b_moe_w4a16",
        "display_name": "Gemma-4-26B-A4B W4A16",
        "model_id": "google/gemma-4-26B-A4B-it-W4A16",
        "min_vram_gib": 28.0,
        "recommended_kv_bits": 3,
        "default_kv_budget_gib": 4.00,
    },
}


# ---------------------------------------------------------------------------
# 1. Hardware Auto-Detection & Optimal Model Tier Selection (ZERO_TORCH_OK)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HardwareProfile:
    """Zero-PyTorch hardware capability snapshot & selected local model tier."""

    os: str
    arch: str
    cpu_count: int
    cuda_available: bool
    gpus: tuple[dict[str, str], ...]
    primary_gpu_name: str | None
    primary_vram_gib: float
    selected_tier_key: str
    selected_tier_id: str
    selected_model_name: str
    selected_model_id: str
    recommended_kv_bits: int
    recommended_kv_budget_gib: float
    has_onnxruntime: bool
    has_tree_sitter: bool
    has_watchdog: bool

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["gpus"] = list(self.gpus)
        return d


def select_model_tier(
    *,
    primary_vram_gib: float,
    tier_override: str | None = None,
) -> dict[str, Any]:
    """Map primary GPU VRAM GiB (or explicit override) to the optimal model tier."""
    if tier_override and tier_override != "auto":
        key = tier_override.strip().lower()
        if key not in MODEL_TIERS:
            raise ValueError(f"Unknown tier_override={tier_override!r}; expected one of {sorted(MODEL_TIERS)}")
        return {"key": key, **MODEL_TIERS[key]}

    if primary_vram_gib >= 28.0:
        key = "gemma-4-26b-a4b-w4a16"
    elif primary_vram_gib >= 8.0:
        key = "qwen2.5-coder-7b"
    else:
        key = "gemma-4-e2b"
    return {"key": key, **MODEL_TIERS[key]}


def detect_hardware_and_select_tier(
    *,
    gpus_override: Sequence[Mapping[str, str]] | None = None,
    cpu_count_override: int | None = None,
    os_override: str | None = None,
    tier_override: str | None = None,
) -> HardwareProfile:
    """Probe CPU / NVIDIA GPU / VRAM without importing torch and select optimal model tier."""
    env = detect_environment()
    gpus_raw = list(gpus_override) if gpus_override is not None else list(env.get("gpus") or [])
    gpus_norm = tuple(
        {"name": str(g.get("name", "unknown")), "memory": str(g.get("memory", "0 MiB"))}
        for g in gpus_raw
    )
    vram_mibs = [_parse_gpu_memory_mib(g["memory"]) for g in gpus_norm]
    primary_vram_gib = round((vram_mibs[0] / 1024.0) if vram_mibs else 0.0, 2)
    cuda_available = len(gpus_norm) > 0 and primary_vram_gib > 0.0

    tier = select_model_tier(primary_vram_gib=primary_vram_gib, tier_override=tier_override)
    if primary_vram_gib >= 28.0:
        kv_budget = round(min(8.0, max(2.0, primary_vram_gib * 0.15)), 2)
    elif primary_vram_gib >= 8.0:
        kv_budget = round(min(3.0, max(0.75, primary_vram_gib * 0.10)), 2)
    else:
        kv_budget = float(tier["default_kv_budget_gib"])

    return HardwareProfile(
        os=(os_override or str(env.get("os") or platform.system())).lower(),
        arch=str(env.get("arch") or platform.machine()),
        cpu_count=int(cpu_count_override if cpu_count_override is not None else env.get("cpu_count", 1)),
        cuda_available=cuda_available,
        gpus=gpus_norm,
        primary_gpu_name=gpus_norm[0]["name"] if gpus_norm else None,
        primary_vram_gib=primary_vram_gib,
        selected_tier_key=str(tier["key"]),
        selected_tier_id=str(tier["tier_id"]),
        selected_model_name=str(tier["display_name"]),
        selected_model_id=str(tier["model_id"]),
        recommended_kv_bits=int(tier["recommended_kv_bits"]),
        recommended_kv_budget_gib=kv_budget,
        has_onnxruntime=bool(env.get("has_onnxruntime", False)),
        has_tree_sitter=bool(env.get("has_tree_sitter", False)),
        has_watchdog=bool(env.get("has_watchdog", False)),
    )


# ---------------------------------------------------------------------------
# 2. Client Config Generator (Claude Code, Cursor, Cline, Continue, Aider)
# ---------------------------------------------------------------------------
def build_v120_client_configs(
    *,
    repo_path: Path,
    host: str = DEFAULT_UP_HOST,
    port: int = DEFAULT_UP_PORT,
    model_id: str = "kvhawk-managed-hybrid",
) -> dict[str, Any]:
    """Build ready-to-paste client configs for Claude Code, Cursor, Cline, Continue, and Aider."""
    base = build_client_configs(repo_path=repo_path, host=host, port=port, model_id=model_id)
    base_url = base["base_url"]
    repo_str = str(repo_path.resolve())

    endpoints = {
        **base["endpoints"],
        "healthz": f"http://{host}:{port}/healthz",
        "metrics": f"http://{host}:{port}/metrics",
    }

    cursor_mcp_json = {
        "mcpServers": {
            "kvhawk": {
                "command": "kvhawk",
                "args": ["up", repo_str, "--mcp-stdio"],
            }
        }
    }
    cursor_openai_settings = {
        "overrideOpenAIBaseUrl": base_url,
        "openAIApiKey": "kvhawk-local",
        "model": model_id,
    }

    return {
        "schema": UP_GATEWAY_SCHEMA,
        "base_url": base_url,
        "endpoints": endpoints,
        "claude_code": base["claude_code_mcp"],
        "claude_code_mcp": base["claude_code_mcp"],
        "cursor": {
            "mcp_json_path": ".cursor/mcp.json",
            "mcp_json": cursor_mcp_json,
            "openai_override": cursor_openai_settings,
        },
        "cline": base["cline"],
        "continue": base["continue"],
        "aider": base["aider"],
    }


def format_v120_client_configs(configs: Mapping[str, Any]) -> str:
    """Render human-readable, copy-pasteable configs for all 5 developer clients."""
    ep = configs["endpoints"]
    lines = [
        "KVHawk v1.2.0 Gateway Endpoints:",
        f"  Healthz : {ep.get('healthz', ep.get('health'))}",
        f"  Metrics : {ep.get('metrics', '')}",
        f"  Models  : {ep['models']}",
        f"  Chat    : {ep['chat_completions']}",
        f"  Search  : {ep['search']}",
        f"  Stats   : {ep['stats']}",
        "",
        "Client Configs (copy/paste):",
        "",
        "  [1] Claude Code (MCP):",
        f"      {configs['claude_code']['cli']}",
        "      # .mcp.json:",
        *[f"      {ln}" for ln in json.dumps(configs["claude_code"]["mcp_json"], indent=2).splitlines()],
        "",
        "  [2] Cursor (.cursor/mcp.json + OpenAI Base URL):",
        *[f"      {ln}" for ln in json.dumps(configs["cursor"]["mcp_json"], indent=2).splitlines()],
        f"      # Cursor Settings -> Models -> Override OpenAI Base URL: {configs['cursor']['openai_override']['overrideOpenAIBaseUrl']}",
        f"      # API Key: {configs['cursor']['openai_override']['openAIApiKey']} | Model: {configs['cursor']['openai_override']['model']}",
        "",
        "  [3] Cline (VS Code OpenAI-Compatible Provider):",
        *[f"      {ln}" for ln in json.dumps(configs["cline"], indent=2).splitlines()],
        "",
        "  [4] Continue (~/.continue/config.json):",
        *[f"      {ln}" for ln in json.dumps(configs["continue"], indent=2).splitlines()],
        "",
        "  [5] Aider:",
        f"      {configs['aider']['cli']}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Git-Hook + Incremental `.kvlayer` Delta Sync (Modified Files Only)
# ---------------------------------------------------------------------------
GIT_HOOK_MARKER = "# kvhawk-up-kvlayer-sync"


@dataclass
class IncrementalDeltaReport:
    """Telemetry from a single incremental `.kvlayer` sync pass."""

    modified_files: list[str]
    deleted_files: list[str]
    unchanged_files_skipped: int
    reencoded_files: int
    layer_committed: bool
    elapsed_ms: float
    layer_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GitHookKVLayerSync:
    """Lightweight git-hook installer and incremental `.kvlayer` updater.

    Re-encodes ONLY files whose SHA-256 changed since the last `.kvimage`/`.kvlayer`
    snapshot, leaving untouched files completely intact.
    """

    def __init__(
        self,
        *,
        repo_path: Path,
        runtime: KVHawkUpRuntime | None = None,
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        self.runtime = runtime
        self._lock = threading.Lock()
        self._total_reencoded: int = 0
        self._total_skipped: int = 0
        self._last_report: IncrementalDeltaReport | None = None

    def install_git_hooks(
        self,
        *,
        gateway_url: str = f"http://{DEFAULT_UP_HOST}:{DEFAULT_UP_PORT}",
        hooks: Sequence[str] = ("post-commit", "post-checkout", "post-merge"),
    ) -> dict[str, Any]:
        """Install non-destructive git hooks that ping the local KVHawk `.kvlayer` updater."""
        git_dir = self.repo_path / ".git"
        if not git_dir.is_dir():
            return {"installed": False, "reason": "not_a_git_repo", "hooks": []}
        hooks_dir = git_dir / "hooks"
        hooks_dir.mkdir(parents=True, exist_ok=True)
        installed: list[str] = []
        snippet = (
            f"\n{GIT_HOOK_MARKER}\n"
            f"curl -fsS -m 1 -X POST {gateway_url}/v1/layers/commit "
            f"-H 'Content-Type: application/json' -d '{{\"name\":\"git-hook\"}}' >/dev/null 2>&1 || true\n"
        )
        for hook_name in hooks:
            hp = hooks_dir / hook_name
            if hp.exists():
                existing = hp.read_text(encoding="utf-8", errors="replace")
                if GIT_HOOK_MARKER not in existing:
                    hp.write_text(existing.rstrip() + "\n" + snippet, encoding="utf-8")
            else:
                hp.write_text("#!/bin/sh\n" + snippet, encoding="utf-8")
            try:
                mode = hp.stat().st_mode
                hp.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            except OSError:
                pass
            installed.append(str(hp))
        return {"installed": True, "hooks": installed}

    def sync_modified_files(self, *, changed_paths: Sequence[str] | None = None) -> IncrementalDeltaReport:
        """Diff repo file hashes against mounted `.kvimage` state and re-encode ONLY modified files."""
        t0 = time.perf_counter()
        with self._lock:
            if self.runtime is None or self.runtime.mount is None:
                return IncrementalDeltaReport(
                    modified_files=[],
                    deleted_files=[],
                    unchanged_files_skipped=0,
                    reencoded_files=0,
                    layer_committed=False,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            mount = self.runtime.mount
            ws = mount.workspace
            known_hashes = mount.file_hashes
            current_hashes = _scan_repo_hashes(self.repo_path)

            if changed_paths is not None:
                candidate_set = {Path(p).as_posix().lstrip("./") for p in changed_paths}
            else:
                candidate_set = set(current_hashes.keys()) | set(known_hashes.keys())

            modified: list[str] = []
            deleted: list[str] = []
            skipped = 0

            for rel in sorted(candidate_set):
                cur_h = current_hashes.get(rel)
                prev_h = known_hashes.get(rel)
                if cur_h is None and prev_h is not None:
                    deleted.append(rel)
                elif cur_h is not None and cur_h != prev_h:
                    modified.append(rel)
                elif cur_h is not None:
                    skipped += 1

            # Also count untouched files outside explicit candidate_set
            if changed_paths is not None:
                skipped += max(0, len(current_hashes) - len(candidate_set & set(current_hashes.keys())))

            changed_files: dict[str, str] = {}
            for rel in modified:
                text = _read_text_safe(self.repo_path / rel)
                if text is not None:
                    changed_files[rel] = text

            reencoded = len(changed_files) + len(deleted)
            layer_committed = False
            layer_name: str | None = None
            if reencoded > 0:
                layer_name = f"delta-{int(time.time() * 1000)}"
                layers_dir = Path(self.runtime.store_dir) / "layers"
                layers_dir.mkdir(parents=True, exist_ok=True)
                ws.commit_layer(
                    name=layer_name,
                    files=changed_files if changed_files else None,
                    whiteout_paths=deleted if deleted else None,
                    layer_dir=layers_dir / layer_name,
                )
                for rel in changed_files:
                    known_hashes[rel] = current_hashes[rel]
                for rel in deleted:
                    known_hashes.pop(rel, None)
                layer_committed = True

            self._total_reencoded += reencoded
            self._total_skipped += skipped
            report = IncrementalDeltaReport(
                modified_files=modified,
                deleted_files=deleted,
                unchanged_files_skipped=skipped,
                reencoded_files=reencoded,
                layer_committed=layer_committed,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                layer_name=layer_name,
            )
            self._last_report = report
            return report

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_reencoded_files": self._total_reencoded,
                "total_unchanged_skipped": self._total_skipped,
                "last_report": self._last_report.to_dict() if self._last_report else None,
            }


# ---------------------------------------------------------------------------
# 4. Built-in MCP Server (`kvhawk_query`, `kvhawk_patch`, `kvhawk_status`, `kvhawk_economics`)
# ---------------------------------------------------------------------------
MCP_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "kvhawk_query",
        "description": "Search mounted .kvimage + live .kvlayer index and return targeted file/symbol context slices.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language issue or symbol query"},
                "top_k": {"type": "integer", "default": 5},
                "max_tokens": {"type": "integer", "default": 2048},
            },
            "required": ["query"],
        },
    },
    {
        "name": "kvhawk_patch",
        "description": "Apply a targeted file update and commit an incremental .kvlayer delta (re-encodes only the modified file).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rel_path": {"type": "string", "description": "Repository-relative POSIX file path"},
                "content": {"type": "string", "description": "Updated file content"},
                "write_disk": {"type": "boolean", "default": False},
            },
            "required": ["rel_path", "content"],
        },
    },
    {
        "name": "kvhawk_status",
        "description": "Return hardware profile, selected model tier, .kvimage mount state, and .kvlayer watcher health.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "kvhawk_economics",
        "description": "Return live PhysCostContext $/task ledger, cloud token savings %, and BurstsOutlast cache telemetry.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class UpGatewayMCPServer:
    """Zero-Torch JSON-RPC 2.0 MCP server exposing the 4 KVHawk v1.2.0 gateway tools."""

    def __init__(self, gateway: KVHawkUpGateway) -> None:
        self.gateway = gateway

    def list_tools(self) -> list[dict[str, Any]]:
        return list(MCP_TOOL_DEFINITIONS)

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        if name == "kvhawk_query":
            return self.gateway.mcp_query(
                query=str(args.get("query", "")),
                top_k=int(args.get("top_k", 5)),
                max_tokens=args.get("max_tokens"),
            )
        if name == "kvhawk_patch":
            return self.gateway.mcp_patch(
                rel_path=str(args["rel_path"]),
                content=str(args["content"]),
                write_disk=bool(args.get("write_disk", False)),
            )
        if name == "kvhawk_status":
            return self.gateway.mcp_status()
        if name == "kvhawk_economics":
            return self.gateway.mcp_economics()
        raise KeyError(f"Unknown MCP tool: {name!r}")

    def handle_jsonrpc(self, req: Mapping[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = str(req.get("method", ""))
        params = req.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "kvhawk-up-gateway", "version": "1.2.0"},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.list_tools()},
            }
        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            tool_args = params.get("arguments") or {}
            try:
                payload = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def run_stdio(self) -> None:
        """Serve JSON-RPC 2.0 MCP requests line-by-line over stdin/stdout."""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            else:
                if "id" not in req:
                    continue
                resp = self.handle_jsonrpc(req)
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


# ---------------------------------------------------------------------------
# 5. Unified `KVHawkUpGateway` Orchestrator
# ---------------------------------------------------------------------------
class KVHawkUpGateway:
    """Productized `kvhawk up` local hybrid gateway (`ZERO_TORCH_OK`)."""

    def __init__(
        self,
        *,
        repo_path: Path | str = ".",
        host: str = DEFAULT_UP_HOST,
        port: int = DEFAULT_UP_PORT,
        store_dir: str | None = None,
        mode: str = "lexical",
        dense_model: str | None = None,
        gateway_mode: str = "managed_hybrid",
        upstream_url: str | None = None,
        upstream_model: str | None = None,
        upstream_api_key_env: str = DEFAULT_UPSTREAM_API_KEY_ENV,
        upstream_price_per_1m_in: float = DEFAULT_UPSTREAM_PRICE_IN,
        upstream_price_per_1m_out: float = DEFAULT_UPSTREAM_PRICE_OUT,
        upstream_timeout_s: float = 30.0,
        local_first: bool = True,
        gpu: bool = False,
        gpu_model: str | None = None,
        gpu_dry_run: bool = False,
        watch: bool = True,
        poll_interval_ms: int = 150,
        debounce_ms: int = 300,
        ast_chunking: bool = True,
        max_blocks: int = 50000,
        tier_override: str | None = None,
        install_git_hooks: bool = False,
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        self.host = host
        self.port = int(port)
        self.gpu = bool(gpu)
        self.upstream_model = upstream_model
        self.install_git_hooks_flag = bool(install_git_hooks)
        self.hardware: HardwareProfile = detect_hardware_and_select_tier(tier_override=tier_override)
        resolved_gpu_model = gpu_model or self.hardware.selected_model_id

        self.pricing = PricingProfile(
            cloud_price_per_1m_in_usd=float(upstream_price_per_1m_in),
            cloud_price_per_1m_out_usd=float(upstream_price_per_1m_out),
        )
        self.ledger = PhysCostLedger(pricing=self.pricing)
        self.burst_controller = BurstAdmissionController(
            policy="kvhawk_3bit_kvimage",
            vram_budget_bytes=max(1, int(self.hardware.recommended_kv_budget_gib * (1024**3))),
            bytes_per_token=DEFAULT_KVIMAGE_3BIT_BYTES_PER_TOKEN,
        )

        self.runtime = KVHawkUpRuntime(
            repo_path=self.repo_path,
            host=self.host,
            port=self.port,
            store_dir=store_dir,
            mode=mode,
            dense_model=dense_model,
            gateway_mode=gateway_mode,
            upstream_url=upstream_url,
            upstream_model=upstream_model,
            upstream_api_key_env=upstream_api_key_env,
            upstream_price_per_1m_in=float(upstream_price_per_1m_in),
            upstream_price_per_1m_out=float(upstream_price_per_1m_out),
            upstream_timeout_s=float(upstream_timeout_s),
            local_first=bool(local_first),
            gpu=bool(gpu),
            gpu_model=resolved_gpu_model,
            gpu_dry_run=bool(gpu_dry_run),
            watch=bool(watch),
            poll_interval_ms=int(poll_interval_ms),
            debounce_ms=int(debounce_ms),
            ast_chunking=bool(ast_chunking),
            max_blocks=int(max_blocks),
        )
        self.git_sync = GitHookKVLayerSync(repo_path=self.repo_path, runtime=self.runtime)
        self.mcp = UpGatewayMCPServer(self)
        self._start_info: dict[str, Any] | None = None
        self._fallback_kv_emitter: Any = None

    @property
    def kv_emitter(self) -> Any:
        rt_em = getattr(self.runtime, "kv_emitter", None)
        if rt_em is not None:
            return rt_em
        if self._fallback_kv_emitter is None:
            try:
                from .top.emitter import KVFrameRingEmitter

                self._fallback_kv_emitter = KVFrameRingEmitter(maxlen=256)
            except Exception:
                return None
        return self._fallback_kv_emitter

    @property
    def bound_port(self) -> int:
        return self.runtime.bound_port

    def start(self) -> dict[str, Any]:
        info = self.runtime.start()
        model_id = self.upstream_model or (
            self.hardware.selected_model_id if self.gpu else "kvhawk-managed-hybrid"
        )
        configs = build_v120_client_configs(
            repo_path=self.repo_path,
            host=self.host,
            port=self.runtime.bound_port,
            model_id=model_id,
        )
        hook_info: dict[str, Any] | None = None
        if self.install_git_hooks_flag:
            hook_info = self.git_sync.install_git_hooks(
                gateway_url=f"http://{self.host}:{self.runtime.bound_port}"
            )
        info["schema"] = UP_GATEWAY_SCHEMA
        info["hardware_profile"] = self.hardware.to_dict()
        info["configs"] = configs
        info["mcp_tools"] = [t["name"] for t in self.mcp.list_tools()]
        info["git_hooks"] = hook_info
        self._start_info = info
        return info

    def self_check(self) -> dict[str, Any]:
        return self.runtime.self_check()

    def sync_delta(self, *, changed_paths: Sequence[str] | None = None) -> IncrementalDeltaReport:
        return self.git_sync.sync_modified_files(changed_paths=changed_paths)

    # --- MCP Tool Implementations ---
    def mcp_query(
        self,
        *,
        query: str,
        top_k: int = 5,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        if self.runtime.mount is None:
            raise RuntimeError("Gateway not started; call start() before mcp_query()")
        t0 = time.perf_counter()
        res = self.runtime.mount.workspace.search(
            query,
            top_k=int(top_k),
            max_tokens=int(max_tokens) if max_tokens is not None else None,
        )
        bridge = getattr(self.runtime, "kv_bridge", None)
        if bridge is not None:
            bridge.emit_route("/v1/search", {"query": query, "top_k": int(top_k)}, res, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        return {
            "query": query,
            "top_k": int(top_k),
            "hits": res.get("hits", res.get("results", [])),
            "meta": {k: v for k, v in res.items() if k not in ("hits", "results")},
        }

    def mcp_patch(
        self,
        *,
        rel_path: str,
        content: str,
        write_disk: bool = False,
    ) -> dict[str, Any]:
        if self.runtime.mount is None:
            raise RuntimeError("Gateway not started; call start() before mcp_patch()")
        rel = Path(rel_path).as_posix().lstrip("./")
        if write_disk:
            target = (self.repo_path / rel).resolve()
            if not str(target).startswith(str(self.repo_path)):
                raise ValueError(f"Path escapes repository root: {rel_path!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            report = self.sync_delta(changed_paths=[rel])
            return {"ok": True, "rel_path": rel, "write_disk": True, "delta": report.to_dict()}

        t0 = time.perf_counter()
        ws = self.runtime.mount.workspace
        layer_name = f"mcp-patch-{int(time.time() * 1000)}"
        layers_dir = Path(self.runtime.store_dir) / "layers"
        layers_dir.mkdir(parents=True, exist_ok=True)
        ws.commit_layer(
            name=layer_name,
            files={rel: content},
            layer_dir=layers_dir / layer_name,
        )
        self.runtime.mount.file_hashes[rel] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        bridge = getattr(self.runtime, "kv_bridge", None)
        if bridge is not None:
            bridge.emit_route("/v1/layers/commit", {"name": layer_name, "path": rel}, {"n_blocks": 1}, elapsed_ms=elapsed_ms)
        return {
            "ok": True,
            "rel_path": rel,
            "write_disk": False,
            "reencoded_files": 1,
            "layer_name": layer_name,
            "elapsed_ms": elapsed_ms,
        }

    def mcp_status(self) -> dict[str, Any]:
        ws_stats = self.runtime.mount.workspace.stats() if self.runtime.mount is not None else {}
        em = self.kv_emitter
        return {
            "schema": UP_GATEWAY_SCHEMA,
            "ok": self.runtime.mount is not None,
            "repo_path": str(self.repo_path),
            "host": self.host,
            "port": self.runtime.bound_port,
            "hardware_profile": self.hardware.to_dict(),
            "workspace": ws_stats,
            "watcher": self.runtime.watcher.stats() if self.runtime.watcher is not None else {"active": False},
            "git_sync": self.git_sync.stats(),
            "kv_emitter": em.stats() if em is not None and hasattr(em, "stats") else None,
            "mcp_tools": [t["name"] for t in self.mcp.list_tools()],
        }

    def mcp_economics(self) -> dict[str, Any]:
        return {
            "schema": UP_GATEWAY_SCHEMA,
            "pricing": asdict(self.pricing),
            "ledger": self.ledger.to_dict(),
            "burst_controller": self.burst_controller.summarize().to_dict(),
            "proxy": self.runtime.proxy.stats() if self.runtime.proxy is not None else None,
        }

    def stop(self) -> None:
        self.runtime.stop()


# ---------------------------------------------------------------------------
# 6. CLI Wiring (`kvhawk up`)
# ---------------------------------------------------------------------------
def add_up_gateway_arguments(p: argparse.ArgumentParser) -> None:
    """Register all `kvhawk up` CLI flags (100% backward compatible with v0.74/v0.75 + v1.2.0)."""
    add_up_arguments(p)
    p.add_argument(
        "--print-client-configs",
        action="store_true",
        help="Print ready-to-paste configs for Claude Code, Cursor, Cline, Continue, and Aider and exit",
    )
    p.add_argument(
        "--tier",
        default="auto",
        choices=["auto", "gemma-4-e2b", "qwen2.5-coder-7b", "gemma-4-26b-a4b-w4a16"],
        help="Override hardware auto-detected local model tier (default: auto)",
    )
    p.add_argument(
        "--install-git-hooks",
        action="store_true",
        help="Install lightweight git hooks (post-commit/post-checkout/post-merge) for incremental .kvlayer updates",
    )
    p.add_argument(
        "--mcp-stdio",
        action="store_true",
        help="Serve the 4-tool KVHawk Gateway MCP server over stdio alongside the mounted .kvimage",
    )


def run_up_gateway(args: argparse.Namespace) -> int:
    repo_p = Path(args.repo_path).resolve()
    hw = detect_hardware_and_select_tier(tier_override=getattr(args, "tier", "auto"))

    if getattr(args, "print_client_configs", False) or getattr(args, "print_configs", False):
        model_id = args.upstream_model or (hw.selected_model_id if args.gpu else "kvhawk-managed-hybrid")
        configs = build_v120_client_configs(
            repo_path=repo_p,
            host=args.host,
            port=int(args.port),
            model_id=model_id,
        )
        if args.json:
            print(json.dumps({"hardware_profile": hw.to_dict(), **configs}, indent=2))
        else:
            print(
                f"Detected Hardware: {hw.primary_gpu_name or 'CPU-only'} "
                f"({hw.primary_vram_gib:.1f} GiB VRAM, {hw.cpu_count} cores) "
                f"-> Selected Tier: {hw.selected_model_name} ({hw.selected_model_id})\n"
            )
            print(format_v120_client_configs(configs))
        return 0

    is_auto = bool(getattr(args, "auto", False))
    dry_run = bool(getattr(args, "dry_run", False))
    wire_res: dict[str, Any] | None = None
    if is_auto:
        wire_res = detect_and_wire_agents(
            repo_p,
            mcp_roots=getattr(args, "mcp_root", None),
            mode=args.mode,
            write=not dry_run,
        )
        if dry_run:
            info_dry = {
                "ok": True,
                "auto": True,
                "dry_run": True,
                "repo_path": str(repo_p),
                "host": args.host,
                "port": int(args.port),
                "mode": args.mode,
                "n_files": 0,
                "n_blocks": 0,
                "detected_clients": wire_res["detected"],
                "wired_clients": wire_res["wired"],
                "mcp_wiring": wire_res,
                "hardware_profile": hw.to_dict(),
            }
            if args.json:
                print(json.dumps(info_dry, indent=2, default=str))
            else:
                print(format_up_auto_banner(info_dry))
            return 0

    gw = KVHawkUpGateway(
        repo_path=repo_p,
        host=args.host,
        port=int(args.port),
        store_dir=args.store,
        mode=args.mode,
        dense_model=args.dense_model,
        gateway_mode=args.gateway_mode,
        upstream_url=args.upstream_url,
        upstream_model=args.upstream_model,
        upstream_api_key_env=args.upstream_api_key_env,
        upstream_price_per_1m_in=float(args.upstream_price_per_1m_in),
        upstream_price_per_1m_out=float(args.upstream_price_per_1m_out),
        upstream_timeout_s=float(getattr(args, "upstream_timeout", 30.0)),
        local_first=bool(args.local_first),
        gpu=bool(args.gpu),
        gpu_model=args.gpu_model,
        gpu_dry_run=bool(args.gpu_dry_run),
        watch=not bool(args.no_watch),
        poll_interval_ms=int(args.poll_interval_ms),
        debounce_ms=int(getattr(args, "debounce_ms", 300)),
        ast_chunking=not bool(args.no_ast),
        max_blocks=int(args.max_blocks),
        tier_override=getattr(args, "tier", "auto"),
        install_git_hooks=bool(getattr(args, "install_git_hooks", False)),
    )

    try:
        info = gw.start()
        if getattr(args, "remove_git_hooks", False):
            from .git_hooks import install_git_hooks as _manage_git_hooks

            info["git_hooks"] = _manage_git_hooks(repo_p, remove=True)
        elif getattr(args, "git_hooks", False):
            from .git_hooks import install_git_hooks as _manage_git_hooks

            info["git_hooks"] = _manage_git_hooks(repo_p, remove=False)
        if wire_res is not None:
            info["auto"] = True
            info["dry_run"] = False
            info["detected_clients"] = wire_res["detected"]
            info["wired_clients"] = wire_res["wired"]
            info["mcp_wiring"] = wire_res
        if getattr(args, "mcp_stdio", False):
            sys.stderr.write(
                f"[kvhawk up] MCP stdio active | repo={repo_p} | tier={hw.selected_model_name} "
                f"| http=http://{args.host}:{gw.bound_port}\n"
            )
            gw.mcp.run_stdio()
            return 0

        if args.once:
            check = gw.self_check()
            info["self_check"] = check
            if args.json:
                print(json.dumps(info, indent=2))
            elif is_auto:
                print(format_up_auto_banner(info))
            else:
                _print_banner(info)
                print(
                    f"  Tier    : {hw.selected_model_name} ({hw.selected_model_id}) "
                    f"[vram={hw.primary_vram_gib:.1f} GiB, kv_budget={hw.recommended_kv_budget_gib:.2f} GiB]"
                )
                print(
                    f"\nSelf-check: {'PASS' if check['ok'] else 'FAIL'} "
                    f"(health={check['health_status']}, models={check['models_count']}, "
                    f"search={check['search_status']}, stats={check['stats_status']})"
                )
                print("")
                print(format_v120_client_configs(info["configs"]))
            return 0 if check["ok"] else 1

        if is_auto:
            print(format_up_auto_banner(info), flush=True)
        else:
            _print_banner(info)
            print(
                f"  Tier    : {hw.selected_model_name} ({hw.selected_model_id}) "
                f"[vram={hw.primary_vram_gib:.1f} GiB, kv_budget={hw.recommended_kv_budget_gib:.2f} GiB]"
            )
            print(f"  MCP     : {', '.join(info['mcp_tools'])}")
            print("")
            print(format_v120_client_configs(info["configs"]))
            print("\nKVHawk gateway running. Press Ctrl-C to stop.", flush=True)
            if not getattr(args, "json", False) and not getattr(args, "mcp_stdio", False):
                print(
                    "Feedback or rig benchmarks? Run 'kvhawk feedback' or post at https://github.com/barrhawk/kvhawk/discussions",
                    flush=True,
                )

        stop_evt = threading.Event()

        def _sig(_signum: int, _frame: Any) -> None:
            stop_evt.set()

        try:
            signal.signal(signal.SIGINT, _sig)
            signal.signal(signal.SIGTERM, _sig)
        except Exception:
            pass

        while not stop_evt.is_set():
            stop_evt.wait(timeout=0.5)
        return 0
    finally:
        gw.stop()


__all__ = [
    "GIT_HOOK_MARKER",
    "GitHookKVLayerSync",
    "HardwareProfile",
    "IncrementalDeltaReport",
    "KVHawkUpGateway",
    "MCP_TOOL_DEFINITIONS",
    "MODEL_TIERS",
    "UP_GATEWAY_SCHEMA",
    "UpGatewayMCPServer",
    "add_up_gateway_arguments",
    "build_v120_client_configs",
    "detect_hardware_and_select_tier",
    "format_v120_client_configs",
    "run_up_gateway",
    "select_model_tier",
]
