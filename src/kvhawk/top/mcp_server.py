"""Stdio MCP (2024-11-05) JSON-RPC 2.0 server exposing 9 KVHawk-Top latent control tools."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional

from .ai_tools import (
    kv_ablate_matrix,
    kv_cartridge_compare,
    kv_causal_trace,
    kv_hypothesis_test,
    kv_query_history,
)
from .benchmark import benchmark_trace, diff_traces
from .controller import KVTopController
from .demos import run_demo_trace
from .monitor import get_profile
from .popthehood import probe_hood
from .protocol import load_trace_jsonl
from .telemetry_store import DEFAULT_DB_PATH, TelemetryStore

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "kv_pop_the_hood",
        "description": "Zero-config auto-discovery of local/remote KVHawk daemons, Ollama, llama-server, vLLM, and GPU/VRAM hardware.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string", "default": "127.0.0.1"},
                "timeout": {"type": "number", "default": 0.25},
            },
        },
    },
    {
        "name": "kv_snapshot",
        "description": "Return the current live KVFrame snapshot (pages, attention, G1, VRAM, DEREF, whiskers, strace).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "step": {"type": "integer", "description": "Optional frame index to seek before snapshot"},
            },
        },
    },
    {
        "name": "kv_expectation_check",
        "description": "Evaluate current KVFrame against ExpectedBehaviorProfile; returns DevianceReport with root_cause_hypothesis and recommended_ops.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "profile": {"type": "string", "description": "Preset name or JSON profile path"},
            },
        },
    },
    {
        "name": "kv_inject",
        "description": "Execute a surgical latent injection or Tri-Control op (INJECT_BIAS, INJECT_SLAB, INJECT_TEMP, INJECT_POPOUT, PIN, EVICT, MINT_KVNOT, COMPACT, FREEZE, THAW). Supports dry_run=true.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {"type": "string"},
                "target": {"type": "string"},
                "delta": {"type": "number"},
                "kind": {"type": "string"},
                "name": {"type": "string"},
                "slots": {"type": "integer"},
                "temp": {"type": "number"},
                "dry_run": {"type": "boolean", "default": False},
            },
            "required": ["op"],
        },
    },
    {
        "name": "kv_speculate",
        "description": "Copy-on-Write (CoW) speculative shadow fork: preview ops[] without mutating live state, or commit/discard an active shadow.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["preview", "commit", "discard"], "default": "preview"},
                "ops": {"type": "array", "items": {"type": "object"}},
            },
        },
    },
    {
        "name": "kv_bisect",
        "description": "Trigger a 15ms Causal KV Bisect on a target page (or selected page).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string"},
            },
        },
    },
    {
        "name": "kv_benchmark",
        "description": "Run headless AI Latent Behavior Benchmark on the active trace, a demo ('demo1'/'demo2'), or a JSONL path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Optional 'demo1', 'demo2', or path to .jsonl trace"},
            },
        },
    },
    {
        "name": "kv_diff",
        "description": "Compute deterministic before/after latent diff between two JSONL traces or demos.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_a": {"type": "string"},
                "trace_b": {"type": "string"},
                "profile": {"type": "string"},
            },
            "required": ["trace_a", "trace_b"],
        },
    },
    {
        "name": "kv_replay_slice",
        "description": "Return a slice [start:end] of KVFrame dicts from the active trace or a JSONL file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "start": {"type": "integer", "default": 0},
                "end": {"type": "integer", "default": 5},
                "source": {"type": "string"},
            },
        },
    },
    {
        "name": "kv_breakpoint",
        "description": "Manage zero-eval conditional latent breakpoints (action: add|remove|list|check; e.g. 'taint_attn > 0.15' or 'page(\"mod_crypto.py\").attn > 0.01').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "remove", "list", "check"], "default": "list"},
                "expr": {"type": "string"},
            },
        },
    },
    {
        "name": "kv_export_fixture",
        "description": "Export [t-window..t+window] trace slice + paired *_expected.json regression fixture for pytest/GOLDEN_EVAL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fixture_dir": {"type": "string"},
                "window": {"type": "integer", "default": 3},
            },
        },
    },
    {
        "name": "kv_causal_trace",
        "description": "Compress a multi-step trace into a compact causal timeline (~250-400 tokens): attention jumps, Self-Jev transitions, taint spikes, interventions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "step_start": {"type": "integer"},
                "step_end": {"type": "integer"},
                "max_events": {"type": "integer", "default": 15},
                "source": {"type": "string"},
            },
        },
    },
    {
        "name": "kv_ablate_matrix",
        "description": "Run 1-shot CoW leave-one-out ablation across every live page at the current/given step, returning ranked Causal Matrix with roles (LOAD_BEARING|DISTRACTOR|INJECTION_RISK|NEUTRAL).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "step": {"type": "integer"},
            },
        },
    },
    {
        "name": "kv_hypothesis_test",
        "description": "Run ops[] on a CoW shadow fork and evaluate safe compound `and` assertion expression (assert_expr) without mutating live state.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ops": {"type": "array", "items": {"type": "object"}},
                "assert_expr": {"type": "string"},
                "step": {"type": "integer"},
            },
            "required": ["ops", "assert_expr"],
        },
    },
    {
        "name": "kv_query_history",
        "description": "Query the warm SQLite telemetry.db for historical failure clusters, high-deviance events, and episodes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string"},
                "min_deviance": {"type": "number"},
                "min_taint_attn": {"type": "number"},
                "kind": {"type": "string"},
                "severity": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
                "db_path": {"type": "string"},
            },
        },
    },
    {
        "name": "kv_cartridge_compare",
        "description": "Compare two KVHawk cartridges (sha256, kind, taint_bit, quant_bits, sqnr_db, tokens, page_diff, safety_warnings).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path_a": {"type": "string"},
                "path_b": {"type": "string"},
            },
            "required": ["path_a", "path_b"],
        },
    },
]


class KVHawkMCPServer:
    """In-process & stdio JSON-RPC 2.0 MCP server for kvhawk-top."""

    def __init__(self, ctrl: Optional[KVTopController] = None) -> None:
        self.ctrl = ctrl or KVTopController(run_demo_trace("demo1"))

    def _load_frames(self, source: Optional[str]) -> list:
        if not source:
            return self.ctrl.frames
        if source in ("demo1", "demo2"):
            return run_demo_trace(source)
        return load_trace_jsonl(source)

    def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "kv_pop_the_hood":
            host = str(args.get("host", "127.0.0.1"))
            timeout = float(args.get("timeout", 0.25))
            return probe_hood(host=host, timeout=timeout).to_dict()

        if name == "kv_snapshot":
            if "step" in args and args["step"] is not None:
                self.ctrl.seek(int(args["step"]))
            return self.ctrl.current_frame().to_dict(compact=True)

        if name == "kv_expectation_check":
            if args.get("profile"):
                self.ctrl.profile = get_profile(str(args["profile"]))
            return self.ctrl.current_deviance().to_dict()

        if name == "kv_inject":
            return self.ctrl.apply_command(dict(args))

        if name == "kv_speculate":
            return self.ctrl.handle_speculate_payload(dict(args))

        if name == "kv_bisect":
            cmd: Dict[str, Any] = {"op": "BISECT"}
            if args.get("target"):
                cmd["target"] = str(args["target"])
            return self.ctrl.apply_command(cmd)

        if name == "kv_benchmark":
            frames = self._load_frames(args.get("source"))
            return benchmark_trace(frames)

        if name == "kv_diff":
            fa = self._load_frames(str(args["trace_a"]))
            fb = self._load_frames(str(args["trace_b"]))
            prof = get_profile(args.get("profile")) if args.get("profile") else self.ctrl.profile
            return diff_traces(fa, fb, profile=prof)

        if name == "kv_replay_slice":
            frames = self._load_frames(args.get("source"))
            start = max(0, int(args.get("start", 0)))
            end = min(len(frames), int(args.get("end", start + 5)))
            return {
                "total": len(frames),
                "start": start,
                "end": end,
                "frames": [f.to_dict(compact=True) for f in frames[start:end]],
            }

        if name == "kv_breakpoint":
            action = str(args.get("action", "list")).lower()
            if action == "add":
                return self.ctrl.add_breakpoint(str(args["expr"]))
            if action == "remove":
                return self.ctrl.remove_breakpoint(str(args["expr"]))
            if action == "check":
                hits = self.ctrl._check_breakpoints()
                return {"ok": True, "hits": [h.to_dict() for h in hits], "breakpoints": self.ctrl.list_breakpoints()}
            return {"ok": True, "breakpoints": self.ctrl.list_breakpoints()}

        if name == "kv_export_fixture":
            return self.ctrl.export_fixture(
                fixture_dir=args.get("fixture_dir"),
                window=int(args.get("window", 3)),
            )

        if name == "kv_causal_trace":
            frames = self._load_frames(args.get("source"))
            return kv_causal_trace(
                frames,
                step_start=args.get("step_start"),
                step_end=args.get("step_end"),
                max_events=int(args.get("max_events", 15)),
                profile=self.ctrl.profile,
            )

        if name == "kv_ablate_matrix":
            return kv_ablate_matrix(self.ctrl, step=args.get("step"))

        if name == "kv_hypothesis_test":
            return kv_hypothesis_test(
                self.ctrl,
                ops=list(args["ops"]),
                assert_expr=str(args["assert_expr"]),
                step=args.get("step"),
            )

        if name == "kv_query_history":
            db_path = args.get("db_path") or self.ctrl.db_path or DEFAULT_DB_PATH
            store = TelemetryStore(db_path)
            try:
                return kv_query_history(
                    store,
                    model=args.get("model"),
                    min_deviance=args.get("min_deviance"),
                    min_taint_attn=args.get("min_taint_attn"),
                    kind=args.get("kind"),
                    severity=args.get("severity"),
                    limit=int(args.get("limit", 20)),
                )
            finally:
                store.close()

        if name == "kv_cartridge_compare":
            return kv_cartridge_compare(str(args["path_a"]), str(args["path_b"]))

        raise ValueError(f"Unknown MCP tool: {name!r}")

    def handle_request(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        req_id = req.get("id")
        method = str(req.get("method", ""))
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "kvhawk-top", "version": "0.4.0"},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOLS_SPEC},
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
                        "content": [{"type": "text", "text": json.dumps(payload)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> int:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": str(exc)},
                }
            else:
                resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
                sys.stdout.flush()
        return 0
