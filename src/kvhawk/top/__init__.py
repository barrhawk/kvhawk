"""kvhawk-top v0.4.0: Zero-PyTorch dual-mode Terminal KV-State Visualizer, Pop-The-Hood, Latent Injection, CoW Speculation & MCP."""

from .ai_tools import (
    kv_ablate_matrix,
    kv_cartridge_compare,
    kv_causal_trace,
    kv_hypothesis_test,
    kv_query_history,
)
from .attach import (
    AttachInventory,
    LiveAttachSession,
    format_savings_ticker,
    probe_attach_sources,
    read_dogfood_ticker_stats,
)
from .benchmark import BENCHMARK_SCHEMA, DIFF_SCHEMA, benchmark_trace, diff_traces
from .breakpoints import BreakpointHit, LatentBreakpoint, evaluate_breakpoints, parse_breakpoint
from .cartridges import CartridgeMeta, compare_cartridges, inspect_cartridge, scan_cartridges
from .controller import KVTopController
from .demos import generate_demo1_trace, generate_demo2_trace, generate_demo3_trace, run_demo_trace
from .emitter import KVFrameRingEmitter
from .mcp_server import MCP_PROTOCOL_VERSION, TOOLS_SPEC, KVHawkMCPServer
from .telemetry_store import DEFAULT_DB_PATH, TelemetryStore, save_trace_compressed
from .test_runner import run_fixture_suite
from .workshop import WorkshopIteration, WorkshopResult, run_workshop
from .monitor import (
    PRESET_PROFILES,
    DevianceReport,
    Deviation,
    ExpectedBehaviorProfile,
    WatchdogRule,
    evaluate_deviance,
    get_profile,
    learn_norm_from_trace,
    load_profile,
    parse_watchdog_rules,
    save_profile,
)
from .popthehood import (
    HardwareInfo,
    HoodInventory,
    PopTheHoodAdapter,
    ServiceProbe,
    probe_hood,
)
from .protocol import (
    KV_GREP_OPCODES,
    SCHEMA_VERSION,
    ZERO_TORCH_OK,
    CoWBranch,
    DerefInfo,
    KVFrame,
    KVPage,
    KVStreamClient,
    KVStreamServer,
    SelfJevState,
    StraceEvent,
    TokenAttribution,
    WhiskerSlot,
    Zone1Chip,
    assert_zero_torch,
    load_trace_jsonl,
    save_trace_jsonl,
)
from .renderer import render_frame
from .snapshot_card import export_snapshot_card, render_snapshot_card_html
from .speculate import SpeculativePreview, run_speculation

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "ZERO_TORCH_OK",
    "SCHEMA_VERSION",
    "KV_GREP_OPCODES",
    "BENCHMARK_SCHEMA",
    "DIFF_SCHEMA",
    "MCP_PROTOCOL_VERSION",
    "TOOLS_SPEC",
    "assert_zero_torch",
    "LatentBreakpoint",
    "BreakpointHit",
    "parse_breakpoint",
    "evaluate_breakpoints",
    "KVFrameRingEmitter",
    "TelemetryStore",
    "DEFAULT_DB_PATH",
    "save_trace_compressed",
    "CartridgeMeta",
    "scan_cartridges",
    "inspect_cartridge",
    "compare_cartridges",
    "WorkshopIteration",
    "WorkshopResult",
    "run_workshop",
    "run_fixture_suite",
    "kv_causal_trace",
    "kv_ablate_matrix",
    "kv_hypothesis_test",
    "kv_query_history",
    "kv_cartridge_compare",
    "KVPage",
    "Zone1Chip",
    "WhiskerSlot",
    "CoWBranch",
    "SelfJevState",
    "StraceEvent",
    "TokenAttribution",
    "DerefInfo",
    "KVFrame",
    "KVStreamServer",
    "KVStreamClient",
    "KVTopController",
    "ExpectedBehaviorProfile",
    "PRESET_PROFILES",
    "Deviation",
    "DevianceReport",
    "WatchdogRule",
    "evaluate_deviance",
    "learn_norm_from_trace",
    "get_profile",
    "load_profile",
    "save_profile",
    "parse_watchdog_rules",
    "SpeculativePreview",
    "run_speculation",
    "ServiceProbe",
    "HardwareInfo",
    "HoodInventory",
    "PopTheHoodAdapter",
    "probe_hood",
    "AttachInventory",
    "LiveAttachSession",
    "probe_attach_sources",
    "read_dogfood_ticker_stats",
    "format_savings_ticker",
    "export_snapshot_card",
    "render_snapshot_card_html",
    "KVHawkMCPServer",
    "save_trace_jsonl",
    "load_trace_jsonl",
    "generate_demo1_trace",
    "generate_demo2_trace",
    "generate_demo3_trace",
    "run_demo_trace",
    "benchmark_trace",
    "diff_traces",
    "render_frame",
]
