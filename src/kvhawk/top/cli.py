"""CLI entry point for `kvhawk-top v0.4.0` (Human TUI + Pop-The-Hood + Inject/Speculate + MCP + Benchmark/Diff)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path
from typing import List, Optional

from rich.console import Console
from rich.table import Table

from .attach import AttachInventory, LiveAttachSession, probe_attach_sources
from .benchmark import benchmark_trace, diff_traces
from .breakpoints import parse_breakpoint
from .cartridges import scan_cartridges
from .controller import KVTopController
from .demos import generate_demo1_trace, generate_demo2_trace, generate_demo3_trace, run_demo_trace
from .mcp_server import KVHawkMCPServer
from .monitor import (
    get_profile,
    learn_norm_from_trace,
    parse_watchdog_rules,
    save_profile,
)
from .popthehood import PopTheHoodAdapter, probe_hood
from .protocol import (
    KVFrame,
    KVStreamClient,
    KVStreamServer,
    assert_zero_torch,
    load_trace_jsonl,
    save_trace_jsonl,
)
from .renderer import render_frame
from .telemetry_store import DEFAULT_DB_PATH, TelemetryStore
from .test_runner import run_fixture_suite
from .workshop import run_workshop


def _default_override_log() -> Path:
    return Path.home() / ".local" / "state" / "kvhawk-top" / "overrides.jsonl"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kvhawk-top",
        description=(
            "Zero-PyTorch dual-mode (Human TUI + AI Programmatic/Benchmark/MCP) "
            "Terminal KV-State Visualizer & Master Control Console (v0.4.0)."
        ),
    )
    p.add_argument("subcmd", nargs="?", choices=["demo", "ls-cartridges", "workshop", "trends", "test"], help="Subcommand: demo | ls-cartridges | workshop | trends | test")
    p.add_argument("target_arg", nargs="?", default=None, help="Optional positional arg for subcommand (dir for ls-cartridges/test)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--demo1", action="store_true", help="Run Demo 1 (Superthread + HeadMem Sonar + Surgical Pop-Out)")
    src.add_argument("--demo2", action="store_true", help="Run Demo 2 (Async Whisker + Taint Firewall + .kvnots + R1->R2)")
    src.add_argument("--demo3", action="store_true", help="Run Demo 3 (KV_GREP <1.5ms + KV_WAIT/CoW Spec Fork + Zone-1 0.075ms IRQ_ACK)")
    src.add_argument("--demo-menu", action="store_true", help="Open Interactive Demo & Replay Player Menu on startup")
    src.add_argument("--replay", metavar="TRACE_JSONL", help="Replay a kv_frame/v1 JSONL trace file")
    src.add_argument("--connect", metavar="URL", help="Connect to a live KVStreamServer (e.g. http://127.0.0.1:8765)")
    src.add_argument("--popthehood", action="store_true", help="Zero-config auto-discovery of KVHawk/Ollama/llama-server/vLLM + GPU")
    src.add_argument("--attach", action="store_true", help="Zero-config live attach to dogfood.jsonl + kvhawkd/Whisker-Live/kvhawk up/llama-server")

    p.add_argument("--host", default="127.0.0.1", help="Target host/IP for --popthehood / --attach (default: 127.0.0.1)")
    p.add_argument("--dogfood", metavar="PATH", default=None, help="Optional dogfood.jsonl path for --attach")
    p.add_argument("--max", dest="max_mode", action="store_true", help="Start in 24-bit TrueColor Braille Max Mode")
    p.add_argument("--export-demo", nargs=2, metavar=("DEMO", "OUT_JSONL"), help="Export demo1, demo2, or demo3 to JSONL and exit")
    p.add_argument("--export-card", metavar="OUT_HTML", help="Export self-contained dark-mode HTML/SVG share card and exit")
    p.add_argument("--card-dir", default=None, metavar="DIR", help="Directory for 1-key dark-mode card export (default: /tmp/kvhawk_cards)")
    p.add_argument("--record", metavar="OUT_JSONL", help="Record displayed frames to a kv_frame/v1 JSONL file")
    p.add_argument("--override-log", metavar="PATH", help="JSONL log path for human/AI Tri-Control overrides (DreamCycle RLVR)")

    # Expectation vs. Deviance + Watchdog + Norm Learning
    p.add_argument("--norm", metavar="PRESET_OR_JSON", default=None, help="ExpectedBehaviorProfile preset (coding_superthread|async_whisker_agent|strict_security) or JSON path")
    p.add_argument("--learn-norm", metavar="GOOD_TRACE_JSONL", help="Learn empirical mean +/- 2 sigma norm profile from a good JSONL trace")
    p.add_argument("-o", "--out", metavar="OUT_PATH", help="Output path (used with --learn-norm)")
    p.add_argument("--on-deviance", action="append", default=[], metavar="SEV:OP[:TARGET]", help="Deterministic watchdog reflex (repeatable, e.g. CRITICAL:FREEZE or ALERT:MINT_KVNOT)")
    p.add_argument("--break-on", action="append", default=[], metavar="EXPR", help="Conditional latent breakpoint (repeatable, e.g. 'taint_attn > 0.15' or 'page(\"mod_crypto.py\").attn > 0.01')")
    p.add_argument("--fixture-dir", default="/tmp/kvhawk_fixtures", metavar="DIR", help="Directory for 1-key regression fixture export (default: /tmp/kvhawk_fixtures)")
    p.add_argument("--fleet", default="", metavar="NODES", help="Comma-separated multi-node Fleet Ladder Ribbon (e.g. s25u,osprey,thinkpad)")
    p.add_argument("--db-path", default=None, metavar="PATH", help="SQLite telemetry DB path (default: ~/.kvhawk/telemetry.db)")
    p.add_argument("--cartridge-dir", action="append", default=[], metavar="DIR", help="Additional cartridge directory to scan (repeatable)")
    p.add_argument("--kind", default="kvskill", metavar="KIND", help="Workshop cartridge kind (kvskill|kvnots|kv_fix)")
    p.add_argument("--from-trace", default="demo2", metavar="TRACE", help="Workshop source trace (demo1|demo2|demo3|path.jsonl)")
    p.add_argument("--model", default=None, metavar="MODEL", help="Optional model filter for trends")

    # Benchmark, Diff, Inject, Speculate, MCP
    p.add_argument("--benchmark", action="store_true", help="Run headless AI Latent Behavior Benchmark on the trace")
    p.add_argument("--diff", nargs=2, metavar=("TRACE_A", "TRACE_B"), help="Deterministic before/after latent diff between two JSONL traces")
    p.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    p.add_argument("--snapshot", action="store_true", help="Print the current KVFrame snapshot as JSON and exit")
    p.add_argument("--send-cmd", metavar="JSON_CMD", help="Send a JSON Tri-Control command (e.g. '{\"op\":\"PIN\",\"target\":\"p0\"}')")
    p.add_argument("--inject", metavar="JSON_CMD", help="Execute a surgical latent injection op (supports dry_run:true)")
    p.add_argument("--speculate", metavar="JSON_OPS", help="Run CoW speculative shadow fork on JSON list of ops and print diff")
    p.add_argument("--mcp", action="store_true", help="Run stdio MCP (2024-11-05) JSON-RPC 2.0 server")

    p.add_argument("--serve", metavar="HOST:PORT", help="Expose live SSE /v1/kv/stream, /v1/kv/cmd, /v1/kv/speculate, /v1/kv/deviance")
    p.add_argument("--agent-cmd", metavar="CMD", default=None, help="Agent command to launch on 'a' hotkey (default: auto-detect agy/claude/$SHELL)")

    p.add_argument("--once", action="store_true", help="Render a single frame to stdout and exit")
    p.add_argument("--step", type=int, default=None, help="Seek to a specific frame index before rendering/snapshot")
    p.add_argument("--width", type=int, default=None, help="Override render width (for --once)")
    p.add_argument("--height", type=int, default=None, help="Override render height (for --once)")
    p.add_argument("--speed", type=float, default=1.0, help="Initial playback speed (0.25..4.0)")
    return p


def _print_table(title: str, data: dict) -> None:
    console = Console()
    tbl = Table(title=title)
    tbl.add_column("Metric", style="bold cyan")
    tbl.add_column("Value", style="white")
    for k, v in data.items():
        tbl.add_row(k, json.dumps(v) if isinstance(v, (dict, list)) else str(v))
    console.print(tbl)


def resolve_bare_top_startup(
    host: str = "127.0.0.1",
    dogfood_path: Optional[Path | str] = None,
    timeout: float = 0.25,
) -> tuple[List[KVFrame], str, Optional[LiveAttachSession], bool, AttachInventory]:
    """Probe live sources for zero-flag `kvhawk top`; auto-attach if alive, else open Demo Player."""
    inv = probe_attach_sources(host=host, dogfood_path=dogfood_path, timeout=timeout)
    has_live = bool(inv.dogfood_exists or inv.alive_services())
    if has_live:
        sess = LiveAttachSession(host=host, dogfood_path=dogfood_path, timeout=timeout)
        frames = sess.initial_frames()
        return frames, "LIVE", sess, False, inv
    return generate_demo1_trace(), "DEMO", None, True, inv


def main(argv: Optional[List[str]] = None) -> int:
    assert_zero_torch()
    parser = build_parser()
    args = parser.parse_args(argv)

    # 0. v0.4 IDE Subcommands: ls-cartridges, workshop, trends, test
    if args.subcmd == "ls-cartridges":
        dirs = [args.target_arg] if args.target_arg else (args.cartridge_dir or None)
        carts = [c.to_dict() for c in scan_cartridges(dirs)]
        if args.as_json:
            print(json.dumps({"schema": "kv_cartridges/v1", "count": len(carts), "cartridges": carts}, indent=2))
        else:
            console = Console()
            tbl = Table(title=f"KVHawk Cartridges ({len(carts)})")
            for col in ("NAME", "KIND", "QUANT", "SQNR", "TOKENS", "TAINT", "SHA256"):
                tbl.add_column(col)
            for c in carts:
                tbl.add_row(c["name"], c["kind"], f"{c['quant_bits']}b", f"{c['sqnr_db']}dB", str(c["tokens"]), str(c["taint_bit"]), c["sha256"][:12])
            console.print(tbl)
        return 0

    if args.subcmd == "workshop":
        src = args.from_trace
        w_frames = run_demo_trace(src) if src in ("demo1", "demo2", "demo3") else load_trace_jsonl(src)
        prof = get_profile(args.norm)
        res = run_workshop(w_frames, kind=args.kind, out_dir=args.out, profile=prof)
        if args.as_json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            _print_table(f"KVHAWK-TOP Workshop [{res.kind}]", res.to_dict())
        return 0

    if args.subcmd == "trends":
        store = TelemetryStore(args.db_path or DEFAULT_DB_PATH)
        try:
            if store.episode_count() == 0:
                store.ingest_trace(generate_demo1_trace(), source="DEMO", checkpoint_tag="ckpt-demo1")
                store.ingest_trace(generate_demo2_trace(), source="DEMO", checkpoint_tag="ckpt-demo2")
            summary = store.trend_summary(model=args.model)
        finally:
            store.close()
        if args.as_json:
            print(json.dumps(summary, indent=2))
        else:
            _print_table("KVHAWK-TOP RSI Trends", {k: v for k, v in summary.items() if k != "episodes"})
        return 0

    if args.subcmd == "test":
        fdir = args.target_arg or args.fixture_dir
        report = run_fixture_suite(fdir)
        if args.as_json:
            print(json.dumps(report, indent=2))
        else:
            console = Console()
            tbl = Table(title=f"KVHAWK-TOP Latent Test Runner [{report['overall_gate']}] ({report['passed']}/{report['total']} passed)")
            for col in ("FIXTURE", "STEP", "STATUS", "SEVERITY", "DEVIANCE", "FAILURES"):
                tbl.add_column(col)
            for r in report["results"]:
                tbl.add_row(
                    r["fixture"],
                    str(r.get("step", "-")),
                    "PASS" if r["passed"] else "FAIL",
                    str(r.get("severity", "-")),
                    str(r.get("deviance_score", "-")),
                    "; ".join(r.get("failures", [])),
                )
            console.print(tbl)
        return 0 if report["overall_gate"] == "PASS" else 1

    # 1. --export-demo
    if args.export_demo:
        demo_name, out_path = args.export_demo
        frames = run_demo_trace(demo_name)
        saved = save_trace_jsonl(out_path, frames, compact=True)
        print(f"Exported {len(frames)} kv_frame/v1 frames ({demo_name}) -> {saved}")
        return 0

    # 2. --learn-norm
    if args.learn_norm:
        src_frames = run_demo_trace(args.learn_norm) if args.learn_norm in ("demo1", "demo2", "demo3") else load_trace_jsonl(args.learn_norm)
        learned = learn_norm_from_trace(src_frames, name=Path(args.learn_norm).stem)
        if args.out:
            saved = save_profile(args.out, learned)
            if args.as_json:
                print(json.dumps(learned.to_dict(), indent=2))
            else:
                print(f"Learned norm profile from {len(src_frames)} frames -> {saved}")
        else:
            print(json.dumps(learned.to_dict(), indent=2))
        return 0

    # 3. --diff
    if args.diff:
        a_path, b_path = args.diff
        fa = run_demo_trace(a_path) if a_path in ("demo1", "demo2", "demo3") else load_trace_jsonl(a_path)
        fb = run_demo_trace(b_path) if b_path in ("demo1", "demo2", "demo3") else load_trace_jsonl(b_path)
        prof = get_profile(args.norm)
        res = diff_traces(fa, fb, profile=prof)
        if args.as_json:
            print(json.dumps(res, indent=2))
        else:
            _print_table(f"KVHAWK-TOP Latent Diff [{res['verdict']}]", res)
        return 0

    # 4. --popthehood / --attach --json (inventory report)
    if args.popthehood and args.as_json and not args.once and not args.export_card:
        inv = probe_hood(host=args.host)
        print(json.dumps(inv.to_dict(), indent=2))
        return 0

    if args.attach and args.as_json and not args.once and not args.export_card and not args.snapshot and not args.benchmark:
        inv = probe_attach_sources(host=args.host, dogfood_path=args.dogfood)
        print(json.dumps(inv.to_dict(), indent=2))
        return 0

    # 5. Remote --connect one-shot commands
    if args.connect and (args.snapshot or args.send_cmd or args.inject or args.speculate):
        client = KVStreamClient(args.connect)
        if args.inject or args.send_cmd:
            cmd = json.loads(args.inject or args.send_cmd)
            print(json.dumps(client.send_cmd(cmd), indent=2))
            return 0
        if args.speculate:
            ops = json.loads(args.speculate)
            print(json.dumps(client.speculate(ops=ops if isinstance(ops, list) else [ops]), indent=2))
            return 0
        if args.snapshot:
            print(json.dumps(client.snapshot().to_dict(compact=True), indent=2))
            return 0

    # 6. Load frames
    remote_client: Optional[KVStreamClient] = None
    attach_session: Optional[LiveAttachSession] = None
    auto_demo_menu = False
    is_bare_top = not any(
        (
            args.subcmd,
            args.demo1,
            args.demo2,
            args.demo3,
            args.demo_menu,
            args.replay,
            args.connect,
            args.popthehood,
            args.attach,
            args.benchmark,
            args.mcp,
            args.diff,
            args.export_demo,
            args.learn_norm,
            args.export_card,
            args.snapshot,
            args.send_cmd,
            args.inject,
            args.speculate,
        )
    )
    if args.attach:
        attach_session = LiveAttachSession(host=args.host, dogfood_path=args.dogfood)
        frames = attach_session.initial_frames()
        source_mode = "LIVE"
    elif is_bare_top:
        frames, source_mode, attach_session, auto_demo_menu, _ = resolve_bare_top_startup(
            host=args.host,
            dogfood_path=args.dogfood,
        )
    elif args.popthehood:
        inv = probe_hood(host=args.host)
        adapter = PopTheHoodAdapter(inv)
        frames = [adapter.next_frame()]
        source_mode = "LIVE"
    elif args.connect:
        remote_client = KVStreamClient(args.connect)
        frames = [remote_client.snapshot()]
        source_mode = "LIVE"
    elif args.replay:
        frames = load_trace_jsonl(args.replay)
        source_mode = "REPLAY"
    elif args.demo2:
        frames = generate_demo2_trace()
        source_mode = "DEMO"
    elif args.demo3:
        frames = generate_demo3_trace()
        source_mode = "DEMO"
    else:
        frames = generate_demo1_trace()
        source_mode = "DEMO"

    # 7. Headless AI Benchmark Mode
    if args.benchmark:
        report = benchmark_trace(frames)
        if args.as_json:
            print(json.dumps(report, indent=2))
        else:
            _print_table(f"KVHAWK-TOP Latent Behavior Benchmark [{report['overall_gate']}]", report)
        return 0 if report["overall_gate"] == "PASS" else 2

    profile = get_profile(args.norm)
    watchdog_rules = parse_watchdog_rules(args.on_deviance) if args.on_deviance else []
    breakpoints = [parse_breakpoint(e) for e in args.break_on] if args.break_on else []
    fleet_nodes = [n.strip() for n in args.fleet.split(",") if n.strip()] if args.fleet else []
    override_path = Path(args.override_log) if args.override_log else _default_override_log()

    ctrl = KVTopController(
        frames=frames,
        mode="max" if args.max_mode else "utility",
        source_mode=source_mode,
        speed=args.speed,
        override_log_path=override_path,
        record_path=args.record,
        profile=profile,
        watchdog_rules=watchdog_rules,
        breakpoints=breakpoints,
        fleet=fleet_nodes,
        fixture_dir=args.fixture_dir,
        db_path=args.db_path,
        cartridge_dirs=args.cartridge_dir or None,
        agent_cmd=args.agent_cmd,
        attach_session=attach_session,
        card_dir=args.card_dir,
    )

    if args.demo_menu or args.subcmd == "demo" or auto_demo_menu:
        ctrl.active_overlay = "demo_menu"

    if args.step is not None:
        ctrl.seek(args.step)

    if args.export_card:
        card_res = ctrl.export_snapshot_card(out_path=args.export_card)
        if args.as_json:
            print(json.dumps(card_res, indent=2))
        else:
            print(f"Exported dark-mode share card (step #{card_res['step']}) -> {card_res['path']}")
        return 0

    # 8. --mcp stdio server
    if args.mcp:
        return KVHawkMCPServer(ctrl).serve_stdio()

    # 9. One-shot local inject / send-cmd / speculate / snapshot
    if args.inject or args.send_cmd:
        cmd = json.loads(args.inject or args.send_cmd)
        print(json.dumps(ctrl.apply_command(cmd), indent=2))
        return 0

    if args.speculate:
        raw_ops = json.loads(args.speculate)
        ops = raw_ops if isinstance(raw_ops, list) else [raw_ops]
        print(json.dumps(ctrl.speculate(ops).to_dict(), indent=2))
        return 0

    if args.snapshot:
        print(json.dumps(ctrl.current_frame().to_dict(compact=True), indent=2))
        return 0

    # Optional live SSE/Control/Speculate/Deviance HTTP server
    server: Optional[KVStreamServer] = None
    if args.serve:
        host, _, port_str = args.serve.partition(":")
        host = host or "127.0.0.1"
        port = int(port_str) if port_str else 8765
        server = KVStreamServer(
            ctrl.current_frame,
            ctrl.apply_command,
            host=host,
            port=port,
            handle_speculate=ctrl.handle_speculate_payload,
            get_deviance=lambda: ctrl.current_deviance().to_dict(),
        )
        ctrl.server_url = server.start()
        if args.once:
            print(f"Serving at {ctrl.server_url}", file=sys.stderr)

    # Background SSE subscriber if --connect TUI
    if remote_client is not None and not args.once:
        def _bg_stream() -> None:
            try:
                for fr in remote_client.stream_frames():
                    ctrl.push_live_frame(fr)
            except Exception:
                pass

        threading.Thread(target=_bg_stream, daemon=True).start()

    try:
        if args.once:
            console = Console(
                width=args.width or 120,
                height=args.height or 36,
                color_system="truecolor",
                force_terminal=True,
            )
            console.print(render_frame(ctrl, width=console.width, height=console.height))
            return 0

        from .tui import run_tui

        run_tui(ctrl, loop_playback=(source_mode != "REPLAY"), remote_client=remote_client)
        return 0
    finally:
        if server is not None:
            server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
