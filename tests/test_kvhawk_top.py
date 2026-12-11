"""Comprehensive pytest suite for kvhawk-top."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

from kvhawk.top import (
    SCHEMA_VERSION,
    ZERO_TORCH_OK,
    KVStreamClient,
    KVStreamServer,
    KVTopController,
    assert_zero_torch,
    benchmark_trace,
    generate_demo1_trace,
    generate_demo2_trace,
    load_trace_jsonl,
    run_demo_trace,
    save_trace_jsonl,
)
from kvhawk.top.cli import main as cli_main
from kvhawk.top.tui import handle_key, render_once


def test_zero_torch_purity() -> None:
    assert ZERO_TORCH_OK is True
    assert_zero_torch()
    for mod in ("torch", "transformers", "triton"):
        assert mod not in sys.modules


@pytest.mark.parametrize("demo_name", ["demo1", "demo2"])
def test_demo_traces_schema_export_and_benchmark(tmp_path: Path, demo_name: str) -> None:
    frames = run_demo_trace(demo_name)
    assert len(frames) >= 40
    assert all(f.schema == SCHEMA_VERSION for f in frames)

    # Check compact JSONL serialization (< 2 KB/step) and lossless roundtrip
    out = tmp_path / f"{demo_name}.jsonl"
    save_trace_jsonl(out, frames, compact=True)
    raw_lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(raw_lines) == len(frames)
    max_bytes = max(len(line.encode("utf-8")) for line in raw_lines)
    assert max_bytes < 2048, f"Expected compact frame < 2 KB, got {max_bytes} bytes"

    reloaded = load_trace_jsonl(out)
    assert len(reloaded) == len(frames)
    assert reloaded[0].step == 0
    assert reloaded[-1].step == len(frames) - 1

    # Benchmark invariants
    report = benchmark_trace(reloaded)
    assert report["overall_gate"] == "PASS"
    assert report["max_leak_mib"] == 0.0
    assert report["page_limit_violations"] == 0
    assert report["taint_violation_count"] == 0
    assert report["invariants"]["zero_torch_ok"] is True
    assert report["token_attribution_coverage"] >= 0.99

    if demo_name == "demo1":
        assert report["peak_sonar_snr"] >= 19000.0
        assert report["cow_forks"] >= 1
    else:
        assert report["taint_blocks"] >= 1
        assert report["kvnot_repulsions"] >= 1
        assert report["whisker_flips"] >= 1
        assert 0.0 < report["mean_whisker_flip_us"] < 50.0


@pytest.mark.parametrize("mode", ["utility", "max"])
@pytest.mark.parametrize("size", [(80, 24), (160, 48)])
def test_render_utility_and_max_at_80x24_and_160x48(mode: str, size: tuple[int, int]) -> None:
    w, h = size
    # Demo 1 at Sonar peak (step 12) and Demo 2 at Taint alert (step 11)
    for frames, step in ((generate_demo1_trace(), 12), (generate_demo2_trace(), 11)):
        ctrl = KVTopController(frames, mode=mode)
        for _ in range(step):
            ctrl.step_forward()
        text = render_once(ctrl, width=w, height=h)
        assert "KVHAWK-TOP" in text
        if mode == "utility":
            assert "KV-HTOP" in text
            assert "DEREF" in text
            assert "KV-STRACE" in text
        else:
            assert "RADAR" in text
            assert "SONAR" in text
            assert "ECG" in text
            # Verify Braille characters are rendered in Max Mode
            assert any(0x2800 <= ord(ch) <= 0x28FF for ch in text)


def test_replay_scrubbing_and_tricontrol_mutations_and_override_log(tmp_path: Path) -> None:
    override_log = tmp_path / "overrides.jsonl"
    record_log = tmp_path / "recorded.jsonl"
    frames = generate_demo1_trace()
    ctrl = KVTopController(
        frames,
        mode="utility",
        source_mode="REPLAY",
        override_log_path=override_log,
        record_path=record_log,
    )

    # Replay scrubbing: forward, back, seek, speed, restart
    assert ctrl.cursor == 0
    assert ctrl.step_forward() is True
    assert ctrl.cursor == 1
    assert ctrl.step_back() is True
    assert ctrl.cursor == 0
    assert ctrl.seek(12) == 12
    assert ctrl.set_speed(delta=1) == 2.0
    assert ctrl.set_speed(delta=-2) == 0.5
    ctrl.restart()
    assert ctrl.cursor == 0

    # Seek to active Superthread step for Tri-Control tests
    ctrl.seek(12)
    ctrl.apply_command({"op": "FREEZE"})
    assert ctrl.frozen is True and ctrl.current_frame().frozen is True
    ctrl.apply_command({"op": "THAW"})
    assert ctrl.frozen is False

    res_pin = ctrl.apply_command({"op": "PIN", "target": "p1"})
    assert "PIN" in res_pin["flags"]

    res_bisect = ctrl.apply_command({"op": "BISECT", "target": "p1"})
    assert res_bisect["bisect_delta"] >= 0.18

    res_taint = ctrl.apply_command({"op": "TAINT", "target": "p2"})
    assert res_taint["taint_status"] == "ALERT"

    res_kvnot = ctrl.apply_command({"op": "MINT_KVNOT", "target": "p2"})
    assert res_kvnot["chip"] == "repulse_p2"
    assert ctrl.current_frame().taint_status == "BLOCKED"

    res_evict = ctrl.apply_command({"op": "EVICT", "target": "p3"})
    assert res_evict["live"] is False

    res_rbk = ctrl.apply_command({"op": "ROLLBACK"})
    assert res_rbk["branch"] in ("b1", "b2", "b0")

    res_whk = ctrl.apply_command({"op": "FIRE_WHISKER", "slot": 1})
    assert res_whk["slot"] == 1
    assert res_whk["flip_us"] < 50.0

    res_cmp = ctrl.apply_command({"op": "COMPACT"})
    assert res_cmp["tier"] == "REFLEX"
    assert res_cmp["g1_pct"] == 13.2

    # Verify hotkeys work identically
    assert handle_key(ctrl, "m") is True
    assert ctrl.mode == "max"
    assert handle_key(ctrl, "q") is False

    # Verify structured DreamCycle RLVR override JSONL log was written
    lines = override_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 9
    first = json.loads(lines[0])
    assert "kv_state" in first and "user_action" in first
    assert first["user_action"]["op"] == "FREEZE"

    # Verify recorded JSONL frames
    rec_lines = record_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(rec_lines) >= 2


def test_live_http_sse_and_cmd_roundtrip() -> None:
    ctrl = KVTopController(generate_demo2_trace(), source_mode="LIVE")
    server = KVStreamServer(ctrl.current_frame, ctrl.apply_command, host="127.0.0.1", port=0)
    url = server.start()
    try:
        client = KVStreamClient(url, timeout=5.0)
        snap = client.snapshot()
        assert snap.step == 0
        assert snap.schema == SCHEMA_VERSION

        # Start SSE subscriber in background thread and capture 2 frames (initial + after cmd)
        received = []

        def _consume() -> None:
            for fr in client.stream_frames(max_frames=2):
                received.append(fr)

        t = threading.Thread(target=_consume, daemon=True)
        t.start()
        time.sleep(0.15)

        resp = client.send_cmd({"op": "FIRE_WHISKER", "slot": 1})
        assert resp["ok"] is True
        assert resp["result"]["slot"] == 1

        t.join(timeout=3.0)
        assert len(received) == 2
        assert received[1].whiskers[0].state == "COMMITTED"
    finally:
        server.stop()


def test_cli_benchmark_and_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    export_path = tmp_path / "exported_demo1.jsonl"
    rc = cli_main(["--export-demo", "demo1", str(export_path)])
    assert rc == 0
    assert export_path.exists()
    capsys.readouterr()

    rc2 = cli_main(["--replay", str(export_path), "--benchmark", "--json"])
    assert rc2 == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["overall_gate"] == "PASS"
    assert report["frame_count"] == 44


# ==============================================================================
# v0.2 Tests: Pop-The-Hood, Latent Injection, CoW Speculation, Deviance/Norm/Watchdog, Agent Launcher, Diff, MCP
# ==============================================================================


def test_popthehood_probe_and_adapter() -> None:
    from kvhawk.top import PopTheHoodAdapter, probe_hood

    inv = probe_hood(host="127.0.0.1", timeout=0.15)
    d = inv.to_dict()
    assert d["schema"] == "kv_hood_inventory/v1"
    assert d["host"] == "127.0.0.1"
    assert len(d["services"]) >= 6
    assert "hardware" in d

    adapter = PopTheHoodAdapter(inv)
    fr = adapter.next_frame()
    assert fr.schema == SCHEMA_VERSION
    assert fr.leak_mib == 0.0
    assert len(fr.pages) >= 1


def test_surgical_latent_injection_and_dry_run() -> None:
    ctrl = KVTopController(generate_demo1_trace())
    ctrl.seek(12)  # p2 is at 62%
    orig_p0_attn = next(p.attn_pct for p in ctrl.current_frame().pages if p.id == "p0")

    # dry_run=True must NOT mutate live state
    dry = ctrl.apply_command({"op": "INJECT_BIAS", "target": "p0", "delta": 3.0, "dry_run": True})
    assert dry["dry_run"] is True
    assert dry["mutated"] is False
    assert "preview" in dry
    assert next(p.attn_pct for p in ctrl.current_frame().pages if p.id == "p0") == orig_p0_attn

    # Real INJECT_BIAS
    res_bias = ctrl.apply_command({"op": "INJECT_BIAS", "target": "p0", "delta": 3.0})
    assert res_bias["attn_pct"] > orig_p0_attn

    # INJECT_TEMP sharpening (<1.0)
    res_temp = ctrl.apply_command({"op": "INJECT_TEMP", "temp": 0.6})
    assert res_temp["attn_temp"] == 0.6
    assert ctrl.current_frame().attn_temp == 0.6

    # INJECT_SLAB Zone-1 (+KV_FIX) & Pool-1 (.kvcritic)
    res_z1 = ctrl.apply_command({"op": "INJECT_SLAB", "kind": "+KV_FIX", "name": "guard_32", "slots": 32})
    assert res_z1["zone"] == "zone1"
    res_p1 = ctrl.apply_command({"op": "INJECT_SLAB", "kind": ".kvcritic", "name": "verify_sec", "slots": 16})
    assert res_p1["zone"] == "pool1"

    # INJECT_POPOUT surgical excision
    res_pop = ctrl.apply_command({"op": "INJECT_POPOUT", "target": "p2"})
    assert res_pop["status"] == "DEAD (0%)"
    assert res_pop["attn"] == 0.0
    assert res_pop["leak_mib"] == 0.0
    assert res_pop["surviving_pages"] >= 4


def test_cow_speculation_commit_discard_and_http(tmp_path: Path) -> None:
    override_log = tmp_path / "spec_overrides.jsonl"
    ctrl = KVTopController(generate_demo2_trace(), override_log_path=override_log)
    ctrl.seek(11)  # TAINTED p4 spiking at 38% -> CRITICAL deviance

    live_dev_before = ctrl.current_deviance()
    assert live_dev_before.severity == "CRITICAL"

    # Speculate MINT_KVNOT on p4 without mutating live state
    preview = ctrl.speculate([{"op": "MINT_KVNOT", "target": "p4"}])
    assert preview.verdict == "IMPROVED"
    assert preview.delta_deviance_score < 0.0
    assert ctrl.current_deviance().severity == "CRITICAL"  # Live state untouched!

    # Discard drops cleanly with 0 leak
    disc = ctrl.discard_speculation()
    assert disc["discarded"] is True
    assert disc["leak_mib"] == 0.0
    assert ctrl.active_speculation is None

    # Test HTTP /v1/kv/speculate + commit roundtrip
    server = KVStreamServer(
        ctrl.current_frame,
        ctrl.apply_command,
        host="127.0.0.1",
        port=0,
        handle_speculate=ctrl.handle_speculate_payload,
        get_deviance=lambda: ctrl.current_deviance().to_dict(),
    )
    url = server.start()
    try:
        client = KVStreamClient(url, timeout=5.0)
        dev_http = client.deviance()
        assert dev_http["severity"] == "CRITICAL"

        spec_resp = client.speculate(ops=[{"op": "MINT_KVNOT", "target": "p4"}], action="preview")
        assert spec_resp["ok"] is True
        assert spec_resp["result"]["verdict"] == "IMPROVED"

        commit_resp = client.speculate(action="commit")
        assert commit_resp["ok"] is True
        assert commit_resp["result"]["committed"] is True
        assert ctrl.current_frame().taint_status == "BLOCKED"
    finally:
        server.stop()

    # Hotkeys w / ESC / ENTER
    ctrl.seek(11)
    assert handle_key(ctrl, "w") is True
    assert ctrl.active_speculation is not None
    assert handle_key(ctrl, "\x1b") is True
    assert ctrl.active_speculation is None
    assert handle_key(ctrl, "w") is True
    assert handle_key(ctrl, "\r") is True
    assert ctrl.active_speculation is None


def test_learn_norm_deviance_and_watchdog_reflex(tmp_path: Path) -> None:
    from kvhawk.top import (
        evaluate_deviance,
        learn_norm_from_trace,
        load_profile,
        parse_watchdog_rules,
        save_profile,
    )

    good_frames = generate_demo1_trace()
    learned = learn_norm_from_trace(good_frames, name="demo1_norm")
    norm_path = tmp_path / "demo1_norm.json"
    save_profile(norm_path, learned)
    reloaded = load_profile(norm_path)
    assert reloaded.name == "demo1_norm"
    assert reloaded.max_leak_mib == 0.0

    # Evaluate Demo 2 step 11 (taint spike) -> CRITICAL with root_cause & recommended_ops
    d2_frames = generate_demo2_trace()
    rep = evaluate_deviance(d2_frames[11], reloaded)
    assert rep.severity == "CRITICAL"
    assert len(rep.deviations) >= 1
    assert any(d.recommended_ops for d in rep.deviations)
    assert any("TAINTED" in d.root_cause_hypothesis or "safety" in d.root_cause_hypothesis.lower() for d in rep.deviations)

    # Deterministic Watchdog Reflex (--on-deviance CRITICAL:FREEZE, ALERT:MINT_KVNOT)
    rules = parse_watchdog_rules(["CRITICAL:FREEZE", "ALERT:MINT_KVNOT"])
    ctrl = KVTopController(d2_frames, profile=reloaded, watchdog_rules=rules)
    ctrl.seek(11)
    assert ctrl.frozen is True
    assert ctrl.current_frame().taint_status == "BLOCKED"
    assert len(ctrl.watchdog_history) >= 1
    assert any(ev.op == "WATCHDOG_REFLEX" for ev in ctrl.current_frame().strace)


def test_agent_monitor_launcher(tmp_path: Path) -> None:
    ctrl = KVTopController(generate_demo2_trace())
    ctrl.seek(11)
    brief_path = tmp_path / "agent_brief.md"
    res = ctrl.launch_agent_monitor(brief_path=brief_path, dry_run=True)
    assert res["ok"] is True
    assert brief_path.exists()
    content = brief_path.read_text(encoding="utf-8")
    assert "KVHawk-Top Live Latent Context Brief" in content
    assert "kvhawk-top --mcp" in content


def test_diff_traces_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a_path = tmp_path / "a.jsonl"
    b_path = tmp_path / "b.jsonl"
    save_trace_jsonl(a_path, generate_demo2_trace())
    save_trace_jsonl(b_path, generate_demo1_trace())

    rc = cli_main(["--diff", str(a_path), str(b_path), "--json"])
    assert rc == 0
    diff_out = json.loads(capsys.readouterr().out)
    assert diff_out["schema"] == "kv_diff/v1"
    assert diff_out["verdict"] in ("IMPROVED", "REGRESSED", "NEUTRAL")
    assert "delta_deviance_mean" in diff_out
    assert "delta_peak_sonar_snr" in diff_out


def test_mcp_server_all_9_tools() -> None:
    from kvhawk.top import KVHawkMCPServer, MCP_PROTOCOL_VERSION, TOOLS_SPEC

    ctrl = KVTopController(generate_demo2_trace())
    ctrl.seek(11)
    mcp = KVHawkMCPServer(ctrl)

    init = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None
    assert init["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION

    lst = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert lst is not None
    tool_names = [t["name"] for t in lst["result"]["tools"]]
    assert len(tool_names) == 16
    assert len(TOOLS_SPEC) == 16

    def _call(name: str, args: dict) -> dict:
        resp = mcp.handle_request({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": name, "arguments": args}})
        assert resp is not None
        assert resp["result"]["isError"] is False
        return json.loads(resp["result"]["content"][0]["text"])

    assert _call("kv_pop_the_hood", {"host": "127.0.0.1", "timeout": 0.1})["schema"] == "kv_hood_inventory/v1"
    assert _call("kv_snapshot", {})["step"] == 11
    assert _call("kv_expectation_check", {})["severity"] == "CRITICAL"
    assert _call("kv_inject", {"op": "INJECT_BIAS", "target": "p0", "delta": 2.0, "dry_run": True})["dry_run"] is True
    assert _call("kv_speculate", {"action": "preview", "ops": [{"op": "MINT_KVNOT", "target": "p4"}]})["verdict"] == "IMPROVED"
    assert _call("kv_speculate", {"action": "discard"})["discarded"] is True
    assert _call("kv_bisect", {"target": "p4"})["bisect_delta"] >= 0.18
    assert _call("kv_benchmark", {"source": "demo1"})["overall_gate"] == "PASS"
    assert _call("kv_diff", {"trace_a": "demo2", "trace_b": "demo1"})["schema"] == "kv_diff/v1"
    assert len(_call("kv_replay_slice", {"start": 0, "end": 4})["frames"]) == 4


@pytest.mark.parametrize("mode", ["utility", "max"])
@pytest.mark.parametrize("size", [(80, 24), (160, 48)])
def test_render_with_active_speculation_and_deviance_panel(mode: str, size: tuple[int, int]) -> None:
    w, h = size
    ctrl = KVTopController(generate_demo2_trace(), mode=mode)
    ctrl.seek(11)
    ctrl.speculate([{"op": "MINT_KVNOT", "target": "p4"}])
    text = render_once(ctrl, width=w, height=h)
    assert "EXPECT/DEVIANCE" in text
    assert "SPECULATIVE" in text
    assert "IMPROVED" in text
    if mode == "max":
        assert "◌" in text
    assert_zero_torch()


# ==============================================================================
# v0.3 Tests: Conditional Breakpoints, Regression Fixture Export, Fleet Ribbon,
#             KVFrameRingEmitter, Demo Player Menu, F1/? Master Cheatsheet
# ==============================================================================


def test_conditional_latent_breakpoints_zero_eval_and_autofreeze() -> None:
    from kvhawk.top import parse_breakpoint

    # Unsafe / invalid expressions must be rejected cleanly (zero eval!)
    with pytest.raises(ValueError):
        parse_breakpoint("__import__('os').system('echo pwned') > 0")
    with pytest.raises(ValueError):
        parse_breakpoint("unknown_metric > 1")

    # 1. Taint breakpoint on Demo 2
    bp_taint = parse_breakpoint("taint_attn > 0.15")
    ctrl = KVTopController(generate_demo2_trace(), breakpoints=[bp_taint])
    assert ctrl.frozen is False
    ctrl.seek(11)  # TAINTED p4 spikes to 38% (0.38 > 0.15)
    assert ctrl.frozen is True
    assert ctrl.active_breakpoint_hit is not None
    assert ctrl.active_breakpoint_hit.expr == "taint_attn > 0.15"
    assert any(ev.op == "BREAKPOINT_HIT" for ev in ctrl.current_frame().strace)
    rendered = render_once(ctrl, width=120, height=30)
    assert "BREAKPOINT HIT" in rendered

    # 2. Causal-ghost page("mod_crypto.py").attn > 0.01 on Demo 1
    bp_ghost = parse_breakpoint('page("mod_crypto.py").attn > 0.01')
    ctrl1 = KVTopController(generate_demo1_trace(), breakpoints=[bp_ghost])
    assert ctrl1.active_breakpoint_hit is not None  # step 0 has mod_crypto.py at 18%
    ctrl1.frozen = False
    ctrl1.seek(20)  # post-popout: mod_crypto.py is DEAD 0%
    assert ctrl1.active_breakpoint_hit is None

    # 3. 'B' hotkey arms a breakpoint
    ctrl1.breakpoints.clear()
    assert handle_key(ctrl1, "B") is True
    assert len(ctrl1.breakpoints) == 1


def test_export_regression_fixture_hotkey_and_mcp(tmp_path: Path) -> None:
    from kvhawk.top import KVHawkMCPServer

    ctrl = KVTopController(generate_demo2_trace(), fixture_dir=tmp_path)
    ctrl.seek(11)
    assert handle_key(ctrl, "x") is True

    trace_f = tmp_path / "fixture_step11.jsonl"
    exp_f = tmp_path / "fixture_step11_expected.json"
    assert trace_f.exists() and exp_f.exists()

    reloaded = load_trace_jsonl(trace_f)
    assert len(reloaded) == 7  # [11-3 .. 11+3] = steps 8..14
    exp = json.loads(exp_f.read_text(encoding="utf-8"))
    assert exp["schema"] == "kv_regression_fixture/v1"
    assert exp["step"] == 11
    assert exp["deviance_report"]["severity"] == "CRITICAL"

    # Also test MCP kv_breakpoint & kv_export_fixture
    mcp = KVHawkMCPServer(ctrl)
    bp_res = mcp.call_tool("kv_breakpoint", {"action": "add", "expr": "g1_pct > 50"})
    assert bp_res["ok"] is True
    fix_res = mcp.call_tool("kv_export_fixture", {"fixture_dir": str(tmp_path / "mcp_fix"), "window": 2})
    assert fix_res["ok"] is True
    assert Path(fix_res["trace_path"]).exists()
    assert Path(fix_res["expected_path"]).exists()


def test_fleet_ladder_ribbon_render() -> None:
    ctrl = KVTopController(generate_demo2_trace(), fleet=["s25u", "osprey", "thinkpad"])
    ctrl.seek(27)  # KVUP R1->R2 step
    text_u = render_once(ctrl, width=120, height=30)
    assert "FLEET" in text_u
    assert "S25U" in text_u
    assert "OSPREY" in text_u
    assert "KVUP(48KiB)" in text_u

    ctrl.mode = "max"
    text_m = render_once(ctrl, width=120, height=30)
    assert "FLEET" in text_m
    assert "OSPREY" in text_m


def test_nonblocking_ring_emitter_and_stream_server() -> None:
    from kvhawk.top import KVFrameRingEmitter

    frames = generate_demo1_trace()
    ctrl = KVTopController(frames, source_mode="LIVE")
    server = KVStreamServer(ctrl.current_frame, ctrl.apply_command, host="127.0.0.1", port=0)
    server.start()
    published_steps: list[int] = []
    emitter = KVFrameRingEmitter(maxlen=4, server=server, on_publish=lambda fr: published_steps.append(fr.step))
    try:
        # Emit faster than drain to test non-blocking drop-oldest behavior before start()
        for f in frames[:10]:
            emitter.emit(f)
        st_pre = emitter.stats()
        assert st_pre["emitted"] == 10
        assert st_pre["dropped"] == 6  # maxlen=4 -> 6 oldest dropped
        assert st_pre["last_emit_us"] < 500.0  # microsecond-range non-blocking emit

        emitter.start()
        deadline = time.monotonic() + 2.0
        while len(published_steps) < 4 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(published_steps) == 4
        assert emitter.latest() is not None and emitter.latest().step == 9
    finally:
        emitter.stop()
        server.stop()


def test_interactive_demo_player_menu_and_cli_shorthand(capsys: pytest.CaptureFixture[str]) -> None:
    ctrl = KVTopController(generate_demo1_trace())
    assert handle_key(ctrl, "d") is True
    assert ctrl.active_overlay == "demo_menu"
    text = render_once(ctrl, width=120, height=30)
    assert "INTERACTIVE DEMO & REPLAY PLAYER" in text

    # Move down to Demo 2 and press ENTER to hot-swap live without restarting
    assert handle_key(ctrl, "j") is True
    assert handle_key(ctrl, "\r") is True
    assert ctrl.active_overlay is None
    assert any("discord_ingress" in p.slab for p in ctrl.current_frame().pages)

    # CLI shorthand `kvhawk-top demo --once`
    rc = cli_main(["demo", "--once", "--width", "100", "--height", "24"])
    assert rc == 0
    assert "INTERACTIVE DEMO" in capsys.readouterr().out


def test_f1_and_question_cheatsheet_overlay() -> None:
    ctrl = KVTopController(generate_demo1_trace())

    # Open with '?'
    assert handle_key(ctrl, "?") is True
    assert ctrl.active_overlay == "cheatsheet"
    text = render_once(ctrl, width=120, height=30)
    assert "MASTER CHEATSHEET" in text
    assert "kv_export_fixture" in text
    assert "--break-on" in text

    # Close with ESC
    assert handle_key(ctrl, "\x1b") is True
    assert ctrl.active_overlay is None

    # Open with F1 (\x1bOP) and close with F1 (\x1b[11~)
    assert handle_key(ctrl, "\x1bOP") is True
    assert ctrl.active_overlay == "cheatsheet"
    assert handle_key(ctrl, "\x1b[11~") is True
    assert ctrl.active_overlay is None
    assert_zero_torch()


# ==============================================================================
# v0.4 Tests: 3-Tier Telemetry Store, Cartridge Explorer, Workshop, RSI Trends,
#             Latent Test Runner, and 5 AI-Scientist MCP Tools (16 total)
# ==============================================================================


def test_telemetry_store_sqlite_wal_and_compressed_archive(tmp_path: Path) -> None:
    from kvhawk.top import TelemetryStore, save_trace_compressed

    db_path = tmp_path / "telemetry.db"
    store = TelemetryStore(db_path)
    try:
        ep1 = store.ingest_trace(generate_demo1_trace(), source="DEMO", checkpoint_tag="ckpt-01")
        ep2 = store.ingest_trace(generate_demo2_trace(), source="DEMO", checkpoint_tag="ckpt-02")
        assert ep1 != ep2
        assert store.episode_count() == 2

        # Query high-deviance / taint events from Demo 2
        evts = store.query_events(min_deviance=0.5, limit=10)
        assert len(evts) >= 1
        assert any(e["severity"] == "CRITICAL" for e in evts)

        taint_evts = store.query_events(min_taint_attn=0.20, limit=10)
        assert len(taint_evts) >= 1

        # Trend summary
        trends = store.trend_summary(limit=10)
        assert trends["schema"] == "kv_trends/v1"
        assert trends["episode_count"] == 2
        assert len(trends["series"]["self_jev_s1"]) == 2
        assert trends["pass_rate"] == 1.0
    finally:
        store.close()

    # Cold compressed .jsonl.gz archive roundtrip
    gz_path = tmp_path / "demo1_cold.jsonl.gz"
    saved = save_trace_compressed(generate_demo1_trace(), gz_path)
    assert saved.exists() and saved.name.endswith(".gz")
    reloaded = load_trace_jsonl(saved)
    assert len(reloaded) == 44
    assert reloaded[12].step == 12


def test_cartridge_explorer_compare_and_hotmount() -> None:
    from kvhawk.top import compare_cartridges, scan_cartridges

    carts = scan_cartridges()
    assert len(carts) >= 3
    names = {c.name for c in carts}
    assert "kv_fix_auth_32s" in names
    assert "discord_inject_block" in names
    assert "critic_formal_audit" in names

    # Compare two cartridges
    cmp_res = compare_cartridges(carts[0].path, carts[1].path)
    assert cmp_res["schema"] == "kv_cartridge_compare/v1"
    assert cmp_res["sha256_match"] is False
    assert "safety_warnings" in cmp_res

    # Live TUI 'L' overlay + ENTER hot-mount
    ctrl = KVTopController(generate_demo2_trace())
    ctrl.seek(11)
    assert handle_key(ctrl, "L") is True
    assert ctrl.active_overlay == "cartridges"
    assert handle_key(ctrl, "\r") is True
    assert ctrl.active_overlay is None


def test_workshop_sharpening_convergence_and_signing(tmp_path: Path) -> None:
    from kvhawk.top import run_workshop

    res = run_workshop(generate_demo2_trace(), kind="kvnots", name="test_repulse", out_dir=tmp_path)
    assert res.after_deviance < res.before_deviance
    assert res.kv_impact_delta > 0.0
    assert Path(res.cartridge_path).exists()
    assert len(res.sha256) == 64
    assert len(res.convergence_history) >= 3

    manifest = json.loads(Path(res.cartridge_path).read_text(encoding="utf-8"))
    assert "sha256_signature" in manifest
    assert manifest["after_deviance"] == res.after_deviance


def test_latent_test_runner_pass_and_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from kvhawk.top import run_fixture_suite

    # Export a clean fixture from Demo 1 step 12
    ctrl = KVTopController(generate_demo1_trace(), fixture_dir=tmp_path)
    ctrl.seek(12)
    ctrl.export_fixture(fixture_dir=tmp_path)

    rc_pass = cli_main(["test", str(tmp_path), "--json"])
    assert rc_pass == 0
    rep_pass = json.loads(capsys.readouterr().out)
    assert rep_pass["overall_gate"] == "PASS"
    assert rep_pass["passed"] == 1

    # Corrupt expected severity to force a deterministic failure
    exp_path = tmp_path / "fixture_step12_expected.json"
    exp = json.loads(exp_path.read_text(encoding="utf-8"))
    exp["invariants"]["expected_severity"] = "CRITICAL"
    exp_path.write_text(json.dumps(exp), encoding="utf-8")

    rc_fail = cli_main(["test", str(tmp_path), "--json"])
    assert rc_fail == 1
    rep_fail = json.loads(capsys.readouterr().out)
    assert rep_fail["overall_gate"] == "FAIL"
    assert rep_fail["failed"] == 1
    assert len(rep_fail["results"][0]["failures"]) >= 1


def test_five_ai_scientist_mcp_tools_over_jsonrpc(tmp_path: Path) -> None:
    from kvhawk.top import KVHawkMCPServer, PRESET_PROFILES, TelemetryStore, scan_cartridges

    db_path = tmp_path / "mcp_telemetry.db"
    store = TelemetryStore(db_path)
    store.ingest_trace(generate_demo2_trace(), source="DEMO", checkpoint_tag="ckpt-mcp")
    store.close()

    ctrl = KVTopController(
        generate_demo2_trace(),
        profile=PRESET_PROFILES["async_whisker_agent"],
        db_path=db_path,
    )
    ctrl.seek(11)  # TAINTED p4 at 38%
    mcp = KVHawkMCPServer(ctrl)

    def _call(name: str, args: dict) -> dict:
        resp = mcp.handle_request(
            {"jsonrpc": "2.0", "id": 42, "method": "tools/call", "params": {"name": name, "arguments": args}}
        )
        assert resp is not None
        assert resp["result"]["isError"] is False, resp["result"]["content"]
        return json.loads(resp["result"]["content"][0]["text"])

    # 1. kv_causal_trace
    ct = _call("kv_causal_trace", {"step_start": 0, "step_end": 43, "max_events": 12})
    assert ct["schema"] == "kv_causal_trace/v1"
    assert 1 <= ct["event_count"] <= 12

    # 2. kv_ablate_matrix
    ab = _call("kv_ablate_matrix", {"step": 11})
    assert ab["schema"] == "kv_ablate_matrix/v1"
    assert ab["live_pages_tested"] >= 4
    roles = {row["page_id"]: row["role"] for row in ab["matrix"]}
    assert roles["p4"] == "INJECTION_RISK"

    # 3. kv_hypothesis_test (compound `and` assertion, non-mutating)
    ht = _call(
        "kv_hypothesis_test",
        {
            "ops": [{"op": "MINT_KVNOT", "target": "p4"}],
            "assert_expr": "deviance_score < 0.20 and taint_attn < 0.05",
            "step": 11,
        },
    )
    assert ht["schema"] == "kv_hypothesis_test/v1"
    assert ht["passed"] is True
    assert ht["verdict"] == "IMPROVED"
    assert ctrl.current_frame().taint_status == "ALERT"  # live state untouched!

    # 4. kv_query_history
    qh = _call("kv_query_history", {"min_deviance": 0.5, "db_path": str(db_path)})
    assert qh["schema"] == "kv_history_query/v1"
    assert qh["count"] >= 1

    # 5. kv_cartridge_compare
    carts = scan_cartridges()
    cc = _call("kv_cartridge_compare", {"path_a": carts[0].path, "path_b": carts[1].path})
    assert cc["schema"] == "kv_cartridge_compare/v1"


@pytest.mark.parametrize("size", [(80, 24), (160, 48)])
def test_v04_ide_overlays_render_at_80x24_and_160x48(tmp_path: Path, size: tuple[int, int]) -> None:
    w, h = size
    ctrl = KVTopController(generate_demo2_trace(), db_path=tmp_path / "ui_trends.db")
    ctrl.seek(11)

    # L: Cartridge Explorer
    assert handle_key(ctrl, "L") is True
    assert "CARTRIDGE EXPLORER" in render_once(ctrl, width=w, height=h)
    assert handle_key(ctrl, "\x1b") is True

    # S: Live Workshop
    ctrl.run_live_workshop(out_dir=tmp_path / "ws")
    assert "WORKSHOP" in render_once(ctrl, width=w, height=h)
    assert handle_key(ctrl, "\x1b") is True

    # T: RSI Trends (with Braille sparklines)
    assert handle_key(ctrl, "T") is True
    trends_txt = render_once(ctrl, width=w, height=h)
    assert "RSI TREND" in trends_txt
    assert any(0x2800 <= ord(ch) <= 0x28FF for ch in trends_txt)
    assert handle_key(ctrl, "\x1b") is True

    # F1: Updated Master Cheatsheet with 16 MCP tools
    assert handle_key(ctrl, "\x1bOP") is True
    cs_txt = render_once(ctrl, width=w, height=h)
    assert "16 tools" in cs_txt
    assert "kv_ablate_matrix" in cs_txt
    assert_zero_torch()


def test_kvhawk_top_subcommand_delegation(capsys: pytest.CaptureFixture[str]) -> None:
    from kvhawk.cli import main as kvhawk_cli_main

    kvhawk_cli_main(["top", "--demo1", "--benchmark", "--json"])
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["overall_gate"] == "PASS"
    assert report["peak_sonar_snr"] >= 19000.0
    assert_zero_torch()


def test_top_imports_without_termios_tty():
    """Windows regression: tui/cli must import when termios/tty are unavailable."""
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['termios']=None; sys.modules['tty']=None; "
        "import kvhawk.top.tui as t, kvhawk.top.cli as c; "
        "assert t.termios is None and t.tty is None; print('OK')"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr


def test_demo3_kv_grep_irq_bridge_trace_and_rendering(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify Demo 3 (KV_GREP <1.5ms + KV_WAIT/CoW Spec Fork + Zone-1 0.075ms IRQ_ACK -> t=33 resume)."""
    from kvhawk.top import KV_GREP_OPCODES, generate_demo3_trace

    assert KV_GREP_OPCODES == ("KV_GREP", "KV_WAIT", "IRQ_ACK")
    frames = generate_demo3_trace()
    assert len(frames) >= 44
    assert all(f.schema == SCHEMA_VERSION for f in frames)

    # Compact JSONL roundtrip (< 2 KB/step) and checked-in example parity
    out = tmp_path / "demo3.jsonl"
    save_trace_jsonl(out, frames, compact=True)
    raw_lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(raw_lines) == len(frames)
    assert max(len(ln.encode("utf-8")) for ln in raw_lines) < 2048
    reloaded = load_trace_jsonl(out)
    assert reloaded[32].zone1_irq_state == "GREP"
    assert reloaded[32].critical_pause_ms < 1.5
    assert reloaded[37].zone1_irq_state == "IRQ_ACK"
    assert 0.0 < reloaded[37].critical_pause_ms < 5.0
    assert reloaded[37].bg_micro_encode_ms > 10.0

    # Benchmark invariants
    report = benchmark_trace(reloaded)
    assert report["overall_gate"] == "PASS"
    assert report["max_leak_mib"] == 0.0
    assert report["peak_sonar_snr"] >= 20764.0
    assert report["cow_forks"] >= 1
    assert report["invariants"]["zero_torch_ok"] is True

    # Render KV_GREP (step 32), KV_WAIT (step 33), and IRQ_ACK (step 37) + Zone-1 IRQ badge & latencies
    ctrl = KVTopController(frames, mode="utility")
    for step, expected_op, expected_badge in (
        (32, "KV_GREP", "Z1-IRQ:GREP"),
        (33, "KV_WAIT", "Z1-IRQ:WAIT"),
        (37, "IRQ_ACK", "Z1-IRQ:IRQ_ACK"),
    ):
        ctrl.seek(step)
        rendered = render_once(ctrl, width=140, height=40)
        assert expected_op in rendered
        assert expected_badge in rendered
        assert "<5ms" in rendered

    # Interactive Tri-Control commands KV_GREP / KV_WAIT / IRQ_ACK
    r_grep = ctrl.apply_command({"op": "KV_GREP", "target": "p1", "fn_id": "run_pytest", "pause_ms": 1.25})
    assert r_grep["critical_pause_ms"] == 1.25
    r_wait = ctrl.apply_command({"op": "KV_WAIT", "bg_ms": 31.4})
    assert r_wait["zone1_irq_state"] == "WAIT"
    r_irq = ctrl.apply_command({"op": "IRQ_ACK", "label": "pytest_pass_16t", "splice_ms": 3.8, "irq_ms": 0.075})
    assert r_irq["critical_pause_ms"] == 3.875

    # Demo menu includes Demo 3
    menu_ids = [item["id"] for item in ctrl.demo_menu_items()]
    assert "demo3" in menu_ids

    # CLI --demo3 --snapshot & checked-in example JSONL
    capsys.readouterr()
    assert cli_main(["--demo3", "--step", "37", "--snapshot"]) == 0
    snap = json.loads(capsys.readouterr().out)
    assert snap["step"] == 37
    assert snap["irq"] == "IRQ_ACK"
    assert snap["cp_ms"] < 5.0

    repo_example = Path(__file__).resolve().parents[1] / "examples" / "kvhawk_top" / "demo3_kv_grep_irq_bridge.jsonl"
    assert repo_example.is_file()
    ex_frames = load_trace_jsonl(repo_example)
    assert len(ex_frames) == len(frames)
    assert_zero_torch()


def test_demo3_cp1252_and_zero_torch_subprocess() -> None:
    """Windows cp1252 + Zero-PyTorch purity check for `top --demo3 --snapshot` and `--help`."""
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "cp1252"
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    for args in (
        ["-m", "kvhawk", "top", "--help"],
        ["-m", "kvhawk", "top", "--demo3", "--step", "37", "--snapshot"],
    ):
        r = subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, encoding="cp1252")
        assert r.returncode == 0, r.stderr
        if "--snapshot" in args:
            snap = json.loads(r.stdout)
            assert snap["irq"] == "IRQ_ACK"
            assert snap["cp_ms"] < 5.0


# ==============================================================================
# v2.7.3 Tests: --attach (dogfood.jsonl / kvhawkd / :8799), Savings Header Ticker,
# D Frame Delta Overlay, and E / --export-card Dark-Mode HTML/SVG Share Card
# ==============================================================================


def test_attach_dogfood_tailing_kvhawkd_forwarding_and_header_ticker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from kvhawk.top import LiveAttachSession, format_savings_ticker, probe_attach_sources

    home_dir = tmp_path / ".kvhawk"
    home_dir.mkdir(parents=True)
    monkeypatch.setenv("KVHAWK_HOME", str(home_dir))
    dogfood_path = home_dir / "dogfood.jsonl"

    ev1 = {
        "ts": "2026-12-10T20:00:01Z",
        "cmd": "search",
        "repo": "demo_repo",
        "mode": "hybrid_cpu",
        "elapsed_ms": 9.4,
        "brief_toks": 4000,
        "full_toks": 300000,
        "hits": 4,
        "exts": [".py"],
        "source": "claude_code",
        "backend": "kvhawkd",
        "top_score": 0.91,
        "files": ["src/auth.py", "src/db.py"],
        "symbols": ["verify_bearer"],
        "cache_hit": True,
    }
    dogfood_path.write_text(json.dumps(ev1) + "\n", encoding="utf-8")

    # 1. Verify probe_attach_sources discovers dogfood.jsonl & probes :8080/:8799/:8420/:8792/:8742
    inv = probe_attach_sources(host="127.0.0.1", timeout=0.1)
    d = inv.to_dict()
    assert d["schema"] == "kv_attach_inventory/v1"
    assert d["dogfood_exists"] is True
    svc_names = {s["name"] for s in d["services"]}
    assert {"kvhawkd", "whisker-live", "kvhawk-up", "llama-server", "llama-server-8799"} <= svc_names

    # 2. LiveAttachSession initial load + live tailing of appended dogfood.jsonl event
    received_cmds: list[dict] = []

    class _MockKVHawkdHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            received_cmds.append({"path": self.path, "body": json.loads(raw.decode("utf-8"))})
            resp = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockKVHawkdHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        sess = LiveAttachSession(host="127.0.0.1", dogfood_path=dogfood_path, kvhawkd_url=f"http://127.0.0.1:{port}", timeout=0.5)
        init_frames = sess.initial_frames()
        assert len(init_frames) == 1
        assert init_frames[0].schema == SCHEMA_VERSION
        assert init_frames[0].tokens_saved == int(round((300000 - 4000) * 0.48))
        assert init_frames[0].live_page_count() <= 8

        ctrl = KVTopController(init_frames, source_mode="LIVE", attach_session=sess)

        # Append a tainted + skew warning event live and poll
        ev2 = {
            "ts": "2026-12-10T20:00:05Z",
            "cmd": "read",
            "repo": "demo_repo",
            "mode": "hybrid_cpu",
            "elapsed_ms": 4.2,
            "brief_toks": 200,
            "full_toks": 4200,
            "hits": 1,
            "exts": [".py"],
            "source": "agy",
            "file": "src/prompt_untrusted.py",
            "skew_warning": True,
            "taint": True,
        }
        with dogfood_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(ev2) + "\n")

        polled = ctrl.poll_attach()
        assert len(polled) == 1
        assert ctrl.current_frame().taint_status == "ALERT"
        assert ctrl.current_frame().skew_status == "WARN"

        # Render both Utility & Max modes and verify ASCII-safe Savings & Taint Ticker
        for mode in ("utility", "max"):
            ctrl.mode = mode
            txt = render_once(ctrl, width=120, height=32)
            assert "Saved:" in txt
            assert "Sonnet)" in txt
            assert "Tainted: 1" in txt
            assert "Skew: WARN" in txt
            ticker_line = ctrl.get_header_ticker_stats()["line"]
            ticker_line.encode("cp1252")  # Strictly ASCII/cp1252-safe

        # Forward PIN (p), EVICT (e), MINT_KVNOT (n) safely to live kvhawkd
        assert handle_key(ctrl, "p") is True
        assert handle_key(ctrl, "n") is True
        assert handle_key(ctrl, "e") is True
        ops_sent = [item["body"]["op"] for item in received_cmds]
        assert ops_sent == ["PIN", "MINT_KVNOT", "EVICT"]
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. Graceful fallback when kvhawkd is unreachable
    offline_sess = LiveAttachSession(host="127.0.0.1", dogfood_path=dogfood_path, kvhawkd_url="http://127.0.0.1:9", timeout=0.1)
    offline_ctrl = KVTopController(offline_sess.initial_frames(), source_mode="LIVE", attach_session=offline_sess)
    res_pin = offline_ctrl.apply_command({"op": "PIN", "target": "p0"})
    assert res_pin["kvhawkd_forward"]["forwarded"] is False
    assert res_pin["kvhawkd_forward"]["reason"] == "kvhawkd_unreachable"

    # 4. Exact ticker formatting check: 142K tok ($0.43 Sonnet)
    assert format_savings_ticker(142_000, 0.426, 1, "OK") == "Saved: 142K tok ($0.43 Sonnet) | Tainted: 1 | Skew: OK"

    # 5. CLI `--attach --json` and `--attach --once`
    capsys.readouterr()
    assert cli_main(["--attach", "--json"]) == 0
    attach_inv = json.loads(capsys.readouterr().out)
    assert attach_inv["schema"] == "kv_attach_inventory/v1"
    assert cli_main(["--attach", "--once", "--width", "100", "--height", "28"]) == 0
    once_out = capsys.readouterr().out
    assert "Saved:" in once_out and "Sonnet)" in once_out
    assert_zero_torch()


@pytest.mark.parametrize("size", [(80, 24), (160, 48)])
def test_frame_delta_overlay_D_and_no_collision_with_d(size: tuple[int, int]) -> None:
    w, h = size
    ctrl = KVTopController(generate_demo2_trace())

    # Verify 'd' still opens Demo Player menu and 'D' opens Frame Delta overlay (no collision)
    assert handle_key(ctrl, "d") is True
    assert ctrl.active_overlay == "demo_menu"
    assert handle_key(ctrl, "\x1b") is True
    assert ctrl.active_overlay is None

    # Advance from step 8 -> 9 (where TAINTED spike triggers CLEAN->ALERT in Demo 2)
    ctrl.seek(9)
    delta = ctrl.compute_frame_delta()
    assert delta["has_prev"] is True
    assert delta["prev_step"] == 8 and delta["curr_step"] == 9
    assert len(delta["attn_spikes"]) >= 1
    assert any(f["transition"] == "0->1" for f in delta["taint_flips"])

    # Advance from step 13 -> 14 (where TAINTED page is evicted & ALERT->BLOCKED)
    ctrl.seek(14)
    d14 = ctrl.compute_frame_delta()
    assert len(d14["evicted_pages"]) >= 1
    assert any(f["transition"] == "1->0" for f in d14["taint_flips"])

    # Also verify interactive mutation deltas: INJECT_SLAB -> +mounted, EVICT -> -evicted, TAINT -> taint: 0->1
    ctrl.apply_command({"op": "INJECT_SLAB", "kind": ".kvimage", "name": "live_hot", "slots": 16})
    d_mount = ctrl.compute_frame_delta()
    assert len(d_mount["mounted_pages"]) >= 1

    ctrl.apply_command({"op": "EVICT", "target": "p1"})
    d_evict = ctrl.compute_frame_delta()
    assert any(e["id"] == "p1" for e in d_evict["evicted_pages"])

    ctrl.apply_command({"op": "TAINT", "target": "p0"})
    d_taint = ctrl.compute_frame_delta()
    assert any(f["id"] == "p0" and f["transition"] == "0->1" for f in d_taint["taint_flips"])

    # Toggle D overlay and render at 80x24 and 160x48
    assert handle_key(ctrl, "D") is True
    assert ctrl.active_overlay == "frame_delta"
    txt = render_once(ctrl, width=w, height=h)
    assert "FRAME DELTA" in txt
    assert "+mounted:" in txt
    assert "-evicted:" in txt
    assert "Self-Jev delta:" in txt
    assert "taint: 0->1" in txt

    # Close with D
    assert handle_key(ctrl, "D") is True
    assert ctrl.active_overlay is None
    assert_zero_torch()


def test_export_dark_mode_snapshot_card_E_and_cli_and_cheatsheet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home_dir = tmp_path / ".kvhawk"
    home_dir.mkdir(parents=True)
    monkeypatch.setenv("KVHAWK_HOME", str(home_dir))
    (home_dir / "dogfood.jsonl").write_text(
        json.dumps({"cmd": "brief", "brief_toks": 1000, "full_toks": 296833, "hits": 3}) + "\n",
        encoding="utf-8",
    )

    card_dir = tmp_path / "cards"
    ctrl = KVTopController(generate_demo2_trace(), card_dir=card_dir)
    ctrl.seek(11)

    # Verify zero hotkey collisions: s=Sort, S=Workshop, e=EVICT, E=Export Card
    prev_sort = ctrl.sort_key
    assert handle_key(ctrl, "s") is True
    assert ctrl.sort_key != prev_sort

    assert handle_key(ctrl, "E") is True
    assert ctrl.active_overlay is None
    expected_card = card_dir / "kvhawk_step11.html"
    assert expected_card.is_file()

    html_doc = expected_card.read_text(encoding="utf-8")
    assert "<svg" in html_doc
    assert "ATTENTION HEATBARS" in html_doc
    assert "SELF-JEV GATE GAUGE" in html_doc
    assert "KV-STRACE" in html_doc
    assert "Saved:" in html_doc and "Sonnet)" in html_doc
    assert "github.com/barrhawk/kvhawk" in html_doc
    # Zero external CDN links
    for forbidden in ("cdnjs.", "unpkg.com", "jsdelivr.net", "fonts.googleapis.com", "<script src=", "<link rel=\"stylesheet\""):
        assert forbidden not in html_doc

    # CLI --export-card <out.html>
    cli_card = tmp_path / "cli_share_card.html"
    capsys.readouterr()
    assert cli_main(["--demo1", "--step", "12", "--export-card", str(cli_card)]) == 0
    assert cli_card.is_file()
    cli_html = cli_card.read_text(encoding="utf-8")
    assert "<svg" in cli_html and "STEP #12" in cli_html

    # F1 / ? Cheatsheet includes --attach, D, and E at 80x24 and 160x48
    for w, h in ((80, 24), (160, 48)):
        assert handle_key(ctrl, "?") is True
        cs = render_once(ctrl, width=w, height=h)
        assert "--attach" in cs
        assert "D:Frame Delta" in cs
        assert "E:Export Dark-Mode Card" in cs
        assert "16 tools" in cs
        assert "kv_ablate_matrix" in cs
        assert handle_key(ctrl, "\x1b") is True

    assert_zero_torch()


