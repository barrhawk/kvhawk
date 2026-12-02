#!/usr/bin/env python3
"""v0.8.1 Agent-to-Agent KV Bus Test Suite (0.00 CU, strict Zero-PyTorch).

Covers:
1. Tier-1 same-weight handoff & pickup (`summary_tokens=0`, `< 300 B` wire packet, HMAC + BlockJack verified).
2. Tier-2 heterogeneous/cloud pickup (auto-resolves disk-verified `ChiefOfStaffEngine.brief()` + verbatim snippets).
3. Persistence across fresh `KVAgentBus` and `MCPServer` restart (atomic fsync+replace + persisted bus HMAC key).
4. 3/3+ tamper rejections: modified `pinned_blocks`, modified `task`, cross-agent `to_agent` spoof, plus `kvlayer_ids` & `model_weight_sha`.
5. Secret redaction (`sk-` / `ghp_` never hits disk in `inbox_<to_agent>.json`).
6. MCP JSON-RPC `kvhawk_handoff` + `kvhawk_pickup` end-to-end, `<= 35`-word descriptions, and `--no-chief-of-staff` 5-tool preservation.
7. `benchmarks/v081/eval_a2a_kv_handoff_l4.py --dry-run-cpu` + JSON-vs-MD report parity.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Strict sys.meta_path Zero-PyTorch blocker (active for the entire test module)
# ---------------------------------------------------------------------------
_FORBIDDEN_PREFIXES = (
    "torch",
    "transformers",
    "triton",
    "modal",
    "bitsandbytes",
    "accelerate",
    "deepspeed",
    "vllm",
)


class _ZeroTorchBlocker:
    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        root = fullname.split(".", 1)[0]
        if root in _FORBIDDEN_PREFIXES:
            raise ImportError(f"Zero-PyTorch blocker forbids importing {fullname!r}")
        return None


_BLOCKER = _ZeroTorchBlocker()


@pytest.fixture(autouse=True, scope="module")
def _enforce_zero_torch_meta_path():
    sys.meta_path.insert(0, _BLOCKER)
    try:
        for mod in _FORBIDDEN_PREFIXES:
            assert mod not in sys.modules, f"Forbidden module already loaded: {mod}"
        yield
        for mod in _FORBIDDEN_PREFIXES:
            assert mod not in sys.modules, f"Forbidden module leaked during test run: {mod}"
    finally:
        if _BLOCKER in sys.meta_path:
            sys.meta_path.remove(_BLOCKER)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _seed_repo(root: Path) -> Path:
    (root / "src" / "a2a_demo").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "src" / "a2a_demo" / "__init__.py").write_text('"""A2A demo package."""\n', encoding="utf-8")
    (root / "src" / "a2a_demo" / "ledger.py").write_text(
        '"""Ledger transfer kernel."""\n\n'
        "def settle_batch(entries: list[float], fee_bps: int = 15) -> float:\n"
        '    """Settle a batch of positive transfers with basis-point fee."""\n'
        "    gross = sum(entries)\n"
        "    return round(gross * (1.0 - fee_bps / 10_000.0), 4)\n",
        encoding="utf-8",
    )
    (root / "src" / "a2a_demo" / "router.py").write_text(
        '"""Router calling settle_batch."""\n'
        "from a2a_demo.ledger import settle_batch\n\n"
        "def dispatch_settlement(amounts: list[float]) -> dict:\n"
        '    return {"net": settle_batch(amounts, fee_bps=20)}\n',
        encoding="utf-8",
    )
    (root / "tests" / "test_ledger.py").write_text(
        "from a2a_demo.ledger import settle_batch\n\n"
        "def test_settle():\n"
        "    assert settle_batch([100.0], fee_bps=100) == 99.0\n",
        encoding="utf-8",
    )
    return root


def _rpc_call(mcp: Any, req_id: int, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    resp = mcp.handle_message({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    })
    assert resp is not None
    assert "result" in resp, f"JSON-RPC error for {tool_name}: {resp}"
    assert not resp["result"]["isError"], f"Tool {tool_name} error: {resp['result']['content']}"
    return json.loads(resp["result"]["content"][0]["text"])


# ---------------------------------------------------------------------------
# 1. Tier-1 Same-Weight Zero-Text KV Handoff & Pickup
# ---------------------------------------------------------------------------
def test_tier1_zero_text_kv_handoff_and_pickup(tmp_path: Path):
    from kvhawk.kv_agent_bus import KVAgentBus

    bus = KVAgentBus(store_dir=tmp_path / "bus_store")
    model_sha = "a" * 64
    img_sha = "b" * 64

    sent = bus.handoff(
        from_agent="investigator-a",
        to_agent="coder-b",
        task="Locate BlockJackMACGuard",
        kvimage_sha=img_sha,
        kvlayer_ids=["layer_v081"],
        pinned_blocks=[3, 7, 12],
        model_weight_sha=model_sha,
        l8_hop_b64="AQIDBA==",
        note="Pinned target blocks.",
    )
    assert sent["ok"] is True
    assert sent["summary_tokens"] == 0
    assert sent["blockjack_bound_blocks"] == 3
    assert sent["secrets_redacted"] == 0
    assert sent["packet_wire_bytes"] < 300, f"Expected <300B wire packet, got {sent['packet_wire_bytes']}B"

    picked = bus.pickup("coder-b", agent_model_sha=model_sha, consume=True)
    assert picked["ok"] is True
    assert picked["count"] == 1
    assert picked["rejected_count"] == 0
    assert picked["consumed"] is True
    assert picked["verify_us"] >= 0.0

    pkt = picked["packets"][0]
    assert pkt["handoff_tier"] == "tier1_zero_text_kv"
    assert pkt["summary_tokens"] == 0
    assert pkt["kvimage_sha"] == img_sha
    assert pkt["kvlayer_ids"] == ["layer_v081"]
    assert pkt["pinned_blocks"] == [3, 7, 12]
    assert pkt["l8_hop_b64"] == "AQIDBA=="
    assert pkt["mount_descriptor"]["summary_tokens"] == 0
    assert pkt["verified"] is True

    # Inbox was consumed
    empty = bus.pickup("coder-b", agent_model_sha=model_sha, consume=True)
    assert empty["count"] == 0


# ---------------------------------------------------------------------------
# 2. Tier-2 Heterogeneous / Cloud Pickup (Verified Brief + Verbatim Snippets)
# ---------------------------------------------------------------------------
def test_tier2_heterogeneous_pickup_resolves_verified_brief(tmp_path: Path):
    from kvhawk.kv_agent_bus import KVAgentBus
    from kvhawk.workspace import KVHawkWorkspace

    repo = _seed_repo(tmp_path / "repo_t2")
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)
    try:
        bus = KVAgentBus(store_dir=tmp_path / "store_t2", workspace=ws)
        bus.handoff(
            from_agent="local-gemma",
            to_agent="cloud-claude",
            task="Inspect `settle_batch` in `src/a2a_demo/ledger.py` and `dispatch_settlement` in `src/a2a_demo/router.py`",
            kvimage_sha="c" * 64,
            pinned_blocks=[0, 1],
            model_weight_sha="d" * 64,
        )

        # Heterogeneous receiver (different model SHA -> Tier-2)
        picked = bus.pickup(
            "cloud-claude",
            agent_model_sha="e" * 64,
            consume=False,
            include_snippets=True,
            max_tokens=500,
        )
        assert picked["count"] == 1
        pkt = picked["packets"][0]
        assert pkt["handoff_tier"] == "tier2_pointer_brief"
        assert pkt["verified"] is True
        brief = pkt["brief"]
        assert brief["ok"] is True
        assert len(brief.get("snippets", [])) >= 1
        assert any("settle_batch" in str(sn.get("text", "")) for sn in brief["snippets"])

        # Empty model SHA also selects Tier-2
        picked_empty_sha = bus.pickup(
            "cloud-claude",
            agent_model_sha="",
            consume=True,
            include_snippets=True,
            max_tokens=500,
        )
        assert picked_empty_sha["count"] == 1
        assert picked_empty_sha["packets"][0]["handoff_tier"] == "tier2_pointer_brief"
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 3. Persistence Across Fresh KVAgentBus & MCPServer Restart
# ---------------------------------------------------------------------------
def test_persistence_across_bus_and_mcp_restart(tmp_path: Path):
    from kvhawk.kv_agent_bus import KVAgentBus
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    repo = _seed_repo(tmp_path / "repo_persist")
    store_dir = tmp_path / "persist_store"
    model_sha = "1" * 64

    # Instance 1 writes handoff
    bus1 = KVAgentBus(store_dir=store_dir)
    h1 = bus1.handoff(
        from_agent="agent-a",
        to_agent="agent-b",
        task="Check settle_batch",
        kvimage_sha="2" * 64,
        pinned_blocks=[4, 5],
        model_weight_sha=model_sha,
    )
    assert h1["generation_id"] == 1

    # Fresh KVAgentBus instance (simulates process restart) verifies & consumes
    bus2 = KVAgentBus(store_dir=store_dir)
    p2 = bus2.pickup("agent-b", agent_model_sha=model_sha, consume=True)
    assert p2["count"] == 1
    assert p2["packets"][0]["packet_id"] == h1["packet_id"]
    assert p2["packets"][0]["handoff_tier"] == "tier1_zero_text_kv"

    # Next handoff has strictly monotonic generation_id == 2
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)
    try:
        mcp1 = MCPServer(ws, profile="agent", store_dir=store_dir)
        h2 = _rpc_call(mcp1, 1, "kvhawk_handoff", {
            "from_agent": "agent-a",
            "to_agent": "agent-b",
            "task": "Verify `settle_batch` in `src/a2a_demo/ledger.py`",
            "kvimage_sha": "3" * 64,
            "pinned_blocks": [1],
            "model_weight_sha": model_sha,
        })
        assert h2["generation_id"] == 2

        # Fresh MCPServer instance picks it up after restart
        mcp2 = MCPServer(ws, profile="agent", store_dir=store_dir)
        p_mcp = _rpc_call(mcp2, 2, "kvhawk_pickup", {
            "agent_id": "agent-b",
            "agent_model_sha": model_sha,
            "consume": True,
        })
        assert p_mcp["count"] == 1
        assert p_mcp["packets"][0]["packet_id"] == h2["packet_id"]
        assert p_mcp["packets"][0]["handoff_tier"] == "tier1_zero_text_kv"
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 4. 3/3+ Tamper Rejections (pinned_blocks, task, to_agent spoof, etc.)
# ---------------------------------------------------------------------------
def test_tamper_rejections_3_of_3_and_extra_fields(tmp_path: Path):
    from kvhawk.kv_agent_bus import KVAgentBus, KVBusTamperError

    store_dir = tmp_path / "tamper_store"
    bus = KVAgentBus(store_dir=store_dir)
    model_sha = "f" * 64

    def _tamper_case(case_name: str, mutator) -> None:
        agent = f"victim-{case_name}"
        bus.handoff(
            from_agent="investigator",
            to_agent=agent,
            task="Inspect settle_batch",
            kvimage_sha="9" * 64,
            kvlayer_ids=["l1"],
            pinned_blocks=[1, 2, 3],
            model_weight_sha=model_sha,
        )
        inbox_file = bus.inbox_path(agent)
        data = json.loads(inbox_file.read_text(encoding="utf-8"))
        mutator(data, inbox_file)
        with pytest.raises(KVBusTamperError):
            bus.pickup(agent, agent_model_sha=model_sha, consume=True)

    # Case 1: 1-byte tamper of pinned_blocks
    def _mut_pins(data: dict, inbox_file: Path) -> None:
        data["packets"][0]["pinned_blocks"][0] = 999
        inbox_file.write_text(json.dumps(data), encoding="utf-8")

    # Case 2: 1-byte tamper of task
    def _mut_task(data: dict, inbox_file: Path) -> None:
        data["packets"][0]["task"] = "Inspect settle_batcX"
        inbox_file.write_text(json.dumps(data), encoding="utf-8")

    # Case 3: Cross-agent to_agent spoof (copy valid packet from another agent into victim inbox)
    def _mut_spoof(data: dict, inbox_file: Path) -> None:
        bus.handoff(
            from_agent="investigator",
            to_agent="other-agent",
            task="Legit packet for other-agent",
            kvimage_sha="9" * 64,
            pinned_blocks=[1],
            model_weight_sha=model_sha,
        )
        other_data = json.loads(bus.inbox_path("other-agent").read_text(encoding="utf-8"))
        data["packets"] = other_data["packets"]
        inbox_file.write_text(json.dumps(data), encoding="utf-8")

    # Extra Case 4: Tamper kvlayer_ids
    def _mut_layers(data: dict, inbox_file: Path) -> None:
        data["packets"][0]["kvlayer_ids"].append("evil_layer")
        inbox_file.write_text(json.dumps(data), encoding="utf-8")

    # Extra Case 5: Tamper model_weight_sha
    def _mut_model_sha(data: dict, inbox_file: Path) -> None:
        data["packets"][0]["model_weight_sha"] = "0" * 64
        inbox_file.write_text(json.dumps(data), encoding="utf-8")

    _tamper_case("pins", _mut_pins)
    _tamper_case("task", _mut_task)
    _tamper_case("spoof", _mut_spoof)
    _tamper_case("layers", _mut_layers)
    _tamper_case("model", _mut_model_sha)


# ---------------------------------------------------------------------------
# 5. Secret Redaction (sk- / ghp_ NEVER hits disk)
# ---------------------------------------------------------------------------
def test_secret_redaction_never_hits_disk(tmp_path: Path):
    from kvhawk.kv_agent_bus import KVAgentBus

    bus = KVAgentBus(store_dir=tmp_path / "secret_store")
    fake_sk = "sk-" + "proj-SecretTestToken1234567890ABCD"
    fake_ghp = "ghp_" + "AbCdEfGhIjKlMnOpQrStUvWxYz1234567890"

    res = bus.handoff(
        from_agent="agent-a",
        to_agent="agent-b",
        task=f"Rotate key {fake_sk} in ledger.py",
        note=f"PAT was {fake_ghp}",
        kvimage_sha="7" * 64,
        pinned_blocks=[2],
        model_weight_sha="8" * 64,
    )
    assert res["secrets_redacted"] >= 2

    raw_disk = bus.inbox_path("agent-b").read_text(encoding="utf-8")
    assert fake_sk not in raw_disk
    assert fake_ghp not in raw_disk
    assert "[REDACTED_SECRET]" in raw_disk

    picked = bus.pickup("agent-b", agent_model_sha="8" * 64, consume=True)
    assert picked["count"] == 1
    assert fake_sk not in picked["packets"][0]["task"]
    assert fake_ghp not in picked["packets"][0]["note"]


# ---------------------------------------------------------------------------
# 6. MCP JSON-RPC End-to-End + Terse Descriptions + 5-Tool Opt-Out
# ---------------------------------------------------------------------------
def test_mcp_handoff_pickup_e2e_and_profile_surface(tmp_path: Path):
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    repo = _seed_repo(tmp_path / "repo_mcp")
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)
    try:
        mcp = MCPServer(ws, profile="agent", store_dir=tmp_path / "mcp_store")
        tools = mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
        by_name = {t["name"]: t for t in tools}
        assert "kvhawk_handoff" in by_name
        assert "kvhawk_pickup" in by_name
        for name in ("kvhawk_handoff", "kvhawk_pickup"):
            wc = len(str(by_name[name]["description"]).split())
            assert wc <= 35, f"{name} description exceeds 35 words ({wc})"

        # --no-chief-of-staff / enable_chief_of_staff=False preserves exact 5 minimal tools
        mcp_min = MCPServer(ws, profile="agent", enable_chief_of_staff=False)
        tools_min = mcp_min.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
        assert len(tools_min) == 5

        # End-to-end Tier-2 pickup via MCP JSON-RPC
        sent = _rpc_call(mcp, 3, "kvhawk_handoff", {
            "from_agent": "investigator",
            "to_agent": "coder",
            "task": "Inspect `settle_batch` in `src/a2a_demo/ledger.py`",
            "kvimage_sha": "5" * 64,
            "pinned_blocks": [0],
            "model_weight_sha": "6" * 64,
        })
        assert sent["ok"] is True

        picked = _rpc_call(mcp, 4, "kvhawk_pickup", {
            "agent_id": "coder",
            "agent_model_sha": "",
            "consume": True,
            "include_snippets": True,
            "max_tokens": 450,
        })
        assert picked["ok"] is True
        assert picked["count"] == 1
        assert picked["packets"][0]["handoff_tier"] == "tier2_pointer_brief"
        assert picked["packets"][0]["brief"]["ok"] is True
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 7. Benchmark --dry-run-cpu + JSON-vs-MD Report Parity
# ---------------------------------------------------------------------------
def test_benchmark_dry_run_cpu_and_report_parity():
    bench_script = REPO_ROOT / "benchmarks" / "v081" / "eval_a2a_kv_handoff_l4.py"
    assert bench_script.exists(), f"Missing benchmark script: {bench_script}"

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(bench_script), "--dry-run-cpu", "--repo", str(REPO_ROOT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["dry_run"] is True
    assert payload["n_tasks"] == 4
    assert payload["tier1_summary_tokens"] == 0
    assert payload["tier1_packet_wire_bytes_max"] < 300
    assert payload["tamper_rejections"] == "3/3"

    # If live report artifacts exist, verify exact JSON-vs-MD parity
    json_path = REPO_ROOT / "results" / "v081_a2a_kv_handoff_report.json"
    md_path = REPO_ROOT / "results" / "V081_A2A_KV_HANDOFF_REPORT.md"
    if json_path.exists() and md_path.exists():
        report = json.loads(json_path.read_text(encoding="utf-8"))
        md_text = md_path.read_text(encoding="utf-8")
        summary = report["summary"]
        assert str(summary["total_wall_speedup"]) in md_text
        assert str(summary["text_a2a_total_wall_ms_p50"]) in md_text
        assert str(summary["kvpacket_total_wall_ms_p50"]) in md_text
        assert str(summary["tamper_rejections"]) in md_text
        assert f"{summary['kvpacket_pass']}/{summary['n_tasks']}" in md_text
        assert f"{summary['text_a2a_pass']}/{summary['n_tasks']}" in md_text
