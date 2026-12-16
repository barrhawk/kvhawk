"""CPU unit & integration tests for v2.7.8: Gemma-4 GBNF, Sticky-Taint Guard, CoW Isolation & 7-Day Soak."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from kvhawk import kv_attestation
from kvhawk.cow_fork_kv import CoWKVTree
from kvhawk.gemma4_gbnf import (
    Gemma4ToolPrefixAcceptor,
    compile_gemma4_tools_to_gbnf,
    find_missing_or_placeholder_required,
    heal_and_validate_tool_calls,
    parse_gemma4_tool_calls,
    validate_tool_call_arguments,
)
from kvhawk.kv_lsm_compactor import BackgroundKVLSMCompactor, LSMCompactionConfig
from kvhawk.soak_bench import run_compaction_soak_bench
from kvhawk.taint_guard import (
    SealedTaintBlock,
    TaintIntegrityError,
    merge_taint_bits,
    open_tainted_block,
    run_taint_integrity_self_test,
    seal_tainted_block,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "k8s_canary_rollout",
                "description": "Roll out canary service",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "namespace": {"type": "string", "enum": ["inference", "edge-gateway"]},
                        "traffic_split": {
                            "type": "object",
                            "properties": {
                                "canary_pct": {"type": "integer"},
                                "max_p99_ms": {"type": "number"},
                                "auto_rollback": {"type": "boolean"},
                            },
                            "required": ["canary_pct", "max_p99_ms"],
                        },
                        "regions": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    },
                    "required": ["service", "namespace", "traffic_split"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "telemetry_read",
                "description": "Read device telemetry",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "subsystem": {"type": "string", "enum": ["battery", "thermal", "memory", "npu"]},
                        "verbose": {"type": "boolean"},
                    },
                    "required": ["subsystem"],
                    "additionalProperties": False,
                },
            },
        },
    ]


def test_gemma4_gbnf_compile_parse_prefix_and_heal():
    tools = _sample_tools()
    gbnf = compile_gemma4_tools_to_gbnf(tools)

    # Check canonical Gemma-4 tokens and alphabetical dictsort order in compiled rule
    assert "<|tool_call>call:k8s_canary_rollout" in gbnf
    assert "<tool_call|>" in gbnf
    assert '<|\\"|>' in gbnf
    # Alphabetical property order: namespace < regions < service < traffic_split
    obj_line = [ln for ln in gbnf.splitlines() if ln.startswith("fn-k8s-canary-rollout-obj ::=")][0]
    ns_pos = obj_line.index("namespace")
    reg_pos = obj_line.index("regions")
    svc_pos = obj_line.index("service")
    ts_pos = obj_line.index("traffic-split")
    assert ns_pos < reg_pos < svc_pos < ts_pos

    # Prefix acceptor validates full & incremental prefixes, rejects out-of-order / bare JSON quotes
    acc = Gemma4ToolPrefixAcceptor(tools)
    valid_raw = (
        '<|channel>thought\n<channel|>'
        '<|tool_call>call:k8s_canary_rollout{'
        'namespace:<|"|>inference<|"|>,'
        'regions:[<|"|>us-west1<|"|>],'
        'service:<|"|>router<|"|>,'
        'traffic_split:{auto_rollback:true,canary_pct:15,max_p99_ms:185.5}'
        '}<tool_call|><|tool_response>'
    )
    assert acc.accepts_complete(valid_raw)
    for cut in range(1, len(valid_raw), 7):
        assert acc.accepts_prefix(valid_raw[:cut])
    assert not acc.accepts_complete('<|tool_call>call:telemetry_read{subsystem:"npu"}<tool_call|><|tool_response>')

    # Parse Gemma-4 call blocks
    parsed = parse_gemma4_tool_calls(valid_raw, strict=True)
    assert len(parsed) == 1
    assert parsed[0]["name"] == "k8s_canary_rollout"
    assert parsed[0]["arguments"]["traffic_split"]["canary_pct"] == 15

    # Placeholder rejection
    assert (
        find_missing_or_placeholder_required(
            {"service": "UNKNOWN", "namespace": "inference", "traffic_split": {"canary_pct": 10, "max_p99_ms": 50}},
            tools[0]["function"]["parameters"],
        )
        == "service"
    )
    bad_calls = [{"name": "telemetry_read", "arguments": {"subsystem": "TBD"}}]
    healed_bad, err_bad = heal_and_validate_tool_calls(bad_calls, tools, max_edit_distance=2)
    assert healed_bad == [] and err_bad is not None

    # Key + enum typo healing within Levenshtein <= 2
    typo_calls = [
        {
            "name": "k8s_canary_rollout",
            "arguments": {
                "servce": "router",       # dist 1 -> service
                "namesapce": "infernce",  # key dist 2 -> namespace; enum dist 1 -> inference
                "traffic_split": {
                    "canry_pct": 20,      # dist 1 -> canary_pct
                    "max_p99_ms": 120.0,
                },
            },
        },
        {
            "name": "telemetry_read",
            "arguments": {
                "subsytem": "battry",     # key dist 1 -> subsystem; enum dist 1 -> battery
            },
        },
    ]
    healed, err = heal_and_validate_tool_calls(typo_calls, tools, max_edit_distance=2)
    assert err is None, f"Unexpected heal error: {err}"
    assert healed[0]["arguments"]["service"] == "router"
    assert healed[0]["arguments"]["namespace"] == "inference"
    assert healed[0]["arguments"]["traffic_split"]["canary_pct"] == 20
    assert healed[1]["arguments"]["subsystem"] == "battery"
    ok, verr = validate_tool_call_arguments("telemetry_read", healed[1]["arguments"], tools)
    assert ok and verr is None

    # Typos > max_edit_distance are NOT repaired
    far_typo = [{"name": "telemetry_read", "arguments": {"subsystem": "quantum_flux_sensor"}}]
    far_healed, far_err = heal_and_validate_tool_calls(far_typo, tools, max_edit_distance=2)
    assert far_healed == [] and far_err is not None


def test_gemma4_gbnf_cli_compile_and_heal(tmp_path: Path):
    tools_file = tmp_path / "tools.json"
    out_gbnf = tmp_path / "tools.gbnf"
    tools_file.write_text(json.dumps(_sample_tools()), encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["PYTHONIOENCODING"] = "cp1252"

    # CLI compile
    res_c = subprocess.run(
        [sys.executable, "-m", "kvhawk.cli", "gbnf", "compile", "--tools", str(tools_file), "--out", str(out_gbnf)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_gbnf.is_file()
    gbnf_txt = out_gbnf.read_text(encoding="utf-8")
    assert "call-telemetry-read" in gbnf_txt
    assert "Wrote Gemma-4 GBNF grammar" in res_c.stdout

    # CLI heal with minor typo
    raw_typo = '<|tool_call>call:telemetry_read{subsytem:<|"|>themral<|"|>}<tool_call|><|tool_response>'
    res_h = subprocess.run(
        [sys.executable, "-m", "kvhawk.cli", "gbnf", "heal", "--tools", str(tools_file), "--text", raw_typo, "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res_h.stdout)
    assert payload["ok"] is True
    assert payload["calls"][0]["arguments"]["subsystem"] == "thermal"

    # CLI heal rejects placeholder with exit code 1
    raw_ph = '<|tool_call>call:telemetry_read{subsystem:<|"|>UNKNOWN<|"|>}<tool_call|>'
    res_bad = subprocess.run(
        [sys.executable, "-m", "kvhawk.cli", "gbnf", "heal", "--tools", str(tools_file), "--text", raw_ph, "--json"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_bad.returncode == 1
    assert json.loads(res_bad.stdout)["ok"] is False


def test_taint_guard_aesgcm_aad_and_lsm_sticky_compaction():
    # Verify kv_attestation re-exports
    assert kv_attestation.seal_tainted_block is seal_tainted_block
    assert kv_attestation.open_tainted_block is open_tainted_block
    assert kv_attestation.merge_taint_bits is merge_taint_bits
    assert kv_attestation.TaintIntegrityError is TaintIntegrityError

    key = os.urandom(32)
    payload = b"confidential-untrusted-kv-block"
    sealed = seal_tainted_block(payload, taint_bit=1, key=key, context_id="ctx-1")
    assert open_tainted_block(sealed, key=key, expected_taint_bit=1) == payload

    # Taint laundering 1 -> 0 rejected even if attacker rewrites AAD header
    with pytest.raises(TaintIntegrityError):
        open_tainted_block(replace(sealed, taint_bit=0), key=key)
    with pytest.raises(TaintIntegrityError):
        open_tainted_block(
            SealedTaintBlock(
                nonce=sealed.nonce,
                ciphertext=sealed.ciphertext,
                taint_bit=0,
                context_id="ctx-1",
            ),
            key=key,
        )
    with pytest.raises(TaintIntegrityError):
        open_tainted_block(sealed, key=key, expected_taint_bit=0)

    # Full 256-bit-flip self-test
    self_test = run_taint_integrity_self_test(flips=256)
    assert self_test["passed"] is True
    assert self_test["flips_rejected"] == 256
    assert self_test["laundering_rejected"] == self_test["laundering_cases"]
    assert self_test["throughput_mb_s"] > 0.0

    # Sticky taint preservation across BackgroundKVLSMCompactor mutations, merges, and compactions
    compactor = BackgroundKVLSMCompactor(
        LSMCompactionConfig(tombstone_ratio_watermark=0.25, max_erratum_blocks=4, dirty_batch_size=4),
        initial_blocks={0: "clean-0", 1: "tainted-1", 2: "clean-2", 3: "clean-3"},
        initial_tainted_blocks={1},
    )
    # Overwriting tainted block 1 with tainted=False MUST keep block 1 tainted (sticky invariant)
    compactor.record_mutation(1, "overwritten-1", tainted=False)
    # Merging tainted block 1 into clean block 2 MUST taint block 2
    compactor.merge_blocks(2, [1, 3], "merged-from-1-and-3")
    # Block 0 remains clean
    compactor.record_mutation(0, "updated-clean-0", tainted=False)
    compactor.record_mutation(3, "updated-clean-3", tainted=False)

    did_compact = compactor.compact_once(force=True)
    assert did_compact is True
    snap = compactor.acquire_snapshot()
    assert snap.get_block(0).tainted is False
    assert snap.get_block(1).tainted is True
    assert snap.get_block(2).tainted is True
    assert snap.get_block(3).tainted is False

    telem = compactor.get_telemetry()
    assert telem.taint_preserved is True
    assert telem.taint_violations_detected == 0
    assert telem.taint_preserved_count >= 2


def test_cow_fork_evict_compact_rollback_isolation_and_7day_soak(tmp_path: Path):
    # 1. Defensive shallow-copy isolation across fork -> commit -> evict/compact -> rollback
    orig_meta = {"slab": b"base-0", "meta": {"owner": "parent"}}
    tree = CoWKVTree()
    tree.mount_base(
        {
            "seg_0": {"payload": orig_meta, "token_count": 64, "nbytes": 1024},
            "seg_1": {"payload": b"base-1", "token_count": 64, "nbytes": 1024},
        },
        base_branch_id="base",
    )
    # Mutating caller dict after mount must not mutate base page
    orig_meta["slab"] = b"corrupted-by-caller"
    base_segs = tree.get_branch_segments("base")
    assert base_segs["seg_0"].payload["slab"] == b"base-0"
    base_p0 = base_segs["seg_0"].page_id
    base_p1 = base_segs["seg_1"].page_id

    h = tree.fork("base", "worker_a")
    head0 = h.head_commit_id
    tree.commit_delta("worker_a", "seg_0", {"slab": b"delta-0-v1"}, token_count=64, nbytes=1024)
    tree.commit_delta("worker_a", "seg_1", b"delta-1-v2", token_count=64, nbytes=1024)
    tree.evict_delta_segment("worker_a", "seg_0")
    tree.compact_branch("worker_a", keep_base_commit=True)
    rb = tree.rollback("worker_a", head0)
    assert rb["restored_commit_id"] == head0

    # Surviving parent base slabs must be untouched
    base_after = tree.get_branch_segments("base")
    assert base_after["seg_0"].page_id == base_p0
    assert base_after["seg_1"].page_id == base_p1
    assert base_after["seg_0"].payload["slab"] == b"base-0"
    assert base_after["seg_1"].payload == b"base-1"
    tree.drop_branch("worker_a")
    assert len(tree._pages) == 2

    # 2. 7-day compaction soak (2016 ticks, 40 CoW rollbacks, < 3s on CPU)
    t0 = time.perf_counter()
    soak = run_compaction_soak_bench(days=7, ticks_per_day=288, cow_rollbacks=40, seed=42)
    dt_s = time.perf_counter() - t0
    assert soak["passed"] is True
    assert soak["days"] == 7
    assert soak["total_ticks"] == 2016
    assert soak["cow_rollbacks"] == 40
    assert soak["compactions"] > 0
    assert soak["slab_leak_count"] == 0
    assert soak["taint_preserved_rate"] == 1.0
    assert soak["parent_isolation_ok"] is True
    assert dt_s < 3.0, f"7-day soak took {dt_s:.2f}s (expected < 3.0s)"

    # 3. CLI `kvhawk bench --soak --days 7` under cp1252
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["PYTHONIOENCODING"] = "cp1252"

    res_json = subprocess.run(
        [sys.executable, "-m", "kvhawk.cli", "bench", "--soak", "--days", "7", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_data = json.loads(res_json.stdout)
    assert cli_data["passed"] is True
    assert cli_data["total_ticks"] == 2016
    assert cli_data["slab_leak_count"] == 0

    res_card = subprocess.run(
        [sys.executable, "-m", "kvhawk.cli", "bench", "--soak", "--days", "7"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PASS" in res_card.stdout
    res_card.stdout.encode("cp1252")

    assert "torch" not in sys.modules
