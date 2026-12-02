#!/usr/bin/env python3
"""v0.8.4 Multi-Writer MVCC/RGA CRDT Swarm CPU Chaos Test Suite (0.00 CU, strict Zero-PyTorch).

Covers:
1. Strict `sys.meta_path` Zero-PyTorch blocker across `kvhawk`, `kvhawk.mvcc_swarm`,
   `kvhawk.kv_agent_bus`, and `kvhawk.mcp_server`.
2. `ScopedCapToken` MAC/expiry/perm/scope/fenced-gen rejection + binary wire round-trip.
3. 16-Worker Multiprocess Chaos Suite over localhost TCP/ZMQ (`SwarmTransportServer` +
   4-frame `KVPacketEnvelopeV2`) against a 2,048-block mock `.kvimage`:
     - 8 concurrent commits to disjoint AST functions in the same file ->
       1 fast-path `S1:CLEAN_COMMIT` + 7 `S2:STALE_DISJOINT_REBASE` with 0 re-mints!
     - 4 overlapping edits to `b_01` -> 1 winner + 3 `S3:STALE_OVERLAP_ABORT` (`MVCC_AST_CONFLICT`)
       with `SnapshotView(g_now)` + colliding block diff.
     - 2 simulated writer crashes (`S5`) -> 100% orphan `stage_*.kvlayer` GC.
     - 2 capability faults (`S4`): 1 tampered MAC + 1 out-of-scope write path.
4. `ShadowMinterBridge` `S7:CLOUD_CLI_SUBAGENT_FAULT` rejection (`denied_actions: ["bash"]`
   and `exit_code != 0`) + valid cloud diff -> signed `.kvlayer` + `354.0 KiB` L-8 packet
   wired through `KVAgentBus.shadow_mint_diff(...)`.
5. Exact `362,496 B` (`354.0 KiB`) `L8HopPayload` wire size + round-trip + CPU MaxSim
   lookup across 2,048 blocks (4,096 centroids) via `KVAgentBus.l8_route_packet(...)`.
6. Report JSON-vs-MD parity check (`results/v084_mvcc_swarm_report.json` vs
   `results/V084_MVCC_SWARM_REPORT.md`).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Strict sys.meta_path Zero-PyTorch blocker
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


# ---------------------------------------------------------------------------
# Multiprocess worker function (must be top-level for spawn/fork pickling)
# ---------------------------------------------------------------------------
def _chaos_worker_task(args: tuple[str, bytes, dict[str, Any], bytes, bytes, float]) -> dict[str, Any]:
    endpoint, cap_bytes, manifest, l8_bytes, inline_delta, start_at = args
    from kvhawk.mvcc_swarm import KVPacketEnvelopeV2, ScopedCapToken, SwarmTransportClient

    # Synchronize workers so they race simultaneously against the coordinator
    now = time.perf_counter()
    if start_at > now:
        time.sleep(start_at - now)

    cap = ScopedCapToken.from_bytes(cap_bytes)
    env = KVPacketEnvelopeV2(
        cap_token=cap,
        mvcc_manifest=manifest,
        l8_hop_bytes=l8_bytes,
        inline_kv_delta=inline_delta,
    )
    client = SwarmTransportClient(endpoint, timeout_s=15.0)
    resp = client.send_envelope(env)
    return resp


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch Import Surface
# ---------------------------------------------------------------------------
def test_zero_pytorch_imports():
    import kvhawk
    import kvhawk.kv_agent_bus
    import kvhawk.mcp_server
    import kvhawk.mvcc_swarm

    assert hasattr(kvhawk.mvcc_swarm, "MVCCSwarmCoordinator")
    assert hasattr(kvhawk.kv_agent_bus.KVAgentBus, "mvcc_commit")
    assert hasattr(kvhawk.kv_agent_bus.KVAgentBus, "l8_route_packet")
    assert hasattr(kvhawk.kv_agent_bus.KVAgentBus, "shadow_mint_diff")
    for mod in _FORBIDDEN_PREFIXES:
        assert mod not in sys.modules


# ---------------------------------------------------------------------------
# 2. ScopedCapToken Security & Wire Format
# ---------------------------------------------------------------------------
def test_scoped_cap_token_security_and_wire_roundtrip():
    from kvhawk.mvcc_swarm import (
        CAP_BLOOM_BYTES,
        CapPerm,
        CapTokenFaultError,
        MVCCStatus,
        ScopedCapToken,
    )

    master_key = b"kvhawk-v084-master-key-32bytes!!"
    tok = ScopedCapToken.issue(
        master_key=master_key,
        swarm_id="swarm-alpha",
        agent_id="worker-01",
        key_epoch=3,
        perm_mask=int(CapPerm.READ_BASE | CapPerm.WRITE_NS),
        min_fenced_gen_id=5,
        ttl_seconds=30.0,
        write_prefixes=("src/kvhawk/", "tests/"),
    )
    assert len(tok.write_glob_bloom) == CAP_BLOOM_BYTES
    assert len(tok.mac) == 32

    # Wire round-trip
    raw = tok.to_bytes()
    tok2 = ScopedCapToken.from_bytes(raw)
    assert tok2 == tok

    # Valid verify
    verify_us = tok2.verify(
        master_key,
        expected_swarm_id="swarm-alpha",
        expected_key_epoch=3,
        required_perm=int(CapPerm.WRITE_NS),
        write_paths=["src/kvhawk/mvcc_swarm.py", "tests/test_v084_mvcc_swarm_cpu.py"],
        fenced_gen_id=5,
    )
    assert verify_us >= 0.0

    # Tampered MAC -> S4
    tampered = ScopedCapToken(
        swarm_id=tok.swarm_id,
        agent_id=tok.agent_id,
        key_epoch=tok.key_epoch,
        perm_mask=tok.perm_mask,
        min_fenced_gen_id=tok.min_fenced_gen_id,
        exp_unix_ns=tok.exp_unix_ns,
        write_glob_bloom=tok.write_glob_bloom,
        mac=bytes([tok.mac[0] ^ 0xFF]) + tok.mac[1:],
        mac_algo=tok.mac_algo,
    )
    with pytest.raises(CapTokenFaultError) as ei:
        tampered.verify(master_key)
    assert ei.value.status == MVCCStatus.S4_CAPABILITY_OR_MAC_FAULT
    assert ei.value.reason == "mac_mismatch"

    # Expired lease -> S4
    expired = ScopedCapToken.issue(
        master_key=master_key,
        swarm_id="swarm-alpha",
        agent_id="worker-exp",
        exp_unix_ns=time.time_ns() - 10_000,
    )
    with pytest.raises(CapTokenFaultError) as ei:
        expired.verify(master_key)
    assert ei.value.reason == "lease_expired"

    # Out-of-scope path -> S4
    with pytest.raises(CapTokenFaultError) as ei:
        tok.verify(master_key, write_paths=["etc/shadow"])
    assert ei.value.reason == "path_out_of_scope"

    # Insufficient perm -> S4
    with pytest.raises(CapTokenFaultError) as ei:
        tok.verify(master_key, required_perm=int(CapPerm.GC))
    assert ei.value.reason == "insufficient_perm"

    # Generation fence violation -> S4
    with pytest.raises(CapTokenFaultError) as ei:
        tok.verify(master_key, fenced_gen_id=4)
    assert ei.value.reason == "fenced_gen_violation"


# ---------------------------------------------------------------------------
# 3. 16-Worker Multiprocess Chaos Suite over Localhost TCP/ZMQ
# ---------------------------------------------------------------------------
def test_16_worker_multiprocess_mvcc_chaos_suite(tmp_path: Path):
    from kvhawk.mvcc_swarm import (
        ASTBlockDeltaOp,
        CapPerm,
        KVPacketEnvelopeV2,
        MVCCCommitRequest,
        MVCCStatus,
        MVCCSwarmCoordinator,
        RDMARendezvousDesc,
        RGABlockNode,
        ScopedCapToken,
        SnapshotView,
        SwarmTransportServer,
        hash64,
    )

    stage_dir = tmp_path / "stages"
    coord = MVCCSwarmCoordinator(
        swarm_id="chaos-16w",
        master_key=b"chaos-test-32-byte-secret-key!!!",
        base_epoch=1,
        key_epoch=1,
        stage_dir=stage_dir,
    )

    # Seed a 2,048-block mock .kvimage across 16 files (128 AST blocks per file)
    hot_file = "src/kvhawk/hot_module.py"
    for f_idx in range(16):
        fp = hot_file if f_idx == 0 else f"src/kvhawk/mod_{f_idx:02d}.py"
        blocks = [
            RGABlockNode(
                block_id=f"b_{b_idx:02d}",
                lamport_ts=0,
                agent_id="init",
                content_hash64=hash64(f"{fp}:b_{b_idx:02d}:v0"),
                sig_hash64=hash64(f"def fn_{b_idx:02d}():"),
                pre_rope_page_id=f"page_{f_idx}_{b_idx}",
                token_count=64,
            )
            for b_idx in range(128)
        ]
        coord.register_file_blocks(fp, blocks)

    assert sum(len(seq.active_blocks()) for seq in coord.files.values()) == 2048

    # Transport server dispatches 4-frame envelopes directly into MVCCSwarmCoordinator
    def _handle_env(env: KVPacketEnvelopeV2) -> dict[str, Any]:
        m = env.mvcc_manifest
        snap = SnapshotView.from_dict(m["snapshot"])
        ops = [ASTBlockDeltaOp.from_dict(o) for o in m["ops"]]
        res = coord.commit(
            MVCCCommitRequest(
                cap_token=env.cap_token,
                snapshot=snap,
                ops=ops,
                stage_file=m.get("stage_file"),
                lease_id=m.get("lease_id"),
            )
        )
        out = res.to_dict()
        out["worker_role"] = m.get("worker_role", "")
        out["agent_id"] = env.cap_token.agent_id
        return out

    server = SwarmTransportServer(_handle_env, host="127.0.0.1", port=0, backend="auto")
    endpoint = server.start()

    try:
        # Take a shared snapshot at gen 0 for the 8 disjoint same-file writers
        snap0 = coord.begin_snapshot()
        assert snap0.read_gen_id == 0

        start_at = time.perf_counter() + 0.15
        disjoint_tasks: list[tuple[str, bytes, dict[str, Any], bytes, bytes, float]] = []

        # Phase A: 8 concurrent commits to DISJOINT AST functions (b_00..b_07) in hot_module.py
        for i in range(8):
            aid = f"disjoint-{i}"
            cap = coord.issue_cap_token(aid, perm_mask=int(CapPerm.ALL), write_prefixes=("src/kvhawk/",))
            lease_id, stage_path = coord.begin_stage_lease(aid, ttl_seconds=30.0)
            # Worker 7 changes sig_hash64 to verify requires_boundary_pic propagation
            sig_str = f"def fn_{i:02d}(extra=1):" if i == 7 else f"def fn_{i:02d}():"
            op = ASTBlockDeltaOp(
                op_type="REPLACE",
                file_path=hot_file,
                ast_block_id=f"b_{i:02d}",
                lamport_ts=i + 1,
                agent_id=aid,
                content_hash64=hash64(f"{hot_file}:b_{i:02d}:v1"),
                sig_hash64=hash64(sig_str),
                pre_rope_page_id=f"page_0_{i}_v1",
                token_count=72,
            )
            manifest = {
                "worker_role": "disjoint",
                "snapshot": snap0.to_dict(),
                "ops": [op.to_dict()],
                "lease_id": lease_id,
                "stage_file": str(stage_path),
            }
            disjoint_tasks.append((endpoint, cap.to_bytes(), manifest, b"", b"3bit-delta", start_at))

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=8) as pool:
            disjoint_results = pool.map(_chaos_worker_task, disjoint_tasks)

        s1_count = sum(1 for r in disjoint_results if r["status"] == MVCCStatus.S1_CLEAN_COMMIT.value)
        s2_count = sum(1 for r in disjoint_results if r["status"] == MVCCStatus.S2_STALE_DISJOINT_REBASE.value)
        assert s1_count == 1, f"Expected 1 S1:CLEAN_COMMIT, got {s1_count}: {disjoint_results}"
        assert s2_count == 7, f"Expected 7 S2:STALE_DISJOINT_REBASE, got {s2_count}: {disjoint_results}"
        assert all(r["ok"] for r in disjoint_results)
        assert all(r["remint_count"] == 0 for r in disjoint_results), "Disjoint RGA rebase must have 0 re-mints!"
        assert any(r["requires_boundary_pic"] for r in disjoint_results), "Signature change must set requires_boundary_pic"
        assert coord.global_gen_id == 8

        # Phase B: 4 overlapping edits to b_01 + 2 simulated writer crashes (S5) + 2 cap faults (S4) = 8 more workers
        snap8 = coord.begin_snapshot()
        assert snap8.read_gen_id == 8

        # 2 simulated writer crashes (S5): allocate stage leases with short TTL and never commit
        crashed_files: list[Path] = []
        for c_idx in range(2):
            _, sp = coord.begin_stage_lease(f"crashed-{c_idx}", ttl_seconds=0.001, payload_bytes=b"ORPHAN_KV")
            assert sp is not None and sp.exists()
            crashed_files.append(sp)

        phase_b_tasks: list[tuple[str, bytes, dict[str, Any], bytes, bytes, float]] = []
        start_b = time.perf_counter() + 0.15

        # 4 overlapping writers all targeting b_01 in hot_module.py from snap8
        for i in range(4):
            aid = f"overlap-{i}"
            cap = coord.issue_cap_token(aid, perm_mask=int(CapPerm.ALL), write_prefixes=("src/kvhawk/",))
            op = ASTBlockDeltaOp(
                op_type="REPLACE",
                file_path=hot_file,
                ast_block_id="b_01",
                lamport_ts=100 + i,
                agent_id=aid,
                content_hash64=hash64(f"overlap-edit-{i}"),
                sig_hash64=hash64("def fn_01():"),
                pre_rope_page_id=f"page_overlap_{i}",
                token_count=64,
            )
            manifest = {
                "worker_role": "overlap",
                "snapshot": snap8.to_dict(),
                "ops": [op.to_dict()],
            }
            phase_b_tasks.append((endpoint, cap.to_bytes(), manifest, b"", b"", start_b))

        # 1 tampered MAC worker (S4)
        bad_mac_cap = coord.issue_cap_token("tamper-mac", write_prefixes=("src/kvhawk/",))
        bad_mac_cap = ScopedCapToken(
            swarm_id=bad_mac_cap.swarm_id,
            agent_id=bad_mac_cap.agent_id,
            key_epoch=bad_mac_cap.key_epoch,
            perm_mask=bad_mac_cap.perm_mask,
            min_fenced_gen_id=bad_mac_cap.min_fenced_gen_id,
            exp_unix_ns=bad_mac_cap.exp_unix_ns,
            write_glob_bloom=bad_mac_cap.write_glob_bloom,
            mac=bytes([bad_mac_cap.mac[0] ^ 0xAA]) + bad_mac_cap.mac[1:],
            mac_algo=bad_mac_cap.mac_algo,
        )
        phase_b_tasks.append(
            (
                endpoint,
                bad_mac_cap.to_bytes(),
                {
                    "worker_role": "s4_tamper",
                    "snapshot": snap8.to_dict(),
                    "ops": [
                        ASTBlockDeltaOp(
                            op_type="REPLACE",
                            file_path=hot_file,
                            ast_block_id="b_10",
                            content_hash64=1,
                            sig_hash64=1,
                        ).to_dict()
                    ],
                },
                b"",
                b"",
                start_b,
            )
        )

        # 1 out-of-scope path worker (S4)
        scoped_cap = coord.issue_cap_token("out-of-scope", write_prefixes=("src/kvhawk/",))
        phase_b_tasks.append(
            (
                endpoint,
                scoped_cap.to_bytes(),
                {
                    "worker_role": "s4_scope",
                    "snapshot": snap8.to_dict(),
                    "ops": [
                        ASTBlockDeltaOp(
                            op_type="REPLACE",
                            file_path="etc/passwd",
                            ast_block_id="b_00",
                            content_hash64=2,
                            sig_hash64=2,
                        ).to_dict()
                    ],
                },
                b"",
                b"",
                start_b,
            )
        )

        with ctx.Pool(processes=6) as pool:
            phase_b_results = pool.map(_chaos_worker_task, phase_b_tasks)

        overlap_res = [r for r in phase_b_results if r["worker_role"] == "overlap"]
        winners = [r for r in overlap_res if r["ok"]]
        aborts = [r for r in overlap_res if r["status"] == MVCCStatus.S3_STALE_OVERLAP_ABORT.value]
        assert len(winners) == 1, f"Expected 1 winner on b_01, got {len(winners)}: {overlap_res}"
        assert len(aborts) == 3, f"Expected 3 S3 aborts on b_01, got {len(aborts)}: {overlap_res}"
        for ab in aborts:
            assert ab["error_code"] == "MVCC_AST_CONFLICT"
            assert ab["latest_snapshot"]["read_gen_id"] == 9
            assert len(ab["colliding_blocks"]) == 1
            assert ab["colliding_blocks"][0]["ast_block_id"] == "b_01"

        s4_res = [r for r in phase_b_results if r["worker_role"].startswith("s4_")]
        assert len(s4_res) == 2
        assert all(not r["ok"] and r["status"] == MVCCStatus.S4_CAPABILITY_OR_MAC_FAULT.value for r in s4_res)
        assert {r["error_code"] for r in s4_res} == {"mac_mismatch", "path_out_of_scope"}

        # Wait briefly and GC orphaned stage_*.kvlayer files from the 2 crashed writers (S5)
        time.sleep(0.01)
        gc_cap = coord.issue_cap_token("gc-daemon", perm_mask=int(CapPerm.GC))
        gc_report = coord.gc_orphaned_stages(cap_token=gc_cap)
        assert gc_report["ok"] is True
        assert gc_report["reaped_count"] == 2
        assert list(stage_dir.glob("stage_*.kvlayer")) == []

        # Verify parked RDMARendezvousDesc stub exists and is instantiable
        rdma = RDMARendezvousDesc(rkey=0x1234, remote_addr=0xDEADBEEF, length_bytes=4096)
        assert rdma.transport == "parked_rdma"
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 4. Exact 354.0 KiB (362,496 B) L-8 Hop Payload & 4,096-Centroid MaxSim
# ---------------------------------------------------------------------------
def test_l8_354kib_payload_and_cpu_maxsim_routing(tmp_path: Path):
    from kvhawk.kv_agent_bus import KVAgentBus
    from kvhawk.mvcc_swarm import (
        L8_BLOOM_BYTES,
        L8_D_CANONICAL,
        L8_HEADER_BYTES,
        L8_N_ANCHORS,
        L8_PAYLOAD_BYTES,
        L8_TOTAL_BYTES,
        L8BlockCentroidIndex,
        L8HopPayload,
        build_bloom_filter,
    )

    assert L8_HEADER_BYTES == 2048
    assert L8_PAYLOAD_BYTES == 360_448
    assert L8_TOTAL_BYTES == 362_496 == 354 * 1024

    rng = np.random.default_rng(2026)
    n_blocks = 2048
    centroids = rng.standard_normal((n_blocks, 2, L8_D_CANONICAL), dtype=np.float32)
    block_paths = [f"src/pkg_{i // 64}/file_{i % 64}.py" for i in range(n_blocks)]

    # Plant a strong signal at target_block = 777
    target_block = 777
    target_vec = centroids[target_block, 0].copy()
    target_vec /= np.linalg.norm(target_vec)
    anchors = np.tile(target_vec[None, :], (L8_N_ANCHORS, 1)) + 0.05 * rng.standard_normal(
        (L8_N_ANCHORS, L8_D_CANONICAL)
    ).astype(np.float32)
    weights = np.linspace(1.0, 2.0, L8_N_ANCHORS, dtype=np.float32)
    bloom = build_bloom_filter(["src/pkg_12/"], n_bytes=L8_BLOOM_BYTES)

    payload = L8HopPayload(
        src_model_id="google/gemma-4-E2B-it",
        anchors=anchors,
        anchor_weights=weights,
        path_prefix_bloom=bloom,
        procrustes_adapter_hash=b"\x42" * 32,
    )
    raw = payload.to_bytes()
    assert len(raw) == 362_496

    parsed = L8HopPayload.from_bytes(raw)
    assert parsed.src_model_id == "google/gemma-4-E2B-it"
    assert parsed.src_layer_idx == 8
    assert parsed.procrustes_adapter_hash == b"\x42" * 32
    assert np.allclose(parsed.anchors_f32(), payload.anchors_f32(), atol=1e-3)

    index = L8BlockCentroidIndex(centroids, block_paths=block_paths)
    assert index.n_centroids == 4096

    bus = KVAgentBus(store_dir=tmp_path / "bus_l8")
    # Exact full 4,096-centroid MaxSim
    res_full = bus.l8_route_packet(raw, index, top_k=8, use_bloom_filter=False)
    assert res_full["ok"] is True
    assert res_full["payload_bytes"] == 362_496
    assert res_full["top_block_ids"][0] == target_block
    assert res_full["latency_ms"] > 0.0

    # Bloom-filtered MaxSim (narrows 2,048 -> 64 blocks in src/pkg_12/)
    res_bloom = bus.l8_route_packet(raw, index, top_k=8, use_bloom_filter=True)
    assert res_bloom["ok"] is True
    assert res_bloom["top_block_ids"][0] == target_block


# ---------------------------------------------------------------------------
# 5. Cloud CLI Shadow Minter Bridge (S7 Guard + Bus Wiring)
# ---------------------------------------------------------------------------
def test_shadow_minter_bridge_s7_and_bus_wiring(tmp_path: Path):
    from kvhawk.kv_agent_bus import KVAgentBus
    from kvhawk.mvcc_swarm import (
        CapPerm,
        CloudCLISubagentFaultError,
        L8_TOTAL_BYTES,
        MVCCStatus,
        RGABlockNode,
        hash64,
    )

    bus = KVAgentBus(store_dir=tmp_path / "bus_shadow")
    coord = bus.get_mvcc_coordinator()
    coord.register_file_blocks(
        "src/kvhawk/ledger.py",
        [
            RGABlockNode(
                block_id="b_settle",
                content_hash64=hash64("old"),
                sig_hash64=hash64("def settle(x):"),
                pre_rope_page_id="p0",
                token_count=32,
            )
        ],
    )
    cap = coord.issue_cap_token("cloud-shadow", perm_mask=int(CapPerm.ALL), write_prefixes=("src/kvhawk/",))
    snap = coord.begin_snapshot()

    # S7 rejection: denied_actions non-empty
    with pytest.raises(CloudCLISubagentFaultError) as ei:
        bus.shadow_mint_diff(
            {"exit_code": 0, "denied_actions": ["bash"], "edits": []},
            cap_token=cap,
            snapshot=snap,
        )
    assert ei.value.status == MVCCStatus.S7_CLOUD_CLI_SUBAGENT_FAULT
    assert ei.value.denied_actions == ["bash"]

    # S7 rejection: exit_code != 0
    with pytest.raises(CloudCLISubagentFaultError) as ei:
        bus.shadow_mint_diff(
            {"exit_code": 1, "denied_actions": [], "edits": []},
            cap_token=cap,
            snapshot=snap,
        )
    assert ei.value.status == MVCCStatus.S7_CLOUD_CLI_SUBAGENT_FAULT

    # Valid headless agy response -> signed .kvlayer + 354 KiB L-8 hop + MVCC commit + secret redaction
    secret = "sk-" + "1234567890abcdef1234567890"
    res = bus.shadow_mint_diff(
        {
            "exit_code": 0,
            "denied_actions": [],
            "edits": [
                {
                    "op_type": "REPLACE",
                    "file_path": "src/kvhawk/ledger.py",
                    "ast_block_id": "b_settle",
                    "sig_text": "def settle(x):",
                    "source_text": f"def settle(x):\n    # token={secret}\n    return x * 2\n",
                }
            ],
        },
        cap_token=cap,
        snapshot=snap,
    )
    assert res["ok"] is True
    assert res["l8_payload_bytes"] == L8_TOTAL_BYTES == 362_496
    assert res["secrets_redacted"] >= 1
    assert res["commit_result"]["ok"] is True
    assert res["commit_result"]["status"] == MVCCStatus.S1_CLEAN_COMMIT.value
    # Verify secret never hit disk in the promoted layer file
    layer_text = Path(res["commit_result"]["layer_file"]).read_text(encoding="utf-8")
    assert secret not in layer_text


# ---------------------------------------------------------------------------
# 6. JSON-vs-MD Report Parity Test
# ---------------------------------------------------------------------------
def test_v084_mvcc_swarm_report_json_md_parity():
    json_path = REPO_ROOT / "results" / "v084_mvcc_swarm_report.json"
    md_path = REPO_ROOT / "results" / "V084_MVCC_SWARM_REPORT.md"
    if not json_path.exists() or not md_path.exists():
        pytest.skip("GPU report artifacts not yet generated")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    md = md_path.read_text(encoding="utf-8")

    assert data["schema"] == "kvhawk.v084_mvcc_swarm_report/v1"
    assert str(data["l8_routing"]["payload_bytes"]) in md or "362,496" in md
    assert f"{data['l8_routing']['recall_at_8']:.4f}" in md or f"{data['l8_routing']['recall_at_8'] * 100:.1f}%" in md
    assert f"{data['l8_routing']['gpu_maxsim_p50_ms']:.3f}" in md
    assert f"{data['mvcc_rebase']['post_rebase_fcd_kl']:.4f}" in md
    assert f"{data['shadow_minter']['e2e_commit_p50_ms']:.2f}" in md
    assert data["environment"]["model_id"] in md
