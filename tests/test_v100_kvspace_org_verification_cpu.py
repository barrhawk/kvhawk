#!/usr/bin/env python3
"""KVHawk v1.0.0 — CPU Adversarial & Regression Verification Suite (ZERO_TORCH_OK).

Covers:
  - Invariant 2 (CPU Supply-Chain & Tamper Chaos): 100 trials x 5 adversarial vectors
    (BLAKE2b-256 1-bit payload flips, Isonomy sharing_group_id mismatch, model_weight_sha
    mismatch, forged HMAC-SHA256 builder_sig, HijackKV source_text_sha256 mismatch).
  - Invariant 4 (Multi-Writer MVCC Contention & Rebase Watermark Chaos): 16 concurrent
    agents issuing 64 disjoint + overlapping conflicting AST edits against the same file ->
    deterministic RGA ordering, 0 silent overwrites (S3 conflict rejection), 0 stale
    tombstones, 0 base re-mints on disjoint edits, and exact `needs_shadow_refresh=True`
    at `max_rebase_depth=3`.
  - A2A `< 256 B` zero-token Tier-1 packet wire size, HMAC/BlockJack/recipient tamper
    rejection, and `ScopedCapToken` lease expiry rejection.
  - `L-8` Int8 CPU routing (`362,496 B` wire round-trip + MaxSim routing under
    `OPENBLAS_NUM_THREADS=1`).
  - Strict `ZERO_TORCH_OK` subprocess import invariant.
  - JSON vs Markdown verification report parity.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kvhawk.kv_agent_bus import KVAgentBus, KVBusTamperError
from kvhawk.kvskill import (
    ActionCartridgeBatch,
    KVSkillCartridge,
    KVSkillGroupMismatchError,
    KVSkillIntegrityError,
    KVSkillModelMismatchError,
    KVSkillSignatureError,
    KVSkillTamperError,
    mint_kvskill,
    verify_skill_integrity,
)
from kvhawk.mvcc_swarm import (
    ASTBlockDeltaOp,
    CapPerm,
    CapTokenFaultError,
    L8_BLOOM_BYTES,
    L8_D_CANONICAL,
    L8_N_ANCHORS,
    L8_TOTAL_BYTES,
    L8BlockCentroidIndex,
    L8HopPayload,
    MVCCCommitRequest,
    MVCCStatus,
    MVCCSwarmCoordinator,
    RGABlockNode,
    ScopedCapToken,
    build_bloom_filter,
    hash64,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

MODEL_SHA = "sha256:qwen25-coder-7b-instruct-bf16-v100verify"
BUILDER_KEY = b"kvhawk-v100-org-cpu-builder-key-32b!!"
SHARING_GROUP = "kvhawk-org-verify-prod"


# ---------------------------------------------------------------------------
# 1. Strict ZERO_TORCH_OK Subprocess Check (Invariant 5)
# ---------------------------------------------------------------------------
def test_zero_torch_ok_subprocess() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["OPENBLAS_NUM_THREADS"] = "1"
    code = (
        "import sys; "
        "import kvhawk.kvskill; "
        "import kvhawk.mvcc_swarm; "
        "import kvhawk.kv_agent_bus; "
        "import kvhawk.triton_dual_kv_attn; "
        "bad = [m for m in ('torch', 'triton', 'transformers', 'vllm', 'modal') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports loaded: {bad}'; "
        "print('ZERO_TORCH_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in res.stdout


# ---------------------------------------------------------------------------
# 2. Supply-Chain & Tamper Chaos — 100 Trials x 5 Vectors (Invariant 2)
# ---------------------------------------------------------------------------
def test_invariant2_supply_chain_and_tamper_chaos_100_trials() -> None:
    rng = random.Random(20261202)
    n_trials = 100
    src_md = "# Specialist Cartridge\nAudit KVHawk page guards and MVCC boundaries.\n"
    payload = bytes((i * 73 + (i >> 5)) % 256 for i in range(12288))  # 3 distinct 4 KiB pages

    cart = mint_kvskill(
        skill_id="kvhawk/security_auditor@1.0.0",
        source_md=src_md,
        payload=payload,
        model_weight_sha=MODEL_SHA,
        builder_id="kvhawk-ci-builder",
        builder_key=BUILDER_KEY,
        sharing_group_id=SHARING_GROUP,
        n_tokens=256,
        seam_mode="raw_prerope",
        strip_bos_sink=True,
        page_bytes=4096,
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
        packing="uint32",
    )

    # Sanity: valid cartridge verifies cleanly
    ok = verify_skill_integrity(
        cart,
        expected_model_weight_sha=MODEL_SHA,
        expected_sharing_group_id=SHARING_GROUP,
        expected_source_text=src_md,
        builder_key=BUILDER_KEY,
    )
    assert ok["ok"] is True
    assert ok["pages_checked"] == 3

    bitflip_caught = 0
    group_rejected = 0
    model_rejected = 0
    sig_rejected = 0
    source_rejected = 0

    for t in range(n_trials):
        # 2a. Random 1-bit payload flip -> BLAKE2b-256 BlockJack
        raw = bytearray(cart.payload)
        pos = rng.randrange(len(raw))
        raw[pos] ^= 1 << rng.randrange(8)
        tampered = KVSkillCartridge(header=cart.header, payload=bytes(raw))
        with pytest.raises(KVSkillTamperError):
            verify_skill_integrity(
                tampered,
                expected_model_weight_sha=MODEL_SHA,
                expected_sharing_group_id=SHARING_GROUP,
                builder_key=BUILDER_KEY,
            )
        bitflip_caught += 1

        # 2b. Cross-tenant Isonomy sharing_group_id mismatch
        with pytest.raises(KVSkillGroupMismatchError):
            verify_skill_integrity(
                cart,
                expected_model_weight_sha=MODEL_SHA,
                expected_sharing_group_id=f"attacker-group-{t}",
                builder_key=BUILDER_KEY,
            )
        group_rejected += 1

        # 2c. model_weight_sha mismatch
        with pytest.raises(KVSkillModelMismatchError):
            verify_skill_integrity(
                cart,
                expected_model_weight_sha=f"sha256:foreign-model-{t:04d}",
                expected_sharing_group_id=SHARING_GROUP,
                builder_key=BUILDER_KEY,
            )
        model_rejected += 1

        # 2d. Forged HMAC-SHA256 builder_sig
        with pytest.raises(KVSkillSignatureError):
            verify_skill_integrity(
                cart,
                expected_model_weight_sha=MODEL_SHA,
                expected_sharing_group_id=SHARING_GROUP,
                builder_key=f"forged-key-{t}".encode("utf-8"),
            )
        sig_rejected += 1

        # 2e. source_text_sha256 HijackKV provenance mismatch
        with pytest.raises(KVSkillIntegrityError):
            verify_skill_integrity(
                cart,
                expected_model_weight_sha=MODEL_SHA,
                expected_sharing_group_id=SHARING_GROUP,
                expected_source_text=src_md + f"# hijack-{t}\n",
                builder_key=BUILDER_KEY,
            )
        source_rejected += 1

    assert bitflip_caught == 100
    assert group_rejected == 100
    assert model_rejected == 100
    assert sig_rejected == 100
    assert source_rejected == 100

    # 2f. Page-swap attack caught by page-index domain separation
    swapped = cart.payload[4096:8192] + cart.payload[0:4096] + cart.payload[8192:]
    with pytest.raises(KVSkillTamperError):
        verify_skill_integrity(
            KVSkillCartridge(header=cart.header, payload=swapped),
            expected_model_weight_sha=MODEL_SHA,
            expected_sharing_group_id=SHARING_GROUP,
            builder_key=BUILDER_KEY,
        )

    # 2g. ActionCartridgeBatch refuses tampered/cross-group mount with 0 leaked slots
    batch = ActionCartridgeBatch(max_slots=16, builder_key=BUILDER_KEY)
    batch.mount_base(
        worldstate_kvimage="base-kvimage",
        model_weight_sha=MODEL_SHA,
        sharing_group_id=SHARING_GROUP,
        n_shared_tokens=8192,
        base_bytes=8192 * 11200,
    )
    with pytest.raises(KVSkillGroupMismatchError):
        batch.fork_slot(cart, group_id="wrong-tenant")
    assert batch.active_slot_ids() == []


# ---------------------------------------------------------------------------
# 3. 16-Agent 64-Edit MVCC Contention & Rebase Watermark Chaos (Invariant 4)
# ---------------------------------------------------------------------------
def test_invariant4_16_agent_64_edit_mvcc_contention_and_rebase_watermark(tmp_path: Path) -> None:
    master_key = b"kvhawk-v100-inv4-mvcc-chaos-key!"
    hot_file = "src/kvhawk/hot_org_file.py"
    coord = MVCCSwarmCoordinator(
        swarm_id="org-chaos-16x64",
        master_key=master_key,
        base_epoch=1,
        key_epoch=1,
        stage_dir=tmp_path / "stages",
        max_rebase_depth=3,
    )

    # Seed 64 AST blocks in the hot file: b_00 .. b_63
    init_blocks = [
        RGABlockNode(
            block_id=f"b_{i:02d}",
            lamport_ts=0,
            agent_id="init",
            content_hash64=hash64(f"block_{i:02d}_v0"),
            sig_hash64=hash64(f"def fn_{i:02d}():"),
            pre_rope_page_id=f"page_init_{i:02d}",
            token_count=64,
        )
        for i in range(64)
    ]
    coord.register_file_blocks(hot_file, init_blocks)

    # 3a. Exact rebase watermark test at max_rebase_depth=3:
    # Take a stale snapshot at gen=0, commit 1 clean edit, then 3 stale disjoint edits ->
    # rebase_depth reaches 1, 2, 3 -> needs_shadow_refresh transitions False, False, True!
    wm_file = "src/kvhawk/watermark_probe.py"
    coord.register_file_blocks(
        wm_file,
        [
            RGABlockNode(
                block_id=f"w_{i}",
                lamport_ts=0,
                agent_id="init",
                content_hash64=hash64(f"w_{i}_v0"),
                sig_hash64=hash64(f"def w_{i}():"),
                pre_rope_page_id=f"wp_{i}",
                token_count=32,
            )
            for i in range(8)
        ],
    )
    snap_wm = coord.begin_snapshot()
    cap_wm = coord.issue_cap_token("wm-agent", write_prefixes=("src/kvhawk/",))

    # Clean commit (depth 0)
    r0 = coord.commit(
        MVCCCommitRequest(
            cap_token=cap_wm,
            snapshot=snap_wm,
            ops=[
                ASTBlockDeltaOp(
                    op_type="REPLACE",
                    file_path=wm_file,
                    ast_block_id="w_0",
                    agent_id="wm-agent",
                    content_hash64=hash64("w_0_v1"),
                    sig_hash64=hash64("def w_0():"),
                )
            ],
        )
    )
    assert r0.ok and r0.status == MVCCStatus.S1_CLEAN_COMMIT
    assert r0.rebase_depth == 0
    assert r0.needs_shadow_refresh is False
    assert r0.remint_count == 0

    # Stale disjoint commits #1, #2, #3 against snap_wm -> depths 1, 2, 3
    depths: list[int] = []
    refresh_flags: list[bool] = []
    for k in (1, 2, 3):
        rk = coord.commit(
            MVCCCommitRequest(
                cap_token=cap_wm,
                snapshot=snap_wm,
                ops=[
                    ASTBlockDeltaOp(
                        op_type="REPLACE",
                        file_path=wm_file,
                        ast_block_id=f"w_{k}",
                        agent_id="wm-agent",
                        content_hash64=hash64(f"w_{k}_v1"),
                        sig_hash64=hash64(f"def w_{k}():"),
                    )
                ],
            )
        )
        assert rk.ok and rk.status == MVCCStatus.S2_STALE_DISJOINT_REBASE
        assert rk.remint_count == 0
        depths.append(rk.rebase_depth)
        refresh_flags.append(rk.needs_shadow_refresh)

    assert depths == [1, 2, 3]
    assert refresh_flags == [False, False, True], f"Expected watermark trigger at depth 3, got {refresh_flags}"

    # Shadow refresh resets depth to 0 and clears needs_shadow_refresh
    snap_fresh = coord.begin_snapshot()
    r_ref = coord.commit(
        MVCCCommitRequest(
            cap_token=cap_wm,
            snapshot=snap_fresh,
            ops=[
                ASTBlockDeltaOp(
                    op_type="REPLACE",
                    file_path=wm_file,
                    ast_block_id="w_4",
                    agent_id="wm-agent",
                    content_hash64=hash64("w_4_v1"),
                    sig_hash64=hash64("def w_4():"),
                )
            ],
            is_shadow_refresh=True,
        )
    )
    assert r_ref.ok and r_ref.rebase_depth == 0 and r_ref.needs_shadow_refresh is False

    # 3b. 16 concurrent agents issuing 64 AST edits against hot_org_file.py:
    #   - 32 disjoint REPLACE ops (blocks b_00..b_31)
    #   - 8 disjoint INSERT_AFTER ops (anchors b_32..b_39 -> ins_00..ins_07)
    #   - 8 disjoint DELETE ops (blocks b_40..b_47 -> must become tombstones, 0 stale survivors!)
    #   - 16 overlapping conflicting REPLACE ops targeting 4 contested blocks (b_50..b_53, 4 agents each)
    #     -> exactly 4 winners + 12 S3_STALE_OVERLAP_ABORT (0 silent overwrites!)
    snap_hot = coord.begin_snapshot()
    agent_caps = [
        coord.issue_cap_token(f"agent-{a:02d}", write_prefixes=("src/kvhawk/",))
        for a in range(16)
    ]

    jobs: list[tuple[str, MVCCCommitRequest]] = []
    # 32 disjoint REPLACE
    for i in range(32):
        aid = i % 16
        jobs.append(
            (
                "disjoint_replace",
                MVCCCommitRequest(
                    cap_token=agent_caps[aid],
                    snapshot=snap_hot,
                    ops=[
                        ASTBlockDeltaOp(
                            op_type="REPLACE",
                            file_path=hot_file,
                            ast_block_id=f"b_{i:02d}",
                            agent_id=f"agent-{aid:02d}",
                            content_hash64=hash64(f"block_{i:02d}_mut_by_{aid}"),
                            sig_hash64=hash64(f"def fn_{i:02d}():"),
                        )
                    ],
                ),
            )
        )
    # 8 disjoint INSERT_AFTER
    for j in range(8):
        aid = j % 16
        jobs.append(
            (
                "disjoint_insert",
                MVCCCommitRequest(
                    cap_token=agent_caps[aid],
                    snapshot=snap_hot,
                    ops=[
                        ASTBlockDeltaOp(
                            op_type="INSERT_AFTER",
                            file_path=hot_file,
                            ast_block_id=f"ins_{j:02d}",
                            anchor_block_id=f"b_{32 + j:02d}",
                            lamport_ts=100 + j,
                            agent_id=f"agent-{aid:02d}",
                            content_hash64=hash64(f"ins_{j:02d}"),
                            sig_hash64=hash64(f"def ins_{j:02d}():"),
                        )
                    ],
                ),
            )
        )
    # 8 disjoint DELETE (tombstone check)
    for j in range(8):
        aid = (8 + j) % 16
        jobs.append(
            (
                "disjoint_delete",
                MVCCCommitRequest(
                    cap_token=agent_caps[aid],
                    snapshot=snap_hot,
                    ops=[
                        ASTBlockDeltaOp(
                            op_type="DELETE",
                            file_path=hot_file,
                            ast_block_id=f"b_{40 + j:02d}",
                            agent_id=f"agent-{aid:02d}",
                        )
                    ],
                ),
            )
        )
    # 16 overlapping conflicting REPLACE ops (4 contested blocks x 4 agents each)
    for c_idx in range(4):
        target_bid = f"b_{50 + c_idx:02d}"
        for racer in range(4):
            aid = (c_idx * 4 + racer) % 16
            jobs.append(
                (
                    f"conflict_{target_bid}",
                    MVCCCommitRequest(
                        cap_token=agent_caps[aid],
                        snapshot=snap_hot,
                        ops=[
                            ASTBlockDeltaOp(
                                op_type="REPLACE",
                                file_path=hot_file,
                                ast_block_id=target_bid,
                                agent_id=f"agent-{aid:02d}",
                                content_hash64=hash64(f"{target_bid}_racer_{racer}"),
                                sig_hash64=hash64(f"def fn_{50 + c_idx:02d}():"),
                            )
                        ],
                    ),
                )
            )
    assert len(jobs) == 64

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda item: (item[0], coord.commit(item[1])), jobs))

    disjoint_res = [r for kind, r in results if kind.startswith("disjoint_")]
    assert len(disjoint_res) == 48
    assert all(r.ok for r in disjoint_res), f"Disjoint commit failed: {[r for r in disjoint_res if not r.ok]}"
    assert all(r.remint_count == 0 for r in disjoint_res), "Expected 0 base re-mints on all disjoint edits"

    # Overlapping conflicts: exactly 1 winner + 3 S3_STALE_OVERLAP_ABORT per contested block (0 silent overwrites!)
    for c_idx in range(4):
        target_bid = f"b_{50 + c_idx:02d}"
        group = [r for kind, r in results if kind == f"conflict_{target_bid}"]
        winners = [r for r in group if r.ok]
        aborts = [r for r in group if r.status == MVCCStatus.S3_STALE_OVERLAP_ABORT]
        assert len(winners) == 1, f"Expected 1 winner on {target_bid}, got {len(winners)}"
        assert len(aborts) == 3, f"Expected 3 S3 aborts on {target_bid}, got {len(aborts)}"
        assert all(a.error_code == "MVCC_AST_CONFLICT" for a in aborts)

    # Verify 0 stale tombstones & deterministic RGA block ordering
    seq = coord.files[hot_file]
    nodes_by_id = {n.block_id: n for n in seq._nodes}
    active_ids = [b.block_id for b in seq.active_blocks()]
    for j in range(8):
        deleted_id = f"b_{40 + j:02d}"
        assert deleted_id not in active_ids, f"Stale tombstone survived in active_blocks: {deleted_id}"
        assert nodes_by_id[deleted_id].tombstone is True
    for j in range(8):
        anchor = f"b_{32 + j:02d}"
        inserted = f"ins_{j:02d}"
        assert active_ids.index(inserted) == active_ids.index(anchor) + 1
    assert len(active_ids) == 64 - 8 + 8  # 64 initial - 8 deleted + 8 inserted = 64 active blocks


# ---------------------------------------------------------------------------
# 4. A2A < 256 B Packet Tamper & ScopedCapToken Expiry (Invariant 5)
# ---------------------------------------------------------------------------
def test_a2a_sub_256b_packet_tamper_and_cap_expiry(tmp_path: Path) -> None:
    bus = KVAgentBus(tmp_path / "a2a_bus", hmac_key=b"a2a-test-hmac-key-32-bytes!!!!!!")
    kv_sha = "a" * 64
    res = bus.handoff(
        from_agent="bug_hunter",
        to_agent="verifier",
        task="verify_fix",
        kvimage_sha=kv_sha,
        kvlayer_ids=["gen_000001.kvlayer"],
        pinned_blocks=[0],
        model_weight_sha=MODEL_SHA,
    )
    assert res["ok"] is True
    assert res["summary_tokens"] == 0
    assert res["packet_wire_bytes"] < 256, f"Expected < 256 B wire packet, got {res['packet_wire_bytes']} B"

    # Tamper with stored inbox packet HMAC -> must fail closed with KVBusTamperError
    inbox_path = Path(res["inbox_path"])
    raw_inbox = json.loads(inbox_path.read_text(encoding="utf-8"))
    orig_hmac = raw_inbox["packets"][0]["hmac_sha256"]
    raw_inbox["packets"][0]["hmac_sha256"] = ("0" if orig_hmac[0] != "0" else "1") + orig_hmac[1:]
    inbox_path.write_text(json.dumps(raw_inbox), encoding="utf-8")
    with pytest.raises(KVBusTamperError):
        bus.pickup("verifier", agent_model_sha=MODEL_SHA, raise_on_tamper=True)

    # Restore HMAC, tamper with BlockJack MAC -> must fail closed with KVBusTamperError
    raw_inbox["packets"][0]["hmac_sha256"] = orig_hmac
    bj = raw_inbox["packets"][0]["blockjack_macs"]
    orig_bj = bj["0"]
    bj["0"] = ("f" if orig_bj[0] != "f" else "0") + orig_bj[1:]
    inbox_path.write_text(json.dumps(raw_inbox), encoding="utf-8")
    with pytest.raises(KVBusTamperError):
        bus.pickup("verifier", agent_model_sha=MODEL_SHA, raise_on_tamper=True)

    # Restore BlockJack MAC -> valid Tier-1 pickup succeeds with 0 summary tokens
    bj["0"] = orig_bj
    inbox_path.write_text(json.dumps(raw_inbox), encoding="utf-8")
    picked = bus.pickup("verifier", agent_model_sha=MODEL_SHA, consume=True)
    assert len(picked["packets"]) == 1
    assert picked["packets"][0]["handoff_tier"] == "tier1_zero_text_kv"
    assert picked["packets"][0]["summary_tokens"] == 0
    assert picked["packets"][0]["verified"] is True

    # ScopedCapToken expiry rejection
    expired = ScopedCapToken.issue(
        master_key=b"cap-expiry-master-key-32-bytes!!",
        swarm_id="org-verify",
        agent_id="stale-worker",
        exp_unix_ns=time.time_ns() - 1_000_000,
    )
    with pytest.raises(CapTokenFaultError) as ei:
        expired.verify(b"cap-expiry-master-key-32-bytes!!")
    assert ei.value.status == MVCCStatus.S4_CAPABILITY_OR_MAC_FAULT
    assert ei.value.reason == "lease_expired"


# ---------------------------------------------------------------------------
# 5. L-8 Int8 CPU Routing under OPENBLAS_NUM_THREADS=1 (Invariant 5)
# ---------------------------------------------------------------------------
def test_l8_int8_cpu_routing_under_single_thread_openblas(tmp_path: Path) -> None:
    rng = np.random.default_rng(100)
    n_blocks = 512
    centroids = rng.standard_normal((n_blocks, 2, L8_D_CANONICAL), dtype=np.float32)
    block_paths = [f"src/mod_{i // 32}/file_{i % 32}.py" for i in range(n_blocks)]

    target_block = 333
    tvec = centroids[target_block, 0].copy()
    tvec /= np.linalg.norm(tvec)
    anchors = np.tile(tvec[None, :], (L8_N_ANCHORS, 1)) + 0.05 * rng.standard_normal(
        (L8_N_ANCHORS, L8_D_CANONICAL)
    ).astype(np.float32)
    weights = np.ones(L8_N_ANCHORS, dtype=np.float32)
    bloom = build_bloom_filter(["src/mod_10/"], n_bytes=L8_BLOOM_BYTES)

    payload = L8HopPayload(
        src_model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        anchors=anchors,
        anchor_weights=weights,
        path_prefix_bloom=bloom,
        procrustes_adapter_hash=b"\x99" * 32,
    )
    raw = payload.to_bytes()
    assert len(raw) == L8_TOTAL_BYTES == 362_496

    index = L8BlockCentroidIndex(centroids, block_paths=block_paths)
    bus = KVAgentBus(tmp_path / "l8_bus")
    res_full = bus.l8_route_packet(raw, index, top_k=4, use_bloom_filter=False)
    assert res_full["ok"] is True
    assert res_full["top_block_ids"][0] == target_block

    res_bloom = bus.l8_route_packet(raw, index, top_k=4, use_bloom_filter=True)
    assert res_bloom["ok"] is True
    assert res_bloom["top_block_ids"][0] == target_block


# ---------------------------------------------------------------------------
# 6. JSON vs Markdown Verification Report Parity (Invariant 5)
# ---------------------------------------------------------------------------
def test_v100_kvspace_org_report_json_md_parity() -> None:
    json_path = REPO_ROOT / "results" / "v100_kvspace_org_verification_report.json"
    md_path = REPO_ROOT / "results" / "V100_KVSPACE_ORG_VERIFICATION_REPORT.md"
    assert json_path.exists(), f"Missing GPU verification JSON report: {json_path}"
    assert md_path.exists(), f"Missing GPU verification MD report: {md_path}"

    report: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    md = md_path.read_text(encoding="utf-8")

    assert report["all_gpu_invariants_pass"] is True
    assert report["invariant_1_e2e_org_workflow"]["pass"] is True
    assert report["invariant_2_adversarial_security"]["pass"] is True
    assert report["invariant_3_numerical_and_soak"]["pass"] is True

    inv1 = report["invariant_1_e2e_org_workflow"]
    inv2 = report["invariant_2_adversarial_security"]
    inv3 = report["invariant_3_numerical_and_soak"]
    soak = inv3["soak_50_cycle"]
    rt = inv2["red_team_exfiltration"]
    sc = inv2["supply_chain_chaos"]

    assert rt["red_team_leaked_canaries"] == 0
    assert rt["slots_0_to_14_own_hits"] == 15
    assert soak["delta_allocated_mib"] == 0.0
    assert inv1["phase3_a2a_verification"]["a2a_packet_wire_bytes"] < 256
    assert inv1["phase3_a2a_verification"]["verifier_stale_leak_count"] == 0

    # Key numbers must match verbatim between JSON and Markdown
    for token in (
        report["environment"]["gpu_name"],
        report["environment"]["model_id"],
        f"{rt['red_team_leaked_canaries']}/15",
        f"{rt['slots_0_to_14_own_hits']}/15",
        f"{sc['bitflip_caught']}/{sc['n_trials']}",
        f"{soak['delta_allocated_mib']:.4f} MiB",
        f"{inv1['phase3_a2a_verification']['a2a_packet_wire_bytes']} B",
    ):
        assert token in md, f"Parity mismatch: {token!r} missing from {md_path.name}"
