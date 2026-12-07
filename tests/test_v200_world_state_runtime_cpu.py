"""KVHawk v2.0 Phase 0 CPU unit tests — STRICT ZERO_TORCH_OK runtime & seed generator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import kvhawk.world_state as ws
from kvhawk.world_state import (
    DIRECTORY_CARTRIDGE_TOKENS,
    GLOBAL3_LEAF_TOKENS,
    MAX_ACTIVE_WHISKERS,
    MAX_SPECULATIVE_BRANCHES,
    SHADOW_TOKEN_BUFFER_BYTES,
    TWO_HOP_1B_L2_RAM_MIB,
    ZONE0_OS_TOKENS,
    ZONE1_DOMAIN_TOKENS,
    KVHawkPagedRuntime,
    KVMarkProvenanceError,
    PreemptibleDualChannelRouter,
    System1PointerTree,
    WhiskerPool,
    WhiskerSlot,
    generate_stratified_phase0_dataset,
)


def test_strict_zero_torch_ok_on_import() -> None:
    """First test: importing kvhawk.world_state & paged_runtime must NEVER import torch/triton."""
    assert "torch" not in sys.modules, "kvhawk.world_state violated ZERO_TORCH_OK by importing torch!"
    assert "triton" not in sys.modules, "kvhawk.world_state violated ZERO_TORCH_OK by importing triton!"
    assert hasattr(ws, "KVHawkPagedRuntime")
    assert hasattr(ws, "WhiskerPool")
    assert hasattr(ws, "WhiskerSlot")
    assert hasattr(ws, "generate_stratified_phase0_dataset")


def test_two_zone_pinned_register_and_hot_swap_under_1ms() -> None:
    """Zone 0 (64-tok) immutable, Zone 1 (192-tok) hot-swaps across code_v1/chess_v1/d2_v1 < 1 ms."""
    rt = KVHawkPagedRuntime(initial_domain="code_v1", strict_re_prefill_sla=True)
    assert len(rt.shadow_token_buffer) == SHADOW_TOKEN_BUFFER_BYTES == 512

    z0_before, z1_before = rt.read_shadow_tokens()
    assert len(z0_before) == ZONE0_OS_TOKENS == 64
    assert len(z1_before) == ZONE1_DOMAIN_TOKENS == 192

    callback_calls: list[tuple[str, int]] = []

    def fast_re_prefill(domain_id: str, shadow_bytes: bytes) -> np.ndarray:
        callback_calls.append((domain_id, len(shadow_bytes)))
        return np.full((ZONE1_DOMAIN_TOKENS, 8), 0.75, dtype=np.float16)

    for idx, dom in enumerate(("chess_v1", "d2_v1", "code_v1"), start=1):
        new_z1_tokens = [2000 + idx * 1000 + i for i in range(ZONE1_DOMAIN_TOKENS)]
        receipt = rt.hot_swap_domain_adapter(dom, new_z1_tokens, fast_re_prefill)
        assert receipt.new_domain == dom
        assert receipt.within_sla is True
        assert receipt.re_prefill_ms < 1.0
        assert receipt.zone0_untouched is True

        z0_after, z1_after = rt.read_shadow_tokens()
        assert z0_after == z0_before
        assert z1_after == new_z1_tokens

    assert len(callback_calls) == 3
    assert all(sz == 512 for _d, sz in callback_calls)


def test_tick_heartbeat_o1_eviction_on_noop() -> None:
    """<tick> -> <noop> performs O(1) immediate KV slot eviction with 0 retained KV growth."""
    rt = KVHawkPagedRuntime(initial_domain="d2_v1")
    initial_pages = rt.live_page_count

    for i in range(25):
        rec = rt.handle_tick_heartbeat("trunk", [10, 20, 30, i], "<noop>")
        assert rec.evicted_o1 is True
        assert rec.retained_kv_delta_tokens == 0
        assert rec.committed_page_id is None

    assert rt.evicted_tick_slots == 25
    assert rt.live_page_count == initial_pages

    # Non-noop action commits a dynamic page
    rec_ground = rt.handle_tick_heartbeat("trunk", [42, 43, 44], "<ground>")
    assert rec_ground.evicted_o1 is False
    assert rec_ground.retained_kv_delta_tokens == 3
    assert rec_ground.committed_page_id is not None
    assert rt.live_page_count == initial_pages + 1


def test_cow_fork_refcount_limit_and_mutation_isolation() -> None:
    """Trunk + 3 speculative CoW branches share physical pages; 4th raises; CoW mutate isolates."""
    rt = KVHawkPagedRuntime(initial_domain="code_v1")
    rec = rt.handle_tick_heartbeat("trunk", [101, 102, 103, 104], "<ground>")
    shared_pid = rec.committed_page_id
    assert shared_pid is not None
    assert rt.get_page(shared_pid).ref_count == 1

    branches = [rt.cow_fork("trunk") for _ in range(MAX_SPECULATIVE_BRANCHES)]
    assert len(rt.active_speculative_branches) == 3
    assert rt.get_page(shared_pid).ref_count == 4  # trunk + 3 branches

    # 4th speculative branch must be rejected
    with pytest.raises(RuntimeError, match="Speculative CoW branch limit"):
        rt.cow_fork("trunk")

    # CoW mutate on branch 0 allocates private page and decrements shared ref_count
    mut_page = rt.copy_on_write_mutate(
        branches[0].branch_id,
        shared_pid,
        [201, 202, 203, 204],
        np.full((4, 8), 1.5, dtype=np.float16),
    )
    assert mut_page.page_id != shared_pid
    assert rt.get_page(shared_pid).ref_count == 3
    assert mut_page.ref_count == 1


def test_compact_and_fold_kvmark_provenance_and_cot_gc() -> None:
    """compact_and_fold() verifies fragile SHA-256 KVMARK provenance, GCs CoT pages, and catches tamper."""
    rt = KVHawkPagedRuntime(initial_domain="code_v1")
    b1 = rt.cow_fork("trunk", branch_id="spec_a")
    cot1 = rt.append_cot_page(b1.branch_id, list(range(32)))
    cot2 = rt.append_cot_page(b1.branch_id, list(range(32, 64)))
    cot_ids = {cot1.page_id, cot2.page_id}

    receipt = rt.compact_and_fold(b1.branch_id, folded_summary_tokens=[7, 8, 9, 10])
    assert receipt.kvmark_verified is True
    assert receipt.min_sign_margin >= 0.20
    assert receipt.cot_pages_freed == 2
    assert receipt.cot_tokens_gc == 64
    assert b1.branch_id not in rt.active_speculative_branches
    assert rt.live_page_count == 3  # Zone 0 + Zone 1 + 1 folded summary page
    for cid in cot_ids:
        if cid == receipt.folded_page_id:
            assert rt.get_page(cid).is_cot is False
        else:
            with pytest.raises(KeyError):
                rt.get_page(cid)

    # Now verify tamper detection: mutate payload bytes directly without re-sealing
    b2 = rt.cow_fork("trunk", branch_id="spec_tamper")
    cot_bad = rt.append_cot_page(b2.branch_id, [1, 2, 3, 4])
    assert cot_bad.kv_payload is not None
    cot_bad.kv_payload[0, 0] = np.float16(99.0)  # Tamper without updating KVMARK digest!

    with pytest.raises(KVMarkProvenanceError):
        rt.compact_and_fold(b2.branch_id, folded_summary_tokens=[11, 12], verify_kvmark=True)


def test_system1_pointer_tree_2hop_1b_and_5hop_1t_beam2_cow() -> None:
    """System1PointerTree: 2-hop (1B = 127.6 MiB L2 RAM) and 5-hop (1T Beam-2 CoW descent)."""
    tree = System1PointerTree(centroid_dim=16)

    spec2 = tree.capacity_spec(2)
    assert spec2["l2_ram_mib"] == TWO_HOP_1B_L2_RAM_MIB
    assert spec2["directory_cartridge_tokens"] == DIRECTORY_CARTRIDGE_TOKENS == 256
    assert spec2["global3_leaf_tokens"] == GLOBAL3_LEAF_TOKENS == 512

    spec5 = tree.capacity_spec(5)
    assert spec5["addressable_leaf_slots"] == 64 ** 5
    assert spec5["beam_width"] == 2

    # 2-hop 1B lookup
    tree.insert_leaf((7, 42), payload_ref="global3_leaf_code_07_42")
    res2 = tree.navigate_2hop("<leaf_07>", "<leaf_42>")
    assert res2.mode == "2hop_1B"
    assert res2.selected_paths == [["<leaf_07>", "<leaf_42>"]]
    assert res2.resolved_payload_refs == ["global3_leaf_code_07_42"]
    assert res2.l2_ram_mib_budget == 127.6

    # 5-hop 1T Beam-2 CoW descent wired to live KVHawkPagedRuntime
    tree5 = System1PointerTree(centroid_dim=16)
    target_vec = np.zeros(16, dtype=np.float32)
    target_vec[0] = 1.0
    alt_vec = np.zeros(16, dtype=np.float32)
    alt_vec[0] = 0.85
    alt_vec[1] = 0.52

    tree5.insert_leaf((1, 2, 3, 4, 5), payload_ref="1T_leaf_primary", centroid=target_vec)
    tree5.insert_leaf((1, 2, 3, 4, 6), payload_ref="1T_leaf_secondary", centroid=alt_vec)
    tree5.insert_leaf((9, 9, 9, 9, 9), payload_ref="1T_leaf_distractor", centroid=-target_vec)

    rt = KVHawkPagedRuntime(initial_domain="code_v1")
    res5 = tree5.beam2_cow_descent(target_vec, depth=5, beam_width=2, runtime=rt)
    assert res5.mode == "5hop_1T_beam2"
    assert res5.hop_count == 5
    assert len(res5.resolved_payload_refs) == 2
    assert res5.resolved_payload_refs[0] == "1T_leaf_primary"
    assert res5.selected_paths[0] == ["<leaf_01>", "<leaf_02>", "<leaf_03>", "<leaf_04>", "<leaf_05>"]
    assert res5.cow_forks_used >= 2
    assert len(rt.active_speculative_branches) == 0  # All beam branches cleanly folded


def test_preemptible_dual_channel_router_reflex_interrupt() -> None:
    """PreemptibleDualChannelRouter streams <act:...>/<speak>/<text> and flushes TTS immediately."""
    router = PreemptibleDualChannelRouter(tts_ring_capacity=64)
    router.feed_stream([
        "<act:teleport(412,288)>",
        "<speak>",
        "Diablo ",
        "lightning ",
        "hose ",
        "incoming!",
        "</speak>",
        "<text>Repositioned to safe tile.</text>",
    ])
    assert router.drain_actions() == ["<act:teleport(412,288)>"]
    assert router.drain_tts() == "Diablo lightning hose incoming!"
    assert router.drain_text() == "Repositioned to safe tile."

    # Mid-speech emergency interrupt flushes TTS ring buffer & prepends urgent reflex act
    router.feed_stream(["<speak>", "Long ", "commentary ", "about ", "loot..."])
    assert len(router.tts_ring_buffer) == 4
    intr = router.trigger_emergency_interrupt(
        "d2_hp_below_20pct", urgent_act="<act:drink_rejuv>"
    )
    assert intr.flushed_tts_tokens == 4
    assert len(router.tts_ring_buffer) == 0
    assert router.drain_actions() == ["<act:drink_rejuv>"]
    assert router.interrupt_count == 1


def test_stratified_phase0_dataset_1000_rows(tmp_path: Path) -> None:
    """Verify exact 40/22/20/18 stratification, 2-hop <leaf_00..63>, and D2 reflex payloads."""
    out_file = tmp_path / "phase0_1k.jsonl"
    stats = generate_stratified_phase0_dataset(out_file, num_samples=1000, seed=42)

    assert stats["num_samples"] == 1000
    assert stats["stratum_counts"] == {
        "clean_idle_noop": 400,
        "stale_drift_ground": 220,
        "verified_spawn_cow": 200,
        "ready_compact": 180,
    }
    assert stats["reflex_preempt_count"] > 0

    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1000

    ground_rows = [r for r in rows if r["stratum"] == "stale_drift_ground"]
    assert len(ground_rows) == 220
    for r in ground_rows:
        assert r["world_drifted"] is True
        assert len(r["pointer_hops"]) == 2
        for ptr in r["pointer_hops"]:
            idx = System1PointerTree.parse_leaf_pointer(ptr)
            assert 0 <= idx <= 63

    d2_reflex = [r for r in rows if r["domain"] == "d2_v1" and r["reflex_preempt"]]
    assert len(d2_reflex) > 100
    for r in d2_reflex[:10]:
        assert "<act:" in r["completion"]
        assert "<speak>" in r["completion"] and "</speak>" in r["completion"]
        assert "<text>" in r["completion"] and "</text>" in r["completion"]


def test_whisker_pool_arm_commit_zero_copy_flip_and_sibling_eviction() -> None:
    """WhiskerPool: O(1) CoW arm, <1ms pointer-flip commit, sibling O(1) eviction with 0 leaked pages."""
    rt = KVHawkPagedRuntime(initial_domain="d2_v1")
    rec_base = rt.handle_tick_heartbeat("trunk", [501, 502, 503, 504], "<ground>")
    base_pid = rec_base.committed_page_id
    assert base_pid is not None
    base_live_pages = rt.live_page_count  # Zone0 + Zone1 + 1 dynamic page = 3
    assert base_live_pages == 3
    assert rt.get_page(base_pid).ref_count == 1

    pool = WhiskerPool(rt, max_active_whiskers=MAX_ACTIVE_WHISKERS)
    assert pool.max_active_whiskers == 4

    # Arm 3 concurrent speculative whiskers (ASR partial, notification interrupt, D2 Stygian Doll)
    s_asr = pool.arm_whisker(
        "asr_partial",
        lambda ev: ev.get("event") == "asr_eos",
        [np.full((8, 8), 0.4, dtype=np.float16)],
        ["<speak>", "Got it, ", "running now."],
    )
    s_notif = pool.arm_whisker(
        "notif_alert",
        lambda ev: ev.get("event") == "urgent_notif",
        [np.full((6, 8), 0.5, dtype=np.float16)],
        ["<act:ack_notif>", "<speak>", "Build failed."],
    )
    s_doll = pool.arm_whisker(
        "d2_stygian_doll",
        lambda ev: ev.get("event") == "stygian_doll_near" and ev.get("hp_pct", 100) < 35,
        [
            np.full((4, 8), 0.9, dtype=np.float16),
            np.full((4, 8), 0.8, dtype=np.float16),
        ],
        ["<act:drink_rejuv>", "<act:teleport(412,288)>", "<speak>", "Doll pop!"],
    )
    assert isinstance(s_doll, WhiskerSlot)
    assert pool.active_count == 3

    # CoW invariant: Trunk base page is shared (zero duplication), ref_count == 1 + 3 = 4
    assert rt.get_page(base_pid).ref_count == 4
    # Live pages = 3 base + 1 (asr) + 1 (notif) + 2 (doll) = 7
    assert rt.live_page_count == base_live_pages + 4

    # Evaluate trigger predicate -> selects d2_stygian_doll
    matched = pool.evaluate_triggers({"event": "stygian_doll_near", "hp_pct": 18})
    assert matched == "d2_stygian_doll"

    # Commit winner: O(1) pointer flip onto Trunk, drop 2 siblings (2 private pages freed, 0 leaks)
    commit = pool.commit_whisker(matched)
    assert commit.whisker_id == "d2_stygian_doll"
    assert commit.opening_tokens == ["<act:drink_rejuv>", "<act:teleport(412,288)>", "<speak>", "Doll pop!"]
    assert commit.preloaded_first_tokens == commit.opening_tokens
    assert commit.flip_latency_ms < 1.0
    assert commit.siblings_dropped == 2
    assert commit.sibling_pages_freed == 2
    assert len(commit.committed_page_ids) == 2
    assert pool.active_count == 0

    # Zero leaked pages: Trunk now owns base pages (ref_count==1) + 2 committed whisker pages (ref_count==1)
    assert rt.live_page_count == base_live_pages + 2
    assert rt.get_page(base_pid).ref_count == 1
    trunk = rt.get_branch("trunk")
    for pid in commit.committed_page_ids:
        assert pid in trunk.dynamic_page_ids
        assert rt.get_page(pid).ref_count == 1
    for dropped_pid in s_asr.preloaded_page_ids + s_notif.preloaded_page_ids:
        with pytest.raises(KeyError):
            rt.get_page(dropped_pid)


def test_whisker_pool_k4_cap_and_drop_all_zero_leaks() -> None:
    """WhiskerPool enforces hard K <= 4 cap and drop_whisker/drop_all_whiskers leak 0 pages."""
    rt = KVHawkPagedRuntime(initial_domain="code_v1")
    with pytest.raises(ValueError, match="max_active_whiskers"):
        WhiskerPool(rt, max_active_whiskers=5)

    pool = WhiskerPool(rt, max_active_whiskers=4)
    base_pages = rt.live_page_count

    for i in range(4):
        pool.arm_whisker(
            f"w{i}",
            f"pred_{i}",
            [{"token_ids": [100 + i, 200 + i]}],
            [f"<act:op_{i}>"],
        )
    assert pool.active_count == 4
    assert rt.live_page_count == base_pages + 4

    # 5th concurrent whisker must be rejected (hard K <= 4 cap)
    with pytest.raises(RuntimeError, match="WhiskerPool cap reached"):
        pool.arm_whisker("w_overflow", "pred_5", [np.ones((2, 8), dtype=np.float16)], ["<noop>"])

    # Drop single whisker -> frees its 1 private page
    drop_rec = pool.drop_whisker("w0")
    assert drop_rec.pages_freed == 1
    assert pool.active_count == 3
    assert rt.live_page_count == base_pages + 3

    # Drop all remaining whiskers -> frees remaining 3 private pages, 0 leaks
    freed_all = pool.drop_all_whiskers()
    assert freed_all == 3
    assert pool.active_count == 0
    assert rt.live_page_count == base_pages
    for pid in rt.get_branch("trunk").all_page_ids:
        assert rt.get_page(pid).ref_count == 1
