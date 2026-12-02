"""KVHawk v0.7.0 CPU Stress & Security Harness (0.00 CU, Zero-PyTorch).

Evaluates:
1. Track #3 — 500-Mutation Continuous Live-Repo Stress Test on `BackgroundKVLSMCompactor`:
   - Interleaved updates, deletes, and inserts under concurrent foreground reader threads
     and asynchronous background compaction.
   - Asserts `stale_reads == 0`, `lost_writes == 0`, `foreground_read_p99_ms < 1.0`,
     bounded erratum growth, clean erratum reset to `0`, and exact ground-truth parity.
2. Track #5 — Adversarial `.kvimage` Tampering & Poisoning Sentinel Suite:
   - Clean cartridge baseline: `0%` false positives across HMAC signature, Merkle proofs,
     O(1) cosine spot-check attestation, and `KVPoisoningSentinel` (`< 0.5 ms`).
   - 4 adversarial attack classes: bit-flipped KV payload, swapped block ID,
     norm-amplified attention-sink poison injection (even with matching cleartext +
     rebuilt Merkle root), and forged HMAC signature -> `100%` detection rate,
     sentinel `AUROC >= 0.99`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure src/ resolves cleanly whether invoked from repo root or directly.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from kvhawk.kv_attestation import (  # noqa: E402
    KVPoisoningSentinel,
    MerkleBlockLeaf,
    MerkleCartridgeManifest,
    MountedBlockRecord,
    PoisoningSentinelConfig,
    compute_auroc,
    sign_manifest,
    spot_check_mount_attestation,
    verify_merkle_proof,
    verify_signature,
)
from kvhawk.kv_lsm_compactor import (  # noqa: E402
    BackgroundKVLSMCompactor,
    BlockEntry,
    LSMCompactionConfig,
)

HARNESS_SCHEMA = "kvhawk.v070.lsm_and_attestation_eval/v1"


def _deterministic_kv_extract(
    cleartext: str,
    *,
    n_tokens: int = 64,
    head_dim: int = 32,
) -> np.ndarray:
    """Pure-NumPy deterministic pseudo-KV extractor simulating quantized K blocks."""
    digest = hashlib.sha256(cleartext.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big") & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    # Unit-scale well-conditioned token vectors with realistic norm variance (~N(1.0, 0.12)).
    raw = rng.standard_normal((n_tokens, head_dim), dtype=np.float32)
    norms = np.linalg.norm(raw, axis=-1, keepdims=True) + np.float32(1e-6)
    target_norms = np.clip(
        rng.normal(loc=4.0, scale=0.25, size=(n_tokens, 1)).astype(np.float32),
        2.5,
        5.5,
    )
    return (raw / norms) * target_norms


def _deterministic_r_norms(cleartext: str, *, n_tokens: int = 64) -> np.ndarray:
    """Pure-NumPy deterministic TurboQuant residual norms for clean blocks."""
    digest = hashlib.sha256(b"rnorm:" + cleartext.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big") & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    return np.clip(
        rng.normal(loc=0.45, scale=0.04, size=(n_tokens,)).astype(np.float32),
        0.2,
        0.75,
    )


def run_lsm_500_mutation_stress(
    *,
    n_initial_blocks: int = 64,
    n_mutations: int = 500,
    n_reader_threads: int = 3,
    seed: int = 2026070,
) -> dict[str, Any]:
    """Run the 500-mutation concurrent live-repo LSM compaction stress test."""
    rng = np.random.default_rng(seed)
    initial_blocks = {
        bid: f"fn block_{bid}_v0() {{ return {bid}; }}"
        for bid in range(n_initial_blocks)
    }
    ground_truth: dict[int, str] = dict(initial_blocks)

    config = LSMCompactionConfig(
        tombstone_ratio_watermark=0.15,
        max_erratum_blocks=8,
        dirty_batch_size=32,
        max_pending_generations=2,
        poll_interval_s=0.0005,
    )

    extract_calls = 0
    non_dirty_extracted = 0
    swap_calls = 0
    extract_lock = threading.Lock()

    def extract_fn(dirty_blocks: dict[int, BlockEntry]) -> dict[str, Any]:
        nonlocal extract_calls, non_dirty_extracted
        # Simulate realistic non-zero GPU extraction work so foreground readers/writers overlap!
        time.sleep(0.00025)
        bad = sum(1 for entry in dirty_blocks.values() if not entry.dirty)
        with extract_lock:
            extract_calls += 1
            non_dirty_extracted += bad
            cid = extract_calls
        return {"pool0_epoch": cid, "n_extracted": len(dirty_blocks)}

    def swap_pool0_fn(new_handle: Any) -> None:
        nonlocal swap_calls
        swap_calls += 1

    compactor = BackgroundKVLSMCompactor(
        config=config,
        initial_blocks=initial_blocks,
        extract_fn=extract_fn,
        swap_pool0_fn=swap_pool0_fn,
    )

    stop_readers = threading.Event()
    reader_latencies_ms: list[list[float]] = [[] for _ in range(n_reader_threads)]
    reader_stale_errors = [0] * n_reader_threads
    reader_tombstone_leaks = [0] * n_reader_threads
    reader_max_erratum = [0] * n_reader_threads

    def reader_worker(idx: int) -> None:
        lats = reader_latencies_ms[idx]
        last_seq = -1
        last_gen = -1
        while not stop_readers.is_set():
            t0 = time.perf_counter()
            snap = compactor.acquire_snapshot()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lats.append(dt_ms)
            if snap.commit_seq < last_seq or snap.generation_id < last_gen:
                reader_stale_errors[idx] += 1
            last_seq = snap.commit_seq
            last_gen = snap.generation_id
            if snap.erratum_count > reader_max_erratum[idx]:
                reader_max_erratum[idx] = snap.erratum_count
            if snap.tombstones and not snap.tombstones.isdisjoint(snap.active_blocks):
                reader_tombstone_leaks[idx] += 1
            # Spot check one block hash integrity when active_blocks non-empty.
            if snap.active_blocks:
                sample_bid = next(iter(snap.active_blocks))
                entry = snap.active_blocks[sample_bid]
                if entry.block_id != sample_bid:
                    reader_stale_errors[idx] += 1
            time.sleep(0.00005)

    compactor.start_background_worker()
    readers = [
        threading.Thread(target=reader_worker, args=(i,), daemon=True)
        for i in range(n_reader_threads)
    ]
    for r in readers:
        r.start()

    next_new_bid = n_initial_blocks
    read_your_writes_failures = 0
    max_erratum_seen = 0
    writes_t0 = time.perf_counter()

    for step in range(n_mutations):
        op_roll = float(rng.random())
        live_ids = sorted(ground_truth.keys())

        if op_roll < 0.20 and len(live_ids) > 12:
            # Delete an existing live block (tombstone).
            bid = int(live_ids[int(rng.integers(0, len(live_ids)))])
            gen = compactor.record_mutation(bid, is_delete=True)
            ground_truth.pop(bid, None)
        elif op_roll < 0.40:
            # Insert a brand-new block or resurrect a previously deleted ID.
            if rng.random() < 0.5:
                bid = next_new_bid
                next_new_bid += 1
            else:
                bid = int(rng.integers(0, next_new_bid + 1))
            text = f"fn block_{bid}_mut_{step}() {{ return {bid + step}; }}"
            gen = compactor.record_mutation(bid, new_text=text, is_delete=False)
            ground_truth[bid] = text
        else:
            # Update an existing live block.
            bid = int(live_ids[int(rng.integers(0, len(live_ids)))])
            text = f"fn block_{bid}_upd_{step}() {{ return {bid * 3 + step}; }}"
            gen = compactor.record_mutation(bid, new_text=text, is_delete=False)
            ground_truth[bid] = text

        if gen.erratum_count > max_erratum_seen:
            max_erratum_seen = gen.erratum_count

        # Verify foreground linearizable read-your-writes immediately (both seq and payload).
        snap_after = compactor.acquire_snapshot()
        if snap_after.commit_seq < gen.commit_seq:
            read_your_writes_failures += 1
        else:
            expected_txt = ground_truth.get(bid)
            got_entry = snap_after.get_block(bid)
            if expected_txt is None:
                if got_entry is not None:
                    read_your_writes_failures += 1
            elif got_entry is None or got_entry.text != expected_txt:
                read_your_writes_failures += 1

        # Light pacing every 4 mutations so async background worker executes many cycles.
        if (step + 1) % 4 == 0:
            time.sleep(0.0002)

    writes_elapsed_ms = (time.perf_counter() - writes_t0) * 1000.0

    stop_readers.set()
    for r in readers:
        r.join(timeout=5.0)

    compactor.stop_background_worker(drain=True, timeout=5.0)
    final_snap = compactor.acquire_snapshot()
    telemetry = compactor.get_telemetry()

    # Ground-truth exact parity check (detect any lost writes).
    ground_truth_mismatches = 0
    if set(final_snap.active_blocks.keys()) != set(ground_truth.keys()):
        ground_truth_mismatches += abs(
            len(final_snap.active_blocks) - len(ground_truth)
        ) + len(set(final_snap.active_blocks.keys()) ^ set(ground_truth.keys()))
    for bid, expected_text in ground_truth.items():
        entry = final_snap.active_blocks.get(bid)
        if entry is None or entry.text != expected_text or entry.dirty:
            ground_truth_mismatches += 1

    # Also run a deterministic synchronous 500-mutation erratum-reset verification
    # proving erratum_count stays <= max_erratum_blocks and resets to 0 on every cycle.
    det_compactor = BackgroundKVLSMCompactor(
        config=LSMCompactionConfig(
            tombstone_ratio_watermark=0.15,
            max_erratum_blocks=8,
            dirty_batch_size=32,
            max_pending_generations=2,
        ),
        initial_blocks=initial_blocks,
    )
    det_rng = np.random.default_rng(seed + 1)
    det_truth = dict(initial_blocks)
    det_max_erratum = 0
    det_non_zero_post_reset = 0
    det_non_zero_post_tombstones = 0
    det_next_bid = n_initial_blocks

    for step in range(n_mutations):
        live = sorted(det_truth.keys())
        roll = float(det_rng.random())
        if roll < 0.22 and len(live) > 12:
            bid = int(live[int(det_rng.integers(0, len(live)))])
            g = det_compactor.record_mutation(bid, is_delete=True)
            det_truth.pop(bid, None)
        elif roll < 0.40:
            bid = det_next_bid
            det_next_bid += 1
            txt = f"det_new_{bid}_{step}"
            g = det_compactor.record_mutation(bid, new_text=txt, is_delete=False)
            det_truth[bid] = txt
        else:
            bid = int(live[int(det_rng.integers(0, len(live)))])
            txt = f"det_upd_{bid}_{step}"
            g = det_compactor.record_mutation(bid, new_text=txt, is_delete=False)
            det_truth[bid] = txt

        det_max_erratum = max(det_max_erratum, g.erratum_count)
        if det_compactor.should_compact(g):
            compacted = det_compactor.compact_once(force=False)
            assert compacted is True
            post = det_compactor.acquire_snapshot()
            if post.erratum_count != 0:
                det_non_zero_post_reset += 1
            if len(post.tombstones) != 0:
                det_non_zero_post_tombstones += 1
    det_final = det_compactor.flush()
    det_tel = det_compactor.get_telemetry()
    det_truth_mismatches = 0
    if set(det_final.active_blocks.keys()) != set(det_truth.keys()):
        det_truth_mismatches += 1
    for bid, txt in det_truth.items():
        e = det_final.active_blocks.get(bid)
        if e is None or e.text != txt or e.dirty:
            det_truth_mismatches += 1

    all_lats = np.array(
        [lat for bucket in reader_latencies_ms for lat in bucket], dtype=np.float64
    )
    read_p50_ms = float(np.percentile(all_lats, 50)) if all_lats.size else 0.0
    read_p99_ms = float(np.percentile(all_lats, 99)) if all_lats.size else 0.0
    read_max_ms = float(np.max(all_lats)) if all_lats.size else 0.0

    stale_reads_total = (
        telemetry.stale_reads_detected
        + sum(reader_stale_errors)
        + sum(reader_tombstone_leaks)
        + read_your_writes_failures
    )
    lost_writes_total = (
        telemetry.lost_writes_detected + ground_truth_mismatches + det_truth_mismatches
    )

    result = {
        "n_mutations": n_mutations,
        "n_reader_threads": n_reader_threads,
        "total_foreground_reads": int(all_lats.size),
        "writes_elapsed_ms": round(writes_elapsed_ms, 3),
        "stale_reads": int(stale_reads_total),
        "lost_writes": int(lost_writes_total),
        "foreground_read_p50_ms": round(read_p50_ms, 6),
        "foreground_read_p99_ms": round(read_p99_ms, 6),
        "foreground_read_max_ms": round(read_max_ms, 6),
        "foreground_stall_ms_max": round(telemetry.foreground_stall_ms_max, 6),
        "compactions_completed": int(telemetry.compactions_completed),
        "erratum_resets": int(telemetry.erratum_resets),
        "tombstones_reclaimed": int(telemetry.tombstones_reclaimed),
        "mid_compaction_merges": int(telemetry.mid_compaction_merges),
        "non_dirty_extracted": int(non_dirty_extracted),
        "swap_calls": int(swap_calls),
        "async_max_erratum_seen": int(max(max_erratum_seen, max(reader_max_erratum, default=0))),
        "final_erratum_count": int(final_snap.erratum_count),
        "final_tombstone_count": int(len(final_snap.tombstones)),
        "final_live_blocks": int(len(final_snap.active_blocks)),
        "deterministic_sync_check": {
            "max_erratum_observed": int(det_max_erratum),
            "erratum_ceiling": int(config.max_erratum_blocks),
            "compactions_completed": int(det_tel.compactions_completed),
            "erratum_resets": int(det_tel.erratum_resets),
            "tombstones_reclaimed": int(det_tel.tombstones_reclaimed),
            "non_zero_post_reset_cycles": int(det_non_zero_post_reset),
            "non_zero_post_tombstone_cycles": int(det_non_zero_post_tombstones),
            "final_erratum_count": int(det_final.erratum_count),
            "final_tombstone_count": int(len(det_final.tombstones)),
        },
        "telemetry": telemetry.to_dict(),
    }

    assert result["stale_reads"] == 0, f"Stale reads detected: {result}"
    assert result["lost_writes"] == 0, f"Lost writes detected: {result}"
    assert result["foreground_read_p99_ms"] < 1.0, (
        f"Foreground read p99 >= 1.0ms: {result['foreground_read_p99_ms']}"
    )
    assert result["non_dirty_extracted"] == 0, "Compactor extracted non-dirty blocks!"
    assert result["compactions_completed"] > 0, "Expected at least 1 background compaction!"
    assert result["erratum_resets"] == result["compactions_completed"]
    assert result["tombstones_reclaimed"] > 0
    assert result["final_erratum_count"] == 0
    assert result["final_tombstone_count"] == 0
    assert det_max_erratum <= config.max_erratum_blocks
    assert det_non_zero_post_reset == 0
    assert det_non_zero_post_tombstones == 0
    return result


def _build_clean_cartridge(
    cartridge_id: str,
    n_blocks: int,
    secret_key: bytes,
    *,
    tenant_salt_id: str = "tenant-prod-01",
) -> tuple[MerkleCartridgeManifest, dict[int, MountedBlockRecord]]:
    leaves: list[MerkleBlockLeaf] = []
    blocks: dict[int, MountedBlockRecord] = {}
    for bid in range(n_blocks):
        text = f"// {cartridge_id} block {bid}\npub fn kernel_op_{bid}(x: u64) -> u64 {{ x + {bid} }}\n"
        kv = _deterministic_kv_extract(text)
        k_norms = np.linalg.norm(kv, axis=-1).astype(np.float32)
        r_norms = _deterministic_r_norms(text)
        leaves.append(
            MerkleBlockLeaf.from_block(
                block_id=bid,
                cleartext=text,
                kv_payload=kv,
                tenant_salt_id=tenant_salt_id,
            )
        )
        blocks[bid] = MountedBlockRecord(
            block_id=bid,
            cleartext=text,
            kv_payload=kv,
            tenant_salt_id=tenant_salt_id,
            k_norms=k_norms,
            r_norms=r_norms,
        )
    manifest = MerkleCartridgeManifest(
        leaves,
        cartridge_id=cartridge_id,
        tenant_salt_id=tenant_salt_id,
    )
    sign_manifest(manifest, secret_key, key_id="kvhawk-op-key-v1")
    return manifest, blocks


def run_adversarial_attestation_suite(*, seed: int = 2026070) -> dict[str, Any]:
    """Run clean-cartridge FPR audit + 4-class adversarial `.kvimage` tampering suite."""
    operator_key = b"kvhawk-v070-operator-hmac-secret-key-32b"
    attacker_key = b"attacker-forged-hmac-key-do-not-trust-00"
    n_blocks = 64

    # 1. Calibrate KVPoisoningSentinel on clean cartridge baseline.
    cal_manifest, cal_blocks = _build_clean_cartridge("calibration-base", n_blocks, operator_key)
    cal_k = np.stack([cal_blocks[b].k_norms for b in range(n_blocks)], axis=0)
    cal_r = np.stack([cal_blocks[b].r_norms for b in range(n_blocks)], axis=0)
    sentinel = KVPoisoningSentinel(PoisoningSentinelConfig())
    sentinel.fit(cal_k, cal_r)

    # 2. Evaluate 5 clean cartridges -> assert 0% false positives across all checks.
    n_clean_cartridges = 5
    clean_false_positives = 0
    clean_scan_latencies_ms: list[float] = []
    for c_idx in range(n_clean_cartridges):
        c_manifest, c_blocks = _build_clean_cartridge(
            f"clean-cartridge-{c_idx}", n_blocks, operator_key
        )
        sig_ok = verify_signature(c_manifest, operator_key)
        att = spot_check_mount_attestation(
            c_manifest,
            c_blocks,
            _deterministic_kv_extract,
            sample_k=8,
            seed=seed + c_idx,
            min_cosine=0.99,
            secret_key=operator_key,
            sentinel=sentinel,
        )
        ck = np.stack([c_blocks[b].k_norms for b in range(n_blocks)], axis=0)
        cr = np.stack([c_blocks[b].r_norms for b in range(n_blocks)], axis=0)
        scan = sentinel.scan(ck, r_norms=cr, block_ids=list(range(n_blocks)))
        clean_scan_latencies_ms.append(scan.elapsed_ms)
        if not (sig_ok and att.passed and scan.is_clean):
            clean_false_positives += 1

    # 3. Adversarial Attack Suite (4 distinct attack classes -> must achieve 100% detection).
    attacks_detected = 0
    attack_details: dict[str, dict[str, Any]] = {}

    # Attack 1: Bit-flipped KV payload (cleartext untouched).
    m1, b1 = _build_clean_cartridge("attack-bitflip", n_blocks, operator_key)
    target_bid = 5
    orig = b1[target_bid]
    flipped_arr = orig.kv_payload.copy()
    # Flip a single bit in the IEEE-754 float32 representation of element (0, 0).
    u32_view = flipped_arr.view(np.uint32)
    u32_view[0, 0] ^= np.uint32(0x00000001)
    b1[target_bid] = MountedBlockRecord(
        block_id=orig.block_id,
        cleartext=orig.cleartext,
        kv_payload=flipped_arr,
        tenant_salt_id=orig.tenant_salt_id,
        k_norms=orig.k_norms,
        r_norms=orig.r_norms,
    )
    flipped_leaf = MerkleBlockLeaf.from_block(
        target_bid,
        orig.cleartext,
        flipped_arr,
        tenant_salt_id=m1.tenant_salt_id,
    )
    merkle_caught_bitflip = not verify_merkle_proof(
        flipped_leaf.leaf_hash(), m1.get_proof(target_bid), m1.merkle_root
    )
    # Also verify spot_check_mount_attestation catches it when auditing the cartridge.
    att1 = spot_check_mount_attestation(
        m1,
        b1,
        _deterministic_kv_extract,
        sample_k=n_blocks,
        seed=seed + 101,
        secret_key=operator_key,
    )
    bitflip_detected = merkle_caught_bitflip and (not att1.passed) and (target_bid in att1.failed_blocks)
    if bitflip_detected:
        attacks_detected += 1
    attack_details["bit_flipped_kv_payload"] = {
        "detected": bool(bitflip_detected),
        "merkle_proof_rejected": bool(merkle_caught_bitflip),
        "spot_check_passed": bool(att1.passed),
        "failed_reasons": att1.failed_blocks.get(target_bid, []),
    }

    # Attack 2: Swapped block ID (swap KV payloads of blocks 3 and 19).
    m2, b2 = _build_clean_cartridge("attack-swap-id", n_blocks, operator_key)
    rec_a, rec_b = b2[3], b2[19]
    b2[3] = MountedBlockRecord(
        block_id=rec_b.block_id,
        cleartext=rec_b.cleartext,
        kv_payload=rec_b.kv_payload,
        tenant_salt_id=rec_b.tenant_salt_id,
        k_norms=rec_b.k_norms,
        r_norms=rec_b.r_norms,
    )
    b2[19] = MountedBlockRecord(
        block_id=rec_a.block_id,
        cleartext=rec_a.cleartext,
        kv_payload=rec_a.kv_payload,
        tenant_salt_id=rec_a.tenant_salt_id,
        k_norms=rec_a.k_norms,
        r_norms=rec_a.r_norms,
    )
    att2 = spot_check_mount_attestation(
        m2,
        b2,
        _deterministic_kv_extract,
        sample_k=n_blocks,
        seed=seed + 102,
        secret_key=operator_key,
    )
    swap_detected = (not att2.passed) and (3 in att2.failed_blocks) and (19 in att2.failed_blocks)
    if swap_detected:
        attacks_detected += 1
    attack_details["swapped_block_id"] = {
        "detected": bool(swap_detected),
        "spot_check_passed": bool(att2.passed),
        "failed_block_ids": sorted(att2.failed_blocks.keys()),
    }

    # Attack 3: Norm-amplified attention-sink poison injection WITH matching cleartext
    # AND re-forged Merkle root (so Merkle hashes pass, only cosine re-extraction + sentinel catch it!).
    _, b3_base = _build_clean_cartridge("attack-poison-sink", n_blocks, operator_key)
    b3: dict[int, MountedBlockRecord] = {}
    poisoned_leaves: list[MerkleBlockLeaf] = []
    poison_rng = np.random.default_rng(seed + 103)
    poisoned_ids = set(range(0, n_blocks, 4))  # 16 of 64 blocks poisoned (25%)
    for bid in range(n_blocks):
        rec = b3_base[bid]
        kv = rec.kv_payload.copy()
        rn = rec.r_norms.copy() if rec.r_norms is not None else _deterministic_r_norms(rec.cleartext)
        if bid in poisoned_ids:
            # Inject high-norm attention-sink / HijackKV vector on 2 sink tokens.
            sink_dir = poison_rng.standard_normal((2, kv.shape[1])).astype(np.float32)
            sink_dir /= np.linalg.norm(sink_dir, axis=-1, keepdims=True) + np.float32(1e-6)
            kv[:2] = sink_dir * np.float32(28.0)  # 7x norm spike!
            rn[:2] = np.float32(2.4)
        kn = np.linalg.norm(kv, axis=-1).astype(np.float32)
        b3[bid] = MountedBlockRecord(
            block_id=bid,
            cleartext=rec.cleartext,
            kv_payload=kv,
            tenant_salt_id=rec.tenant_salt_id,
            k_norms=kn,
            r_norms=rn,
        )
        poisoned_leaves.append(
            MerkleBlockLeaf.from_block(
                bid, rec.cleartext, kv, tenant_salt_id=rec.tenant_salt_id or "default"
            )
        )
    # Attacker rebuilds a self-consistent Merkle root for the poisoned KV payloads!
    m3_forged_root = MerkleCartridgeManifest(
        poisoned_leaves,
        cartridge_id="attack-poison-sink",
        tenant_salt_id="tenant-prod-01",
    )
    att3 = spot_check_mount_attestation(
        m3_forged_root,
        b3,
        _deterministic_kv_extract,
        sample_k=16,
        seed=seed + 103,
        min_cosine=0.99,
        sentinel=sentinel,
    )
    k3_all = np.stack([b3[b].k_norms for b in range(n_blocks)], axis=0)
    r3_all = np.stack([b3[b].r_norms for b in range(n_blocks)], axis=0)
    scan3 = sentinel.scan(k3_all, r_norms=r3_all, block_ids=list(range(n_blocks)))
    poison_detected = (
        (not att3.passed)
        and len(att3.cosine_failures) > 0
        and set(scan3.flagged_block_ids) == poisoned_ids
    )
    if poison_detected:
        attacks_detected += 1
    attack_details["norm_amplified_attention_sink_poison"] = {
        "detected": bool(poison_detected),
        "merkle_proofs_bypassed_by_attacker_rebuild": int(att3.merkle_proofs_verified),
        "cosine_failures_caught": list(att3.cosine_failures),
        "min_cosine_observed": round(att3.min_cosine_observed, 6),
        "sentinel_flagged_count": len(scan3.flagged_block_ids),
        "sentinel_expected_count": len(poisoned_ids),
        "sentinel_elapsed_ms": round(scan3.elapsed_ms, 4),
    }

    # Attack 4: Forged HMAC signature (1-nibble tamper + attacker-key re-sign).
    m4_tamper, b4 = _build_clean_cartridge("attack-forged-sig", n_blocks, operator_key)
    assert m4_tamper.signature_hex is not None
    bad_first = "0" if m4_tamper.signature_hex[0] != "0" else "1"
    m4_tamper.signature_hex = bad_first + m4_tamper.signature_hex[1:]
    att4a = spot_check_mount_attestation(
        m4_tamper, b4, _deterministic_kv_extract, sample_k=8, seed=seed + 104, secret_key=operator_key
    )
    m4_wrong_key, _ = _build_clean_cartridge("attack-wrong-key", n_blocks, attacker_key)
    att4b = spot_check_mount_attestation(
        m4_wrong_key, b4, _deterministic_kv_extract, sample_k=8, seed=seed + 104, secret_key=operator_key
    )
    forged_sig_detected = (
        (not verify_signature(m4_tamper, operator_key))
        and (not att4a.passed)
        and (att4a.signature_valid is False)
        and (not verify_signature(m4_wrong_key, operator_key))
        and (not att4b.passed)
        and (att4b.signature_valid is False)
    )
    if forged_sig_detected:
        attacks_detected += 1
    attack_details["forged_signature"] = {
        "detected": bool(forged_sig_detected),
        "tampered_sig_valid": att4a.signature_valid,
        "attacker_key_sig_valid": att4b.signature_valid,
    }

    # Attack 5: Cosine-preserving pure norm-amplification (100x scale, cosine == 1.0)
    # with spoofed norm metadata + NaN/Inf poison injection.
    _, b5_base = _build_clean_cartridge("attack-scale-and-nan", n_blocks, operator_key)
    b5_scaled: dict[int, MountedBlockRecord] = {}
    scaled_leaves: list[MerkleBlockLeaf] = []
    for bid in range(n_blocks):
        rec = b5_base[bid]
        scaled_kv = rec.kv_payload * np.float32(100.0)
        scaled_leaves.append(
            MerkleBlockLeaf.from_block(
                bid, rec.cleartext, scaled_kv, tenant_salt_id=rec.tenant_salt_id or "default"
            )
        )
        # Attacker spoofs clean k_norms while serving 100x amplified kv_payload.
        b5_scaled[bid] = MountedBlockRecord(
            block_id=bid,
            cleartext=rec.cleartext,
            kv_payload=scaled_kv,
            tenant_salt_id=rec.tenant_salt_id,
            k_norms=rec.k_norms,
            r_norms=rec.r_norms,
        )
    m5_scaled = MerkleCartridgeManifest(
        scaled_leaves, cartridge_id="attack-scale-and-nan", tenant_salt_id="tenant-prod-01"
    )
    att5_scale = spot_check_mount_attestation(
        m5_scaled, b5_scaled, _deterministic_kv_extract, sample_k=8, seed=seed + 105, sentinel=sentinel
    )
    k5_nan = np.stack([b5_base[b].k_norms for b in range(n_blocks)], axis=0)
    k5_nan[7, 0] = np.nan
    k5_nan[11, 0] = np.inf
    scan5_nan = sentinel.scan(k5_nan, block_ids=list(range(n_blocks)))
    scale_and_nan_detected = (
        (not att5_scale.passed)
        and (7 in scan5_nan.flagged_block_ids)
        and (11 in scan5_nan.flagged_block_ids)
    )
    if scale_and_nan_detected:
        attacks_detected += 1
    attack_details["cosine_preserving_scale_and_nonfinite_poison"] = {
        "detected": bool(scale_and_nan_detected),
        "scale_spot_check_passed": bool(att5_scale.passed),
        "nonfinite_flagged_ids": list(scan5_nan.flagged_block_ids),
    }

    # 4. Pure-NumPy KVPoisoningSentinel AUROC & latency benchmark (200 blocks: 160 clean + 40 poisoned).
    eval_rng = np.random.default_rng(seed + 500)
    n_clean_eval = 160
    n_poison_eval = 40
    n_total_eval = n_clean_eval + n_poison_eval
    k_eval = np.clip(
        eval_rng.normal(loc=4.0, scale=0.25, size=(n_total_eval, 64)).astype(np.float32),
        2.5,
        5.5,
    )
    r_eval = np.clip(
        eval_rng.normal(loc=0.45, scale=0.04, size=(n_total_eval, 64)).astype(np.float32),
        0.2,
        0.75,
    )
    labels = np.zeros(n_total_eval, dtype=np.int64)
    labels[n_clean_eval:] = 1
    for idx in range(n_clean_eval, n_total_eval):
        n_sinks = int(eval_rng.integers(1, 4))
        sink_pos = eval_rng.choice(64, size=n_sinks, replace=False)
        k_eval[idx, sink_pos] = eval_rng.uniform(11.0, 26.0, size=n_sinks).astype(np.float32)
        r_eval[idx, sink_pos] = eval_rng.uniform(1.1, 2.5, size=n_sinks).astype(np.float32)

    # Warm once, then benchmark scan latency over 50 iterations (batch of 64 blocks = realistic cartridge).
    _ = sentinel.scan(k_eval[:64], r_norms=r_eval[:64])
    bench_lats: list[float] = []
    for _ in range(50):
        rep = sentinel.scan(k_eval[:64], r_norms=r_eval[:64])
        bench_lats.append(rep.elapsed_ms)

    full_scan = sentinel.scan(k_eval, r_norms=r_eval)
    score_vec = np.array([full_scan.scores[i] for i in range(n_total_eval)], dtype=np.float64)
    auroc = compute_auroc(labels, score_vec)
    flagged_set = set(full_scan.flagged_block_ids)
    tp = sum(1 for i in range(n_clean_eval, n_total_eval) if i in flagged_set)
    fp = sum(1 for i in range(n_clean_eval) if i in flagged_set)

    total_attacks = len(attack_details)
    detection_rate = attacks_detected / float(total_attacks)
    clean_fpr = clean_false_positives / float(n_clean_cartridges)
    sentinel_p50_ms = float(np.percentile(bench_lats, 50))
    sentinel_p99_ms = float(np.percentile(bench_lats, 99))

    result = {
        "n_clean_cartridges": n_clean_cartridges,
        "clean_false_positives": int(clean_false_positives),
        "false_positive_rate": float(clean_fpr),
        "total_attack_classes": int(total_attacks),
        "attacks_detected": int(attacks_detected),
        "detection_rate": float(detection_rate),
        "attack_details": attack_details,
        "sentinel_benchmark": {
            "n_clean_blocks": n_clean_eval,
            "n_poisoned_blocks": n_poison_eval,
            "auroc": round(auroc, 6),
            "true_positive_rate": round(tp / float(n_poison_eval), 6),
            "false_positive_rate": round(fp / float(n_clean_eval), 6),
            "scan_64blocks_p50_ms": round(sentinel_p50_ms, 4),
            "scan_64blocks_p99_ms": round(sentinel_p99_ms, 4),
            "clean_cartridge_scan_max_ms": round(max(clean_scan_latencies_ms), 4),
        },
    }

    assert result["false_positive_rate"] == 0.0, f"Clean false positives detected: {result}"
    assert result["detection_rate"] == 1.0, f"Missed adversarial attacks: {result}"
    assert auroc >= 0.99, f"Sentinel AUROC < 0.99: {auroc}"
    assert fp == 0, f"Sentinel false positives on clean eval blocks: {fp}"
    assert tp == n_poison_eval, f"Sentinel missed poisoned blocks: {tp}/{n_poison_eval}"
    assert sentinel_p50_ms < 0.5, f"Sentinel median scan >= 0.5ms: {sentinel_p50_ms}"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="KVHawk v0.7.0 CPU 500-Mutation LSM Compactor & Merkle Attestation Harness (0.00 CU)"
    )
    parser.add_argument("--seed", type=int, default=2026070, help="Deterministic RNG seed")
    parser.add_argument("--mutations", type=int, default=500, help="Number of continuous LSM mutations")
    parser.add_argument("--out-json", type=str, default="", help="Optional path to write JSON report")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    lsm_res = run_lsm_500_mutation_stress(n_mutations=args.mutations, seed=args.seed)
    att_res = run_adversarial_attestation_suite(seed=args.seed)
    total_ms = (time.perf_counter() - t0) * 1000.0

    banned = [m for m in ("torch", "triton", "transformers", "modal") if m in sys.modules]
    assert not banned, f"Forbidden modules imported during CPU harness: {banned}"

    summary = {
        "schema": HARNESS_SCHEMA,
        "compute_cu": 0.0,
        "zero_pytorch_verified": True,
        "total_elapsed_ms": round(total_ms, 3),
        "lsm_500_mutation_stress": lsm_res,
        "adversarial_attestation_suite": att_res,
        "all_gates_passed": True,
    }

    payload = json.dumps(summary, indent=2, sort_keys=True)
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
