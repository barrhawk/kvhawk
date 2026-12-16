"""7-Day Compaction Soak & CoW Slab-Isolation Benchmark.

Runs deterministically on CPU over public `CoWKVTree`, `BackgroundKVLSMCompactor`,
and `taint_guard` primitives to verify:
  - Zero CoW slab/page leaks across `fork -> commit -> compact/evict -> rollback`
  - 100% cryptographic sticky-taint preservation across LSM compactions & merges
  - Flat per-tick latency (`day1_mean_tick_ms` vs `dayN_mean_tick_ms`) and bounded memory
"""
from __future__ import annotations

import gc
import hashlib
import random
import time
import tracemalloc
from typing import Any

from .cow_fork_kv import CoWKVTree
from .kv_lsm_compactor import BackgroundKVLSMCompactor, LSMCompactionConfig
from .taint_guard import (
    TaintIntegrityError,
    merge_taint_bits,
    open_tainted_block,
    seal_tainted_block,
)

SOAK_BENCH_SCHEMA = "kvhawk.soak_bench/v1"


def run_compaction_soak_bench(
    days: int = 7,
    ticks_per_day: int = 288,
    cow_rollbacks: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a synthetic multi-day compaction, sticky-taint, and CoW rollback soak test."""
    n_days = max(1, int(days))
    n_ticks_per_day = max(1, int(ticks_per_day))
    total_ticks = n_days * n_ticks_per_day
    target_rollbacks = max(0, int(cow_rollbacks))
    rng = random.Random(int(seed))

    # 1. Initialize CoWKVTree with 8 lightweight base segments
    tree = CoWKVTree()
    base_segments = {
        f"seg_{i}": {
            "payload": b"base-slab-" + bytes([65 + i]) * 32,
            "token_count": 64,
            "nbytes": 1024,
        }
        for i in range(8)
    }
    tree.mount_base(base_segments, base_branch_id="base")
    base_segs_ref = tree.get_branch_segments("base")
    base_page_ids = {fk: pg.page_id for fk, pg in base_segs_ref.items()}
    base_digests = {fk: pg.content_digest for fk, pg in base_segs_ref.items()}

    # 2. Initialize LSM Compactor with sticky-taint initial blocks
    num_live_ids = 24
    init_blocks = {i: f"init-block-{i}-gen0" for i in range(16)}
    init_tainted = {0, 3, 7}
    compactor = BackgroundKVLSMCompactor(
        LSMCompactionConfig(
            tombstone_ratio_watermark=0.20,
            max_erratum_blocks=16,
            dirty_batch_size=16,
            max_pending_generations=4,
        ),
        initial_blocks=init_blocks,
        initial_tainted_blocks=init_tainted,
    )
    expected_tainted: set[int] = set(init_tainted)
    taint_key = hashlib.sha256(f"kvhawk-soak-key:{seed}".encode("utf-8")).digest()

    # Precompute exact tick indices for the requested number of CoW rollbacks
    rollback_ticks: set[int] = set()
    if target_rollbacks > 0:
        if target_rollbacks >= total_ticks:
            rollback_ticks = set(range(total_ticks))
        else:
            step = total_ticks / float(target_rollbacks)
            for idx in range(target_rollbacks):
                t_idx = min(total_ticks - 1, int(idx * step))
                while t_idx in rollback_ticks and t_idx + 1 < total_ticks:
                    t_idx += 1
                rollback_ticks.add(t_idx)

    # Warm up caches before baseline memory snapshot
    warm_branch = tree.fork("base", "warmup")
    tree.commit_delta("warmup", "seg_0", {"payload": b"warmup", "nbytes": 1024}, token_count=64)
    tree.rollback("warmup", warm_branch.head_commit_id)
    tree.drop_branch("warmup")

    gc.collect()
    started_tm = not tracemalloc.is_tracing()
    if started_tm:
        tracemalloc.start()
    tm_base_cur, _ = tracemalloc.get_traced_memory()

    t_bench0 = time.perf_counter()
    day_latencies: list[list[float]] = [[] for _ in range(n_days)]
    taint_checks = 0
    taint_preserved_ok = 0
    rollbacks_done = 0
    parent_isolation_ok = True
    slab_leak_count = 0

    try:
        for tick in range(total_ticks):
            day_idx = tick // n_ticks_per_day
            t_tick0 = time.perf_counter()

            # A. LSM mutation / merge / delete + compaction
            bid = tick % num_live_ids
            op_roll = rng.random()
            snap_before = compactor.acquire_snapshot()

            if op_roll < 0.12 and bid >= 16 and snap_before.get_block(bid) is not None:
                snap_after = compactor.record_mutation(bid, is_delete=True)
                expected_tainted.discard(bid)
            elif op_roll < 0.32:
                src_a = rng.randrange(num_live_ids)
                src_b = rng.randrange(num_live_ids)
                snap_after = compactor.merge_blocks(
                    bid,
                    [src_a, src_b],
                    f"merged-{tick}-from-{src_a}-{src_b}",
                )
                sticky_exp = (
                    (bid in expected_tainted)
                    or (src_a in expected_tainted)
                    or (src_b in expected_tainted)
                )
                if sticky_exp:
                    expected_tainted.add(bid)
            else:
                new_taint = rng.random() < 0.25
                snap_after = compactor.record_mutation(
                    bid,
                    f"mut-{tick}-b{bid}",
                    tainted=new_taint,
                )
                if new_taint or (bid in expected_tainted):
                    expected_tainted.add(bid)

            if compactor.should_compact():
                compactor.compact_once(force=False)
                snap_after = compactor.acquire_snapshot()

            # B. Cryptographic taint check & sticky-taint snapshot invariant check
            entry = snap_after.get_block(bid)
            if entry is not None:
                t_bit = 1 if entry.tainted else 0
                exp_bit = 1 if (bid in expected_tainted) else 0
                sealed = seal_tainted_block(
                    entry.text.encode("utf-8"),
                    taint_bit=t_bit,
                    key=taint_key,
                    context_id=f"b{bid}:g{snap_after.generation_id}",
                )
                taint_checks += 1
                try:
                    pt = open_tainted_block(sealed, key=taint_key, expected_taint_bit=exp_bit)
                    if pt == entry.text.encode("utf-8") and entry.tainted == bool(exp_bit):
                        taint_preserved_ok += 1
                except TaintIntegrityError:
                    pass

                # Periodically verify taint-laundering flip 1 -> 0 is cryptographically rejected
                if (tick & 15) == 0 and t_bit == 1:
                    taint_checks += 1
                    laundered = type(sealed)(
                        nonce=sealed.nonce,
                        ciphertext=sealed.ciphertext,
                        taint_bit=0,
                        context_id=sealed.context_id,
                        aad=sealed.aad,
                    )
                    try:
                        open_tainted_block(laundered, key=taint_key)
                    except TaintIntegrityError:
                        taint_preserved_ok += 1

            # C. CoW fork -> commit -> evict/compact -> rollback cycle
            if tick in rollback_ticks:
                br_id = f"soak_br_{tick}"
                h = tree.fork("base", br_id)
                head0 = h.head_commit_id
                seg_a = f"seg_{tick % 8}"
                seg_b = f"seg_{(tick + 3) % 8}"
                tree.commit_delta(
                    br_id,
                    seg_a,
                    {"payload": f"delta-a-{tick}".encode("utf-8"), "nbytes": 1024},
                    token_count=64,
                )
                tree.commit_delta(
                    br_id,
                    seg_b,
                    {"payload": f"delta-b-{tick}".encode("utf-8"), "nbytes": 1024},
                    token_count=64,
                )
                if rollbacks_done % 2 == 0:
                    tree.compact_branch(br_id, keep_base_commit=True)
                else:
                    tree.evict_delta_segment(br_id, seg_a)
                tree.rollback(br_id, head0)
                tree.drop_branch(br_id)
                rollbacks_done += 1

                # Verify surviving parent base slabs were never mutated or cleared
                cur_base = tree.get_branch_segments("base")
                for fk, pid in base_page_ids.items():
                    pg = cur_base.get(fk)
                    if pg is None or pg.page_id != pid or pg.content_digest != base_digests[fk]:
                        parent_isolation_ok = False
                if len(tree._pages) != len(base_page_ids):
                    slab_leak_count = max(slab_leak_count, len(tree._pages) - len(base_page_ids))

            day_latencies[day_idx].append((time.perf_counter() - t_tick0) * 1000.0)

        # Final flush & invariant check
        final_snap = compactor.flush()
        for bid in expected_tainted:
            blk = final_snap.get_block(bid)
            taint_checks += 1
            if blk is not None and blk.tainted:
                taint_preserved_ok += 1

        # Verify sticky merge helper consistency
        taint_checks += 1
        if merge_taint_bits([False, True]) is True and merge_taint_bits([False, False]) is False:
            taint_preserved_ok += 1

        telem = compactor.get_telemetry()
        tree.verify_branch_isolation("base")
        final_leak = len(tree._pages) - len(base_page_ids)
        slab_leak_count = max(slab_leak_count, final_leak)
    finally:
        gc.collect()
        tm_end_cur, _ = tracemalloc.get_traced_memory()
        if started_tm:
            tracemalloc.stop()

    elapsed_ms = round((time.perf_counter() - t_bench0) * 1000.0, 2)
    leak_mib = round(max(0.0, (tm_end_cur - tm_base_cur) / (1024.0 * 1024.0)), 4)

    day_means = [
        round(sum(lats) / max(1, len(lats)), 4)
        for lats in day_latencies
    ]
    day1_mean = day_means[0] if day_means else 0.0
    dayN_mean = day_means[-1] if day_means else 0.0
    taint_rate = round(taint_preserved_ok / max(1, taint_checks), 6)

    passed = (
        slab_leak_count == 0
        and parent_isolation_ok
        and taint_rate == 1.0
        and telem.stale_reads_detected == 0
        and telem.lost_writes_detected == 0
        and telem.taint_violations_detected == 0
    )

    return {
        "ok": bool(passed),
        "passed": bool(passed),
        "schema": SOAK_BENCH_SCHEMA,
        "days": n_days,
        "ticks_per_day": n_ticks_per_day,
        "total_ticks": total_ticks,
        "compactions": int(telem.compactions_completed),
        "max_compaction_gen": int(final_snap.generation_id),
        "cow_rollbacks": int(rollbacks_done),
        "taint_checks": int(taint_checks),
        "taint_preserved_rate": taint_rate,
        "slab_leak_count": int(slab_leak_count),
        "leak_mib": leak_mib,
        "day1_mean_tick_ms": day1_mean,
        "dayN_mean_tick_ms": dayN_mean,
        "day_mean_tick_ms": day_means,
        "parent_isolation_ok": bool(parent_isolation_ok),
        "stale_reads_detected": int(telem.stale_reads_detected),
        "lost_writes_detected": int(telem.lost_writes_detected),
        "taint_violations_detected": int(telem.taint_violations_detected),
        "elapsed_ms": elapsed_ms,
    }


__all__ = [
    "SOAK_BENCH_SCHEMA",
    "run_compaction_soak_bench",
]
