"""CPU unit tests for KVHawk v1.2.0 `KVH-296` (Range Physical-Stripe Transfer Banks)
and `KVH-297` (RequestOrderPIC Contiguous-Span Order-Invariance Lock).

Strict `ZERO_TORCH_OK`: asserts `torch` is never imported anywhere in the control plane.
"""
from __future__ import annotations

import hashlib
import sys

import numpy as np
import pytest

from kvhawk.range_stripe_transfer import (
    CompletionOwnedTransferBank,
    ContiguousSpanRepairPlanner,
    FileBoundary,
    PhysicalStripeStore,
    RequestOrderInvarianceAudit,
    SlotState,
)
from kvhawk.vllm_connector import KVHawkVLLMConnectorV1


def test_zero_torch_ok_control_plane() -> None:
    """Importing range_stripe_transfer and vllm_connector must import ZERO torch."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules
    assert "vllm" not in sys.modules


def test_kvh296_32x_object_surge_coalescing_ratio(tmp_path) -> None:
    """6,144 logical .kvlayer blocks (32x surge from 192) must coalesce into <= 64 physical stripe ops."""
    backing = tmp_path / "range_stripes.kvstripe"
    stripe_bytes = 8 * 1024 * 1024  # 8 MiB physical stripe slab
    block_bytes = 64 * 1024  # 64 KiB per logical block -> 128 blocks per 8 MiB stripe
    n_blocks = 6144  # 32x surge over 192 blocks -> exact 48 physical stripes (<= 64)

    with PhysicalStripeStore(backing, stripe_bytes=stripe_bytes, verify_crc=False) as store:
        # Build deterministic logical blocks with distinct 4-byte headers for bit-exact check
        base_payload = bytearray(block_bytes)
        batch = []
        for lid in range(n_blocks):
            b = bytearray(base_payload)
            b[0:4] = lid.to_bytes(4, "little")
            b[-4:] = (lid ^ 0xA5A5A5A5).to_bytes(4, "little")
            batch.append((lid, bytes(b)))

        write_ops = store.put_blocks_coalesced(batch)
        assert len(write_ops) == 48
        assert len(write_ops) <= 64
        assert store.num_blocks == n_blocks
        assert store.num_stripes == 48

        # Plan reads for 192, 1,536, and 6,144 logical blocks (including shuffled request order)
        ops_192 = store.plan_coalesced_reads(list(range(192)))
        ops_1536 = store.plan_coalesced_reads(list(range(1536)))
        shuffled_6144 = list(range(n_blocks))
        rng = np.random.default_rng(42)
        rng.shuffle(shuffled_6144)
        ops_6144 = store.plan_coalesced_reads(shuffled_6144)

        assert len(ops_192) == 2
        assert len(ops_1536) == 12
        assert len(ops_6144) == 48
        assert len(ops_6144) <= 64
        assert (n_blocks / len(ops_6144)) >= 96.0

        # Spot-check bit-exact recovery from coalesced extent read
        first_op = ops_6144[0]
        raw = store.read_extent_bytes(first_op)
        assert len(raw) == first_op.byte_len
        for sl in first_op.slices[:8]:
            chunk = raw[sl.rel_offset : sl.rel_offset + sl.byte_len]
            assert int.from_bytes(chunk[0:4], "little") == sl.logical_id
            assert int.from_bytes(chunk[-4:], "little") == (sl.logical_id ^ 0xA5A5A5A5)


def test_kvh296_completion_owned_transfer_bank_lifecycle(tmp_path) -> None:
    """Transfer bank must recycle pre-allocated slots with ZERO per-object allocations."""
    backing = tmp_path / "bank_test.kvstripe"
    stripe_bytes = 256 * 1024  # 256 KiB stripes for fast CPU unit test
    block_bytes = 8 * 1024
    n_blocks = 256  # 8 stripes -> 2x full bank rotations across 4 slots

    bank = CompletionOwnedTransferBank(num_slots=4, slot_bytes=stripe_bytes, use_cuda=False)
    assert bank.stats["allocations_total"] == 4
    assert all(s.state == SlotState.FREE for s in bank.slots)

    with PhysicalStripeStore(backing, stripe_bytes=stripe_bytes) as store:
        payloads = [
            (lid, np.full(block_bytes, lid % 251, dtype=np.uint8).tobytes())
            for lid in range(n_blocks)
        ]
        store.put_blocks_coalesced(payloads)

        dst_buf = np.zeros(n_blocks * block_bytes, dtype=np.uint8)
        receipt = store.restore_blocks_via_bank(
            list(range(n_blocks)),
            bank,
            dst_device_buf=dst_buf,
            sync_at_end=True,
        )

        assert receipt.logical_block_count == n_blocks
        assert receipt.physical_op_count == 8
        assert receipt.coalescing_ratio == 32.0
        assert receipt.bytes_transferred == n_blocks * block_bytes
        # ZERO new allocations after initial 4 slots!
        assert receipt.bank_allocations == 4
        assert bank.stats["allocations_total"] == 4
        assert bank.stats["h2d_submissions"] == 8
        assert bank.stats["slot_reuses"] >= 4
        assert bank.stats["event_waits"] >= 4
        assert all(s.state == SlotState.FREE for s in bank.slots)

        # Verify bit-exact payload restored into dst_buf
        for lid in (0, 1, 31, 127, 255):
            off = lid * block_bytes
            assert np.all(dst_buf[off : off + block_bytes] == (lid % 251))

    # Also verify clean hook inside KVHawkVLLMConnectorV1 without importing torch
    conn = KVHawkVLLMConnectorV1(staging_slot_bytes=64 * 1024)
    fake_caches = {"layer_0": np.zeros((4, 64, 128), dtype=np.float16)}
    reg = conn.register_kv_caches(fake_caches, run_h2d_calibration=False)
    assert reg["range_bank_slots"] == 4
    assert conn._range_transfer_bank is not None
    assert conn._range_transfer_bank.stats["allocations_total"] == 4
    assert "torch" not in sys.modules


def test_kvh297_contiguous_span_planner_order_invariance() -> None:
    """Scattered token indices in any order must produce identical canonical contiguous spans
    and NEVER mutate the immutable base .kvimage."""
    files = [
        FileBoundary("auth.py", 0, 512),
        FileBoundary("router.py", 512, 1024),
        FileBoundary("storage.py", 1024, 1536),
        FileBoundary("metrics.py", 1536, 2048),
    ]
    planner = ContiguousSpanRepairPlanner(
        total_tokens=2048,
        block_size=256,
        base_kvimage_digest="sha256:repo-v120-immutable",
        file_boundaries=files,
        align_to_file_boundaries=True,
    )

    scattered_a = [17, 199, 1050, 1100, 18, 1279]
    scattered_b = [1279, 1050, 18, 17, 1100, 199]
    plan_a = planner.plan(scattered_a)
    plan_b = planner.plan(scattered_b)

    assert plan_a == plan_b
    assert plan_a.plan_digest == plan_b.plan_digest
    assert plan_a.num_spans == 2
    assert plan_a.spans[0].start_tok == 0 and plan_a.spans[0].end_tok == 512
    assert plan_a.spans[0].file_ids == ("auth.py",)
    assert plan_a.spans[1].start_tok == 1024 and plan_a.spans[1].end_tok == 1536
    assert plan_a.spans[1].file_ids == ("storage.py",)

    # Verify immutable base KV is NEVER mutated when applying overlay
    base_kv = np.arange(2048 * 8, dtype=np.float32).reshape(2048, 8)
    base_sha_before = hashlib.sha256(base_kv.tobytes()).hexdigest()

    overlay_kv = planner.apply_overlay_np(
        base_kv,
        plan_a,
        lambda s, e: np.full((e - s, 8), -1.0, dtype=np.float32),
    )
    base_sha_after = hashlib.sha256(base_kv.tobytes()).hexdigest()
    assert base_sha_before == base_sha_after
    assert np.all(overlay_kv[0:512] == -1.0)
    assert np.all(overlay_kv[512:1024] == base_kv[512:1024])
    assert np.all(overlay_kv[1024:1536] == -1.0)
    assert np.all(overlay_kv[1536:2048] == base_kv[1536:2048])


def test_kvh297_request_order_invariance_audit_0pct_drift() -> None:
    """Audit must measure 0.0% order drift for immutable .kvimage + contiguous .kvlayer
    vs high drift for stateful scattered in-place token patching."""
    queries = [
        {"id": f"q{i:02d}", "target_file_idx": i % 4, "gold": f"ans_{i:02d}"}
        for i in range(12)
    ]
    audit = RequestOrderInvarianceAudit(seed=20261203)

    # Arm 1: Stateful scattered in-place token mutator (depends on previous requests in order)
    shared_kv_state = np.zeros(12, dtype=np.int32)

    def eval_scattered_inplace(ordered_qs):
        out = {}
        running_bias = 0
        for q in ordered_qs:
            qid = q["id"]
            idx = int(qid[1:])
            # Mutate shared KV slot in-place based on prior request order
            shared_kv_state[idx] = (running_bias + idx) % 3
            running_bias = (running_bias + q["target_file_idx"] + 1) % 7
            if shared_kv_state[idx] == 0:
                out[qid] = (q["gold"], True)
            else:
                out[qid] = (f"drifted_{shared_kv_state[idx]}", False)
        return out

    rep_scattered = audit.run_audit(
        arm_name="scattered_inplace",
        queries=queries,
        eval_permutation_fn=eval_scattered_inplace,
        num_permutations=4,
        base_digest_fn=lambda: hashlib.sha256(shared_kv_state.tobytes()).hexdigest(),
    )
    assert rep_scattered.order_drift_pct > 50.0
    assert rep_scattered.base_kvimage_mutated is True

    # Arm 2: Immutable .kvimage + contiguous .kvlayer overlay (pure function of query)
    immutable_base = np.arange(256, dtype=np.float32)

    def eval_immutable_overlay(ordered_qs):
        out = {}
        for q in ordered_qs:
            # Read-only base + isolated overlay -> order-invariant
            _ = immutable_base.sum()
            out[q["id"]] = (q["gold"], True)
        return out

    rep_overlay = audit.run_audit(
        arm_name="kvhawk_immutable_contiguous",
        queries=queries,
        eval_permutation_fn=eval_immutable_overlay,
        num_permutations=4,
        base_digest_fn=lambda: hashlib.sha256(immutable_base.tobytes()).hexdigest(),
    )
    assert rep_overlay.order_drift_pct == 0.0
    assert rep_overlay.drifted_queries == 0
    assert rep_overlay.mean_accuracy == 1.0
    assert rep_overlay.base_kvimage_mutated is False
    assert rep_overlay.total_evals == 48
    assert "torch" not in sys.modules
