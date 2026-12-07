"""CPU unit tests for KVHawk v1.2.0 SystemX-KVDisk (KVH-259).

Verifies:
    1. Strict `ZERO_TORCH_OK` import purity (`torch` and `triton` never loaded).
    2. CoW `fork()` zero-duplication invariant (`base_bytes_copied == 0`, 0 branch leak).
    3. Cryptographically auditable `DecisionReceipt` HMAC verification & tamper detection.
    4. Calibrated abstention thresholds (explicit abstain, low prob, low margin, high entropy).
    5. `StaticNPUTreeKVBuffer` + `StaticNPUDecisionBatchDescriptor` pointer invariance & static shape.
    6. Pre-RoPE `.kvimage` mounting guard and `evaluate_decision_receipts` metrics.
"""
from __future__ import annotations

import dataclasses
import sys

import numpy as np
import pytest

from kvhawk.cache_reforge import (
    StaticNPUConfig,
    StaticNPUTreeKVBuffer,
    ThreeBitKVLayerSlab,
)
from kvhawk.systemx_kvdisk import (
    ABSTAIN_ACTION_ID,
    EDGE_3B_3BIT_BYTES_PER_TOKEN,
    EDGE_3B_BF16_BYTES_PER_TOKEN,
    SYSTEMX_KVDISK_SCHEMA,
    ActionCandidate,
    DecisionReceipt,
    SystemXConfig,
    SystemXDecisionEngine,
    calibrated_softmax_and_entropy,
    evaluate_decision_receipts,
    log_softmax_1d,
)


def _make_candidates(n_actions: int = 8, include_abstain: bool = True) -> list[ActionCandidate]:
    cands = [
        ActionCandidate(
            action_id=f"kvskill.action_{i}",
            label=f"Action {i}",
            token_ids=(100 + i,),
            is_abstain=False,
            cartridge_uri=f".kvskill/action_{i}.kvskill",
        )
        for i in range(n_actions)
    ]
    if include_abstain:
        cands.append(
            ActionCandidate(
                action_id=ABSTAIN_ACTION_ID,
                label="Abstain and escalate to cloud",
                token_ids=(100 + n_actions,),
                is_abstain=True,
                cartridge_uri="",
            )
        )
    return cands


def _make_base_segments(num_segments: int = 8, tokens_per_seg: int = 512) -> dict[str, dict]:
    return {
        f"seg_{i:02d}": {
            "payload": np.zeros((tokens_per_seg, 16), dtype=np.uint8),
            "token_count": tokens_per_seg,
            "nbytes": tokens_per_seg * EDGE_3B_3BIT_BYTES_PER_TOKEN,
            "bf16_equiv_nbytes": tokens_per_seg * EDGE_3B_BF16_BYTES_PER_TOKEN,
        }
        for i in range(num_segments)
    }


def test_zero_torch_import_purity() -> None:
    """SystemX-KVDisk must NEVER import torch or triton at module load."""
    assert "torch" not in sys.modules, "ZERO_TORCH_OK violated: torch was imported"
    assert "triton" not in sys.modules, "ZERO_TORCH_OK violated: triton was imported"


def test_cow_zero_duplication_and_no_branch_leak() -> None:
    """Forking K=9 action branches copies 0 base KV bytes and leaks 0 branches/pages."""
    engine = SystemXDecisionEngine(config=SystemXConfig(static_npu_max_branches=16))
    engine.mount_kvimage(_make_base_segments(num_segments=8, tokens_per_seg=512))
    cands = _make_candidates(n_actions=8, include_abstain=True)
    engine.register_actions(cands)

    acct_before = engine.cow_tree.active_memory_accounting()
    assert acct_before["num_total_branches"] == 1
    assert acct_before["num_delta_pages"] == 0

    def _scorer(handles, desc):
        assert len(handles) == 9
        assert desc.valid_branch_count == 9
        # Verify CoW tree currently has 1 base + 9 forked branches with 0 delta pages
        peak = engine.cow_tree.active_memory_accounting()
        assert peak["num_total_branches"] == 10
        assert peak["num_delta_pages"] == 0
        assert peak["branch_private_delta_bytes"] == 0
        assert peak["shared_base_bytes"] == acct_before["shared_base_bytes"]
        scores = np.full((9,), -6.0, dtype=np.float64)
        scores[3] = -0.2
        return scores

    receipt = engine.score_actions("audit auth token rotation", _scorer)

    assert receipt.schema == SYSTEMX_KVDISK_SCHEMA
    assert receipt.base_bytes_copied == 0
    assert receipt.branch_private_delta_bytes == 0
    assert receipt.selected_action_id == "kvskill.action_3"
    assert receipt.abstained is False
    assert receipt.num_candidates == 9
    # 10 total branches * 4.57x 3-bit compression => ~45.7x vs BF16 full dup
    assert receipt.vram_compression_ratio > 40.0
    assert all(bs.bytes_copied == 0 for bs in receipt.branch_scores)

    # After scoring, all ephemeral branches must be reclaimed cleanly
    acct_after = engine.cow_tree.active_memory_accounting()
    assert acct_after["num_total_branches"] == 1
    assert acct_after["num_delta_pages"] == 0
    assert acct_after["shared_base_bytes"] == acct_before["shared_base_bytes"]


def test_decision_receipt_cryptographic_verification_and_tamper_detection() -> None:
    """DecisionReceipt HMAC verifies cleanly and rejects any field tampering."""
    engine = SystemXDecisionEngine(receipt_secret=b"kvhawk-systemx-test-secret-32byt")
    engine.mount_kvimage(_make_base_segments(num_segments=4, tokens_per_seg=256))
    engine.register_actions(_make_candidates(n_actions=4, include_abstain=True))

    logits = np.full((256,), -8.0, dtype=np.float64)
    logits[102] = 2.5  # kvskill.action_2
    receipt = engine.score_from_logits("run database migration", logits)

    assert receipt.selected_action_id == "kvskill.action_2"
    assert receipt.abstained is False
    assert engine.verify_receipt(receipt) is True

    # Tamper selected_action_id -> must fail verification
    tampered_action = dataclasses.replace(receipt, selected_action_id="kvskill.action_0")
    assert engine.verify_receipt(tampered_action) is False

    # Tamper abstained flag -> must fail verification
    tampered_abstain = dataclasses.replace(receipt, abstained=True)
    assert engine.verify_receipt(tampered_abstain) is False

    # Tamper base_bytes_copied -> must fail verification
    tampered_bytes = dataclasses.replace(receipt, base_bytes_copied=1024)
    assert engine.verify_receipt(tampered_bytes) is False

    # JSON serialization round-trip structure check
    d = receipt.to_dict()
    assert d["schema"] == SYSTEMX_KVDISK_SCHEMA
    assert d["receipt_mac_hex"] == receipt.receipt_mac_hex
    assert len(d["branch_scores"]) == 5


def test_calibrated_abstention_thresholds() -> None:
    """Verify explicit abstain, low confidence, low margin, and high entropy triggers."""
    cfg = SystemXConfig(
        temperature=1.0,
        min_confidence_prob=0.50,
        min_margin_nats=0.50,
        max_normalized_entropy=0.75,
    )
    engine = SystemXDecisionEngine(config=cfg)
    engine.mount_kvimage(_make_base_segments(num_segments=2, tokens_per_seg=256))
    engine.register_actions(_make_candidates(n_actions=4, include_abstain=True))

    # Case 1: Clear in-domain winner -> fires action, no abstain
    logits_clear = np.full((256,), -5.0, dtype=np.float64)
    logits_clear[101] = 2.0  # action_1
    r_clear = engine.score_from_logits("in-domain query", logits_clear)
    assert r_clear.abstained is False
    assert r_clear.selected_action_id == "kvskill.action_1"
    assert r_clear.selected_prob > 0.95
    assert r_clear.confidence_margin_nats > 6.0

    # Case 2: Explicit ABSTAIN_ESCALATE wins -> abstains
    logits_exp_abs = np.full((256,), -4.0, dtype=np.float64)
    logits_exp_abs[104] = 3.0  # ABSTAIN_ESCALATE token_id = 100 + 4
    r_exp = engine.score_from_logits("out of domain weather query", logits_exp_abs)
    assert r_exp.abstained is True
    assert r_exp.selected_action_id == ABSTAIN_ACTION_ID
    assert "explicit_abstain_highest_score" in r_exp.abstention_reasons

    # Case 3: Ambiguous tie between top-2 actions (low margin) -> abstains
    logits_tie = np.full((256,), -6.0, dtype=np.float64)
    logits_tie[100] = 1.0
    logits_tie[101] = 0.85  # margin = 0.15 < 0.50
    r_tie = engine.score_from_logits("ambiguous query", logits_tie)
    assert r_tie.abstained is True
    assert r_tie.selected_action_id == ABSTAIN_ACTION_ID
    assert any(reason.startswith("low_margin_nats:") for reason in r_tie.abstention_reasons)

    # Case 4: Uniform flat distribution (high entropy) -> abstains
    logits_flat = np.zeros((256,), dtype=np.float64)
    r_flat = engine.score_from_logits("completely OOD gibberish", logits_flat)
    assert r_flat.abstained is True
    assert r_flat.normalized_entropy > 0.99
    assert any(reason.startswith("high_entropy:") for reason in r_flat.abstention_reasons)


def test_static_npu_tree_kv_integration_and_pointer_invariance() -> None:
    """StaticNPUTreeKVBuffer + StaticNPUDecisionBatchDescriptor keep strict pointer invariance."""
    npu_cfg = StaticNPUConfig(
        num_layers=2,
        max_pages=16,
        page_size=64,
        num_kv_heads=2,
        head_dim=64,
        group_size=64,
        max_repair_pages=8,
    )
    npu_buf = StaticNPUTreeKVBuffer(npu_cfg)
    engine = SystemXDecisionEngine(
        config=SystemXConfig(static_npu_max_branches=16, static_npu_max_action_tokens=4),
        static_npu_buffer=npu_buf,
    )
    engine.mount_kvimage(_make_base_segments(num_segments=4, tokens_per_seg=64))
    engine.register_actions(_make_candidates(n_actions=8, include_abstain=True))

    desc = engine.static_batch_descriptor
    init_desc_ptrs = desc.buffer_data_pointers()
    init_buf_ptrs = npu_buf.buffer_data_pointers()

    # Run 20 consecutive decisions and verify zero pointer drift and zero refcount leak
    rng = np.random.default_rng(42)
    for step in range(20):
        logits = rng.normal(loc=-4.0, scale=0.5, size=(256,))
        logits[100 + (step % 8)] = 3.5
        rec = engine.score_from_logits(f"query_{step}", logits)
        assert rec.static_npu_batch_size == 16
        assert rec.static_npu_pointer_invariance_ok is True
        assert desc.valid_branch_count == 9
        assert int(np.sum(desc.branch_valid_mask)) == 9
        assert np.all(desc.branch_valid_mask[:9] == 1)
        assert np.all(desc.branch_valid_mask[9:] == 0)
        assert desc.branch_leaf_pages.shape == (16,)
        assert desc.candidate_token_ids.shape == (16, 4)

    assert desc.buffer_data_pointers() == init_desc_ptrs
    assert npu_buf.buffer_data_pointers() == init_buf_ptrs
    # Refcounts on base NPU pages must return to 1 (no refcount leak across 20 runs)
    for pid in range(4):
        assert int(npu_buf.ref_count[pid]) == 1


def test_mount_threebit_slabs_prerope_guard() -> None:
    """mount_threebit_slabs requires pre_rope=True and mounts packed 3-bit slabs cleanly."""
    rng = np.random.default_rng(7)
    k = rng.standard_normal((2, 128, 64)).astype(np.float32)
    v = rng.standard_normal((2, 128, 64)).astype(np.float32)

    bad_slab = ThreeBitKVLayerSlab.from_fp32(0, k, v, group_size=64, pre_rope=False)
    engine_bad = SystemXDecisionEngine()
    with pytest.raises(ValueError, match="Pre-RoPE"):
        engine_bad.mount_threebit_slabs([bad_slab])

    good_slabs = [
        ThreeBitKVLayerSlab.from_fp32(i, k, v, group_size=64, pre_rope=True)
        for i in range(4)
    ]
    engine_ok = SystemXDecisionEngine()
    handle = engine_ok.mount_threebit_slabs(good_slabs)
    assert len(handle.file_keys) == 4
    assert len(engine_ok.base_kvimage_digest) == 64


def test_evaluate_decision_receipts_and_cloud_savings() -> None:
    """Verify routing accuracy, abstention precision/recall/F1, and cloud token savings."""
    engine = SystemXDecisionEngine(
        config=SystemXConfig(min_confidence_prob=0.5, min_margin_nats=0.5, max_normalized_entropy=0.75)
    )
    engine.mount_kvimage(_make_base_segments(num_segments=2, tokens_per_seg=128))
    engine.register_actions(_make_candidates(n_actions=8, include_abstain=True))

    receipts: list[DecisionReceipt] = []
    expected: list[str] = []

    # 24 in-domain queries (all correct)
    for i in range(24):
        target_idx = i % 8
        logits = np.full((256,), -5.0, dtype=np.float64)
        logits[100 + target_idx] = 2.5
        receipts.append(engine.score_from_logits(f"in_domain_{i}", logits))
        expected.append(f"kvskill.action_{target_idx}")

    # 8 OOD queries (all abstain)
    for i in range(8):
        logits = np.full((256,), -4.0, dtype=np.float64)
        logits[108] = 2.5  # explicit abstain
        receipts.append(engine.score_from_logits(f"ood_{i}", logits))
        expected.append(ABSTAIN_ACTION_ID)

    metrics = evaluate_decision_receipts(
        receipts, expected, avg_full_context_tokens=4096, avg_json_output_tokens=48
    )
    assert metrics["total_queries"] == 32
    assert metrics["in_domain_routing_accuracy"] == 1.0
    assert metrics["abstention_precision"] == 1.0
    assert metrics["abstention_recall"] == 1.0
    assert metrics["abstention_f1"] == 1.0
    assert metrics["zero_copy_all_ok"] is True
    # 24 of 32 handled locally -> 75.0% cloud escalation token savings
    assert metrics["cloud_escalation_token_savings_pct"] == 75.0


def test_numerical_helpers_stability() -> None:
    """log_softmax_1d and calibrated_softmax_and_entropy handle large logits cleanly."""
    big = np.array([1000.0, 999.0, 990.0], dtype=np.float64)
    lp = log_softmax_1d(big)
    assert np.isfinite(lp).all()
    assert abs(float(np.sum(np.exp(lp))) - 1.0) < 1e-12

    probs_t1, h1, nh1 = calibrated_softmax_and_entropy(big, temperature=1.0)
    probs_t2, h2, nh2 = calibrated_softmax_and_entropy(big, temperature=2.0)
    assert abs(float(np.sum(probs_t1)) - 1.0) < 1e-12
    assert h2 > h1
    assert 0.0 <= nh1 <= nh2 <= 1.0
