"""Zero-PyTorch CPU test suite for KVHawk v0.7.0 Tracks #3 & #5:
- `src/kvhawk/kv_lsm_compactor.py` (Background Zero-Stall `.kvlayer` LSM Compactor)
- `src/kvhawk/kv_attestation.py` (Cryptographic `.kvimage` Merkle Attestation & KV-Poisoning Sentinel)
- `benchmarks/v070/eval_lsm_and_attestation_cpu.py` (500-Mutation Stress & Adversarial Suite)
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from kvhawk.kv_attestation import (
    KV_ATTESTATION_SCHEMA,
    KVPoisoningSentinel,
    MerkleBlockLeaf,
    MerkleCartridgeManifest,
    MerkleProofStep,
    MountedBlockRecord,
    PoisoningSentinelConfig,
    compute_auroc,
    sign_manifest,
    spot_check_mount_attestation,
    verify_merkle_proof,
    verify_signature,
)
from kvhawk.kv_lsm_compactor import (
    KV_LSM_COMPACTOR_SCHEMA,
    BackgroundKVLSMCompactor,
    BlockEntry,
    LSMCompactionConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_SCRIPT = REPO_ROOT / "benchmarks" / "v070" / "eval_lsm_and_attestation_cpu.py"


def _synth_kv_extractor(cleartext: str) -> np.ndarray:
    import hashlib

    digest = hashlib.sha256(cleartext.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big") & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((32, 16), dtype=np.float32)
    norms = np.linalg.norm(raw, axis=-1, keepdims=True) + np.float32(1e-6)
    scales = np.clip(rng.normal(4.0, 0.25, size=(32, 1)).astype(np.float32), 2.5, 5.5)
    return (raw / norms) * scales


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch import purity
# ---------------------------------------------------------------------------


def test_zero_pytorch_import_purity() -> None:
    """Importing kv_lsm_compactor, kv_attestation, and top-level kvhawk must never import torch/triton/transformers."""
    code = (
        "import sys\n"
        "import kvhawk\n"
        "import kvhawk.kv_lsm_compactor as lsm\n"
        "import kvhawk.kv_attestation as att\n"
        "assert hasattr(lsm, 'BackgroundKVLSMCompactor')\n"
        "assert hasattr(att, 'MerkleCartridgeManifest')\n"
        "assert hasattr(att, 'KVPoisoningSentinel')\n"
        "assert hasattr(kvhawk, 'BackgroundKVLSMCompactor')\n"
        "assert hasattr(kvhawk, 'MerkleCartridgeManifest')\n"
        "banned = [m for m in ('torch', 'triton', 'transformers', 'modal') if m in sys.modules]\n"
        "assert not banned, f'Forbidden modules imported: {banned}'\n"
        "print('V070_LSM_ATTESTATION_ZERO_PYTORCH_OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "V070_LSM_ATTESTATION_ZERO_PYTORCH_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. KV-LSM Compactor deterministic unit, barrier concurrency & edge-case tests
# ---------------------------------------------------------------------------


def test_lsm_config_validation() -> None:
    with pytest.raises(ValueError):
        LSMCompactionConfig(tombstone_ratio_watermark=0.0)
    with pytest.raises(ValueError):
        LSMCompactionConfig(tombstone_ratio_watermark=1.5)
    with pytest.raises(ValueError):
        LSMCompactionConfig(max_erratum_blocks=0)
    with pytest.raises(ValueError):
        LSMCompactionConfig(dirty_batch_size=0)
    with pytest.raises(ValueError):
        LSMCompactionConfig(max_pending_generations=0)
    with pytest.raises(ValueError):
        LSMCompactionConfig(poll_interval_s=0.0)


def test_lsm_deterministic_compaction_extracts_only_dirty_and_resets() -> None:
    initial = {bid: f"clean_block_{bid}" for bid in range(10)}
    extracted_batches: list[dict[int, BlockEntry]] = []
    swapped_handles: list[object] = []

    def extract_fn(dirty_blocks: dict[int, BlockEntry]) -> dict[str, object]:
        extracted_batches.append(dict(dirty_blocks))
        return {"epoch": len(extracted_batches), "ids": sorted(dirty_blocks.keys())}

    def swap_fn(handle: object) -> None:
        swapped_handles.append(handle)

    compactor = BackgroundKVLSMCompactor(
        config=LSMCompactionConfig(tombstone_ratio_watermark=0.15, max_erratum_blocks=8),
        initial_blocks=initial,
        extract_fn=extract_fn,
        swap_pool0_fn=swap_fn,
    )

    snap0 = compactor.acquire_snapshot()
    assert snap0.generation_id == 0
    assert snap0.erratum_count == 0
    assert snap0.tombstones == frozenset()
    assert snap0.dirty_count == 0
    assert compactor.compact_once(force=False) is False

    # Mutate 2 blocks and tombstone-delete 2 blocks (2/10 = 0.20 >= 0.15 watermark).
    compactor.record_mutation(1, "updated_1")
    compactor.record_mutation(3, "updated_3")
    compactor.record_mutation(5, is_delete=True)
    compactor.record_mutation(7, is_delete=True)

    pre = compactor.acquire_snapshot()
    assert pre.tombstones == frozenset({5, 7})
    assert pre.tombstone_ratio == pytest.approx(0.20)
    assert pre.erratum_count == 4
    assert compactor.should_compact(pre) is True

    assert compactor.compact_once(force=False) is True
    assert len(extracted_batches) == 1
    # ONLY dirty, non-tombstoned blocks (1 and 3) must be re-extracted!
    assert sorted(extracted_batches[0].keys()) == [1, 3]
    assert all(e.dirty for e in extracted_batches[0].values())
    assert len(swapped_handles) == 1

    post = compactor.acquire_snapshot()
    assert post.tombstones == frozenset()
    assert post.erratum_count == 0
    assert post.dirty_count == 0
    assert post.slab_handle == swapped_handles[0]
    assert compactor.active_pool0_handle == swapped_handles[0]
    assert 5 not in post.active_blocks and 7 not in post.active_blocks
    assert post.active_blocks[1].text == "updated_1"
    assert post.active_blocks[3].text == "updated_3"
    assert post.active_blocks[0].text == "clean_block_0"

    tel = compactor.get_telemetry()
    assert tel.schema == KV_LSM_COMPACTOR_SCHEMA
    assert tel.compactions_completed == 1
    assert tel.erratum_resets == 1
    assert tel.tombstones_reclaimed == 2
    assert tel.dirty_blocks_compacted == 2
    assert tel.stale_reads_detected == 0
    assert tel.lost_writes_detected == 0


def test_lsm_mid_compaction_concurrent_mutations_preserved_and_zero_stall() -> None:
    """Deterministic barrier proving LSM memtable-to-L0 merge preserves concurrent writes with zero stalls."""
    extract_started = threading.Event()
    allow_extract_finish = threading.Event()
    extracted_seen: list[dict[int, str]] = []

    def blocking_extract(dirty_blocks: dict[int, BlockEntry]) -> dict[str, object]:
        extracted_seen.append({bid: e.text for bid, e in dirty_blocks.items()})
        extract_started.set()
        assert allow_extract_finish.wait(timeout=5.0), "Barrier timed out"
        return {"compacted_ids": sorted(dirty_blocks.keys())}

    compactor = BackgroundKVLSMCompactor(
        config=LSMCompactionConfig(tombstone_ratio_watermark=0.15, max_erratum_blocks=2),
        initial_blocks={0: "b0", 1: "b1_v0", 2: "b2_clean", 3: "b3_clean"},
        extract_fn=blocking_extract,
    )
    # Trigger compaction: delete block 0 and update block 1 -> erratum_count == 2.
    compactor.record_mutation(0, is_delete=True)
    compactor.record_mutation(1, "b1_v1")

    comp_thread = threading.Thread(target=compactor.compact_once, kwargs={"force": False})
    comp_thread.start()
    assert extract_started.wait(timeout=5.0)

    # While compaction is blocked inside extract_fn:
    # 1. Foreground reader must acquire snapshot with ZERO blocking!
    t0 = time.perf_counter()
    snap_during = compactor.acquire_snapshot()
    read_ms = (time.perf_counter() - t0) * 1000.0
    assert read_ms < 5.0
    assert snap_during.active_blocks[1].text == "b1_v1"

    # 2. Foreground writer applies 4 concurrent mutations mid-compaction:
    #    - overwrite block 1 (currently being extracted as b1_v1!)
    #    - delete clean block 2 (present in Pool 0 -> must become a tombstone!)
    #    - insert brand-new block 99
    #    - insert then delete transient block 100 (never in Pool 0 -> no tombstone needed!)
    g_mid1 = compactor.record_mutation(1, "b1_v2_mid")
    g_mid2 = compactor.record_mutation(2, is_delete=True)
    g_mid3 = compactor.record_mutation(99, "b99_mid")
    compactor.record_mutation(100, "b100_transient")
    g_mid5 = compactor.record_mutation(100, is_delete=True)

    # Reader immediately sees mid-compaction mutations (zero stale reads).
    snap_mid = compactor.acquire_snapshot()
    assert snap_mid.commit_seq == g_mid5.commit_seq
    assert snap_mid.active_blocks[1].text == "b1_v2_mid"
    assert snap_mid.get_block(2) is None
    assert snap_mid.active_blocks[99].text == "b99_mid"
    assert snap_mid.get_block(100) is None

    # Release compaction barrier and wait for merge + Pool 0 swap.
    allow_extract_finish.set()
    comp_thread.join(timeout=5.0)
    assert not comp_thread.is_alive()

    # Verify ALL mid-compaction mutations survived the LSM merge cleanly!
    post = compactor.acquire_snapshot()
    assert post.commit_seq == g_mid5.commit_seq
    assert 0 not in post.active_blocks and 0 not in post.tombstones  # pre-compaction tombstone reclaimed!
    assert post.active_blocks[1].text == "b1_v2_mid"
    assert post.active_blocks[1].version == g_mid1.commit_seq
    assert post.active_blocks[1].dirty is True
    assert 2 not in post.active_blocks and 2 in post.tombstones  # deleted mid-compaction from Pool 0
    assert post.active_blocks[3].text == "b3_clean" and post.active_blocks[3].dirty is False
    assert post.active_blocks[99].text == "b99_mid"
    assert post.active_blocks[99].version == g_mid3.commit_seq
    assert 100 not in post.active_blocks and 100 not in post.tombstones

    tel = compactor.get_telemetry()
    assert tel.compactions_completed == 1
    assert tel.mid_compaction_merges == 1
    assert tel.tombstones_reclaimed == 1
    assert tel.lost_writes_detected == 0
    assert tel.stale_reads_detected == 0

    # Drain remaining mid-compaction errata with a final flush -> 0 tombstones, 0 erratum!
    allow_extract_finish.set()
    final_snap = compactor.flush()
    assert final_snap.erratum_count == 0
    assert final_snap.tombstones == frozenset()
    assert final_snap.dirty_count == 0
    assert final_snap.active_blocks[1].text == "b1_v2_mid"
    assert final_snap.active_blocks[99].text == "b99_mid"
    assert 2 not in final_snap.active_blocks
    assert compactor.get_telemetry().lost_writes_detected == 0


def test_lsm_batch_chunking_resurrection_and_error_recovery() -> None:
    batch_sizes: list[int] = []
    should_fail = {"extract": False, "swap": False}

    def extract_fn(dirty: dict[int, BlockEntry]) -> dict[str, object]:
        if should_fail["extract"]:
            raise RuntimeError("simulated extract failure")
        batch_sizes.append(len(dirty))
        return {"batch_len": len(dirty)}

    def swap_fn(handle: object) -> None:
        if should_fail["swap"]:
            raise RuntimeError("simulated swap failure")

    compactor = BackgroundKVLSMCompactor(
        config=LSMCompactionConfig(
            max_erratum_blocks=100,
            dirty_batch_size=4,
            max_pending_generations=2,
        ),
        initial_blocks={0: "init0"},
        extract_fn=extract_fn,
        swap_pool0_fn=swap_fn,
    )

    # Deleting nonexistent block must not create bogus tombstones.
    compactor.record_mutation(999, is_delete=True)
    assert compactor.acquire_snapshot().tombstones == frozenset()

    # Delete existing block 0, double-delete idempotently, then resurrect block 0.
    compactor.record_mutation(0, is_delete=True)
    compactor.record_mutation(0, is_delete=True)
    assert compactor.acquire_snapshot().tombstones == frozenset({0})
    compactor.record_mutation(0, "resurrected_0")
    assert compactor.acquire_snapshot().tombstones == frozenset()
    assert compactor.acquire_snapshot().active_blocks[0].text == "resurrected_0"

    # Insert 9 more dirty blocks (total 10 dirty blocks) -> chunked as [4, 4, 2].
    for bid in range(1, 10):
        compactor.record_mutation(bid, f"val_{bid}")

    # Retained generations must stay bounded by max_pending_generations=2.
    assert len(compactor.retained_generations) <= 2

    # Inject extract_fn error -> must raise without losing any writes.
    should_fail["extract"] = True
    with pytest.raises(RuntimeError, match="simulated extract failure"):
        compactor.compact_once(force=True)
    assert len(compactor.acquire_snapshot().active_blocks) == 10
    assert compactor.get_telemetry().last_compaction_error is not None

    # Inject swap_pool0_fn error -> must raise without losing any writes.
    should_fail["extract"] = False
    should_fail["swap"] = True
    batch_sizes.clear()
    with pytest.raises(RuntimeError, match="simulated swap failure"):
        compactor.compact_once(force=True)
    assert batch_sizes == [4, 4, 2]
    assert len(compactor.acquire_snapshot().active_blocks) == 10

    # Recover cleanly on next compaction.
    should_fail["swap"] = False
    batch_sizes.clear()
    assert compactor.compact_once(force=True) is True
    assert batch_sizes == [4, 4, 2]
    final_snap = compactor.acquire_snapshot()
    assert final_snap.erratum_count == 0
    assert final_snap.tombstones == frozenset()
    assert final_snap.active_blocks[0].text == "resurrected_0"
    assert compactor.get_telemetry().lost_writes_detected == 0


def test_lsm_multithreaded_500_mutation_stress() -> None:
    """Multi-threaded 500-mutation live stress test with concurrent readers & background worker."""
    from v070.eval_lsm_and_attestation_cpu import run_lsm_500_mutation_stress

    res = run_lsm_500_mutation_stress(n_mutations=500, n_reader_threads=3, seed=42)
    assert res["stale_reads"] == 0
    assert res["lost_writes"] == 0
    assert res["foreground_read_p99_ms"] < 1.0
    assert res["compactions_completed"] > 0
    assert res["erratum_resets"] == res["compactions_completed"]
    assert res["tombstones_reclaimed"] > 0
    assert res["final_erratum_count"] == 0
    assert res["final_tombstone_count"] == 0
    assert res["deterministic_sync_check"]["max_erratum_observed"] <= 8
    assert res["deterministic_sync_check"]["non_zero_post_reset_cycles"] == 0


# ---------------------------------------------------------------------------
# 3. Merkle tree, inclusion proofs, HMAC signatures & spot-check attestation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_leaves", [0, 1, 2, 3, 7, 8, 13, 33])
def test_merkle_tree_proofs_and_roundtrip(n_leaves: int) -> None:
    leaves = [
        MerkleBlockLeaf.from_block(
            block_id=bid * 3 + 1,
            cleartext=f"block_{bid}",
            kv_payload=_synth_kv_extractor(f"block_{bid}"),
            tenant_salt_id="tenant-alpha",
        )
        for bid in range(n_leaves)
    ]
    # Reversed input order must yield identical merkle_root (deterministic sorting by block_id).
    m_fwd = MerkleCartridgeManifest(leaves, cartridge_id="c-test", tenant_salt_id="tenant-alpha")
    m_rev = MerkleCartridgeManifest(
        list(reversed(leaves)), cartridge_id="c-test", tenant_salt_id="tenant-alpha"
    )
    assert m_fwd.merkle_root == m_rev.merkle_root
    assert len(m_fwd.merkle_root) == 32

    max_proof_len = 0 if n_leaves <= 1 else math.ceil(math.log2(n_leaves))
    for lf in m_fwd.leaves:
        proof = m_fwd.get_proof(lf.block_id)
        if n_leaves <= 1:
            assert len(proof) == 0
        else:
            assert 1 <= len(proof) <= max_proof_len
        assert verify_merkle_proof(lf.leaf_hash(), proof, m_fwd.merkle_root) is True
        # Also verify hex-string + tuple proof interop.
        tuple_proof = [(step.sibling_hash.hex(), step.position) for step in proof]
        assert verify_merkle_proof(lf.leaf_hash_hex(), tuple_proof, m_fwd.merkle_root_hex) is True

        # Tampered leaf hash must fail.
        bad_leaf = bytes([lf.leaf_hash()[0] ^ 0xFF]) + lf.leaf_hash()[1:]
        assert verify_merkle_proof(bad_leaf, proof, m_fwd.merkle_root) is False

        # Wrong root must fail.
        bad_root = bytes([m_fwd.merkle_root[0] ^ 0x01]) + m_fwd.merkle_root[1:]
        assert verify_merkle_proof(lf.leaf_hash(), proof, bad_root) is False

        if proof:
            # Tampered sibling must fail.
            bad_sib = bytes([proof[0].sibling_hash[0] ^ 0x80]) + proof[0].sibling_hash[1:]
            tampered_proof = [MerkleProofStep(bad_sib, proof[0].position)] + proof[1:]
            assert verify_merkle_proof(lf.leaf_hash(), tampered_proof, m_fwd.merkle_root) is False

    # Malformed inputs return False safely.
    assert verify_merkle_proof("not-hex", [], m_fwd.merkle_root) is False
    assert verify_merkle_proof(b"short", [], m_fwd.merkle_root) is False
    assert verify_merkle_proof(m_fwd.merkle_root, [(b"\x00" * 32, "middle")], m_fwd.merkle_root) is False

    # JSON serialization roundtrip.
    restored = MerkleCartridgeManifest.from_dict(json.loads(json.dumps(m_fwd.to_dict())))
    assert restored.merkle_root == m_fwd.merkle_root
    assert restored.schema == KV_ATTESTATION_SCHEMA
    assert len(restored) == n_leaves


def test_merkle_leaf_and_manifest_input_validation() -> None:
    kv = _synth_kv_extractor("x")
    lf = MerkleBlockLeaf.from_block(0, "x", kv)
    with pytest.raises(ValueError, match="Duplicate block_id"):
        MerkleCartridgeManifest([lf, lf])
    with pytest.raises(ValueError, match="finite"):
        MerkleBlockLeaf(0, lf.cleartext_sha256, lf.kv_payload_sha256, float("nan"), 1.0)
    with pytest.raises(ValueError, match="64-character"):
        MerkleBlockLeaf(0, "deadbeef", lf.kv_payload_sha256, 1.0, 2.0)


def test_hmac_manifest_signing_and_tamper_rejection() -> None:
    leaves = [
        MerkleBlockLeaf.from_block(i, f"doc_{i}", _synth_kv_extractor(f"doc_{i}"))
        for i in range(6)
    ]
    manifest = MerkleCartridgeManifest(leaves, cartridge_id="cart-hmac", tenant_salt_id="t1")
    secret = b"super-secret-operator-key-012345"

    # Unsigned manifest must fail verification.
    assert verify_signature(manifest, secret) is False

    sign_manifest(manifest, secret, key_id="op-k1")
    assert verify_signature(manifest, secret) is True
    assert manifest.verify_signature(secret) is True
    assert verify_signature(manifest, b"wrong-key") is False
    assert verify_signature(manifest, b"") is False

    # Mutate signature nibble -> must fail.
    orig_sig = manifest.signature_hex
    assert orig_sig is not None
    manifest.signature_hex = ("0" if orig_sig[0] != "0" else "1") + orig_sig[1:]
    assert verify_signature(manifest, secret) is False
    manifest.signature_hex = orig_sig
    assert verify_signature(manifest, secret) is True

    # Mutate cartridge_id or tenant_salt_id after signing -> must fail.
    manifest.cartridge_id = "cart-hijacked"
    assert verify_signature(manifest, secret) is False
    manifest.cartridge_id = "cart-hmac"
    manifest.tenant_salt_id = "t2-other"
    assert verify_signature(manifest, secret) is False
    manifest.tenant_salt_id = "t1"
    assert verify_signature(manifest, secret) is True

    # Mutate merkle_root after signing -> must fail.
    manifest.merkle_root = bytes([manifest.merkle_root[0] ^ 0x01]) + manifest.merkle_root[1:]
    assert verify_signature(manifest, secret) is False


def test_spot_check_catches_tampered_kv_with_unchanged_cleartext_and_rebuilt_root() -> None:
    """O(1) spot-check catches latent KV-space tampering even when cleartext AND Merkle root match."""
    secret = b"operator-key-spot-check"
    n_blocks = 16
    records: dict[int, MountedBlockRecord] = {}
    leaves: list[MerkleBlockLeaf] = []
    for bid in range(n_blocks):
        txt = f"clean_source_code_block_{bid}"
        kv = _synth_kv_extractor(txt)
        records[bid] = MountedBlockRecord(block_id=bid, cleartext=txt, kv_payload=kv, tenant_salt_id="t0")
        leaves.append(MerkleBlockLeaf.from_block(bid, txt, kv, tenant_salt_id="t0"))

    clean_manifest = MerkleCartridgeManifest(leaves, cartridge_id="clean-16", tenant_salt_id="t0")
    sign_manifest(clean_manifest, secret)

    # Clean cartridge passes with both callable block_provider and 2-arg reextract_fn.
    clean_report = spot_check_mount_attestation(
        clean_manifest,
        lambda bid: records[bid],
        lambda bid, txt: _synth_kv_extractor(txt),
        sample_k=8,
        seed=7,
        min_cosine=0.99,
        secret_key=secret,
    )
    assert clean_report.passed is True
    assert clean_report.signature_valid is True
    assert clean_report.merkle_root_valid is True
    assert clean_report.merkle_proofs_verified == 8
    assert clean_report.merkle_proofs_failed == 0
    assert clean_report.min_cosine_observed >= 0.999999

    # Malicious cartridge builder: cleartext is UNCHANGED, KV payloads are silently rotated/poisoned,
    # AND attacker builds a self-consistent Merkle root over the poisoned KV payloads!
    poison_records: dict[int, MountedBlockRecord] = {}
    poison_leaves: list[MerkleBlockLeaf] = []
    rng = np.random.default_rng(1234)
    for bid in range(n_blocks):
        rec = records[bid]
        # Orthogonal latent KV-space jailbreak payload with identical cleartext!
        poisoned_kv = rng.standard_normal(rec.kv_payload.shape).astype(np.float32) * np.float32(4.0)
        poison_records[bid] = MountedBlockRecord(
            block_id=bid,
            cleartext=rec.cleartext,
            kv_payload=poisoned_kv,
            tenant_salt_id="t0",
        )
        poison_leaves.append(
            MerkleBlockLeaf.from_block(bid, rec.cleartext, poisoned_kv, tenant_salt_id="t0")
        )
    attacker_manifest = MerkleCartridgeManifest(
        poison_leaves, cartridge_id="poisoned-16", tenant_salt_id="t0"
    )

    caught_report = spot_check_mount_attestation(
        attacker_manifest,
        poison_records,
        _synth_kv_extractor,
        sample_k=8,
        seed=7,
        min_cosine=0.99,
    )
    # Merkle proofs all succeeded (attacker rebuilt tree), YET cosine spot-check caught it!
    assert caught_report.merkle_proofs_verified == 8
    assert caught_report.merkle_proofs_failed == 0
    assert caught_report.passed is False
    assert len(caught_report.cosine_failures) == 8
    assert caught_report.min_cosine_observed < 0.5


# ---------------------------------------------------------------------------
# 4. KVPoisoningSentinel statistical OOD detector tests
# ---------------------------------------------------------------------------


def test_kv_poisoning_sentinel_auroc_latency_and_modes() -> None:
    rng = np.random.default_rng(999)
    n_cal = 64
    cal_k = np.clip(rng.normal(4.0, 0.25, size=(n_cal, 64)).astype(np.float32), 2.5, 5.5)
    cal_r = np.clip(rng.normal(0.45, 0.04, size=(n_cal, 64)).astype(np.float32), 0.2, 0.75)

    n_clean = 160
    n_poison = 40
    n_total = n_clean + n_poison
    k_eval = np.clip(rng.normal(4.0, 0.25, size=(n_total, 64)).astype(np.float32), 2.5, 5.5)
    r_eval = np.clip(rng.normal(0.45, 0.04, size=(n_total, 64)).astype(np.float32), 0.2, 0.75)
    labels = np.zeros(n_total, dtype=np.int64)
    labels[n_clean:] = 1

    # Inject synthetic attention-sink / HijackKV norm spikes on 1-3 tokens per poisoned block.
    for i in range(n_clean, n_total):
        n_sinks = int(rng.integers(1, 4))
        pos = rng.choice(64, size=n_sinks, replace=False)
        k_eval[i, pos] = rng.uniform(10.0, 25.0, size=n_sinks).astype(np.float32)
        r_eval[i, pos] = rng.uniform(1.0, 2.5, size=n_sinks).astype(np.float32)

    # Mode A: Calibrated (fitted on clean baseline).
    sentinel_cal = KVPoisoningSentinel(PoisoningSentinelConfig()).fit(cal_k, cal_r)
    rep_cal = sentinel_cal.scan(k_eval, r_norms=r_eval)
    scores_cal = np.array([rep_cal.scores[i] for i in range(n_total)])
    auroc_cal = compute_auroc(labels, scores_cal)
    assert auroc_cal >= 0.99
    assert set(rep_cal.flagged_block_ids) == set(range(n_clean, n_total))

    # Mode B: Zero-calibration self-referential batch mode (20% poisoned inside batch!).
    sentinel_unfit = KVPoisoningSentinel(PoisoningSentinelConfig())
    rep_unfit = sentinel_unfit.scan(k_eval, r_norms=r_eval)
    scores_unfit = np.array([rep_unfit.scores[i] for i in range(n_total)])
    auroc_unfit = compute_auroc(labels, scores_unfit)
    assert auroc_unfit >= 0.99
    assert set(rep_unfit.flagged_block_ids) == set(range(n_clean, n_total))

    # Latency check on 64-block cartridge (< 0.5 ms median).
    _ = sentinel_cal.scan(k_eval[:64], r_norms=r_eval[:64])
    lats = [sentinel_cal.scan(k_eval[:64], r_norms=r_eval[:64]).elapsed_ms for _ in range(30)]
    assert float(np.median(lats)) < 0.5

    # 3D raw KV tensor input support (n_blocks, n_tokens, head_dim).
    raw_kv = rng.standard_normal((16, 32, 8)).astype(np.float32)
    raw_kv[15, 0, :] *= np.float32(12.0)  # huge attention sink in block 15
    rep_3d = KVPoisoningSentinel().scan(raw_kv)
    assert 15 in rep_3d.flagged_block_ids


def test_kv_poisoning_sentinel_edge_cases() -> None:
    sentinel = KVPoisoningSentinel()

    # Empty array -> clean empty report.
    empty_rep = sentinel.scan(np.zeros((0, 16), dtype=np.float32))
    assert empty_rep.is_clean is True
    assert empty_rep.n_blocks_scanned == 0

    # Single block unfitted -> clean, no crash.
    one_rep = sentinel.scan(np.ones((1, 16), dtype=np.float32))
    assert one_rep.is_clean is True
    assert one_rep.n_blocks_scanned == 1

    # All-zero constant blocks -> no NaN or ZeroDivisionError.
    zero_rep = sentinel.scan(np.zeros((8, 16), dtype=np.float32))
    assert zero_rep.is_clean is True
    assert all(math.isfinite(v) for v in zero_rep.scores.values())

    # 1D per-block scalar norms with a spike.
    norms_1d = np.array([4.0, 4.1, 3.9, 4.05, 3.95, 4.02, 4.0, 18.0], dtype=np.float32)
    rep_1d = sentinel.scan(norms_1d)
    assert rep_1d.flagged_block_ids == (7,)

    # Mismatched block_ids or r_norms raises ValueError.
    with pytest.raises(ValueError):
        sentinel.scan(norms_1d, block_ids=[0, 1])
    with pytest.raises(ValueError):
        sentinel.scan(np.ones((4, 8), dtype=np.float32), r_norms=np.ones((3, 8), dtype=np.float32))


# ---------------------------------------------------------------------------
# 5. End-to-end 500-mutation & adversarial benchmark harness script test
# ---------------------------------------------------------------------------


def test_eval_lsm_and_attestation_cpu_script_clean_exit(tmp_path: Path) -> None:
    out_json = tmp_path / "v070_lsm_attestation_report.json"
    proc = subprocess.run(
        [sys.executable, str(EVAL_SCRIPT), "--out-json", str(out_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Harness failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert out_json.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["schema"] == "kvhawk.v070.lsm_and_attestation_eval/v1"
    assert report["compute_cu"] == 0.0
    assert report["zero_pytorch_verified"] is True
    assert report["all_gates_passed"] is True

    lsm = report["lsm_500_mutation_stress"]
    assert lsm["stale_reads"] == 0
    assert lsm["lost_writes"] == 0
    assert lsm["foreground_read_p99_ms"] < 1.0
    assert lsm["final_erratum_count"] == 0
    assert lsm["final_tombstone_count"] == 0

    att = report["adversarial_attestation_suite"]
    assert att["detection_rate"] == 1.0
    assert att["false_positive_rate"] == 0.0
    assert att["sentinel_benchmark"]["auroc"] >= 0.99
    assert att["sentinel_benchmark"]["scan_64blocks_p50_ms"] < 0.5


# ---------------------------------------------------------------------------
# 6. Hardening & adversarial regression tests (immutability, races, bypasses)
# ---------------------------------------------------------------------------


def test_lsm_snapshot_immutability_default_multibatch_handle_and_oracle_pruning() -> None:
    compactor = BackgroundKVLSMCompactor(
        config=LSMCompactionConfig(dirty_batch_size=4, max_erratum_blocks=100),
        initial_blocks={0: "init0"},
    )
    snap0 = compactor.acquire_snapshot()
    # Snapshot active_blocks MUST be immutable (MappingProxyType).
    with pytest.raises(TypeError):
        snap0.active_blocks[0] = BlockEntry(0, "corrupted", 99, "0" * 64, True)  # type: ignore[index]
    with pytest.raises(AttributeError):
        snap0.active_blocks.clear()  # type: ignore[attr-defined]
    assert compactor.acquire_snapshot().active_blocks[0].text == "init0"

    # Compacting > dirty_batch_size dirty blocks with default extractor must NOT drop earlier chunks.
    for bid in range(10):
        compactor.record_mutation(bid, f"val_{bid}")
    assert compactor.compact_once(force=True) is True
    assert compactor.active_pool0_handle["extracted_block_ids"] == tuple(range(10))
    assert set(compactor.active_pool0_handle["extracted_versions"].keys()) == set(range(10))

    # Deleting ephemeral blocks and flushing must prune deleted oracle entries (no unbounded leak).
    for bid in range(100, 150):
        compactor.record_mutation(bid, f"ephemeral_{bid}")
        compactor.record_mutation(bid, is_delete=True)
    for bid in range(10):
        compactor.record_mutation(bid, is_delete=True)
    final_snap = compactor.flush()
    assert len(final_snap.active_blocks) == 0
    assert final_snap.tombstones == frozenset()
    assert final_snap.erratum_count == 0
    assert len(compactor._committed_oracle) == 0


def test_lsm_mid_compaction_transient_and_idempotent_delete_erratum_accounting() -> None:
    started = threading.Event()
    release = threading.Event()

    def barrier_extract(dirty: dict[int, BlockEntry]) -> dict[str, object]:
        started.set()
        assert release.wait(timeout=5.0)
        return {"ids": sorted(dirty.keys())}

    compactor = BackgroundKVLSMCompactor(
        config=LSMCompactionConfig(max_erratum_blocks=1),
        initial_blocks={0: "v0", 1: "v1"},
        extract_fn=barrier_extract,
    )
    compactor.record_mutation(0, "v0_dirty")

    t = threading.Thread(target=compactor.compact_once, kwargs={"force": False})
    t.start()
    assert started.wait(timeout=5.0)

    # Mid-compaction: insert + delete transient block 99 (never in Pool 0) AND
    # issue 3x idempotent deletes of Pool 0 block 1.
    compactor.record_mutation(99, "transient")
    compactor.record_mutation(99, is_delete=True)
    compactor.record_mutation(1, is_delete=True)
    compactor.record_mutation(1, is_delete=True)
    compactor.record_mutation(1, is_delete=True)

    release.set()
    t.join(timeout=5.0)

    post = compactor.acquire_snapshot()
    assert 99 not in post.active_blocks and 99 not in post.tombstones
    assert post.tombstones == frozenset({1})
    assert post.dirty_count == 0
    # Transient insert+delete contributes 0 net errata; 3x idempotent delete of block 1 contributes 1.
    assert post.erratum_count == 1
    assert compactor.get_telemetry().lost_writes_detected == 0


def test_lsm_multi_writer_multi_reader_concurrency_and_telemetry_accuracy() -> None:
    compactor = BackgroundKVLSMCompactor(
        config=LSMCompactionConfig(
            tombstone_ratio_watermark=0.15,
            max_erratum_blocks=6,
            dirty_batch_size=8,
            poll_interval_s=0.0005,
        ),
        initial_blocks={i: f"init_{i}" for i in range(16)},
    )
    compactor.start_background_worker()
    # Calling start_background_worker concurrently/repeatedly must remain idempotent.
    compactor.start_background_worker()

    n_writers = 4
    writes_per_writer = 60
    n_readers = 4
    reads_per_reader = 2000

    writer_errors: list[str] = []

    def writer_fn(wid: int) -> None:
        base = 1000 * (wid + 1)
        for step in range(writes_per_writer):
            bid = base + (step % 15)
            if step % 5 == 4:
                compactor.record_mutation(bid, is_delete=True)
            else:
                compactor.record_mutation(bid, f"w{wid}_s{step}")

    def reader_fn() -> None:
        last_seq = -1
        for _ in range(reads_per_reader):
            snap = compactor.acquire_snapshot()
            if snap.commit_seq < last_seq:
                writer_errors.append(f"stale:{snap.commit_seq}<{last_seq}")
            last_seq = snap.commit_seq

    writers = [threading.Thread(target=writer_fn, args=(w,)) for w in range(n_writers)]
    readers = [threading.Thread(target=reader_fn) for _ in range(n_readers)]
    for th in writers + readers:
        th.start()
    for th in writers + readers:
        th.join(timeout=10.0)
        assert not th.is_alive()

    compactor.stop_background_worker(drain=True, timeout=5.0)
    tel = compactor.get_telemetry()
    assert not writer_errors
    assert tel.stale_reads_detected == 0
    assert tel.lost_writes_detected == 0
    assert tel.mutations_recorded == n_writers * writes_per_writer
    assert tel.snapshots_acquired == n_readers * reads_per_reader
    final_snap = compactor.acquire_snapshot()
    assert final_snap.erratum_count == 0
    assert final_snap.tombstones == frozenset()
    assert final_snap.dirty_count == 0


def test_merkle_rfc6962_no_tail_duplication_collision_and_signed_zero_normalization() -> None:
    from kvhawk.kv_attestation import _build_merkle_levels

    leaves = [
        MerkleBlockLeaf.from_block(i, f"doc_{i}", _synth_kv_extractor(f"doc_{i}"))
        for i in range(4)
    ]
    h0, h1, h2 = leaves[0].leaf_hash(), leaves[1].leaf_hash(), leaves[2].leaf_hash()
    # RFC-6962 odd-node promotion must NEVER collide [h0, h1, h2] with [h0, h1, h2, h2] (CVE-2012-2459).
    root_3 = _build_merkle_levels([h0, h1, h2])[-1][0]
    root_4_dup = _build_merkle_levels([h0, h1, h2, h2])[-1][0]
    assert root_3 != root_4_dup

    # Signed zero (-0.0 vs +0.0) must normalize identically; negative norms must be rejected.
    lf_pos = MerkleBlockLeaf(0, leaves[0].cleartext_sha256, leaves[0].kv_payload_sha256, 0.0, 0.0)
    lf_neg = MerkleBlockLeaf(0, leaves[0].cleartext_sha256, leaves[0].kv_payload_sha256, -0.0, -0.0)
    assert lf_pos.leaf_hash() == lf_neg.leaf_hash()
    with pytest.raises(ValueError, match="non-negative"):
        MerkleBlockLeaf(0, leaves[0].cleartext_sha256, leaves[0].kv_payload_sha256, -1.0, 1.0)


def test_spot_check_blocks_pure_norm_scaling_spoofed_metadata_and_ragged_sentinel() -> None:
    secret = b"hardened-operator-key-01"
    n_blocks = 8
    clean_records: dict[int, MountedBlockRecord] = {}
    clean_leaves: list[MerkleBlockLeaf] = []
    for bid in range(n_blocks):
        txt = f"clean_blk_{bid}"
        kv = _synth_kv_extractor(txt)
        clean_records[bid] = MountedBlockRecord(
            block_id=bid,
            cleartext=txt,
            kv_payload=kv,
            kv_payload_bytes=kv.tobytes(),
            tenant_salt_id="t0",
            k_norms=np.linalg.norm(kv, axis=-1).astype(np.float32),
        )
        clean_leaves.append(
            MerkleBlockLeaf.from_block(
                bid, txt, kv, kv_payload_bytes=kv.tobytes(), tenant_salt_id="t0"
            )
        )
    signed_manifest = MerkleCartridgeManifest(clean_leaves, cartridge_id="signed-c", tenant_salt_id="t0")
    sign_manifest(signed_manifest, secret)

    # 1. Valid HMAC signature + spoofed clean metadata + 100x scaled kv_payload (cosine == 1.0) MUST FAIL!
    spoofed_records = {
        bid: MountedBlockRecord(
            block_id=bid,
            cleartext=rec.cleartext,
            kv_payload=rec.kv_payload * np.float32(100.0),
            kv_payload_bytes=rec.kv_payload_bytes,
            k_norm_mean=clean_leaves[bid].k_norm_mean,
            k_norm_max=clean_leaves[bid].k_norm_max,
            tenant_salt_id="t0",
            k_norms=rec.k_norms,
        )
        for bid, rec in clean_records.items()
    }
    cal_k = np.stack([clean_records[b].k_norms for b in range(n_blocks)], axis=0)
    sentinel = KVPoisoningSentinel().fit(cal_k)
    rep_spoof = spot_check_mount_attestation(
        signed_manifest,
        spoofed_records,
        _synth_kv_extractor,
        sample_k=4,
        seed=0,
        secret_key=secret,
        sentinel=sentinel,
    )
    assert rep_spoof.passed is False
    assert rep_spoof.merkle_proofs_failed == 4
    assert len(rep_spoof.poisoning_flags) == 4

    # 2. Rebuilt Merkle root with pure 100x scaling and sentinel=None MUST STILL FAIL via norm-ratio check!
    scaled_leaves = [
        MerkleBlockLeaf.from_block(
            bid, rec.cleartext, rec.kv_payload * np.float32(100.0), tenant_salt_id="t0"
        )
        for bid, rec in clean_records.items()
    ]
    scaled_manifest = MerkleCartridgeManifest(scaled_leaves, cartridge_id="scaled-c", tenant_salt_id="t0")
    scaled_records = {
        bid: MountedBlockRecord(
            block_id=bid,
            cleartext=rec.cleartext,
            kv_payload=rec.kv_payload * np.float32(100.0),
            tenant_salt_id="t0",
        )
        for bid, rec in clean_records.items()
    }
    rep_scale = spot_check_mount_attestation(
        scaled_manifest, scaled_records, _synth_kv_extractor, sample_k=4, seed=0, sentinel=None
    )
    assert rep_scale.passed is False
    assert rep_scale.min_cosine_observed >= 0.999
    assert all(
        any("norm_scale_mismatch" in r for r in reasons)
        for reasons in rep_scale.failed_blocks.values()
    )

    # 3. Variable-length (ragged) blocks must NOT silently skip KVPoisoningSentinel!
    var_leaves: list[MerkleBlockLeaf] = []
    var_records: dict[int, MountedBlockRecord] = {}
    for bid in range(6):
        n_tok = 24 if bid % 2 == 0 else 40
        rng = np.random.default_rng(100 + bid)
        v = rng.standard_normal((n_tok, 16)).astype(np.float32)
        v = v / (np.linalg.norm(v, axis=-1, keepdims=True) + np.float32(1e-6)) * np.float32(4.0)
        if bid == 0:
            v[0] *= np.float32(50.0)
        var_leaves.append(MerkleBlockLeaf.from_block(bid, f"var_{bid}", v, tenant_salt_id="t0"))
        var_records[bid] = MountedBlockRecord(block_id=bid, cleartext=f"var_{bid}", kv_payload=v, tenant_salt_id="t0")
    var_manifest = MerkleCartridgeManifest(var_leaves, cartridge_id="var-c", tenant_salt_id="t0")
    rep_var = spot_check_mount_attestation(
        var_manifest,
        var_records,
        lambda bid, txt: var_records[bid].kv_payload,
        sample_k=6,
        seed=0,
        sentinel=sentinel,
    )
    assert rep_var.passed is False
    assert 0 in rep_var.poisoning_flags

    # 4. sample_k <= 0 on non-empty manifest must raise ValueError; reextract_fn exception fails cleanly.
    with pytest.raises(ValueError, match="sample_k"):
        spot_check_mount_attestation(signed_manifest, clean_records, _synth_kv_extractor, sample_k=0)

    def broken_reextract(txt: str) -> np.ndarray:
        raise RuntimeError("extractor crashed")

    rep_err = spot_check_mount_attestation(
        signed_manifest, clean_records, broken_reextract, sample_k=2, seed=0
    )
    assert rep_err.passed is False
    assert len(rep_err.cosine_failures) == 2


def test_kv_poisoning_sentinel_nonfinite_extreme_spike_and_unfitted_r_norms_resistance() -> None:
    rng = np.random.default_rng(2026)
    cal_k = np.clip(rng.normal(4.0, 0.25, size=(64, 64)).astype(np.float32), 2.5, 5.5)
    cal_r = np.clip(rng.normal(0.45, 0.04, size=(64, 64)).astype(np.float32), 0.2, 0.75)

    # fit() must reject NaN/Inf clean calibration arrays.
    bad_cal = cal_k.copy()
    bad_cal[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        KVPoisoningSentinel().fit(bad_cal)

    sentinel_fit = KVPoisoningSentinel().fit(cal_k, cal_r)

    # NaN, +Inf, -Inf, and float32-squaring-overflow finite spike (1e20) must ALL be caught with finite scores!
    for label, poison_val in [("nan", np.nan), ("pos_inf", np.inf), ("neg_inf", -np.inf), ("1e20", np.float32(1e20))]:
        k_test = cal_k[:16].copy()
        k_test[3, 0] = poison_val
        rep = sentinel_fit.scan(k_test, r_norms=cal_r[:16])
        assert 3 in rep.flagged_block_ids, f"Failed to flag {label} poison"
        assert rep.is_clean is False
        assert all(math.isfinite(v) for v in rep.scores.values())
        assert json.dumps(rep.to_dict(), allow_nan=False)

    # A single NaN block in unfitted mode must NOT blind the sentinel to other poisoned blocks!
    k_blind = cal_k[:16].copy()
    k_blind[0, 0] = np.nan
    k_blind[5, 0] = np.float32(50.0)
    rep_blind = KVPoisoningSentinel().scan(k_blind)
    assert 0 in rep_blind.flagged_block_ids
    assert 5 in rep_blind.flagged_block_ids

    # Fitted on k_norms only, yet poisoned r_norms passed at scan time must STILL be detected!
    sentinel_k_only = KVPoisoningSentinel().fit(cal_k)
    r_pois = cal_r[:16].copy()
    r_pois[4, 0] = np.float32(50.0)
    rep_r = sentinel_k_only.scan(cal_k[:16], r_norms=r_pois)
    assert 4 in rep_r.flagged_block_ids

    # compute_auroc must reject non-finite scores.
    with pytest.raises(ValueError, match="finite"):
        compute_auroc([0, 1], [0.1, float("nan")])
