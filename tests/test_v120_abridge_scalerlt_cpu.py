"""KVHawk v1.2.0 Play 2 — CPU unit tests for AbridgeKV (KVH-268) + RIPE-Negative (KVH-269) + ScaleRLT (KVH-270).

Covers:
  - Strict ZERO_TORCH_OK import hygiene (`torch` and `triton` never imported)
  - `RIPENegativePolicy` deepest-plane protection & `RIPENegativeViolationError` enforcement
  - `AbridgeKVPlan` compression ratio & 3-bit memory accounting math
  - Dense 3-bit bit-packing & groupwise KV quantization roundtrip
  - `PauseTokenCompactor` span compaction, `.kvimage` 3-bit export/load, and SHA-256 tamper detection
  - `detect_wait_loop_stats` mid-CoT Wait-loop bloat detection
  - `ScaleRLTCoWRollout` deferred CoW `N=32` branch spawning, lazy delta commit, rollback, and exact log-prob parity
"""
from __future__ import annotations

import math
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from kvhawk.abridge_kv import (
    ABRIDGE_KV_SCHEMA,
    ABRIDGE_KVIMAGE_SCHEMA,
    SCALERLT_COW_SCHEMA,
    AbridgeKVPlan,
    PauseTokenCompactor,
    RIPENegativePolicy,
    RIPENegativeViolationError,
    ScaleRLTCoWRollout,
    dequantize_3bit_kv_numpy,
    detect_wait_loop_stats,
    pack_3bit_bytes,
    quantize_3bit_kv_numpy,
    unpack_3bit_bytes,
)


def test_zero_torch_ok() -> None:
    """`kvhawk.abridge_kv` MUST remain strictly ZERO_TORCH_OK at module load."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules


def test_ripe_negative_policy_enforces_deepest_plane_invariant() -> None:
    policy = RIPENegativePolicy(num_layers=36, deepest_plane_fraction=0.25, sink_tokens=4)
    # Deepest 25% of 36 layers = layers 27..35 (9 layers)
    assert policy.protected_layers == tuple(range(27, 36))
    assert not policy.is_protected_layer(0)
    assert not policy.is_protected_layer(26)
    assert policy.is_protected_layer(27)
    assert policy.is_protected_layer(35)
    assert sum(policy.layer_protection_mask()) == 9

    # Non-protected layers allow recency_only if requested
    policy.validate_eviction_request(10, "recency_only")
    # Protected deepest-plane layers MUST raise RIPENegativeViolationError on recency_only
    with pytest.raises(RIPENegativeViolationError, match="RIPE-Negative"):
        policy.validate_eviction_request(27, "recency_only")
    with pytest.raises(RIPENegativeViolationError, match="RIPE-Negative"):
        policy.validate_eviction_request(35, "recency_only")

    # Protected layers allow learned_pause_compact / salient_anchor / full_preserve
    policy.validate_eviction_request(35, "learned_pause_compact")
    policy.validate_eviction_request(35, "salient_anchor")
    # Explicit ablation override is permitted only when opted in
    policy.validate_eviction_request(35, "recency_only", allow_ablation_override=True)


def test_3bit_bitpacking_and_quantize_roundtrip() -> None:
    rng = np.random.default_rng(42)
    q = rng.integers(0, 8, size=(2, 17, 128), dtype=np.uint8)
    packed = pack_3bit_bytes(q)
    expected_bytes = ((q.size + 7) // 8) * 3
    assert len(packed) == expected_bytes
    unpacked = unpack_3bit_bytes(packed, q.shape)
    assert np.array_equal(unpacked, q)

    x = rng.standard_normal((2, 32, 128)).astype(np.float32)
    p_bytes, mins, scales, shape = quantize_3bit_kv_numpy(x, group_size=64)
    x_hat = dequantize_3bit_kv_numpy(p_bytes, mins, scales, shape, group_size=64)
    assert x_hat.shape == x.shape
    cos = float(np.dot(x.ravel(), x_hat.ravel()) / (np.linalg.norm(x) * np.linalg.norm(x_hat)))
    assert cos > 0.96


def test_abridge_kv_plan_accounting() -> None:
    policy = RIPENegativePolicy(num_layers=36, deepest_plane_fraction=0.25)
    compactor = PauseTokenCompactor(policy, num_pause_tokens=16, group_size=64)
    plan = compactor.build_plan(
        num_kv_heads=2,
        head_dim=128,
        source_span_start=32,
        source_span_end=288,  # 256-token span -> 16 pause tokens (16x token ratio)
        protected_layer_policy="salient_anchor",
        protected_anchor_tokens=64,
        model_id="Qwen/Qwen2.5-3B-Instruct",
    )
    assert plan.source_span_len == 256
    assert math.isclose(plan.token_compression_ratio, 16.0, rel_tol=1e-6)
    assert len(plan.protected_layers) == 9
    assert len(plan.non_protected_layers) == 27
    # 3-bit + pause compression should give > 20x memory reduction over BF16 full span
    assert plan.memory_compression_ratio > 20.0
    d = plan.to_dict()
    assert d["schema"] == ABRIDGE_KV_SCHEMA
    restored = AbridgeKVPlan.from_dict(d)
    assert restored == plan


def test_pause_token_compactor_and_kvimage_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    num_layers, h_kv, span_len, d = 8, 2, 128, 128
    policy = RIPENegativePolicy(num_layers=num_layers, deepest_plane_fraction=0.25, sink_tokens=4)
    compactor = PauseTokenCompactor(policy, num_pause_tokens=16, group_size=64)
    plan = compactor.build_plan(
        num_kv_heads=h_kv,
        head_dim=d,
        source_span_start=0,
        source_span_end=span_len,
        protected_layer_policy="salient_anchor",
        protected_anchor_tokens=32,
        model_id="test-model",
    )

    layers_kv = {
        l: (
            rng.standard_normal((h_kv, span_len, d)).astype(np.float32),
            rng.standard_normal((h_kv, span_len, d)).astype(np.float32),
        )
        for l in range(num_layers)
    }

    # Verify RIPE-Negative blocks naive recency_only across all layers
    with pytest.raises(RIPENegativeViolationError):
        compactor.compact_all_layers_numpy(layers_kv, plan, eviction_mode="recency_only")

    compacted = compactor.compact_all_layers_numpy(layers_kv, plan, eviction_mode="learned_pause_compact")
    for l in range(num_layers):
        k_c, v_c = compacted[l]
        if policy.is_protected_layer(l):
            assert k_c.shape == (h_kv, 32, d)
            assert v_c.shape == (h_kv, 32, d)
        else:
            assert k_c.shape == (h_kv, 16, d)
            assert v_c.shape == (h_kv, 16, d)

    out_img = tmp_path / "abridge_test.kvimage"
    manifest = compactor.export_kvimage(compacted, plan, out_img, metadata={"run": "unit_test"})
    assert manifest["schema"] == ABRIDGE_KVIMAGE_SCHEMA
    assert out_img.is_file()

    loaded_manifest, loaded_layers = PauseTokenCompactor.load_kvimage(out_img)
    assert loaded_manifest["aggregate_sha256"] == manifest["aggregate_sha256"]
    assert len(loaded_layers) == num_layers
    for l in range(num_layers):
        orig_k, orig_v = compacted[l]
        rec_k, rec_v = loaded_layers[l]
        assert rec_k.shape == orig_k.shape
        cos_k = float(np.dot(orig_k.ravel(), rec_k.ravel()) / (np.linalg.norm(orig_k) * np.linalg.norm(rec_k)))
        cos_v = float(np.dot(orig_v.ravel(), rec_v.ravel()) / (np.linalg.norm(orig_v) * np.linalg.norm(rec_v)))
        assert cos_k > 0.96
        assert cos_v > 0.96

    # Tamper detection: corrupt 1 byte in layer_000_k.q3 and verify load_kvimage rejects it
    tampered = tmp_path / "tampered.kvimage"
    with tarfile.open(out_img, "r") as src_tf, tarfile.open(tampered, "w") as dst_tf:
        for member in src_tf.getmembers():
            data = src_tf.extractfile(member).read()  # type: ignore[union-attr]
            if member.name == "layers/layer_000_k.q3":
                ba = bytearray(data)
                ba[0] ^= 0xFF
                data = bytes(ba)
            import io

            info = tarfile.TarInfo(name=member.name)
            info.size = len(data)
            dst_tf.addfile(info, io.BytesIO(data))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        PauseTokenCompactor.load_kvimage(tampered)


def test_wait_loop_detector() -> None:
    clean = "Step 1: Project Alpha uses relay node B7. Step 2: Node B7 maps to token 419. Answer: 419."
    bloated = (
        "Step 1: Project Alpha uses relay... Wait, let me re-check the relay node. "
        "Hold on, did I miss the earlier clue? Wait, let me double-check the mapping. "
        "Actually, wait, let me re-check the relay node again because I forgot the code. "
        "Wait, let me re-check the relay node again because I forgot the code."
    )
    s_clean = detect_wait_loop_stats(clean)
    s_bloated = detect_wait_loop_stats(bloated)
    assert not s_clean.loop_detected
    assert s_clean.wait_trigger_count == 0
    assert s_bloated.loop_detected
    assert s_bloated.wait_trigger_count >= 5
    assert s_bloated.estimated_bloat_fraction > 0.35


def test_scalerlt_cow_rollout_n32_and_logprob_parity() -> None:
    rng = np.random.default_rng(7)
    # Qwen2.5-3B geometry: 36 layers, 2 kv heads, 128 head_dim -> BF16 = 36 * 2 * 2 * 128 * 2 = 36,864 B/tok
    bf16_bpt = 36_864
    kv3bit_bpt = 7_200
    base_tokens = 1024
    bf16_base_bytes = base_tokens * bf16_bpt
    # Compressed 3-bit AbridgeKV base slab (e.g. 24x smaller)
    abridged_slab = rng.integers(0, 255, size=(1_500_000,), dtype=np.uint8)

    rlt = ScaleRLTCoWRollout(bf16_bytes_per_token=bf16_bpt, kv3bit_bytes_per_token=kv3bit_bpt)
    rlt.mount_abridged_base(
        "abridge_base_v1",
        {"base_kvimage": abridged_slab},
        base_tokens=base_tokens,
        bf16_uncompressed_bytes=bf16_base_bytes,
        abridged_3bit_bytes=int(abridged_slab.nbytes),
    )

    branches = rlt.spawn_rollouts(n_branches=32, prefix="rlt")
    assert len(branches) == 32

    # Before any branch writes, private delta bytes MUST be 0 (deferred CoW)
    acct0 = rlt.memory_accounting()
    assert acct0["schema"] == SCALERLT_COW_SCHEMA
    assert acct0["active_branches"] == 32
    assert acct0["private_delta_bytes"] == 0
    assert acct0["shared_base_bytes"] == int(abridged_slab.nbytes)
    assert acct0["zero_base_duplication"] is True
    assert acct0["vram_reduction_x"] > 500.0

    # Each branch commits 2 deferred decode steps (16 tokens each) with exact logprob parity
    first_commits: dict[str, str] = {}
    for b_idx, bid in enumerate(branches):
        for step in range(2):
            delta = rng.integers(0, 255, size=(16 * kv3bit_bpt,), dtype=np.uint8)
            lp = rng.uniform(-4.0, -0.01, size=(16,))
            res = rlt.commit_deferred_step(
                bid,
                step,
                delta,
                delta_tokens=16,
                logprobs_cow=lp,
                logprobs_ref=lp.copy(),  # exact parity
            )
            if step == 0:
                first_commits[bid] = res["commit_id"]

    acct1 = rlt.memory_accounting()
    assert acct1["private_delta_bytes"] == 32 * 2 * 16 * kv3bit_bpt
    assert acct1["vram_reduction_x"] > 100.0

    parity = rlt.logprob_parity_report(atol=1e-5)
    assert parity["num_compared_tokens"] == 32 * 32
    assert parity["max_abs_diff"] == 0.0
    assert parity["exact_parity_pass"] is True

    # Rollback branch 0 to step 0 and drop branch 1 -> private delta bytes shrink cleanly
    rlt.rollback_branch(branches[0], first_commits[branches[0]])
    rlt.drop_branch(branches[1])
    acct2 = rlt.memory_accounting()
    assert acct2["active_branches"] == 31
    assert acct2["private_delta_bytes"] == (30 * 2 + 1) * 16 * kv3bit_bpt
