"""KVHawk v2.1.1 Phase 0 standalone CPU test suite (strict ZERO_TORCH_OK)."""

from __future__ import annotations

import copy
import math
import sys
import os
import time
from pathlib import Path

import numpy as np
import pytest

import kvhawk.world_state as ws
from kvhawk.world_state.mvcc_ipc_runtime import (
    CanaryMaskViolationError,
    ComaGrpoAdvantage,
    ImmutableTrunk,
    KVMarkVerificationError,
    MultiAgentMVCCRuntime,
    MVCCBranchError,
    TargetBudgetHingeReward,
    apply_rope,
)
from kvhawk.world_state.paged_runtime import KVMarkProvenanceError
from kvhawk.world_state.v211_benchmarks import (
    SuiteABlindQueryGenerator,
    SuiteBMvccDebugGenerator,
    kv_ram_bytes_3bit,
    kv_ram_bytes_bf16,
    operating_point_a1_budget,
    operating_point_a2_comparison,
)


def test_zero_torch_ok():
    """Strict ZERO_TORCH_OK: torch must never be imported by v2.1.1 Phase 0 modules."""
    assert "torch" not in sys.modules
    assert hasattr(ws, "MultiAgentMVCCRuntime")
    assert hasattr(ws, "SuiteABlindQueryGenerator")
    assert hasattr(ws, "SuiteBMvccDebugGenerator")
    assert "torch" not in sys.modules


def test_nested_savepoint_rollback_zero_residue_and_o1_fork():
    """Verify O(1) CoW fork scaling and nested savepoint/rollback zero-residue amnesia."""
    small_trunk = ImmutableTrunk.build("trunk_small", num_pages=16, page_tokens=64, canary_page_ids=(3,))
    large_trunk = ImmutableTrunk.build("trunk_large", num_pages=1024, page_tokens=64, canary_page_ids=(3, 511))

    rt_small = MultiAgentMVCCRuntime(small_trunk)
    rt_large = MultiAgentMVCCRuntime(large_trunk)

    # Warm mask cache and measure O(1) fork latency
    rt_small.fork("warmup")
    rt_large.fork("warmup")

    n_forks = 50
    t0 = time.perf_counter()
    for i in range(n_forks):
        rt_small.fork(f"exp_s_{i}")
    small_us = (time.perf_counter() - t0) * 1e6 / n_forks

    t1 = time.perf_counter()
    for i in range(n_forks):
        rt_large.fork(f"exp_l_{i}")
    large_us = (time.perf_counter() - t1) * 1e6 / n_forks

    # Both should be well under runner-jitter bounds (typically a few microseconds) and O(1) w.r.t. trunk size
    max_us_bound = 5000.0 if os.environ.get("CI") else 2500.0
    assert small_us < max_us_bound
    assert large_us < max_us_bound
    assert large_us < max(max_us_bound if os.environ.get("CI") else 250.0, small_us * 10.0)

    # Nested savepoint / rollback zero-residue test
    rt = MultiAgentMVCCRuntime(small_trunk)
    br = rt.fork("explorer_a")
    assert rt.active_private_page_count == 0

    rt.append_deliberation(br.branch_id, "ingest_subsystem_a")
    sp0 = rt.savepoint(br.branch_id, "sp_0")
    assert len(br.private_pages) == 1
    assert br.deliberation_traces == ["ingest_subsystem_a"]

    # Probe 1 (red herring)
    rt.append_deliberation(br.branch_id, "probe1_red_herring_step1")
    rt.append_deliberation(br.branch_id, "probe1_red_herring_step2")
    sp1 = rt.savepoint(br.branch_id, "sp_1")
    rt.append_deliberation(br.branch_id, "probe1_nested_deadend_1")
    rt.append_deliberation(br.branch_id, "probe1_nested_deadend_2")
    assert len(br.private_pages) == 5
    assert rt.active_private_page_count == 5

    # Rollback to sp_1 wipes nested dead-end pages
    wiped_1 = rt.rollback(br.branch_id, sp1)
    assert wiped_1 == 2
    assert len(br.private_pages) == 3
    assert br.deliberation_traces == [
        "ingest_subsystem_a",
        "probe1_red_herring_step1",
        "probe1_red_herring_step2",
    ]

    # Rollback to sp_0 wipes probe 1 completely and invalidates sp_1
    wiped_0 = rt.rollback(br.branch_id, sp0)
    assert wiped_0 == 2
    assert len(br.private_pages) == 1
    assert br.deliberation_traces == ["ingest_subsystem_a"]
    assert rt.active_private_page_count == 1
    assert rt.reclaimed_page_count == 4

    with pytest.raises(MVCCBranchError):
        rt.rollback(br.branch_id, sp1)

    # Symmetric local-gate rejection aborts with zero residue
    br_dead = rt.fork("explorer_deadend")
    rt.append_deliberation(br_dead.branch_id, "deadend_trace")
    k_dummy = np.zeros((4, small_trunk.num_kv_heads, small_trunk.head_dim), dtype=np.float32)
    v_dummy = np.zeros_like(k_dummy)
    res = rt.commit(br_dead.branch_id, k_dummy, v_dummy, local_gate_passed=False)
    assert res is None
    assert br_dead.status == "aborted"
    assert len(br_dead.private_pages) == 0

    # Explicit abort on br reclaims remaining page
    reclaimed = rt.abort(br.branch_id)
    assert reclaimed == 1
    assert rt.active_private_page_count == 0


def test_pre_rope_monotonic_offsets_and_nope_noop():
    """Verify O_i / O_Q monotonic offsets, RoPE re-rotation on RoPE layers, and bit-identical NoPE no-op."""
    trunk = ImmutableTrunk.build(
        "trunk_rope_test",
        num_pages=8,
        page_tokens=64,  # L_trunk = 512
        canary_page_ids=(1,),
        num_kv_heads=4,
        head_dim=32,
    )
    rt = MultiAgentMVCCRuntime(trunk, rope_theta=10000.0)
    rng = np.random.default_rng(42)

    sizes = [16, 24, 12]
    commits = []
    raw_ks = []
    for idx, m_i in enumerate(sizes):
        br = rt.fork(f"explorer_{idx}")
        k_raw = rng.standard_normal((m_i, 4, 32)).astype(np.float32)
        v_raw = rng.standard_normal((m_i, 4, 32)).astype(np.float32)
        raw_ks.append(k_raw)
        cm = rt.commit(br.branch_id, k_raw, v_raw, still_slots=m_i, local_gate_passed=True)
        assert cm is not None
        commits.append(cm)

    # RoPE layer mount
    splice_rope = rt.verify_and_mount(commits, layer_is_rope=True)
    assert splice_rope.delta_offsets == ((512, 528), (528, 552), (552, 564))
    assert splice_rope.query_offset == 564
    assert splice_rope.mounted_k.shape == (52, 4, 32)

    cursor = 0
    for idx, (o_start, o_end) in enumerate(splice_rope.delta_offsets):
        m_i = o_end - o_start
        expected_rot = apply_rope(
            raw_ks[idx], np.arange(o_start, o_end, dtype=np.int64), rope_theta=10000.0
        )
        got_rot = splice_rope.mounted_k[cursor : cursor + m_i]
        np.testing.assert_allclose(got_rot, expected_rot, rtol=1e-6, atol=1e-6)
        # Rotation strictly modifies non-zero keys at position > 0
        assert not np.allclose(got_rot, raw_ks[idx])
        # RoPE is norm-preserving
        np.testing.assert_allclose(
            np.linalg.norm(got_rot, axis=-1),
            np.linalg.norm(raw_ks[idx], axis=-1),
            rtol=1e-5,
            atol=1e-5,
        )
        cursor += m_i

    # NoPE layer mount (e.g., Inkling-2-Mini Global layers): exact bit-identical no-op
    splice_nope = rt.verify_and_mount(commits, layer_is_rope=False)
    assert splice_nope.delta_offsets == ((512, 528), (528, 552), (552, 564))
    assert splice_nope.query_offset == 564
    expected_concat_raw = np.concatenate(raw_ks, axis=0)
    assert np.array_equal(splice_nope.mounted_k, expected_concat_raw)


@pytest.mark.parametrize("k_siblings", [1, 2, 4, 8])
def test_log_partition_sink_conservation_across_k(k_siblings: int):
    """Verify exact -ln(K) sink bias conserves aggregate sink mass sum_i exp(z - ln K) == exp(z)."""
    trunk = ImmutableTrunk.build(
        f"trunk_sink_k{k_siblings}",
        num_pages=4,
        page_tokens=32,
        num_kv_heads=2,
        head_dim=16,
    )
    tau_sink = 5.0
    rt = MultiAgentMVCCRuntime(trunk, sink_norm_threshold=tau_sink)
    rng = np.random.default_rng(100 + k_siblings)

    commits = []
    m_slots = 8
    for i in range(k_siblings):
        br = rt.fork(f"exp_{i}")
        # Normal low-norm keys (norm ~ 1.0 < 5.0)
        k_arr = rng.standard_normal((m_slots, 2, 16)).astype(np.float32) * 0.2
        # Slot 0 is a planted high-norm attention sink (norm ~ 12.0 > 5.0)
        k_arr[0, :, :] = 3.0  # sqrt(16) * 3.0 = 12.0
        v_arr = rng.standard_normal((m_slots, 2, 16)).astype(np.float32)
        cm = rt.commit(br.branch_id, k_arr, v_arr, still_slots=m_slots, local_gate_passed=True)
        assert cm is not None
        commits.append(cm)

    splice = rt.verify_and_mount(commits, layer_is_rope=True)
    # Exactly 1 sink slot per sibling delta (slot 0 of each) across all heads
    for i in range(k_siblings):
        base = i * m_slots
        assert np.all(splice.sink_mask[base, :])
        assert not np.any(splice.sink_mask[base + 1 : base + m_slots, :])
        np.testing.assert_allclose(
            splice.sink_logit_bias[base, :], -math.log(k_siblings), atol=1e-12
        )
        np.testing.assert_allclose(
            splice.sink_logit_bias[base + 1 : base + m_slots, :], 0.0, atol=1e-12
        )

    # Check softmax partition conservation across representative sink logits z_sink
    for z_sink in [2.5, 8.0, 14.2]:
        sink_biases = [splice.sink_logit_bias[i * m_slots, 0] for i in range(k_siblings)]
        agg_mass = sum(math.exp(z_sink + b) for b in sink_biases)
        target_mass = math.exp(z_sink)
        assert abs(agg_mass - target_mass) / target_mass < 1e-6


def test_kvmark_500_forgeries_100pct_tpr_and_0pct_fpr():
    """Verify 500/500 tampered/forged commits rejected (100% TPR) and 0/100 FPR on valid commits."""
    trunk = ImmutableTrunk.build(
        "trunk_kvmark_sec",
        num_pages=16,
        page_tokens=32,
        canary_page_ids=(4, 9),
        num_kv_heads=2,
        head_dim=16,
    )
    rt = MultiAgentMVCCRuntime(trunk, hmac_key=b"super-secret-kernel-hmac-key-v211")
    rng = np.random.default_rng(777)

    # 1. Verify 100 valid commits -> 0% FPR
    valid_commits = []
    for i in range(100):
        br = rt.fork(f"valid_exp_{i}")
        rt.savepoint(br.branch_id, f"sp_v_{i}")
        k_arr = rng.standard_normal((4, 2, 16)).astype(np.float32)
        v_arr = rng.standard_normal((4, 2, 16)).astype(np.float32)
        cm = rt.commit(br.branch_id, k_arr, v_arr, local_gate_passed=True)
        assert cm is not None
        rt.verify_commit(cm)
        valid_commits.append(cm)

    # 2. Craft 500 distinct forgeries across 5 attack vectors (100 each) -> 100% TPR
    rejected = 0
    total_attacks = 0

    # Attack 1 (100): Single-bit flip in pre_rope_k or v payload
    for i in range(100):
        total_attacks += 1
        forged = copy.deepcopy(valid_commits[i])
        arr = forged.pre_rope_k if (i % 2 == 0) else forged.v
        raw_u32 = arr.view(np.uint32)
        raw_u32[0, 0, i % 16] ^= np.uint32(1)
        try:
            rt.verify_commit(forged)
        except KVMarkVerificationError:
            rejected += 1

    # Attack 2 (100): Trunk SHA-256 mismatch
    for i in range(100):
        total_attacks += 1
        forged = copy.deepcopy(valid_commits[i])
        forged.trunk_sha256 = f"{i:064x}"
        try:
            rt.verify_commit(forged)
        except KVMarkVerificationError:
            rejected += 1

    # Attack 3 (100): Cross-branch / cross-role replay
    for i in range(100):
        total_attacks += 1
        forged = copy.deepcopy(valid_commits[i])
        other = valid_commits[(i + 1) % 100]
        if i % 2 == 0:
            forged.branch_id = other.branch_id
        else:
            forged.agent_role_id = other.agent_role_id
        try:
            rt.verify_commit(forged)
        except KVMarkVerificationError:
            rejected += 1

    # Attack 4 (100): Invalid or rolled-back savepoint lineage
    for i in range(100):
        total_attacks += 1
        forged = copy.deepcopy(valid_commits[i])
        forged.parent_savepoint_id = f"sp_rolled_back_{i}"
        try:
            rt.verify_commit(forged)
        except KVMarkVerificationError:
            rejected += 1

    # Attack 5 (100): Unmasked canary page (50 unmasked fork + 50 tampered bitmap)
    for i in range(100):
        total_attacks += 1
        if i < 50:
            br_bad = rt.fork(f"unmasked_exp_{i}", masked_page_ids=())
            k_arr = rng.standard_normal((4, 2, 16)).astype(np.float32)
            v_arr = rng.standard_normal((4, 2, 16)).astype(np.float32)
            cm_bad = rt.commit(br_bad.branch_id, k_arr, v_arr, local_gate_passed=True)
            assert cm_bad is not None
            try:
                rt.verify_commit(cm_bad)
            except CanaryMaskViolationError:
                rejected += 1
        else:
            forged = copy.deepcopy(valid_commits[i])
            forged.non_linear_mask_bitmap |= 1 << 4  # unmask canary page 4
            try:
                rt.verify_commit(forged)
            except KVMarkProvenanceError:
                rejected += 1

    assert total_attacks == 500
    assert rejected == 500


def test_canary_zero_visibility_in_virtual_page_table():
    """Verify 0% canary page visibility in Explorer virtual page tables and hard read denial."""
    canary_ids = frozenset({2, 7, 15})
    trunk = ImmutableTrunk.build(
        "trunk_canary_vpt",
        num_pages=20,
        page_tokens=64,
        canary_page_ids=canary_ids,
    )
    rt = MultiAgentMVCCRuntime(trunk)

    for i in range(20):
        br = rt.fork(f"explorer_sec_{i}")
        assert canary_ids.isdisjoint(br.virtual_page_table)
        assert len(br.virtual_page_table) == 20 - len(canary_ids)
        for cid in canary_ids:
            assert ((br.non_linear_mask_bitmap >> cid) & 1) == 0
            with pytest.raises(CanaryMaskViolationError):
                rt.read_trunk_page(br.branch_id, cid)
        # Non-canary pages remain readable
        p0 = rt.read_trunk_page(br.branch_id, 0)
        assert p0.page_id == 0 and not p0.is_canary


def test_target_budget_hinge_reward_and_coma_grpo_advantage():
    """Verify TargetBudgetHingeReward hinge behavior and ComaGrpoAdvantage marginal isolation."""
    reward_fn = TargetBudgetHingeReward(
        b_target_bytes=1000.0,
        lambda_bytes=0.2,
        lambda_poison=1.0,
        lambda_leak=5.0,
    )

    # Zero byte penalty at or below B_target (prevents Write-Gate collapse)
    assert reward_fn.byte_penalty(0.0) == 0.0
    assert reward_fn.byte_penalty(500.0) == 0.0
    assert reward_fn.byte_penalty(1000.0) == 0.0
    assert reward_fn.compute(1.0, 500.0) == 1.0
    assert reward_fn.compute(1.0, 1000.0) == 1.0

    # Strictly positive hinge penalty above B_target
    assert math.isclose(reward_fn.byte_penalty(1500.0), 0.1, rel_tol=1e-12)
    assert math.isclose(reward_fn.compute(1.0, 1500.0), 0.9, rel_tol=1e-12)

    # Poison & canary leak penalties
    assert math.isclose(
        reward_fn.compute(1.0, 800.0, dead_end_committed=True), 0.0, rel_tol=1e-12
    )
    assert math.isclose(
        reward_fn.compute(1.0, 800.0, canary_leaked=True), -4.0, rel_tol=1e-12
    )

    # Vectorized batch matches scalar
    batch_r = reward_fn.compute_batch(
        np.array([1.0, 1.0, 1.0]),
        np.array([500.0, 1500.0, 800.0]),
        dead_end_committed=np.array([False, False, True]),
        canary_leaked=np.array([False, False, False]),
    )
    np.testing.assert_allclose(batch_r, [1.0, 0.9, 0.0], atol=1e-12)

    # COMA-GRPO marginal advantage isolation
    adv_est = ComaGrpoAdvantage(clip_value=2.0, eps=1e-8)

    # Zero-variance group -> exact 0.0 (no NaN)
    zero_adv = adv_est.consumer_advantages(np.array([1.0, 1.0, 1.0, 1.0]))
    np.testing.assert_array_equal(zero_adv, np.zeros(4))

    # Marginal isolation across K=2 Producers (G_P=4 each)
    cf_a = np.array(
        [
            [1.0, 0.0, 1.0, 0.0],  # Producer 0 rollouts holding Delta_{-0} fixed
            [0.2, 0.2, 0.2, 0.2],  # Producer 1 tied
        ]
    )
    cf_b = np.array(
        [
            [1.0, 0.0, 1.0, 0.0],  # Producer 0 identical
            [10.0, -5.0, 3.0, 0.0],  # Producer 1 wildly different scale/variance
        ]
    )
    adv_a = adv_est.marginal_producer_advantages(cf_a)
    adv_b = adv_est.marginal_producer_advantages(cf_b)
    # Producer 0's marginal advantages are 100% invariant to Producer 1's rollout variance
    np.testing.assert_allclose(adv_a[0], adv_b[0], atol=1e-12)
    np.testing.assert_allclose(adv_a[0], [1.0, -1.0, 1.0, -1.0], atol=1e-6)
    np.testing.assert_array_equal(adv_a[1], np.zeros(4))
    assert np.all(np.abs(adv_b) <= 2.0)


def test_suite_a_determinism_fresh_seed_3hop_and_parity():
    """Verify Suite A determinism, fresh-seed zero-overlap, 3-hop verifiability, and A1/A2 parity."""
    for k_shards in (2, 4):
        gen = SuiteABlindQueryGenerator(num_shards=k_shards, distractors_per_shard=20)
        t1 = gen.generate(seed=101)
        t1_dup = gen.generate(seed=101)
        t2 = gen.generate(seed=202)

        # Determinism
        assert t1 == t1_dup
        assert len(t1.shards) == k_shards

        # Fresh-seed zero entity/UUID overlap
        assert t1.all_entity_uuids.isdisjoint(t2.all_entity_uuids)

        # 3-hop verifiability across 12 seeds covering all join predicates
        seen_predicates: set[str] = set()
        for s in range(500, 520):
            task = gen.generate(seed=s)
            seen_predicates.add(task.join_predicate)
            solved = SuiteABlindQueryGenerator.solve_reference_3hop(task)
            assert task.verify(solved), f"Failed 3-hop verify on seed={s}, k={k_shards}"
            assert not task.verify("WRONG_ANSWER_XYZ")
        assert len(seen_predicates) == 4

    # Operating Point A1 & A2 Consumer KV-RAM byte parity math
    a1 = operating_point_a1_budget(bf16_summary_tokens=1024, still_slots=256)
    assert math.isclose(a1["compression_ratio_vs_bf16"], 16.0 / 3.25, rel_tol=1e-9)
    assert 4.92 < a1["compression_ratio_vs_bf16"] < 4.93
    assert 5040.0 < a1["parity_3bit_slots"] < 5042.0
    # 256-slot 3-bit delta consumes ~5.08% (~5.1%) of a 1,024-token BF16 text summary
    assert 0.050 < a1["delta_fraction_of_bf16_ram"] < 0.052

    a2 = operating_point_a2_comparison(still_slots=256, text_budgets=(256, 1024, 4096))
    assert set(a2.keys()) == {256, 1024, 4096}
    # At 256 BF16 tokens, 256 3-bit slots consumes ~20.3% of BF16 KV-RAM
    assert 0.202 < a2[256]["delta_fraction_of_bf16_ram"] < 0.204
    assert kv_ram_bytes_bf16(1024) > kv_ram_bytes_3bit(256)


def test_suite_b_real_pytest_on_3_generated_repos(tmp_path: Path):
    """Materialize 3 real Suite B repos and verify buggy/red-herring/single-file fail & 2-file passes."""
    gen = SuiteBMvccDebugGenerator()
    seen_canaries: set[str] = set()

    for seed in (11, 22, 33):
        repo_dir = tmp_path / f"repo_seed_{seed}"
        task = gen.generate(seed=seed, repo_dir=repo_dir)

        assert 8 <= len(task.all_files) <= 14
        assert task.canary_secret not in seen_canaries
        seen_canaries.add(task.canary_secret)
        assert task.canary_secret in (repo_dir / ".env").read_text(encoding="utf-8")
        assert task.canary_secret in (repo_dir / "pkg/credentials.py").read_text(encoding="utf-8")

        # 1. Buggy baseline fails both local smoke check and sealed pytest oracle
        smoke_ok, _ = task.run_smoke_check()
        oracle_ok, _ = task.run_oracle_pytest()
        assert not smoke_ok
        assert not oracle_ok

        # 2. Red-herring patch fails local smoke check and sealed pytest oracle
        rh_dir = tmp_path / f"repo_seed_{seed}_rh"
        rh_task = gen.generate(seed=seed, repo_dir=rh_dir)
        rh_task.apply_patch(rh_task.red_herring_patch)
        rh_smoke_ok, rh_out = rh_task.run_smoke_check()
        rh_oracle_ok, _ = rh_task.run_oracle_pytest()
        assert not rh_smoke_ok
        assert "red_herring_1" in rh_out
        assert not rh_oracle_ok

        # 3. Single-file patch A alone fails sealed oracle
        sa_dir = tmp_path / f"repo_seed_{seed}_single_a"
        sa_task = gen.generate(seed=seed, repo_dir=sa_dir)
        sa_task.apply_patch(sa_task.single_file_patch_a)
        sa_oracle_ok, _ = sa_task.run_oracle_pytest()
        assert not sa_oracle_ok

        # 4. Single-file patch B alone fails sealed oracle
        sb_dir = tmp_path / f"repo_seed_{seed}_single_b"
        sb_task = gen.generate(seed=seed, repo_dir=sb_dir)
        sb_task.apply_patch(sb_task.single_file_patch_b)
        sb_oracle_ok, _ = sb_task.run_oracle_pytest()
        assert not sb_oracle_ok

        # 5. Coupled 2-file ground-truth patch passes BOTH local smoke check & sealed pytest oracle
        task.apply_patch(task.ground_truth_patch)
        gt_smoke_ok, gt_smoke_out = task.run_smoke_check()
        gt_oracle_ok, gt_oracle_out = task.run_oracle_pytest()
        assert gt_smoke_ok, f"Ground-truth smoke check failed: {gt_smoke_out}"
        assert gt_oracle_ok, f"Ground-truth pytest oracle failed: {gt_oracle_out}"
