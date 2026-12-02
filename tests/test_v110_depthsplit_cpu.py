"""KVHawk v1.1.0 Sprint 3 — CPU unit tests for Zero-Training CoMem-DepthSplit [j:L] (KVH-232).

Covers:
  - Strict ZERO_TORCH_OK import hygiene (`torch` and `triton` never imported)
  - `DepthSplitPlan` layer-skip math across `j in {0, 7, 14, 18, 21}` (`L = 28`)
  - `DepthSplitCache` incremental `h_j` accumulation, compaction, and custom `cat_fn`
  - 1-hop & silent 2-hop Depth-Split planning (`delta_tokens_for_lower == 1` on Hop 1, `0` on Hop 2)
  - End-to-end 2-hop `MidSentencePageInController` + `DepthSplitCache` orchestration
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from kvhawk.decode_time_retrieval import (
    DepthSplitCache,
    DepthSplitPlan,
    KVRescueConfig,
    KVRescueGuard,
    LOCKSSVDIndex,
    MidSentencePageInController,
)


def test_zero_torch_ok() -> None:
    """`DepthSplitCache` and `DepthSplitPlan` must remain strictly ZERO_TORCH_OK."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules


@pytest.mark.parametrize(
    ("j", "expected_exec", "expected_speedup"),
    [
        (0, 28, 1.0),
        (7, 21, 28.0 / 21.0),
        (14, 14, 2.0),
        (18, 10, 2.8),
        (21, 7, 4.0),
    ],
)
def test_depth_split_plan_layer_math(j: int, expected_exec: int, expected_speedup: float) -> None:
    plan = DepthSplitPlan(
        split_layer=j,
        num_layers=28,
        live_tail_tokens=80,
        delta_tokens_for_lower=0 if j == 0 else 1,
        page_ids=["inrepo_00"],
        virtual_pos_start=8576,
        hop_index=1,
    )
    assert plan.skipped_layers == j
    assert plan.executed_upper_layers == expected_exec
    assert plan.active_layer_range == (j, 28)
    assert math.isclose(plan.layer_compute_fraction, expected_exec / 28.0, rel_tol=1e-6)
    assert math.isclose(plan.theoretical_seam_speedup_x, expected_speedup, rel_tol=1e-6)


def test_depth_split_cache_validation() -> None:
    with pytest.raises(ValueError, match="num_layers"):
        DepthSplitCache(split_layer=0, num_layers=0)
    with pytest.raises(ValueError, match="split_layer"):
        DepthSplitCache(split_layer=-1, num_layers=28)
    with pytest.raises(ValueError, match="split_layer"):
        DepthSplitCache(split_layer=28, num_layers=28)

    cache = DepthSplitCache(split_layer=14, num_layers=28)
    with pytest.raises(RuntimeError, match="empty"):
        cache.get_concatenated()
    with pytest.raises(ValueError, match="n_tokens"):
        cache.append_hidden(np.zeros((1, 0, 64), dtype=np.float32))


def test_depth_split_cache_accumulation_and_silent_2hop_reuse() -> None:
    rng = np.random.default_rng(2026)
    d_model = 128
    cache = DepthSplitCache(split_layer=14, num_layers=28)

    # 1. Initial prompt prefill (72 tokens)
    h_prompt = rng.standard_normal((1, 72, d_model)).astype(np.float32)
    assert cache.append_hidden(h_prompt) == 72
    assert cache.num_chunks == 1

    # 2. Five pre-trigger decode tokens (steps 0..4)
    step_chunks = [rng.standard_normal((1, 1, d_model)).astype(np.float32) for _ in range(5)]
    for i, ch in enumerate(step_chunks):
        assert cache.append_hidden(ch) == 73 + i
    assert cache.cached_tokens == 77
    assert cache.num_chunks == 6

    # 3. Trigger fires on token 5 (live tail now has 72 + 6 = 78 tokens; token 5 not yet in [0:14))
    plan1 = cache.plan_seam_refresh(
        live_tail_tokens=78,
        page_ids=["hop_a_00"],
        virtual_pos_start=8576,
    )
    assert plan1.hop_index == 1
    assert plan1.delta_tokens_for_lower == 1
    assert plan1.skipped_layers == 14
    assert plan1.executed_upper_layers == 14

    # Run [0:14) on the 1 delta token and append to DepthSplitCache
    h_delta = rng.standard_normal((1, 1, d_model)).astype(np.float32)
    assert cache.append_hidden(h_delta) == 78

    h_all_1 = cache.get_concatenated()
    assert h_all_1.shape == (1, 78, d_model)
    # Compaction invariant: subsequent hops read in O(1) with 1 chunk
    assert cache.num_chunks == 1
    np.testing.assert_allclose(h_all_1[:, :72, :], h_prompt)
    np.testing.assert_allclose(h_all_1[:, 77:78, :], h_delta)

    # 4. Silent Hop 2: ZERO extra output tokens -> live_tail_tokens is STILL 78!
    plan2 = cache.plan_seam_refresh(
        live_tail_tokens=78,
        page_ids=["hop_b_00"],
        virtual_pos_start=8450,
    )
    assert plan2.hop_index == 2
    assert plan2.delta_tokens_for_lower == 0
    assert cache.hop_count == 2
    assert len(cache.plans) == 2

    # Exact same h_j tensor reused without recomputing [0:14)
    h_all_2 = cache.get_concatenated()
    assert h_all_2 is h_all_1

    # Reset clears all state
    cache.reset()
    assert cache.cached_tokens == 0
    assert cache.hop_count == 0
    assert cache.plans == []


def test_depth_split_custom_cat_fn_and_stall_projection() -> None:
    cache = DepthSplitCache(split_layer=18, num_layers=28)
    calls = 0

    def fake_torch_cat(chunks: list[np.ndarray]) -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.concatenate(chunks, axis=1)

    cache.append_hidden(np.ones((1, 10, 32), dtype=np.float32))
    cache.append_hidden(np.full((1, 2, 32), 2.0, dtype=np.float32))
    merged = cache.get_concatenated(cat_fn=fake_torch_cat)
    assert calls == 1
    assert merged.shape == (1, 12, 32)
    # Second call uses compacted single chunk -> no extra cat
    _ = cache.get_concatenated(cat_fn=fake_torch_cat)
    assert calls == 1

    # Monotonic latency reduction as split_layer j increases
    stalls = []
    for j in (0, 7, 14, 18, 21):
        c = DepthSplitCache(split_layer=j, num_layers=28)
        est = c.estimate_stall_ms(full_seam_ms=71.2, full_page_in_ms=21.6, scoring_ms=0.29)
        stalls.append(est["total_stall_ms"])
    assert stalls == sorted(stalls, reverse=True)
    # j=14 should cut ~50% off the 93.09 ms j=0 baseline (~46.7 ms)
    assert 44.0 < stalls[2] < 49.0


def test_silent_2hop_controller_plus_depth_split_no_duplicate_mounts() -> None:
    rng = np.random.default_rng(99)
    dim = 128
    idx = LOCKSSVDIndex(rank=4)

    # Construct orthogonal subspaces for file_A, file_B, and 6 distractors
    q_mat, _ = np.linalg.qr(rng.standard_normal((dim, 32)).astype(np.float32))
    vec_a = q_mat[:, 0]
    vec_b = q_mat[:, 1]
    idx.add_page("hop_a_0", "router_shim.py", np.outer(rng.standard_normal(64), vec_a) + 0.01 * rng.standard_normal((64, dim)))
    idx.add_page("hop_b_0", "codec_constants.py", np.outer(rng.standard_normal(64), vec_b) + 0.01 * rng.standard_normal((64, dim)))
    for k in range(6):
        vk = q_mat[:, 2 + k]
        idx.add_page(f"dist_{k}", f"dist_{k}.py", np.outer(rng.standard_normal(64), vk) + 0.01 * rng.standard_normal((64, dim)))

    guard = KVRescueGuard(KVRescueConfig(max_page_ins=2, min_tokens_before_page_in=1))
    ctrl = MidSentencePageInController(idx, guard, top_k_pages=1)
    ds = DepthSplitCache(split_layer=14, num_layers=28)
    ds.append_hidden(np.zeros((1, 80, dim), dtype=np.float32))

    # Hop 1 mounts file_A
    ev1 = ctrl.plan_page_in(vec_a, current_virtual_pos=8704, step_idx=4, trigger_reason="semantic_cue")
    assert ev1 is not None and ev1.page_ids == ["hop_a_0"]
    p1 = ds.plan_seam_refresh(live_tail_tokens=80, page_ids=ev1.page_ids, virtual_pos_start=8641)
    assert p1.hop_index == 1 and p1.delta_tokens_for_lower == 0

    # Silent Hop 2 mounts file_B (never re-mounts file_A even if query has residual file_A energy)
    ev2 = ctrl.plan_page_in(0.8 * vec_a + 0.6 * vec_b, current_virtual_pos=8641, step_idx=4, trigger_reason="silent_hop2")
    assert ev2 is not None and ev2.page_ids == ["hop_b_0"]
    p2 = ds.plan_seam_refresh(live_tail_tokens=80, page_ids=ev2.page_ids, virtual_pos_start=8578)
    assert p2.hop_index == 2 and p2.delta_tokens_for_lower == 0
    assert ctrl.mounted_page_ids == {"hop_a_0", "hop_b_0"}
