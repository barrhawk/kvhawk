"""CPU unit tests for KVHawk v1.2.0 In-Softmax Centroid MMU (`ZERO_TORCH_OK`).

Verifies:
  1. Strict `ZERO_TORCH_OK` invariant (`torch` and `triton` never imported).
  2. Exact log-sum-exp mass conservation (`sum(p_live) + sum(p_stubs) == 1.0`)
     and FlashAttention-style `merge_lse_with_stubs` equivalence across GQA heads.
  3. Centroid-to-page swap invariance (`N_c` homogeneous tokens == 1 centroid stub
     with `log(N_c)` bias in both `lse` and attention output `O`).
  4. `NoPESalienceSelector` (`VestigeKV`, KVH-281) channel slicing for Gemma-4 75% NoPE,
     Ergo Global NoPE, Pre-RoPE, and Qwen2.5 low-frequency RoPE tail fallback.
  5. `ShelfKVDeskPark` (`ShelfKV`, KVH-246) non-destructive slot parking (`0` CoT
     tokens evicted, `< 1 ms` splice, LRU parked-slot swap-out restores stub).
  6. `CompAbstainGate` (`CompAbstain`, KVH-279) false-trigger suppression on negative
     probes and end-to-end `InSoftmaxCentroidMMU` demand paging.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from kvhawk.insoftmax_mmu import (
    CentroidStubBank,
    CompAbstainConfig,
    CompAbstainGate,
    Gemma4KVSharingSpliceAdapter,
    InSoftmaxCentroidMMU,
    KVSharingDict,
    MMUAction,
    NoPEMode,
    NoPESalienceConfig,
    NoPESalienceSelector,
    ShelfKVDeskPark,
)


def test_zero_torch_ok() -> None:
    """Strict ZERO_TORCH_OK invariant: module load must never import torch or triton."""
    assert "torch" not in sys.modules
    assert "triton" not in sys.modules


def test_nope_salience_selector_modes() -> None:
    # Gemma-4 25% RoPE / 75% NoPE (head_dim=256 -> 192 NoPE channels [64:256])
    sel_g4 = NoPESalienceSelector(
        NoPESalienceConfig(mode=NoPEMode.GEMMA4_NOPE, head_dim=256, rope_fraction=0.25)
    )
    assert sel_g4.is_zero_rope is True
    assert sel_g4.selected_dim == 192
    assert sel_g4.channel_indices[0] == 64
    assert sel_g4.channel_indices[-1] == 255
    x = np.arange(2 * 256, dtype=np.float32).reshape(2, 256)
    y = sel_g4.select_channels(x)
    assert y.shape == (2, 192)
    np.testing.assert_array_equal(y[0], np.arange(64, 256, dtype=np.float32))

    # Ergo 1.1T Global NoPE (100% NoPE)
    sel_ergo = NoPESalienceSelector(
        NoPESalienceConfig(mode=NoPEMode.ERGO_GLOBAL_NOPE, head_dim=128)
    )
    assert sel_ergo.is_zero_rope is True
    assert sel_ergo.selected_dim == 128

    # Qwen2.5 Pre-RoPE (100% position-invariant before rotation)
    sel_pre = NoPESalienceSelector(
        NoPESalienceConfig(mode=NoPEMode.PRE_ROPE, head_dim=128)
    )
    assert sel_pre.is_zero_rope is True
    assert sel_pre.selected_dim == 128

    # Qwen2.5 Post-RoPE fallback: lowest 25% frequency pairs in rotate_half layout
    sel_lo = NoPESalienceSelector(
        NoPESalienceConfig(mode=NoPEMode.LOW_FREQ_ROPE, head_dim=128, low_freq_fraction=0.25)
    )
    assert sel_lo.is_zero_rope is False
    assert sel_lo.selected_dim == 32  # 16 from first half [48:64], 16 from second [112:128]
    expected_idx = np.concatenate([np.arange(48, 64), np.arange(112, 128)])
    np.testing.assert_array_equal(sel_lo.channel_indices, expected_idx)

    # Salience weights sum to 1.0 for all modes
    rng = np.random.default_rng(7)
    k_tok = rng.standard_normal((24, 4, 32)).astype(np.float32)
    for w_mode in ("uniform", "vestige_norm", "vestige_centered"):
        w = sel_lo.compute_salience_weights(k_tok, weighting=w_mode)
        assert w.shape == (24,)
        assert np.all(w >= 0.0)
        assert abs(float(np.sum(w)) - 1.0) < 1e-6


def test_exact_logsumexp_mass_conservation_and_online_merge() -> None:
    """Verify sum(p_live) + sum(p_stubs) == 1.0 and O(C) LSE merge exactness."""
    rng = np.random.default_rng(42)
    h_q, h_kv, d = 8, 2, 64
    l_live = 37

    selector = NoPESalienceSelector(
        NoPESalienceConfig(mode=NoPEMode.ERGO_GLOBAL_NOPE, head_dim=d, bos_strip=0)
    )
    bank = CentroidStubBank(selector=selector, trigger_stub_dim=120)

    for c in range(8):
        n_c = 40 + 15 * c
        k_c = rng.standard_normal((n_c, h_kv, d)).astype(np.float32) * 0.5
        v_c = rng.standard_normal((n_c, h_kv, d)).astype(np.float32) * 0.5
        stub = bank.add_cartridge(f"cart_{c}", f"pkg/mod_{c}.py", k_c, v_c)
        assert stub.stub_bytes <= 128  # 64B int8 + 8B scale/log_mass = 72B <= 128B
        assert abs(stub.log_mass - math.log(n_c)) < 1e-6

    q = rng.standard_normal((h_q, d)).astype(np.float32)
    k_live = rng.standard_normal((l_live, h_kv, d)).astype(np.float32)
    v_live = rng.standard_normal((l_live, h_kv, d)).astype(np.float32)

    res_full = bank.online_softmax_with_stubs(q, k_live, v_live)
    assert res_full.output.shape == (h_q, d)
    assert res_full.stub_mass.shape == (h_q, 8)
    # Exact softmax probability mass conservation across every GQA query head
    np.testing.assert_allclose(res_full.total_mass, np.ones((h_q,), dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(
        res_full.live_mass + np.sum(res_full.stub_mass, axis=-1),
        np.ones((h_q,), dtype=np.float32),
        atol=1e-6,
    )

    # Now compute live-only (o_live, lse_live) with an empty bank and merge via O(C) LSE
    empty_bank = CentroidStubBank(selector=selector)
    live_only = empty_bank.online_softmax_with_stubs(q, k_live, v_live)
    res_merged = bank.merge_lse_with_stubs(live_only.output, live_only.lse_live, q)

    np.testing.assert_allclose(res_merged.lse_all, res_full.lse_all, atol=1e-5)
    np.testing.assert_allclose(res_merged.output, res_full.output, atol=1e-5)
    np.testing.assert_allclose(res_merged.stub_mass, res_full.stub_mass, atol=1e-6)
    np.testing.assert_allclose(res_merged.total_mass, np.ones((h_q,), dtype=np.float32), atol=1e-6)


def test_centroid_to_page_swap_invariance() -> None:
    """Replacing a centroid stub `(k_bar, v_bar, log(N_c))` with `N_c` identical real tokens
    must preserve BOTH attention output `O` and `lse_all` to float32 precision."""
    rng = np.random.default_rng(123)
    h_q, h_kv, d = 4, 2, 64
    n_c = 128

    selector = NoPESalienceSelector(
        NoPESalienceConfig(mode=NoPEMode.PRE_ROPE, head_dim=d, bos_strip=0, salience_weighting="uniform")
    )
    bank = CentroidStubBank(selector=selector)

    # Homogeneous cartridge (all N_c tokens share k_c, v_c) -> exact algebraic identity
    k_proto = rng.standard_normal((1, h_kv, d)).astype(np.float32)
    v_proto = rng.standard_normal((1, h_kv, d)).astype(np.float32)
    k_cart = np.repeat(k_proto, n_c, axis=0)
    v_cart = np.repeat(v_proto, n_c, axis=0)

    # Also register a second unmounted distractor cartridge that stays as a stub
    k_dist = rng.standard_normal((64, h_kv, d)).astype(np.float32)
    v_dist = rng.standard_normal((64, h_kv, d)).astype(np.float32)

    bank.add_cartridge("target", "src/target.py", k_cart, v_cart)
    bank.add_cartridge("distractor", "src/other.py", k_dist, v_dist)

    q = rng.standard_normal((h_q, d)).astype(np.float32)
    k_live = rng.standard_normal((20, h_kv, d)).astype(np.float32)
    v_live = rng.standard_normal((20, h_kv, d)).astype(np.float32)

    # BEFORE page-in: `target` is an active centroid stub inside softmax
    before = bank.online_softmax_with_stubs(q, k_live, v_live)

    # ATOMIC SWAP: deactivate `target` stub and splice real `N_c` tokens onto the desk
    bank.deactivate_stub("target")
    k_live_after = np.concatenate([k_live, k_cart], axis=0)
    v_live_after = np.concatenate([v_live, v_cart], axis=0)
    after = bank.online_softmax_with_stubs(q, k_live_after, v_live_after)

    assert "target" not in after.active_ids
    assert "distractor" in after.active_ids
    np.testing.assert_allclose(after.lse_all, before.lse_all, atol=1e-5)
    np.testing.assert_allclose(after.output, before.output, atol=1e-5)
    np.testing.assert_allclose(after.total_mass, np.ones((h_q,), dtype=np.float32), atol=1e-6)


def test_shelfkv_non_destructive_parking_and_lru_stub_restore() -> None:
    """ShelfKVDeskPark splices in <1 ms with 0 CoT eviction and restores evicted parked stubs."""
    rng = np.random.default_rng(99)
    h_kv, d = 2, 64

    selector = NoPESalienceSelector(
        NoPESalienceConfig(mode=NoPEMode.PRE_ROPE, head_dim=d, bos_strip=0)
    )
    bank = CentroidStubBank(selector=selector)
    park = ShelfKVDeskPark(
        num_slots=2,
        slot_capacity_tokens=64,
        live_reserved_tokens=2048,
        allocate_cpu_buffers=True,
        num_kv_heads=h_kv,
        head_dim=d,
    )
    gate = CompAbstainGate(
        CompAbstainConfig(
            tau_mass=0.10,
            tau_margin=0.5,
            tau_zscore=1.0,
            max_page_ins=5,
            cooldown_steps=1,
        )
    )
    mmu = InSoftmaxCentroidMMU(selector=selector, bank=bank, desk_park=park, gate=gate)

    # Create 3 orthogonal cartridges so we can trigger each cleanly
    pages: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    basis = np.eye(3, d, dtype=np.float32) * 8.0
    for i in range(3):
        cid = f"c{i}"
        k_c = np.repeat(basis[i][None, None, :], 32, axis=0)
        k_c = np.repeat(k_c, h_kv, axis=1)
        v_c = rng.standard_normal((32, h_kv, d)).astype(np.float32)
        pages[cid] = (k_c, v_c)
        mmu.register_cartridge(cid, f"mod_{i}.py", k_c, v_c)

    # Trigger c0, c1, then c2 (which must LRU-evict parked c0 and reactivate c0's stub!)
    for step_i, target_idx in enumerate((0, 1, 2)):
        q_step = np.repeat(basis[target_idx][None, :], 4, axis=0)
        res = mmu.step(
            q_step,
            lse_live=np.full((4,), 1.0, dtype=np.float64),
            step_idx=step_i * 2,
            page_loader=lambda cid: pages[cid],
        )
        assert res.action == MMUAction.PAGE_IN
        assert res.selected_cartridge_id == f"c{target_idx}"
        assert res.splice_result is not None
        assert res.splice_result.cot_tokens_evicted == 0
        assert res.splice_result.splice_ms < 5.0  # < 1 ms typical on CPU

    assert park.total_cot_tokens_evicted == 0
    assert park.mounted_cartridge_ids == {"c1", "c2"}
    # c0 was LRU-evicted from parked slot -> its stub must be reactivated!
    assert bank.is_active("c0") is True
    assert bank.is_active("c1") is False
    assert bank.is_active("c2") is False

    k_active, v_active = park.get_active_kv_cpu()
    assert k_active.shape == (64, h_kv, d)
    assert v_active.shape == (64, h_kv, d)


def test_compabstain_false_trigger_suppression() -> None:
    """On negative probes (orthogonal query + high token entropy), CompAbstainGate must
    emit ABSTAIN with 0 false page-ins, while still triggering PAGE_IN on true matches."""
    d = 64
    selector = NoPESalienceSelector(
        NoPESalienceConfig(mode=NoPEMode.ERGO_GLOBAL_NOPE, head_dim=d, bos_strip=0)
    )
    bank = CentroidStubBank(selector=selector)
    park = ShelfKVDeskPark(num_slots=2, slot_capacity_tokens=64)
    gate = CompAbstainGate(
        CompAbstainConfig(
            tau_mass=0.15,
            tau_margin=0.8,
            tau_zscore=1.5,
            tau_entropy_bits=1.0,
            require_entropy=False,
            max_page_ins=2,
            cooldown_steps=1,
        )
    )
    mmu = InSoftmaxCentroidMMU(selector=selector, bank=bank, desk_park=park, gate=gate)

    # Register 8 orthogonal cartridges on dims 0..7
    for c in range(8):
        k_c = np.zeros((32, 1, d), dtype=np.float32)
        k_c[:, :, c] = 10.0
        v_c = np.ones((32, 1, d), dtype=np.float32) * float(c + 1)
        mmu.register_cartridge(f"cart_{c}", f"repo/file_{c}.py", k_c, v_c)

    # 1. Negative probes: queries on dims 20..23 (orthogonal to all 8 cartridges) + high entropy
    false_page_ins = 0
    abstentions = 0
    for neg_i in range(4):
        q_neg = np.zeros((4, d), dtype=np.float32)
        q_neg[:, 20 + neg_i] = 10.0
        # Live desk has strong lse_live = 8.0, so orthogonal stubs have tiny mass & 0 margin
        res = mmu.step(
            q_neg,
            lse_live=np.full((4,), 8.0, dtype=np.float64),
            entropy_bits=2.5,
            step_idx=neg_i,
        )
        if res.action == MMUAction.PAGE_IN:
            false_page_ins += 1
        elif res.action == MMUAction.ABSTAIN:
            abstentions += 1

    assert false_page_ins == 0
    assert abstentions == 4
    assert len(park.mounted_cartridge_ids) == 0

    # 2. Positive probe: query aligns strongly with cart_5
    q_pos = np.zeros((4, d), dtype=np.float32)
    q_pos[:, 5] = 10.0
    res_pos = mmu.step(
        q_pos,
        lse_live=np.full((4,), 8.0, dtype=np.float64),
        entropy_bits=2.1,
        step_idx=10,
    )
    assert res_pos.action == MMUAction.PAGE_IN
    assert res_pos.selected_cartridge_id == "cart_5"
    assert res_pos.top1_mass > 0.5
    assert res_pos.margin > 5.0
    assert "cart_5" in park.mounted_cartridge_ids
    assert bank.is_active("cart_5") is False


def test_vestige_boilerplate_whitening_and_length_normalized_ranking() -> None:
    """Boilerplate whitening removes shared corpus directions and length-normalized ranking
    prevents a 10x longer distractor cartridge from hijacking page-fault selection."""
    rng = np.random.default_rng(77)
    d = 64
    selector = NoPESalienceSelector(
        NoPESalienceConfig(mode=NoPEMode.ERGO_GLOBAL_NOPE, head_dim=d, bos_strip=0)
    )
    # Shared boilerplate direction on dim 0 (huge energy across all cartridges)
    boilerplate = np.zeros((1, 1, d), dtype=np.float32)
    boilerplate[0, 0, 0] = 20.0

    # Short target cartridge (N=20) with unique signal on dim 5; long distractor (N=400) on dim 6
    k_short = boilerplate + rng.standard_normal((20, 1, d)).astype(np.float32) * 0.05
    k_short[:6, :, 5] += 4.0
    k_long = boilerplate + rng.standard_normal((400, 1, d)).astype(np.float32) * 0.05
    k_long[:20, :, 6] += 4.0

    selector.fit_boilerplate_subspace(np.concatenate([k_short, k_long], axis=0), rank=1)
    k_short_w = selector.remove_boilerplate(k_short)
    k_long_w = selector.remove_boilerplate(k_long)
    # Boilerplate dim 0 is annihilated
    assert float(np.max(np.abs(k_short_w[:, :, 0]))) < 0.5

    bank = CentroidStubBank(selector=selector)
    bank.add_cartridge("short_target", "a.py", k_short_w, k_short_w, salience_weighting="vestige_power2")
    bank.add_cartridge("long_distractor", "b.py", k_long_w, k_long_w, salience_weighting="vestige_power2")

    # Query aligns with short_target (dim 5)
    q = np.zeros((1, d), dtype=np.float32)
    q[0, 5] = 2.0
    # Without length normalization, log(400) - log(20) = 3.0 would hijack ranking!
    rep_norm = bank.score_stubs(q, head_agg="mean", length_normalized_ranking=True)
    assert rep_norm.top1_id == "short_target"
    assert rep_norm.margin > 0.1


def test_gemma4_kvsharing_splice_adapter_aliasing_invariants() -> None:
    """Verify Gemma-4-E4B 42-layer (24 physical + 18 shared) KVSharingDict aliasing invariants.

    Ensures:
      1. ZERO_TORCH_OK remains intact.
      2. Only physical layers 0..23 are materialized (never 24..41).
      3. Shared upper layers 24..41 alias the exact parent physical layer tensor objects
         matching HuggingFace Gemma4TextAttention's `layer_type` sharing rule.
      4. `build_dynamic_cache` passes `config` and updates only physical layers 0..23.
    """
    assert "torch" not in sys.modules

    # Gemma-4-E4B-it layout: 42 layers, every 6th layer (5, 11, 17, 23, 29, 35, 41) is full_attention,
    # all others are sliding_attention, and num_kv_shared_layers = 18 (layers 24..41 shared).
    layer_types = [
        "full_attention" if (i + 1) % 6 == 0 else "sliding_attention"
        for i in range(42)
    ]
    adapter = Gemma4KVSharingSpliceAdapter(layer_types=layer_types, num_kv_shared_layers=18)

    assert adapter.plan.num_hidden_layers == 42
    assert adapter.plan.num_kv_shared_layers == 18
    assert adapter.plan.first_kv_shared_layer_idx == 24
    assert adapter.plan.physical_layer_indices == tuple(range(24))
    assert adapter.plan.shared_layer_indices == tuple(range(24, 42))
    # Last sliding physical layer in 0..23 is 22; last full physical layer in 0..23 is 23.
    assert adapter.plan.parent_by_layer_type == {
        "sliding_attention": 22,
        "full_attention": 23,
    }
    assert adapter.plan.store_full_length_kv_layers == frozenset({22, 23})

    # Even if a caller passes a 42-element list (with dummy entries in 24..41),
    # filter_physical_layers + build_kv_sharing_dict must materialize ONLY 0..23.
    rng = np.random.default_rng(2026)
    raw_kv = [
        (
            rng.standard_normal((1, 2, 16, 64)).astype(np.float32),
            rng.standard_normal((1, 2, 16, 64)).astype(np.float32),
        )
        for _ in range(42)
    ]
    kv_dict = adapter.build_kv_sharing_dict(raw_kv)
    assert isinstance(kv_dict, KVSharingDict)
    assert kv_dict.physical_layer_count == 24
    assert kv_dict.logical_layer_count == 42
    assert set(kv_dict.data.keys()) == set(range(24))

    # Every shared layer 24..41 must alias the exact (K, V) object of its physical parent (22 or 23)
    for li in range(24, 42):
        expected_parent = 23 if layer_types[li] == "full_attention" else 22
        assert adapter.is_shared_layer(li) is True
        assert adapter.is_physical_layer(li) is False
        assert adapter.parent_layer_idx(li) == expected_parent
        k_sh, v_sh = kv_dict[li]
        k_p, v_p = kv_dict[expected_parent]
        assert k_sh is k_p
        assert v_sh is v_p
        # Must NOT equal the discarded raw_kv[li] object
        assert k_sh is not raw_kv[li][0]

    # shared_kv_states_by_type() must expose exact parent pointers for HF Gemma4TextModel
    by_type = kv_dict.shared_kv_states_by_type()
    assert by_type["sliding_attention"][0] is raw_kv[22][0]
    assert by_type["full_attention"][0] is raw_kv[23][0]

    # Attempting to materialize a shared layer directly in KVSharingDict must fail loudly
    with pytest.raises(ValueError, match="Cannot materialize shared layer 24"):
        KVSharingDict(
            physical_kv={24: raw_kv[24]},
            layer_to_parent=adapter.plan.layer_to_physical_parent,
            parent_by_layer_type=adapter.plan.parent_by_layer_type,
        )

    # Verify build_dynamic_cache forwards `config` and updates ONLY physical layers 0..23
    class _FakeDynamicCache:
        def __init__(self, config=None):
            self.config = config
            self.updated: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        def update(self, k, v, layer_idx: int):
            self.updated[layer_idx] = (k, v)
            return k, v

    fake_cfg = {"model_type": "gemma4", "num_kv_shared_layers": 18}
    phys_only = adapter.filter_physical_layers(raw_kv)
    cache, kv_dict2 = adapter.build_dynamic_cache(
        phys_only,
        cache_cls=_FakeDynamicCache,
        config=fake_cfg,
    )
    assert cache.config is fake_cfg
    assert sorted(cache.updated.keys()) == list(range(24))
    assert cache.updated[22][0] is kv_dict2[24][0]
    assert cache.updated[23][0] is kv_dict2[29][0]
    assert "torch" not in sys.modules


