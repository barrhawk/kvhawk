"""KVHawk v2.0.6 Step 2 CPU Unit Tests — Inkling-2-Mini `(pass_id, layer_id)` & `short_conv_tail` Primitives.

STRICT ZERO_TORCH_OK verified first before any lazy PyTorch import in the freeze-helper test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from kvhawk.looped_kv_adapter import (
    DEFAULT_SCONV_KERNEL_SIZE,
    DEFAULT_SCONV_TAIL_STATES,
    INKLING2_MINI_DEFAULT_CONFIG,
    LoopedKVGeometry,
    LoopedPageKey,
)
from kvhawk.world_state.paged_runtime import (
    KVHawkPagedRuntime,
    KVMarkProvenanceError,
    WhiskerPool,
)


def test_strict_zero_torch_ok_paged_runtime_and_looped_adapter() -> None:
    """First test: importing paged_runtime and looped_kv_adapter MUST NEVER import torch or triton."""
    assert "torch" not in sys.modules, "Violated ZERO_TORCH_OK: torch was imported!"
    assert "triton" not in sys.modules, "Violated ZERO_TORCH_OK: triton was imported!"
    assert DEFAULT_SCONV_KERNEL_SIZE == 4
    assert DEFAULT_SCONV_TAIL_STATES == 3
    key = LoopedPageKey(pass_id=2, layer_id=17, slot_index=0)
    assert key.pass_layer == (2, 17)


def test_inkling2_48_virtual_layers_non_colliding_pass_layer_indexing() -> None:
    """All 48 Inkling-2-Mini virtual layers map to 48 distinct, non-colliding physical KV pages."""
    geo = LoopedKVGeometry.from_hf_config(INKLING2_MINI_DEFAULT_CONFIG)
    assert geo.num_physical_layers == 24
    assert geo.num_virtual_layers == 48
    assert geo.sconv_tail_states == 3

    all_keys = geo.all_pass_layer_keys()
    assert len(all_keys) == 48
    assert len(set(all_keys)) == 48

    # Bijection check between cache_idx 0..47 and (pass_id, layer_id)
    for cache_idx, (pass_id, layer_id) in enumerate(all_keys):
        assert pass_id in (0, 1, 2)
        assert 0 <= layer_id < 24
        assert geo.pass_layer_to_cache_idx(pass_id, layer_id) == cache_idx
        assert geo.cache_idx_to_pass_layer(cache_idx) == (pass_id, layer_id)

    rt = KVHawkPagedRuntime(initial_domain="code_v1")
    allocated_pids: set[int] = set()
    for cache_idx, (pass_id, layer_id) in enumerate(all_keys):
        payload = np.full((4, 8), float(cache_idx + 1) * 0.05, dtype=np.float16)
        tail = {(pass_id, layer_id): np.full((3, 8), float(cache_idx + 1) * 0.1, dtype=np.float16)}
        page = rt.alloc_page(
            block_tokens=4,
            tier="l1_hbm",
            token_ids=[1000 + cache_idx, 2000 + cache_idx, 3000 + cache_idx, 4000 + cache_idx],
            kv_payload=payload,
            pass_id=pass_id,
            layer_id=layer_id,
            slot_index=0,
            short_conv_tail=tail,
            branch_id="trunk",
        )
        assert page.page_id not in allocated_pids
        allocated_pids.add(page.page_id)

    assert len(allocated_pids) == 48

    # Verify exact lookup for every (pass_id, layer_id) with zero collisions across looped passes
    for cache_idx, (pass_id, layer_id) in enumerate(all_keys):
        pg = rt.get_page_by_key("trunk", pass_id, layer_id, slot_index=0)
        assert pg.pass_id == pass_id
        assert pg.layer_id == layer_id
        assert pg.looped_key == LoopedPageKey(pass_id, layer_id, 0)
        assert pg.short_conv_tail is not None
        assert pg.short_conv_tail[(pass_id, layer_id)].shape == (3, 8)
        assert np.allclose(pg.short_conv_tail[(pass_id, layer_id)], float(cache_idx + 1) * 0.1, atol=1e-2)

    # Confirm physical layer 11 across pass 0, pass 1, pass 2 maps to 3 distinct physical pages
    p0 = rt.get_page_by_key("trunk", 0, 11, 0)
    p1 = rt.get_page_by_key("trunk", 1, 11, 0)
    p2 = rt.get_page_by_key("trunk", 2, 11, 0)
    assert len({p0.page_id, p1.page_id, p2.page_id}) == 3


def test_short_conv_tail_cow_fork_noop_rollback_and_isolation() -> None:
    """Bit-exact short_conv_tail (k-1=3 states) across cow_fork() and <noop> O(1) rollback."""
    rng = np.random.default_rng(206)
    rt = KVHawkPagedRuntime(initial_domain="d2_v1")

    initial_tail = {
        (0, 5): rng.standard_normal((3, 16)).astype(np.float16),
        (1, 11): rng.standard_normal((3, 16)).astype(np.float16),
        (2, 17): rng.standard_normal((3, 16)).astype(np.float16),
    }
    rec_commit = rt.handle_tick_heartbeat(
        "trunk",
        [10, 11, 12, 13],
        "<ground>",
        pass_id=1,
        layer_id=11,
        short_conv_tail=initial_tail,
    )
    assert rec_commit.evicted_o1 is False
    assert rec_commit.conv_tail_restored is False
    live_before_noop = rt.live_page_count

    # <noop> heartbeat must restore exact pre-tick short_conv_tail and allocate 0 pages
    corrupted_transient = {
        (0, 5): np.full((3, 16), 999.0, dtype=np.float16),
        (1, 11): np.full((3, 16), -999.0, dtype=np.float16),
    }
    rec_noop = rt.handle_tick_heartbeat(
        "trunk",
        [99, 100, 101],
        "<noop>",
        short_conv_tail=corrupted_transient,
    )
    assert rec_noop.evicted_o1 is True
    assert rec_noop.conv_tail_restored is True
    assert rec_noop.retained_kv_delta_tokens == 0
    assert rt.live_page_count == live_before_noop

    trunk_tail = rt.get_short_conv_tail("trunk")
    for k, expected in initial_tail.items():
        assert np.array_equal(trunk_tail[k], expected), f"short_conv_tail corrupted on <noop> for {k}!"

    # cow_fork() must snapshot short_conv_tail bit-exact and isolate branch mutations
    child = rt.cow_fork("trunk", branch_id="spec_conv")
    child_tail = rt.get_short_conv_tail(child.branch_id)
    for k, expected in initial_tail.items():
        assert np.array_equal(child_tail[k], expected)

    # Mutate child's tail via a new tick; trunk's tail must remain bit-exact untouched
    child_new_tail = {
        (1, 11): rng.standard_normal((3, 16)).astype(np.float16),
    }
    rt.handle_tick_heartbeat(
        child.branch_id,
        [201, 202],
        "<spawn>",
        pass_id=1,
        layer_id=11,
        short_conv_tail=child_new_tail,
    )
    assert np.array_equal(rt.get_short_conv_tail(child.branch_id)[(1, 11)], child_new_tail[(1, 11)])
    assert np.array_equal(rt.get_short_conv_tail("trunk")[(1, 11)], initial_tail[(1, 11)])


def test_short_conv_tail_whisker_pool_commit_and_sibling_eviction() -> None:
    """WhiskerPool arm_whisker/commit_whisker flips short_conv_tail bit-exact onto Trunk with 0 leaks."""
    rng = np.random.default_rng(77)
    rt = KVHawkPagedRuntime(initial_domain="d2_v1")
    base_tail = {(0, 5): rng.standard_normal((3, 12)).astype(np.float16)}
    rt.set_short_conv_tail("trunk", base_tail)
    base_live = rt.live_page_count

    pool = WhiskerPool(rt, max_active_whiskers=4)
    winner_tail = {
        (0, 5): rng.standard_normal((3, 12)).astype(np.float16),
        (2, 17): rng.standard_normal((3, 12)).astype(np.float16),
    }
    sibling_tail = {
        (0, 5): rng.standard_normal((3, 12)).astype(np.float16),
    }

    pool.arm_whisker(
        "whisker_win",
        lambda ev: ev.get("hit") == "win",
        [{"token_ids": [501, 502], "pass_id": 2, "layer_id": 17, "slot_index": 0, "short_conv_tail": winner_tail}],
        ["<act:rejuv>", "<speak>", "Saved!"],
        preloaded_short_conv_tail=winner_tail,
    )
    pool.arm_whisker(
        "whisker_sib",
        lambda ev: ev.get("hit") == "sib",
        [{"token_ids": [601, 602], "pass_id": 1, "layer_id": 11, "slot_index": 0, "short_conv_tail": sibling_tail}],
        ["<noop>"],
        preloaded_short_conv_tail=sibling_tail,
    )

    # Trunk tail must be unchanged while whiskers are only armed
    assert np.array_equal(rt.get_short_conv_tail("trunk")[(0, 5)], base_tail[(0, 5)])
    assert (2, 17) not in rt.get_short_conv_tail("trunk")

    receipt = pool.commit_whisker("whisker_win")
    assert receipt.siblings_dropped == 1
    assert receipt.sibling_pages_freed == 1
    assert pool.active_count == 0
    assert rt.live_page_count == base_live + 1  # 0 leaked sibling pages

    # Trunk now holds winner's exact short_conv_tail and indexed page
    trunk_after = rt.get_short_conv_tail("trunk")
    assert np.array_equal(trunk_after[(0, 5)], winner_tail[(0, 5)])
    assert np.array_equal(trunk_after[(2, 17)], winner_tail[(2, 17)])
    pg = rt.get_page_by_key("trunk", 2, 17, 0)
    assert pg.page_id in receipt.committed_page_ids


def test_short_conv_tail_kvmark_tamper_detection_and_compact_gc() -> None:
    """Corrupted short_conv_tail triggers KVMarkProvenanceError; clean <compact> commits tail & GCs with 0 leaks."""
    rng = np.random.default_rng(1234)
    rt = KVHawkPagedRuntime(initial_domain="code_v1")
    start_live = rt.live_page_count  # Zone 0 + Zone 1 = 2

    # 1. Clean branch fork -> CoT pages with short_conv_tail -> compact_and_fold()
    b_clean = rt.cow_fork("trunk", branch_id="spec_clean")
    erratum_tail = {
        (0, 5): rng.standard_normal((3, 8)).astype(np.float16),
        (2, 17): rng.standard_normal((3, 8)).astype(np.float16),
    }
    rt.append_cot_page(b_clean.branch_id, [1, 2, 3, 4], pass_id=0, layer_id=5, short_conv_tail=erratum_tail)
    rt.append_cot_page(b_clean.branch_id, [5, 6, 7, 8], pass_id=2, layer_id=17, short_conv_tail=erratum_tail)

    comp = rt.compact_and_fold(b_clean.branch_id, folded_summary_tokens=[42, 43], pass_id=2, layer_id=17)
    assert comp.kvmark_verified is True
    assert comp.cot_pages_freed == 2
    assert rt.live_page_count == start_live + 1  # Zone 0 + Zone 1 + 1 folded summary page (0 leaks!)
    assert len(b_clean.short_conv_tail) == 0
    assert len(b_clean.page_index) == 0

    # Verified erratum short_conv_tail committed onto trunk and folded page
    folded_pg = rt.get_page(comp.folded_page_id)
    assert folded_pg.short_conv_tail is not None
    for k, expected in erratum_tail.items():
        assert np.array_equal(folded_pg.short_conv_tail[k], expected)
        assert np.array_equal(rt.get_short_conv_tail("trunk")[k], expected)

    # 2. Tamper detection: corrupt 1 float in short_conv_tail without re-sealing KVMARK!
    b_bad = rt.cow_fork("trunk", branch_id="spec_tamper_conv")
    cot_bad = rt.append_cot_page(
        b_bad.branch_id,
        [9, 10, 11, 12],
        pass_id=1,
        layer_id=11,
        short_conv_tail={(1, 11): np.ones((3, 8), dtype=np.float16)},
    )
    assert cot_bad.short_conv_tail is not None
    cot_bad.short_conv_tail[(1, 11)][0, 0] = np.float16(42.0)  # Tamper conv tail directly!

    ok, margin = cot_bad.verify_provenance(rt._master_salt, rt.watermarker, layer_idx=11)
    assert ok is False and margin == 0.0

    with pytest.raises(KVMarkProvenanceError):
        rt.compact_and_fold(b_bad.branch_id, folded_summary_tokens=[99], verify_kvmark=True)


def test_freeze_inkling2_kv_and_conv_parameters_and_zero_contamination() -> None:
    """Verify 100% of K/V proj, K/V short-conv, K/V gates/sinks/norms & MoE are frozen with grad=None.

    Runs in a subprocess so the parent pytest process stays strictly `ZERO_TORCH_OK`
    for downstream pure-NumPy test modules in the same pytest invocation.
    """
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    script = f"""
import sys
from pathlib import Path
import torch

sys.path.insert(0, {str(repo_root / "src")!r})
sys.path.insert(0, {str(repo_root / "benchmarks" / "v206")!r})

from train_inkling2_v205_pipeline import (
    INKLING2_GLOBAL_NOPE_VIRTUAL_LAYERS,
    MockInkling2MiniModel,
    assert_zero_longbench_v2_contamination,
    freeze_inkling2_kv_and_conv_parameters,
    verify_inkling2_frozen_invariants,
)
from kvhawk.world_state.gated_attention import ExecMode

torch.manual_seed(206)
model = MockInkling2MiniModel(vocab_size=128, d_model=32, num_heads=4, head_dim=8, lora_rank=4)
audit = freeze_inkling2_kv_and_conv_parameters(model)

assert audit["frozen_kv_proj"] > 0
assert audit["frozen_kv_conv"] > 0
assert audit["frozen_kv_gates_norms"] > 0
assert audit["frozen_moe"] > 0
assert audit["trainable_qo_lora"] > 0
assert audit["trainable_q_norm"] > 0
assert audit["trainable_g1_router"] > 0
assert audit["trainable_cartridge_adapter"] == len(INKLING2_GLOBAL_NOPE_VIRTUAL_LAYERS) * 4
assert audit["trainable_l8_probe"] > 0

x = torch.randint(3, 120, (2, 8), dtype=torch.long)
out = model(x, exec_mode=ExecMode.CARTRIDGE, step_id=1)
loss = (
    out["h_final"].pow(2).mean()
    + out["g1_gates"].mean()
    + out["probe_out"]["uncertainty"].pow(2).mean()
    + out["probe_out"]["proj"].pow(2).mean()
)
loss.backward()

verified = verify_inkling2_frozen_invariants(model, check_grads=True)
assert verified["frozen_kv_proj"] > 0
assert verified["frozen_kv_conv"] > 0
assert verified["frozen_kv_gates_norms"] > 0
assert verified["frozen_moe"] > 0
assert verified["trainable_with_grad"] > 0

clean = assert_zero_longbench_v2_contamination(
    ["<tick><state>domain=code drift=0</state><clean>"],
    dataset_sources=["StagedInductionCurriculum"],
)
assert clean["status"] == "PASS"

try:
    assert_zero_longbench_v2_contamination(
        ["eval prompt from zai-org/LongBench-v2"],
        dataset_sources=["StagedInductionCurriculum"],
    )
    raise AssertionError("Expected RuntimeError for LongBench-v2 contamination")
except RuntimeError as exc:
    assert "LongBench-v2 contamination" in str(exc)

print("FREEZE_AND_GUARD_OK")
"""
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "1"
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, f"Freeze test subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "FREEZE_AND_GUARD_OK" in res.stdout
    assert "torch" not in sys.modules
