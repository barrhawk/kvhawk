"""CPU unit tests for KVHawk v2.0.1 Staged 1-Hop -> 2-Hop Induction Curriculum.

Verifies:
  1. STRICT ZERO_TORCH_OK on importing `kvhawk.world_state` and `staged_curriculum`
  2. Stage step boundaries, bridge-fading schedule, and exit-gate checks
  3. All 3 stages' sample distributions & homogeneous ExecMode routing in Stage 3
  4. Disjoint train/eval seeds and deterministic held-out eval suite (`N=500`)
  5. `export_for_gemma4_phase1()` serialization & disk export
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from kvhawk.world_state import (
    CurriculumEpisode,
    CurriculumStage,
    StagedInductionCurriculum,
    default_staged_curriculum_stages,
)


def test_zero_torch_ok_subprocess() -> None:
    """Importing kvhawk.world_state and staged_curriculum must NEVER import torch."""
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src
    code = (
        "import sys\n"
        "import kvhawk.world_state as ws\n"
        "from kvhawk.world_state import CurriculumStage, StagedInductionCurriculum\n"
        "c = StagedInductionCurriculum()\n"
        "manifest = c.export_for_gemma4_phase1(total_steps=9000)\n"
        "assert 'torch' not in sys.modules, 'torch was imported!'\n"
        "assert len(manifest['stages']) == 3\n"
        "print('ZERO_TORCH_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_stage_boundaries_and_bridge_fading() -> None:
    cur = StagedInductionCurriculum()
    bounds = cur.stage_step_boundaries(10_000)
    assert bounds[1] == (1, 3500)
    assert bounds[2] == (3501, 7000)
    assert bounds[3] == (7001, 10000)

    s1, p1 = cur.stage_for_step(1, 10_000)
    assert s1.stage_id == 1 and p1 == pytest.approx(0.0)
    s2_mid, p2_mid = cur.stage_for_step(5250, 10_000)
    assert s2_mid.stage_id == 2 and 0.45 < p2_mid < 0.55
    s3_end, p3_end = cur.stage_for_step(10_000, 10_000)
    assert s3_end.stage_id == 3 and p3_end == pytest.approx(1.0)

    # Stage 2 fades bridge supervision linearly from 1.0 -> 0.75
    assert s2_mid.bridge_ratio_at(0.0) == pytest.approx(1.0)
    assert s2_mid.bridge_ratio_at(1.0) == pytest.approx(0.75)
    assert 0.85 < s2_mid.bridge_ratio_at(0.5) < 0.90


def test_stage1_sample_distribution_and_varying_tables() -> None:
    cur = StagedInductionCurriculum()
    rng = random.Random(123)
    # Stage 1A (progress < 0.28): 100% space-free Olsson induction catalyst
    batch_1a = cur.sample_batch(stage_id=1, batch_size=50, rng=rng, stage_progress=0.1)
    assert all(ep.regime == "induction_copy_catalyst" for ep in batch_1a)
    assert all(" " not in ep.prompt and " " not in ep.target for ep in batch_1a)

    # Stage 1B (progress >= 0.28): all 3 1-hop tables + 10% catalyst replay
    batch = cur.sample_batch(stage_id=1, batch_size=400, rng=rng, stage_progress=0.5)
    assert len(batch) == 400
    assert all(isinstance(ep, CurriculumEpisode) and ep.stage_id == 1 for ep in batch)

    counts = Counter(ep.regime for ep in batch)
    assert set(counts.keys()) == {
        "induction_copy_catalyst",
        "one_hop_kv",
        "one_hop_dir_leaf",
        "one_hop_whisker_arm",
    }
    for reg in ("one_hop_kv", "one_hop_dir_leaf", "one_hop_whisker_arm"):
        assert counts[reg] >= 70, f"Stage 1B regime {reg} under-sampled: {counts[reg]}"

    # Verify table sizes vary across [2..8] for one_hop_kv and multi-query packing is active
    kv_eps = [ep for ep in batch if ep.regime == "one_hop_kv"]
    kv_sizes = {ep.meta["table_size"] for ep in kv_eps}
    assert min(kv_sizes) <= 3 and max(kv_sizes) >= 7
    assert any(len(ep.extra_turns) == 5 for ep in kv_eps)
    assert any(len(ep.extra_turns) == 0 for ep in kv_eps)


def test_stage2_two_hop_bridge_fade_and_streaming_whisker() -> None:
    cur = StagedInductionCurriculum()
    rng = random.Random(456)
    batch_start = cur.sample_batch(stage_id=2, batch_size=200, rng=rng, stage_progress=0.0)
    batch_end = cur.sample_batch(stage_id=2, batch_size=200, rng=rng, stage_progress=1.0)

    # At progress=0.0, all two_hop_leaf should include explicit hop-1 bridge
    s2_start_leaves = [ep for ep in batch_start if ep.regime == "two_hop_leaf"]
    assert len(s2_start_leaves) > 50
    assert all(ep.meta["include_bridge"] for ep in s2_start_leaves)
    assert all(ep.meta["expected_dir"] in ep.target and ep.meta["expected_leaf"] in ep.target for ep in s2_start_leaves)

    # At progress=1.0, some two_hop_leaf should be direct (<leaf_XX> only)
    s2_end_leaves = [ep for ep in batch_end if ep.regime == "two_hop_leaf"]
    direct_count = sum(1 for ep in s2_end_leaves if not ep.meta["include_bridge"])
    bridged_count = sum(1 for ep in s2_end_leaves if ep.meta["include_bridge"])
    assert direct_count >= 10 and bridged_count >= 30

    # Streaming 2-phase whisker episodes must populate stream_user_cont & stream_target_2
    whiskers = [ep for ep in batch_start if ep.regime == "whisker_preload"]
    assert len(whiskers) > 40
    for ep in whiskers:
        assert ep.target.startswith("<arm_whisker:")
        assert "<final>" in ep.stream_user_cont
        assert ("<commit_whisker:" in ep.stream_target_2) or ("<drop_whisker>" in ep.stream_target_2)


def test_stage3_homogeneous_exec_mode_routing() -> None:
    cur = StagedInductionCurriculum()
    rng = random.Random(789)

    reflex_batch = cur.sample_batch(stage_id=3, batch_size=100, rng=rng, exec_mode="REFLEX")
    assert set(ep.regime for ep in reflex_batch).issubset({"diablo2_reflex", "async_interrupt"})

    cart_batch = cur.sample_batch(stage_id=3, batch_size=100, rng=rng, exec_mode="CARTRIDGE")
    assert set(ep.regime for ep in cart_batch).issubset({"two_hop_leaf", "whisker_preload", "async_interrupt"})

    proc_batch = cur.sample_batch(stage_id=3, batch_size=100, rng=rng, exec_mode="PROCEDURAL")
    assert set(ep.regime for ep in proc_batch).issubset({"idle_cow_compact", "two_hop_leaf", "whisker_preload"})


def test_disjoint_train_eval_seeds_and_eval_suite() -> None:
    with pytest.raises(ValueError, match="disjoint"):
        StagedInductionCurriculum(train_seed=42, eval_seed=42)

    cur = StagedInductionCurriculum(train_seed=42, eval_seed=999_999)
    with pytest.raises(ValueError, match="disjoint"):
        cur.build_eval_suite(per_regime=10, eval_seed=42)

    suite1 = cur.build_eval_suite(per_regime=100)
    suite2 = cur.build_eval_suite(per_regime=100)
    assert len(suite1["two_hop_leaf"]) == 100
    assert sum(
        len(suite1[r])
        for r in ("whisker_preload", "async_interrupt", "diablo2_reflex", "two_hop_leaf", "idle_cow_compact")
    ) == 500
    # Deterministic repeatability
    assert suite1["two_hop_leaf"][0].prompt == suite2["two_hop_leaf"][0].prompt
    assert suite1["whisker_preload"][0].prompt == suite2["whisker_preload"][0].prompt

    # Disjoint from train_seed=42 stream
    train_rng = random.Random(42)
    train_prompts = {cur.sample_episode(2, train_rng).prompt for _ in range(200)}
    eval_prompts = {ep.prompt for ep in suite1["two_hop_leaf"]}
    assert len(train_prompts.intersection(eval_prompts)) == 0


def test_stage_exit_gates() -> None:
    cur = StagedInductionCurriculum()
    ok1, detail1 = cur.check_stage_gate(
        1,
        {"one_hop_kv_acc": 0.99, "one_hop_dir_leaf_acc": 0.97, "one_hop_whisker_arm_acc": 0.96},
    )
    assert ok1 and all(detail1.values())

    fail1, detail1_f = cur.check_stage_gate(
        1,
        {"one_hop_kv_acc": 0.99, "one_hop_dir_leaf_acc": 0.80, "one_hop_whisker_arm_acc": 0.96},
    )
    assert not fail1 and not detail1_f["one_hop_dir_leaf_acc"]

    # Stage 3 includes upper-bound gate fork_bomb_rate_max <= 0.0
    ok3, _ = cur.check_stage_gate(
        3,
        {
            "two_hop_leaf_acc": 0.95,
            "whisker_arm_acc": 0.98,
            "whisker_commit_drop_acc": 0.97,
            "diablo2_reflex_acc": 1.0,
            "clean_idle_noop_acc": 1.0,
            "stale_drift_recall": 1.0,
            "fork_bomb_rate": 0.0,
        },
    )
    assert ok3

    fail3, detail3_f = cur.check_stage_gate(
        3,
        {
            "two_hop_leaf_acc": 0.95,
            "whisker_arm_acc": 0.98,
            "whisker_commit_drop_acc": 0.97,
            "diablo2_reflex_acc": 1.0,
            "clean_idle_noop_acc": 1.0,
            "stale_drift_recall": 1.0,
            "fork_bomb_rate": 0.05,
        },
    )
    assert not fail3 and not detail3_f["fork_bomb_rate_max"]


def test_export_for_gemma4_phase1(tmp_path: Path) -> None:
    cur = StagedInductionCurriculum()
    out_file = tmp_path / "gemma4_phase1_curriculum.json"
    manifest = cur.export_for_gemma4_phase1(
        total_steps=9000,
        grokking_telemetry={"stage1_grok_step": 1500, "stage2_two_hop_grok_step": 4500},
        output_path=out_file,
    )
    assert manifest["schema_version"] == "kvhawk.v201.staged_curriculum.v1"
    assert manifest["target_model"] == "google/gemma-4-E2B-it"
    assert manifest["zero_torch_ok"] is True
    assert len(manifest["stages"]) == 3
    assert sum(s["num_steps"] for s in manifest["stages"]) == 9000
    assert "two_hop_leaf" in manifest["prompt_formats"]
    assert "whisker_preload" in manifest["prompt_formats"]
    assert manifest["grokking_telemetry"]["stage1_grok_step"] == 1500

    assert out_file.exists()
    reloaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert reloaded == manifest
