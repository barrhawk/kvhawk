"""CPU unit tests for KVHawk v2.0.2 Gemma-4-E2B Phase 1 Full SFT + Probes.

Verifies:
  1. STRICT ZERO_TORCH_OK intact on `kvhawk.world_state`
  2. EarlyAdvanceController state machine (Stage 1 >= 98% x2, Stage 2 >= 97% x2, Stage 3)
  3. 20-min compact FP16 checkpoint serialization & full `--resume` round-trip
  4. G1 Head-Router `REFLEX < 40%` sparsity regularizer + frozen W_K / W_V (`grad is None`)
  5. `StagedInductionCurriculum.export_for_gemma4_phase1()` integration & rich Stage 3 episodes
"""

from __future__ import annotations

import importlib.util
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINER_PATH = _REPO_ROOT / "benchmarks" / "v202" / "train_gemma4_e2b_phase1_sft.py"


def _load_trainer_module():
    spec = importlib.util.spec_from_file_location("v202_phase1_sft", _TRAINER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v202_phase1_sft"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_zero_torch_ok_on_world_state_import() -> None:
    """Importing kvhawk.world_state and export_for_gemma4_phase1() must NEVER import torch."""
    import os

    code = (
        "import sys; sys.modules['torch'] = None; "
        "from kvhawk.world_state import StagedInductionCurriculum; "
        "m = StagedInductionCurriculum().export_for_gemma4_phase1(total_steps=4000); "
        "assert m['zero_torch_ok'] is True and len(m['stages']) == 3; "
        "print('ZERO_TORCH_OK')"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_early_advance_state_machine() -> None:
    mod = _load_trainer_module()
    ctrl = mod.EarlyAdvanceController(
        config=mod.EarlyAdvanceConfig(
            stage1_threshold=0.98,
            stage2_two_hop_threshold=0.97,
            stage2_whisker_arm_threshold=0.97,
            stage2_whisker_commit_threshold=0.97,
            stage3_threshold=0.98,
            consecutive_required=2,
            stage1_max_steps=1000,
            stage2_max_steps=1200,
            stage3_min_steps=200,
            stage3_max_steps=1000,
        )
    )

    # Stage 1: single pass does NOT advance; dip resets streak; 2 consecutive >= 98% advances to Stage 2
    ctrl.stage_step = 200
    adv, _ = ctrl.record_eval(200, {"one_hop_mean_acc": 0.99, "one_hop_kv_acc": 0.99, "one_hop_dir_leaf_acc": 0.99, "one_hop_whisker_arm_acc": 0.99})
    assert not adv and ctrl.stage_id == 1 and ctrl.consec_passes == 1

    ctrl.stage_step = 400
    adv, _ = ctrl.record_eval(400, {"one_hop_mean_acc": 0.95, "one_hop_kv_acc": 0.95, "one_hop_dir_leaf_acc": 0.95, "one_hop_whisker_arm_acc": 0.95})
    assert not adv and ctrl.stage_id == 1 and ctrl.consec_passes == 0

    ctrl.stage_step = 600
    adv, _ = ctrl.record_eval(600, {"one_hop_mean_acc": 0.985, "one_hop_kv_acc": 0.99, "one_hop_dir_leaf_acc": 0.98, "one_hop_whisker_arm_acc": 0.985})
    assert not adv and ctrl.stage_id == 1 and ctrl.consec_passes == 1

    ctrl.stage_step = 800
    adv, reason = ctrl.record_eval(800, {"one_hop_mean_acc": 0.99, "one_hop_kv_acc": 0.99, "one_hop_dir_leaf_acc": 0.99, "one_hop_whisker_arm_acc": 0.99})
    assert adv and ctrl.stage_id == 2 and ctrl.stage_step == 0 and "stage2" in reason

    # Stage 2: missing one metric blocks advance; all 3 >= 97% for 2 consecutive evals advances to Stage 3
    ctrl.stage_step = 200
    adv, _ = ctrl.record_eval(1000, {"two_hop_leaf_acc": 0.98, "whisker_arm_acc": 0.98, "whisker_commit_drop_acc": 0.94})
    assert not adv and ctrl.stage_id == 2 and ctrl.consec_passes == 0

    ctrl.stage_step = 400
    adv, _ = ctrl.record_eval(1200, {"two_hop_leaf_acc": 0.98, "whisker_arm_acc": 0.99, "whisker_commit_drop_acc": 0.975})
    assert not adv and ctrl.stage_id == 2 and ctrl.consec_passes == 1

    ctrl.stage_step = 600
    adv, reason = ctrl.record_eval(1400, {"two_hop_leaf_acc": 0.99, "whisker_arm_acc": 0.99, "whisker_commit_drop_acc": 0.98})
    assert adv and ctrl.stage_id == 3 and "stage3" in reason

    # Stage 3: requires stage3_min_steps and 0% fork_bomb_rate
    full_s3 = {
        "two_hop_leaf_acc": 0.99,
        "whisker_arm_acc": 0.99,
        "whisker_commit_drop_acc": 0.99,
        "diablo2_reflex_acc": 1.0,
        "clean_idle_noop_acc": 1.0,
        "stale_drift_recall": 1.0,
        "fork_bomb_rate": 0.0,
    }
    ctrl.stage_step = 100  # below min_steps=200
    adv, _ = ctrl.record_eval(1500, full_s3)
    assert not adv and not ctrl.done

    ctrl.stage_step = 200
    adv, _ = ctrl.record_eval(1600, full_s3)
    assert not adv and ctrl.consec_passes == 1

    ctrl.stage_step = 400
    adv, _ = ctrl.record_eval(1800, full_s3)
    assert adv and ctrl.done


def test_checkpoint_serialization_and_resume(tmp_path: Path) -> None:
    mod = _load_trainer_module()
    device = torch.device("cpu")
    harness1 = mod.build_synthetic_harness(device, vocab_size=512)
    params1 = mod.collect_trainable_params(harness1)
    opt1 = torch.optim.AdamW(params1, lr=1e-3)
    ctrl1 = mod.EarlyAdvanceController(stage_id=2, stage_step=200, consec_passes=1)
    rng1 = random.Random(123)

    # Mutate sidecar parameters to distinctive values
    with torch.no_grad():
        harness1["attn_layers"][0].mode_head_bias.fill_(0.42)
        harness1["attn_layers"][1].attn.q_norm.weight.fill_(1.37)
        harness1["adapter"].t_k_up["4"].weight.fill_(0.25)
        harness1["probe"].uncertainty_head.bias.fill_(-0.75)

    ckpt_file = tmp_path / "latest.pt"
    info = mod.save_phase1_checkpoint(
        ckpt_file,
        harness1,
        opt1,
        ctrl1,
        global_step=420,
        eval_history=[{"global_step": 200, "one_hop_mean_acc": 0.99}],
        rng=rng1,
        include_optimizer=True,
    )
    assert ckpt_file.exists() and info["size_mb"] > 0.0

    # Restore into a fresh harness & controller
    harness2 = mod.build_synthetic_harness(device, vocab_size=512)
    params2 = mod.collect_trainable_params(harness2)
    opt2 = torch.optim.AdamW(params2, lr=1e-3)
    ctrl2 = mod.EarlyAdvanceController()
    rng2 = random.Random(999)

    restored = mod.load_phase1_checkpoint(ckpt_file, harness2, opt2, ctrl2, rng2)
    assert restored["global_step"] == 420
    assert ctrl2.stage_id == 2 and ctrl2.stage_step == 200 and ctrl2.consec_passes == 1
    assert torch.allclose(
        harness2["attn_layers"][0].mode_head_bias,
        torch.full_like(harness2["attn_layers"][0].mode_head_bias, 0.42),
        atol=1e-2,
    )
    assert torch.allclose(
        harness2["attn_layers"][1].attn.q_norm.weight,
        torch.full_like(harness2["attn_layers"][1].attn.q_norm.weight, 1.37),
        atol=1e-2,
    )
    assert torch.allclose(
        harness2["adapter"].t_k_up["4"].weight,
        torch.full_like(harness2["adapter"].t_k_up["4"].weight, 0.25),
        atol=1e-2,
    )
    assert abs(float(harness2["probe"].uncertainty_head.bias.item()) - (-0.75)) < 1e-2


def test_g1_reflex_sparsity_regularizer_and_frozen_kv() -> None:
    mod = _load_trainer_module()
    from kvhawk.world_state.gated_attention import ExecMode

    device = torch.device("cpu")
    harness = mod.build_synthetic_harness(device, vocab_size=512)
    params = mod.collect_trainable_params(harness)
    opt = torch.optim.AdamW(params, lr=5e-2)

    x = torch.randint(3, 500, (2, 16), device=device)
    for step in range(15):
        for mode in (ExecMode.REFLEX, ExecMode.CARTRIDGE, ExecMode.PROCEDURAL):
            opt.zero_grad(set_to_none=True)
            out = mod.forward_phase1(harness, x, None, exec_mode=mode, step_id=step)
            loss, _ = mod.compute_g1_sparsity_loss(out["g1_gates"], mode, reflex_gate_l1=0.25)
            loss.backward()
            mod.verify_frozen_kv_invariants(harness, require_grads=False)
            opt.step()

    stats = mod.benchmark_g1_sparsity(harness, device)
    assert stats["REFLEX"]["active_head_fraction"] < 0.40, f"REFLEX not lean: {stats}"
    assert (
        stats["REFLEX"]["active_head_fraction"]
        < stats["CARTRIDGE"]["active_head_fraction"]
        < stats["PROCEDURAL"]["active_head_fraction"]
    ), f"Non-monotonic G1 sparsity: {stats}"


def test_curriculum_export_and_rich_stage3_episodes() -> None:
    mod = _load_trainer_module()
    from kvhawk.world_state.staged_curriculum import StagedInductionCurriculum

    cur = StagedInductionCurriculum(train_seed=42, eval_seed=999_999)
    manifest = cur.export_for_gemma4_phase1(total_steps=4000)
    assert manifest["target_model"] == "google/gemma-4-E2B-it"
    assert manifest["gemma4_phase1_adapter_notes"]["global_kv_layers"] == [4, 9, 14]
    assert manifest["gemma4_phase1_adapter_notes"]["freeze_wk_wv"] is True

    rng = random.Random(7)
    seen_targets = [mod.generate_rich_stage3_episode(rng).target for _ in range(80)]
    assert any("<noop>" in t for t in seen_targets)
    assert any("<ground>" in t and "<leaf_" in t for t in seen_targets)
    assert any("<arm_whisker:" in t for t in seen_targets)
    assert any("<act:belt_slot_1><act:teleport_back>" in t and "<speak>" in t and "<text>" in t for t in seen_targets)
    assert any("<spawn>" in t for t in seen_targets)
    assert any("<compact>" in t for t in seen_targets)
