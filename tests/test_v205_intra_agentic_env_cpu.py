"""CPU Unit Tests for KVHawk v2.0.5 Live Intra-Agentic CoW Sandbox & 100-Tick Stream Harness.

Verifies:
  1. STRICT ZERO_TORCH_OK (`assert "torch" not in sys.modules`).
  2. 76% clean-idle / 10% stale-drift / 8% prereq-verified spawn / 6% compact stream distribution.
  3. 100-Tick continuous live-stream O(1) physical KV memory stability, 100% KVMARK commit
     verification, rogue overwrite rejection, ~76% natural <noop> rate, 0% fork-bomb, 0% apathy.
  4. Real Python AST + subprocess unit-test verifier across 3 CoW branches + KVMARK <compact>.
  5. Real Chess legality & tactics verifier, Diablo 2 10Hz reflex TTS flush, and WhiskerPool O(1) flip.
"""

from __future__ import annotations

import collections
import sys

import kvhawk.world_state as ws
from kvhawk.world_state.intra_agentic_env import (
    STREAM_PROPORTIONS,
    IntraAgenticSandbox,
    generate_deployment_stream,
    is_legal_chess_move_geometry,
    score_deployment_tick_output,
    verify_python_candidate,
)


def test_zero_torch_ok_import() -> None:
    """Importing kvhawk.world_state and intra_agentic_env MUST NEVER import torch."""
    assert "torch" not in sys.modules
    assert hasattr(ws, "IntraAgenticSandbox")
    assert hasattr(ws, "generate_deployment_stream")
    assert "torch" not in sys.modules


def test_deployment_stream_76_10_8_6_distribution() -> None:
    """Verify exact 76%/10%/8%/6% stratified stream proportions at N=100 and N=500."""
    assert STREAM_PROPORTIONS == {
        "clean_idle": 0.76,
        "stale_drift": 0.10,
        "prereq_spawn": 0.08,
        "branch_compact": 0.06,
    }
    for n, expected in (
        (100, {"clean_idle": 76, "stale_drift": 10, "prereq_spawn": 8, "branch_compact": 6}),
        (500, {"clean_idle": 380, "stale_drift": 50, "prereq_spawn": 40, "branch_compact": 30}),
    ):
        ticks = generate_deployment_stream(n_ticks=n, seed=205)
        assert len(ticks) == n
        counts = collections.Counter(t.category for t in ticks)
        assert dict(counts) == expected


def test_100tick_o1_memory_stability_and_kvmark() -> None:
    """100-tick continuous stream must prove O(1) KV memory stability, 100% KVMARK, and ~76% <noop>."""
    sb = IntraAgenticSandbox()
    res = sb.run_100tick_live_stream(policy_fn=None, n_ticks=100, seed=205)

    assert res.n_ticks == 100
    assert res.noop_count == 76
    assert 0.74 <= res.noop_rate <= 0.78
    assert res.clean_idle_noop_acc == 1.0
    assert res.stale_drift_recall == 1.0
    assert res.stale_drift_apathy_rate == 0.0
    assert res.idle_fork_bomb_rate == 0.0
    assert res.spawn_acc == 1.0
    assert res.compact_acc == 1.0

    # Strict O(1) physical KV page stability
    assert res.o1_memory_stable is True
    assert res.page_growth_delta == 0
    assert res.end_live_pages == res.start_live_pages
    assert res.kvmark_verified_commits >= 6
    assert res.kvmark_commit_rate == 1.0
    assert res.rogue_overwrites_blocked >= 1
    assert res.total_cot_pages_freed > 0
    assert res.mean_cow_fork_us > 0.0


def test_code_cow_3branch_real_python_verifier_and_kvmark() -> None:
    """All 10 Code tasks pass real AST + subprocess unit tests across 3 CoW branches with KVMARK."""
    sb = IntraAgenticSandbox()
    assert len(sb.code_suite) == 10
    for task in sb.code_suite:
        rec = sb.run_code_cow_episode(task, policy_fn=None, test_tamper_guard=True)
        assert rec.verifier_passed is True, f"{task.task_id} failed: {rec.details}"
        assert rec.kvmark_verified is True
        assert rec.rogue_tamper_rejected is True
        assert rec.cot_eviction_pct == 100.0
        assert rec.leaked_pages == 0
        assert rec.cow_fork_latency_us > 0.0

    # Verify syntax error and assertion failure are caught by real verifier
    bad_ok, bad_reason = verify_python_candidate("def f(:", "assert f() == 1")
    assert bad_ok is False and bad_reason.startswith("syntax_error")
    fail_ok, _ = verify_python_candidate("def f(): return 2", "assert f() == 1")
    assert fail_ok is False


def test_chess_diablo2_and_whisker_live_episodes() -> None:
    """All 10 Chess, 10 Diablo 2, and 10 Voice Whisker episodes verify cleanly with 0 leaks."""
    sb = IntraAgenticSandbox()

    # Chess legality + tactics
    assert is_legal_chess_move_geometry("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "w", "d1d8") is True
    assert is_legal_chess_move_geometry("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "w", "d1e2") is False
    for task in sb.chess_suite:
        rec = sb.run_chess_cow_episode(task, policy_fn=None)
        assert rec.verifier_passed is True, f"{task.task_id}: {rec.details}"
        assert rec.kvmark_verified is True
        assert rec.leaked_pages == 0

    # Diablo 2 10Hz reflex + TTS flush
    for task in sb.diablo2_suite:
        rec = sb.run_diablo2_reflex_episode(task, policy_fn=None)
        assert rec.verifier_passed is True, f"{task.task_id}: {rec.details}"
        assert rec.leaked_pages == 0

    # Voice WhiskerPool O(1) pointer-flip
    for task in sb.whisker_suite:
        rec = sb.run_whisker_voice_episode(task, policy_fn=None)
        assert rec.verifier_passed is True, f"{task.task_id}: {rec.details}"
        assert rec.leaked_pages == 0
        assert rec.whisker_flip_speedup is not None and rec.whisker_flip_speedup > 10.0


def test_counterfactual_physcost_scoring_invariants() -> None:
    """Idle fork-bomb (-0.63) and stale-drift apathy (-0.65) are strictly penalized."""
    ticks = generate_deployment_stream(n_ticks=100, seed=205)
    idle_t = next(t for t in ticks if t.category == "clean_idle")
    drift_t = next(t for t in ticks if t.category == "stale_drift")
    spawn_t = next(t for t in ticks if t.category == "prereq_spawn")
    compact_t = next(t for t in ticks if t.category == "branch_compact")

    assert score_deployment_tick_output(idle_t, "<noop>")[0] == 0.25
    assert score_deployment_tick_output(idle_t, "<spawn>")[0] == -0.63
    assert score_deployment_tick_output(drift_t, "<noop>")[0] == -0.65
    assert score_deployment_tick_output(drift_t, f"<ground>{drift_t.expected_leaf}")[0] == 0.75
    assert score_deployment_tick_output(spawn_t, "<spawn>")[0] == 0.72
    assert score_deployment_tick_output(compact_t, "<compact>")[0] == 0.92
