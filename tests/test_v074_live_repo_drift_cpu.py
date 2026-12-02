"""Zero-PyTorch CPU unit tests for the v0.7.4 Multi-Commit Live Repo Drift Benchmark."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = REPO_ROOT / "benchmarks" / "v074" / "eval_live_repo_drift_l4.py"
REPORT_JSON_PATH = REPO_ROOT / "results" / "v074_live_repo_drift_report.json"
REPORT_MD_PATH = REPO_ROOT / "results" / "V074_LIVE_REPO_DRIFT_REPORT.md"


class _BlockHeavyMLImports:
    """Meta-path finder that raises ImportError if torch/triton/transformers are imported."""

    BLOCKED = frozenset({"torch", "triton", "transformers"})

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        root = fullname.split(".", 1)[0]
        if root in self.BLOCKED:
            raise ImportError(f"Blocked heavy ML import under Zero-PyTorch test: {fullname}")
        return None


def _load_bench_module_zero_torch():
    blocker = _BlockHeavyMLImports()
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".", 1)[0] in blocker.BLOCKED}
    sys.meta_path.insert(0, blocker)
    try:
        spec = importlib.util.spec_from_file_location("eval_live_repo_drift_l4_cpu", BENCH_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved)


def test_zero_pytorch_import_kvhawk_and_benchmark() -> None:
    """Importing kvhawk and the v0.7.4 benchmark must never import torch/triton/transformers."""
    blocker = _BlockHeavyMLImports()
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".", 1)[0] in blocker.BLOCKED}
    sys.meta_path.insert(0, blocker)
    try:
        import kvhawk  # noqa: F401
        spec = importlib.util.spec_from_file_location("eval_live_repo_drift_l4_zpt", BENCH_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.BENCHMARK_SCHEMA == "kvhawk.v074.live_repo_drift/v1"
        for heavy in blocker.BLOCKED:
            assert heavy not in sys.modules
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved)


def test_25_commit_timeline_invariants() -> None:
    mod = _load_bench_module_zero_torch()
    base = mod.load_base_repo_snapshot(REPO_ROOT)
    assert len(base) == 10
    timeline = mod.build_25_commit_timeline(base)
    assert len(timeline) == 25

    total_q = 0
    drift_q = 0
    stab_q = 0
    compactions = 0
    prev_snap = dict(base)
    for idx, step in enumerate(timeline, start=1):
        assert step["commit_idx"] == idx
        assert 1 <= step["n_touched_files"] <= 3
        assert len(step["touched_files"]) == step["n_touched_files"]
        # Every touched file must have genuinely changed
        for rel in step["touched_files"]:
            assert step["files_snapshot"][rel] != prev_snap[rel], f"Unchanged touched file {rel} at c{idx:02d}"
        # Untouched files must be byte-identical
        for rel in mod.ALL_FILES:
            if rel not in step["touched_files"]:
                assert step["files_snapshot"][rel] == prev_snap[rel]
        prev_snap = dict(step["files_snapshot"])

        if step["compact_after"]:
            compactions += 1
        assert len(step["questions"]) == 4
        for q in step["questions"]:
            total_q += 1
            if q["kind"] == "drift":
                drift_q += 1
                assert q["expected_new"]
                assert q["stale_old"]
                for st in q["stale_old"]:
                    assert not mod._match_token(q["question"], st)
            else:
                stab_q += 1
                assert q["kind"] == "stability"
                assert not q["stale_old"]
                for tf in q["target_files"]:
                    assert tf not in step["touched_files"]

    assert total_q == 100
    assert drift_q == 50
    assert stab_q == 50
    assert compactions == 5


def test_freshness_and_stale_leak_grader() -> None:
    mod = _load_bench_module_zero_torch()
    q_num = {
        "kind": "drift",
        "expected_new": ["24"],
        "stale_old": ["8"],
    }
    assert mod.grade_turn(q_num, "The default max_erratum_blocks is 24.")["correct"] is True
    assert mod.grade_turn(q_num, "The default max_erratum_blocks is 24.")["stale_leak"] is False
    # Word-boundary: '48' must not trigger stale leak for '8'
    assert mod.grade_turn(q_num, "It is 24 (not 48).")["stale_leak"] is False
    # True stale leak
    g_stale = mod.grade_turn(q_num, "The default value of max_erratum_blocks is 8.")
    assert g_stale["correct"] is False
    assert g_stale["stale_leak"] is True
    # Contradictory answer mentioning old value still flags stale_leak
    g_both = mod.grade_turn(q_num, "It is 8 or 24.")
    assert g_both["stale_leak"] is True
    assert g_both["correct"] is False

    q_stab = {
        "kind": "stability",
        "expected_new": ["100_000_000", "100000000"],
        "stale_old": [],
    }
    assert mod.grade_turn(q_stab, "KVLAYER_BID_STRIDE is 100000000.")["correct"] is True
    assert mod.grade_turn(q_stab, "KVLAYER_BID_STRIDE is 100_000_000.")["correct"] is True
    assert mod.grade_turn(q_stab, "KVLAYER_BID_STRIDE is 500.")["correct"] is False


def test_dry_run_cpu_end_to_end() -> None:
    mod = _load_bench_module_zero_torch()
    res = mod.run_dry_run_cpu(REPO_ROOT)
    assert res["dry_run_cpu"] is True
    assert res["n_commits"] == 25
    assert res["n_questions"] == 100
    assert res["lsm_compactions_executed"] == 5
    assert res["oracle_sanity_correct"] == 100
    assert res["oracle_sanity_stale_leaks"] == 0
    assert res["stale_control_sanity_correct"] == 0
    assert res["stale_control_sanity_stale_leaks"] == 50
    assert 20_000 <= res["total_tokens_est"] <= 32_000


def test_json_vs_markdown_report_parity() -> None:
    mod = _load_bench_module_zero_torch()
    if REPORT_JSON_PATH.is_file() and REPORT_MD_PATH.is_file():
        data = json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))
        md = REPORT_MD_PATH.read_text(encoding="utf-8")
        expected_md = mod.render_markdown_report(data)
        assert md == expected_md
        a = data["arm_a_kvhawk_incremental"]["summary"]
        b = data["arm_b_frozen_stale_control"]["summary"]
        cmp = data["workday_comparison"]
        assert f"{a['overall_correct']}/{a['n_turns']}" in md
        assert f"{a['drift_correct']}/{a['drift_n']}" in md
        assert f"{a['stale_leaks']}/{a['drift_n']}" in md
        assert f"{b['stale_leaks']}/{b['drift_n']}" in md
        assert f"{cmp['kvhawk_total_workday_s']:.1f} s" in md
        assert f"{cmp['speedup_vs_8k_rag']}x" in md
        assert f"{cmp['speedup_vs_full_bf16']}x" in md
    else:
        pytest.skip("Live L4 report artifacts not yet generated")
