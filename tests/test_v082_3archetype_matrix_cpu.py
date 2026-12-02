"""Zero-PyTorch CPU unit & parity tests for KVHawk v0.8.2 Full 3-Archetype Matrix."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = REPO_ROOT / "benchmarks" / "v082" / "eval_3archetype_matrix.py"
HYPIC_REPORT_PATH = REPO_ROOT / "results" / "hypic_longbench_v2_report.json"
REPORT_JSON_PATH = REPO_ROOT / "results" / "v082_3archetype_matrix_report.json"
REPORT_MD_PATH = REPO_ROOT / "results" / "V082_3ARCHETYPE_MATRIX_REPORT.md"

_FORBIDDEN_ML_MODS = ("torch", "triton", "transformers", "vllm", "lmcache")


class _BlockMLImports:
    """Meta-path import blocker enforcing strict Zero-PyTorch CPU purity."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        root = fullname.split(".", 1)[0]
        if root in _FORBIDDEN_ML_MODS:
            raise ImportError(f"Blocked forbidden GPU/ML import in CPU test: {fullname}")
        return None


def _load_bench_module() -> Any:
    blocker = _BlockMLImports()
    sys.meta_path.insert(0, blocker)
    try:
        spec = importlib.util.spec_from_file_location("eval_3archetype_matrix_cpu", BENCH_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.meta_path.remove(blocker)


def test_zero_pytorch_import_purity() -> None:
    """Importing `kvhawk` and `eval_3archetype_matrix.py` must NEVER import torch/transformers/vllm."""
    mod = _load_bench_module()
    for forbidden in _FORBIDDEN_ML_MODS:
        assert forbidden not in sys.modules, f"Unexpectedly imported {forbidden} during CPU import!"
    assert mod.REPORT_SCHEMA == "kvhawk.v082.3archetype_matrix/v1"


def test_dry_run_cpu_mode() -> None:
    """`run_dry_run_cpu` verifies geometry, Gemma-4 canonical loader, McNemar, and RULER probes."""
    mod = _load_bench_module()
    res = mod.run_dry_run_cpu(HYPIC_REPORT_PATH)
    assert res["mode"] == "dry_run_cpu"
    assert res["gemma4_loaded_overall_pct"] == 53.0
    assert res["qwen_bytes_per_tok_3bit"] == 11_200
    assert res["deepseek_bytes_per_tok_3bit"] == 5_940
    assert res["ruler_4k_probes"] == 20


def test_bootstrap_ci_and_exact_mcnemar_math() -> None:
    """Verify exact two-sided McNemar binomial p-values and 1000-resample deterministic bootstrap CIs."""
    mod = _load_bench_module()

    # Exact case 1: 0 discordant pairs -> p = 1.0
    res_tie = mod.exact_mcnemar_pvalue([True, False, True], [True, False, True])
    assert res_tie["discordant"] == 0
    assert res_tie["mcnemar_exact_p"] == 1.0

    # Exact case 2: 5 vs 0 discordant -> 2 * (1/32) = 0.0625
    a = [True] * 5 + [False] * 5
    b = [False] * 10
    res_5_0 = mod.exact_mcnemar_pvalue(a, b)
    assert res_5_0["a_only_win"] == 5 and res_5_0["b_only_win"] == 0
    assert abs(res_5_0["mcnemar_exact_p"] - 0.0625) < 1e-6

    # Exact case 3: matches Gemma-4 HYPIC vs Arm 2 (8 vs 13 discordant -> 0.38331)
    a3 = [True] * 45 + [True] * 8 + [False] * 13 + [False] * 34
    b3 = [True] * 45 + [False] * 8 + [True] * 13 + [False] * 34
    res_g4 = mod.exact_mcnemar_pvalue(a3, b3)
    assert res_g4["both_win"] == 45
    assert res_g4["a_only_win"] == 8 and res_g4["b_only_win"] == 13
    assert abs(res_g4["mcnemar_exact_p"] - 0.38331) < 1e-5

    # Bootstrap CI determinism & bounds
    vals = [1.0] * 60 + [0.0] * 40
    ci1 = mod.bootstrap_ci_mean(vals, n_boot=1000, seed=42)
    ci2 = mod.bootstrap_ci_mean(vals, n_boot=1000, seed=42)
    assert ci1 == ci2
    assert 48.0 <= ci1[0] < 60.0 < ci1[1] <= 72.0


def test_verbatim_upstream_extractor_and_result_py() -> None:
    """Verify verbatim upstream `extract_answer` and `result.py` (`compensated=False`)."""
    mod = _load_bench_module()

    assert mod.extract_answer("**The correct answer is (D)**.") == "D"
    assert mod.extract_answer("Therefore, The correct answer is A.") == "A"
    assert mod.extract_answer("I am unsure.") is None

    assert mod.score_prediction("A", "A", compensated=False) == (True, 1.0)
    assert mod.score_prediction(None, "A", compensated=False) == (False, 0.0)
    with pytest.raises(AssertionError):
        mod.score_prediction(None, "A", compensated=True)

    recs = [
        {"_id": "1", "domain": "Code Repository Understanding", "difficulty": "easy", "length": "short", "pred": "A", "judge": True, "ttft_ms": 100.0, "total_latency_ms": 500.0, "generated_tokens": 20},
        {"_id": "2", "domain": "Multi-Document QA", "difficulty": "hard", "length": "long", "pred": None, "judge": False, "ttft_ms": 200.0, "total_latency_ms": 600.0, "generated_tokens": 50},
    ]
    up = mod.upstream_result_py_metrics(recs, compensated=False)
    assert up["overall_acc"] == 50.0
    assert up["easy_acc"] == 100.0
    assert up["hard_acc"] == 0.0
    assert up["short_acc"] == 100.0
    assert up["long_acc"] == 0.0


def test_ruler_probe_generator_and_grader() -> None:
    """Verify RULER multi-needle generator produces 20 verifiable probes per length."""
    mod = _load_bench_module()
    for length in (4096, 8192, 16384, 32768):
        suites = mod.build_ruler_probes(length, n_haystacks=4, needles_per_haystack=5)
        assert len(suites) == 4
        probes = [p for s in suites for p in s["probes"]]
        assert len(probes) == 20
        seen_keys = set()
        for s in suites:
            for p in s["probes"]:
                assert p["key_id"] not in seen_keys
                seen_keys.add(p["key_id"])
                assert p["expected_value"] in s["context_text"]
                assert mod.grade_ruler_response(p["expected_value"], p["expected_value"])
                assert not mod.grade_ruler_response("999999" if p["expected_value"] != "999999" else "111111", p["expected_value"])


def test_report_json_vs_md_parity() -> None:
    """Verify JSON and Markdown unified 3-Archetype reports match when present."""
    if not REPORT_JSON_PATH.is_file() or not REPORT_MD_PATH.is_file():
        pytest.skip("Unified v0.8.2 report not yet generated on this checkout")

    mod = _load_bench_module()
    report = json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))
    md = REPORT_MD_PATH.read_text(encoding="utf-8")

    assert report["schema"] == mod.REPORT_SCHEMA
    assert report["dataset"]["manifest_items"] == 100
    assert report["dataset"]["manifest_sha256"] == mod.MANIFEST_EXPECTED_SHA256

    archs = report["archetypes_longbench_100"]
    assert set(archs.keys()) == {"gemma4_26b_keqv", "qwen25_coder_7b_gqa", "deepseek_v2_lite_mla"}

    # Verify all 3 models & key numbers appear verbatim in Markdown
    assert "google/gemma-4-26B-A4B-it" in md
    assert "Qwen/Qwen2.5-Coder-7B-Instruct" in md
    assert "deepseek-ai/DeepSeek-V2-Lite-Chat" in md
    assert f"{archs['qwen25_coder_7b_gqa']['kvhawk']['accuracy_pct']:.1f}%" in md
    assert f"{archs['deepseek_v2_lite_mla']['kvhawk']['accuracy_pct']:.1f}%" in md
    assert f"{archs['qwen25_coder_7b_gqa']['paired']['overall']['mcnemar_exact_p']}" in md
    assert f"{archs['deepseek_v2_lite_mla']['paired']['overall']['mcnemar_exact_p']}" in md

    # Verify RULER and vLLM sections exist
    assert "RULER Multi-Length" in md
    assert "vLLM" in md
    assert report["compute_ledger"]["session_stopped"] is True
    assert float(report["compute_ledger"]["cu_spent"]) <= 55.0
