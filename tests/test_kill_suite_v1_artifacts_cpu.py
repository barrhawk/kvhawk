"""Deterministic CPU verification tests for KVHawk L14 Death-Flag Kill Suite v1 artifacts & runners."""
from __future__ import annotations

import json
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = ROOT / "results" / "kill_suite_v1_report.json"
REPORT_MD = ROOT / "results" / "KILL_SUITE_V1_ANALYSIS.md"
RESEARCH_DIR = ROOT / "benchmarks" / "research"


def test_kill_suite_v1_report_schema_and_budget() -> None:
    assert REPORT_JSON.is_file(), f"Missing {REPORT_JSON}"
    assert REPORT_MD.is_file(), f"Missing {REPORT_MD}"
    rep = json.loads(REPORT_JSON.read_text(encoding="utf-8"))

    # CU budget & session hygiene
    acct = rep["compute_accounting"]
    assert acct["total_cu_spent"] <= 80.0
    assert acct["within_budget"] is True
    assert acct["active_sessions_at_exit"] == 0

    # All 3 death-flag verdicts present
    verdicts = rep["verdicts"]
    for key in (
        "death_flag_1_nvme_kv_vs_raw_reprefill",
        "death_flag_2_l14_frozen_kv_60pct_ceiling",
        "death_flag_3_vs_modern_0p6b_code_rerankers",
    ):
        assert key in verdicts and verdicts[key]["verdict"]

    # Hunt 1: Pre-RoPE sanity check & tensor diff present
    h1 = rep["hunt1_k14_sink_and_recal"]
    assert h1["pre_rope_sanity_check"]["pre_rope_convention_verified"] is True
    assert h1["pre_rope_sanity_check"]["monotonic_mean_improvement"] is True
    assert h1["tensor_diff_table"]["Q_only_3bit_on_contiguous"]["K14"]["mean"] > 0.95

    # Control E: 3 split points {5, 15, 25} with explicit step floor
    ce = rep["hunt1_control_e_lsplit_sweep"]
    for sp in ("L_split_5", "L_split_15", "L_split_25"):
        assert sp in ce
        assert ce[sp]["sft_steps"] >= 160

    # Hunt 2: All 4 arms + zero-drift proofs on frozen-lower arms
    h2 = rep["hunt2_4way_matrix"]
    assert h2["arm1_e2b_l15_34_orpo_ref"]["zero_drift_proof"]["k14_max_abs_diff"] == 0.0
    assert h2["arm2_e2b_l15_34_online_grpo"]["zero_drift_proof"]["k14_max_abs_diff"] == 0.0
    assert h2["arm2_e2b_l15_34_online_grpo"]["training_config"]["total_online_rollouts"] >= 2560
    assert h2["arm3a_e2b_l0_34_unfrozen_independent_paged"]["unseen64"]["bid_f1"] > 0.70
    assert h2["arm3b_e2b_l0_34_unfrozen_contiguous"]["unseen64"]["bid_f1"] > 0.85
    assert h2["arm4_gemma4_e4b_l24_41_frozen_lower"]["zero_drift_proof"]["k23_max_abs_diff"] == 0.0

    # Hunt 3: Cold O_DIRECT separated from warm OS cache across 4K..128K
    h3 = rep["hunt3_text_crossover_a100"]["batched_vectorized_page_in"]
    ks = [r["target_k"] for r in h3["crossover_rows"]]
    assert ks == [4096, 12288, 32768, 65536, 131072]
    assert all(r["cold_nvme_mode"] == "O_DIRECT" for r in h3["crossover_rows"])
    assert h3["crossover_3x_token_threshold"]["cold_nvme_vs_raw_bf16"] == 32768

    # Hunt 4: Strict train-only calibration & all 3 rerankers present
    h4 = rep["hunt4_reranker_duel"]
    assert h4["calibration_protocol"] == "STRICT_TRAIN_ONLY_ZERO_NEG24_LEAKAGE"
    for m in ("minilm_l2_cpu", "bge_reranker_v2_m3_gpu", "qwen3_reranker_0p6b_gpu"):
        assert m in h4["models"]
        assert h4["models"][m]["unseen64"]["dep_f1"] == 0.0


def test_research_scripts_compile_cleanly() -> None:
    scripts = sorted(RESEARCH_DIR.glob("*.py"))
    assert len(scripts) >= 5
    for sp in scripts:
        py_compile.compile(str(sp), doraise=True)
