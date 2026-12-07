"""Unit tests for One-Command Public Skeptic Verifier (`scripts/audit_platos_light_receipts.py`).

Tests:
  - Strict ZERO_TORCH_OK (pure Python stdlib at top-level; no torch/numpy/scipy imported)
  - Exact Fisher's Exact Test hypergeometric math (`math.comb`)
  - Exact Binomial upper-tail p-values for dual-directional flips
  - Deterministic paired bootstrap 95% CI (seed=228, 1,000 resamples)
  - True dual-directional counterfactual flip detection & verbatim formatting
  - Automatic Honesty Red-Flag Warnings (`native_oracle < 0.50`, negative control EM > 0,
    PLS hub `||mu||/sigma > 1.0`, asymmetric zero-EM, tampered eval script SHA-256)
  - PLS Hub DC-mean baseline & Pythagorean centered dynamic `rel_l2`, `R^2`, `centered_angle_deg`
  - Triton mount benchmark sum/ratio (`<= 0.01 ms`), `single_shot`, and anti-synthetic checks
  - End-to-end CLI JSON & Markdown report generation (repeatable `--jsonl`, exit codes)
"""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "audit_platos_light_receipts.py"


def _load_auditor_module():
    spec = importlib.util.spec_from_file_location("audit_platos_light_receipts", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


aud = _load_auditor_module()


def _make_record(
    *,
    direction: str = "E4B->Qwen3-8B:3bit",
    track: str = "track_a_semantic_cf",
    arm: str = "mounted",
    example_id: str = "semantic_cf:task_00",
    expected_answer: str = "Vega",
    pred_text: str = "Answer: Vega",
    normalized_em: float = 1.0,
    strict_em: float = 0.0,
    oracle_cont_kl: float = 0.25,
    oracle_cont_nll: float = 0.26,
    attn_out_cos: float = 0.85,
    gpu_sku: str = "NVIDIA A100-SXM4-40GB",
) -> dict[str, Any]:
    return {
        "example_id": example_id,
        "track": track,
        "arm": arm,
        "direction": direction,
        "ctx_len": 1800,
        "gpu_sku": gpu_sku,
        "latency_ms": 200.0,
        "query_text": "What is the answer?",
        "expected_answer": expected_answer,
        "pred_text": pred_text,
        "oracle_cont_len": 6,
        "metrics": {
            "strict_em": strict_em,
            "normalized_em": normalized_em,
            "attn_out_cos": attn_out_cos,
            "oracle_cont_kl": oracle_cont_kl,
            "oracle_cont_nll": oracle_cont_nll,
            "neg_full_seq_kl": -oracle_cont_kl,
            "neg_nll": -oracle_cont_nll,
        },
    }


def _build_synthetic_direction_records(
    direction: str = "E4B->Qwen3-8B:3bit",
    *,
    oracle_multiturn_hits: int = 1,
    seam_codeqa_hits: int = 1,
    dual_flips_track_a: int = 4,
    same_gt_pair_on_track_a: bool = True,
) -> list[dict[str, Any]]:
    """Create a realistic 3-track x 7-arm record set with controlled hits & red flags."""
    recs: list[dict[str, Any]] = []
    # Track A: 6 tasks
    for i in range(6):
        eid = f"semantic_cf:task_{i:02d}"
        m_gt = f"VAL_A_{i}"
        # Make index 5 share expected_answer with mounted if same_gt_pair_on_track_a
        cf_gt = m_gt if (same_gt_pair_on_track_a and i == 5) else f"VAL_B_{i}"
        is_flip = i < dual_flips_track_a
        m_hit = 1.0 if (is_flip or i == 5) else 0.0
        cf_hit = 1.0 if (is_flip or i == 5) else 0.0

        recs.append(_make_record(direction=direction, track="track_a_semantic_cf", arm="native_oracle", example_id=eid, expected_answer=m_gt, pred_text=f"Answer: {m_gt}", normalized_em=1.0, oracle_cont_kl=0.0, oracle_cont_nll=0.001, attn_out_cos=1.0))
        recs.append(_make_record(direction=direction, track="track_a_semantic_cf", arm="mounted", example_id=eid, expected_answer=m_gt, pred_text=f"Answer: {m_gt if m_hit else 'WRONG'}", normalized_em=m_hit, oracle_cont_kl=0.5 + 0.1 * i, oracle_cont_nll=0.51 + 0.1 * i, attn_out_cos=0.80))
        recs.append(_make_record(direction=direction, track="track_a_semantic_cf", arm="counterfactual_nonce_swap", example_id=eid, expected_answer=cf_gt, pred_text=f"Answer: {cf_gt if cf_hit else 'WRONG_CF'}", normalized_em=cf_hit, oracle_cont_kl=0.6 + 0.1 * i, oracle_cont_nll=0.61 + 0.1 * i, attn_out_cos=0.79))
        recs.append(_make_record(direction=direction, track="track_a_semantic_cf", arm="wrong_cartridge", example_id=eid, expected_answer=m_gt, pred_text="Answer: wrong_guess", normalized_em=0.0, oracle_cont_kl=4.5 + 0.1 * i, oracle_cont_nll=4.51 + 0.1 * i, attn_out_cos=0.68))
        recs.append(_make_record(direction=direction, track="track_a_semantic_cf", arm="seam_only", example_id=eid, expected_answer=m_gt, pred_text="Answer: no_ctx", normalized_em=0.0, oracle_cont_kl=5.5 + 0.1 * i, oracle_cont_nll=5.51 + 0.1 * i, attn_out_cos=0.65))
        recs.append(_make_record(direction=direction, track="track_a_semantic_cf", arm="random_or_shuffled_spoke", example_id=eid, expected_answer=m_gt, pred_text="Answer: rand", normalized_em=0.0, oracle_cont_kl=6.0, oracle_cont_nll=6.01, attn_out_cos=0.55))
        recs.append(_make_record(direction=direction, track="track_a_semantic_cf", arm="no_context", example_id=eid, expected_answer=m_gt, pred_text="Answer: empty", normalized_em=0.0, oracle_cont_kl=6.2, oracle_cont_nll=6.21, attn_out_cos=0.60))

    # Track B: 4 tasks (with optional seam_only hit on repo_sym_watcher)
    for i in range(4):
        eid = "code_qa:repo_sym_watcher" if i == 0 else f"code_qa:sym_{i:02d}"
        m_gt = "WorkspaceWatcher" if i == 0 else f"Sym{i}"
        cf_gt = f"kvh_{i:04x}"
        seam_hit = 1.0 if i < seam_codeqa_hits else 0.0
        recs.append(_make_record(direction=direction, track="track_b_code_qa", arm="native_oracle", example_id=eid, expected_answer=m_gt, pred_text=f"Answer: {m_gt}", normalized_em=1.0, oracle_cont_kl=0.0, oracle_cont_nll=0.001, attn_out_cos=1.0))
        recs.append(_make_record(direction=direction, track="track_b_code_qa", arm="mounted", example_id=eid, expected_answer=m_gt, pred_text=f"Answer: {m_gt if i == 0 else 'Miss'}", normalized_em=1.0 if i == 0 else 0.0, oracle_cont_kl=1.8, oracle_cont_nll=1.81, attn_out_cos=0.75))
        recs.append(_make_record(direction=direction, track="track_b_code_qa", arm="counterfactual_nonce_swap", example_id=eid, expected_answer=cf_gt, pred_text="Answer: Miss", normalized_em=0.0, oracle_cont_kl=2.1, oracle_cont_nll=2.11, attn_out_cos=0.73))
        recs.append(_make_record(direction=direction, track="track_b_code_qa", arm="wrong_cartridge", example_id=eid, expected_answer=m_gt, pred_text="Answer: WrongSym", normalized_em=0.0, oracle_cont_kl=4.8, oracle_cont_nll=4.81, attn_out_cos=0.69))
        recs.append(_make_record(direction=direction, track="track_b_code_qa", arm="seam_only", example_id=eid, expected_answer=m_gt, pred_text=f"Answer: {m_gt if seam_hit else 'Unknown'}", normalized_em=seam_hit, oracle_cont_kl=5.2, oracle_cont_nll=5.21, attn_out_cos=0.68))
        recs.append(_make_record(direction=direction, track="track_b_code_qa", arm="random_or_shuffled_spoke", example_id=eid, expected_answer=m_gt, pred_text="Answer: Rand", normalized_em=0.0, oracle_cont_kl=5.5, oracle_cont_nll=5.51, attn_out_cos=0.55))
        recs.append(_make_record(direction=direction, track="track_b_code_qa", arm="no_context", example_id=eid, expected_answer=m_gt, pred_text="Answer: None", normalized_em=0.0, oracle_cont_kl=5.9, oracle_cont_nll=5.91, attn_out_cos=0.62))

    # MultiTurn: 4 tasks (with optional low oracle EM < 0.50)
    for i in range(4):
        eid = f"multiturn:ctx_{i:02d}"
        m_gt = str(1000 + i)
        cf_gt = str(9000 + i)
        or_hit = 1.0 if i < oracle_multiturn_hits else 0.0
        recs.append(_make_record(direction=direction, track="multiturn", arm="native_oracle", example_id=eid, expected_answer=m_gt, pred_text=f"Answer: {m_gt if or_hit else 'extra ' + m_gt}", normalized_em=or_hit, oracle_cont_kl=0.0, oracle_cont_nll=0.001, attn_out_cos=1.0))
        recs.append(_make_record(direction=direction, track="multiturn", arm="mounted", example_id=eid, expected_answer=m_gt, pred_text="Answer: miss", normalized_em=0.0, oracle_cont_kl=2.2, oracle_cont_nll=2.21, attn_out_cos=0.72))
        recs.append(_make_record(direction=direction, track="multiturn", arm="counterfactual_nonce_swap", example_id=eid, expected_answer=cf_gt, pred_text="Answer: miss", normalized_em=0.0, oracle_cont_kl=2.4, oracle_cont_nll=2.41, attn_out_cos=0.71))
        recs.append(_make_record(direction=direction, track="multiturn", arm="wrong_cartridge", example_id=eid, expected_answer=m_gt, pred_text="Answer: 0", normalized_em=0.0, oracle_cont_kl=5.0, oracle_cont_nll=5.01, attn_out_cos=0.68))
        recs.append(_make_record(direction=direction, track="multiturn", arm="seam_only", example_id=eid, expected_answer=m_gt, pred_text="Answer: 0", normalized_em=0.0, oracle_cont_kl=5.4, oracle_cont_nll=5.41, attn_out_cos=0.66))
        recs.append(_make_record(direction=direction, track="multiturn", arm="random_or_shuffled_spoke", example_id=eid, expected_answer=m_gt, pred_text="Answer: 0", normalized_em=0.0, oracle_cont_kl=5.6, oracle_cont_nll=5.61, attn_out_cos=0.55))
        recs.append(_make_record(direction=direction, track="multiturn", arm="no_context", example_id=eid, expected_answer=m_gt, pred_text="Answer: 0", normalized_em=0.0, oracle_cont_kl=6.0, oracle_cont_nll=6.01, attn_out_cos=0.61))

    return recs


# ---------------------------------------------------------------------------
# 1. ZERO_TORCH_OK Pure-Stdlib Verification
# ---------------------------------------------------------------------------


def test_zero_torch_ok_on_import_and_jsonl_run(tmp_path: Path) -> None:
    """Importing and running JSONL audit MUST NOT import torch, numpy, or scipy."""
    jsonl = tmp_path / "sample.jsonl"
    recs = _build_synthetic_direction_records()
    jsonl.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    code = f"""
import importlib.util, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("aud", {str(_SCRIPT_PATH)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
for forbidden in ("torch", "scipy", "numpy"):
    assert forbidden not in sys.modules, f"Forbidden top-level import: {{forbidden}}"

rc = mod.main(["--jsonl", {str(jsonl)!r}, "--quiet"])
assert rc == 0
for forbidden in ("torch", "scipy", "numpy"):
    assert forbidden not in sys.modules, f"Forbidden import during JSONL audit: {{forbidden}}"
print("ZERO_TORCH_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "ZERO_TORCH_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Exact Fisher's Exact Test & Binomial Tail Math
# ---------------------------------------------------------------------------


def test_fisher_exact_greater_known_values() -> None:
    # 0/25 vs 0/25 -> p = 1.0
    assert aud.fisher_exact_greater(0, 25, 0, 25) == pytest.approx(1.0, abs=1e-12)
    # 0/20 vs 1/20 -> p = 1.0 (testing p1 > p2)
    assert aud.fisher_exact_greater(0, 20, 1, 20) == pytest.approx(1.0, abs=1e-12)
    # 2/2 vs 0/2 -> C(2,2)*C(2,0)/C(4,2) = 1/6
    assert aud.fisher_exact_greater(2, 2, 0, 2) == pytest.approx(1.0 / 6.0, rel=1e-12)
    # 16/25 vs 0/25 -> C(16,16)*C(34,9)/C(50,25)
    expected_16_0 = math.comb(34, 9) / math.comb(50, 25)
    assert aud.fisher_exact_greater(16, 25, 0, 25) == pytest.approx(expected_16_0, rel=1e-12)
    # 10/25 vs 1/25 -> [C(11,10)*C(39,15) + C(11,11)*C(39,14)] / C(50,25)
    expected_10_1 = (
        math.comb(11, 10) * math.comb(39, 15) + math.comb(11, 11) * math.comb(39, 14)
    ) / math.comb(50, 25)
    assert aud.fisher_exact_greater(10, 25, 1, 25) == pytest.approx(expected_10_1, rel=1e-12)
    # Large N stability (no float overflow in comb/comb)
    p_large = aud.fisher_exact_greater(600, 1000, 400, 1000)
    assert 0.0 < p_large < 1e-15


def test_fisher_exact_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        aud.fisher_exact_greater(-1, 10, 0, 10)
    with pytest.raises(ValueError):
        aud.fisher_exact_greater(11, 10, 0, 10)
    with pytest.raises(ValueError):
        aud.fisher_exact_greater(0, 0, 0, 10)


def test_binomial_upper_tail_known_values() -> None:
    assert aud.binomial_upper_tail(0, 25, 0.0025) == 1.0
    assert aud.binomial_upper_tail(26, 25, 0.0025) == 0.0
    # P(X >= 1) for Bin(10, 0.1) = 1 - 0.9^10
    assert aud.binomial_upper_tail(1, 10, 0.1) == pytest.approx(1.0 - 0.9**10, rel=1e-12)
    # Direct sum check for 10/25 dual flips at p_dual=0.0025 and 0.01
    for p_dual in (0.0025, 0.01):
        exact = sum(math.comb(25, x) * (p_dual**x) * ((1.0 - p_dual) ** (25 - x)) for x in range(10, 26))
        assert aud.binomial_upper_tail(10, 25, p_dual) == pytest.approx(exact, rel=1e-12)


def test_paired_bootstrap_kl_reduction_deterministic() -> None:
    mounted = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]
    wrong = [4.5, 4.7, 4.9, 5.1, 5.3, 5.5]
    r1 = aud.paired_bootstrap_kl_reduction(mounted, wrong, n_resamples=1000, seed=228)
    r2 = aud.paired_bootstrap_kl_reduction(mounted, wrong, n_resamples=1000, seed=228)
    assert r1 == r2
    assert r1["mean_reduction"] == pytest.approx(4.0, abs=1e-6)
    assert r1["ci_low"] == pytest.approx(4.0, abs=1e-6)
    assert r1["ci_high"] == pytest.approx(4.0, abs=1e-6)
    assert r1["significant"] is True

    # Negative reduction (mounted worse than baseline) -> not significant
    r_bad = aud.paired_bootstrap_kl_reduction(wrong, mounted, n_resamples=1000, seed=228)
    assert r_bad["mean_reduction"] == pytest.approx(-4.0, abs=1e-6)
    assert r_bad["significant"] is False


# ---------------------------------------------------------------------------
# 3. Dual-Flip Detection & Automatic Honesty Red-Flag Warnings
# ---------------------------------------------------------------------------


def test_dual_flip_detection_and_red_flags() -> None:
    recs = _build_synthetic_direction_records(
        direction="E4B->Qwen3-8B:3bit",
        oracle_multiturn_hits=1,  # 1/4 = 0.25 < 0.50 -> ORACLE_LOW_ACCURACY
        seam_codeqa_hits=1,  # 1/4 on repo_sym_watcher -> NEGATIVE_CONTROL_HIT
        dual_flips_track_a=4,
        same_gt_pair_on_track_a=True,  # task_05 has identical GT so MUST NOT count as flip
    )
    res = aud.audit_jsonl_records(recs, bootstrap_resamples=500, bootstrap_seed=228)
    d = res["directions"]["E4B->Qwen3-8B:3bit"]

    # Track A has 6 tasks, 5 with distinct GT (task_05 has same GT), 4 true dual flips
    ta_df = d["dual_flips"]["tracks"]["track_a_semantic_cf"]
    assert ta_df["n_paired"] == 6
    assert ta_df["n_distinct_gt"] == 5
    assert ta_df["mounted_hits"] == 5
    assert ta_df["cf_swap_hits"] == 5
    assert ta_df["dual_flip_count"] == 4
    assert len(ta_df["flips"]) == 4
    assert all(fl["task_id"] != "semantic_cf:task_05" for fl in ta_df["flips"])
    # Check verbatim string format includes GT -> pred (KL) and wrong_cartridge
    first_v = ta_df["flips"][0]["verbatim"]
    assert "semantic_cf:task_00" in first_v
    assert "VAL_A_0 -> Answer: VAL_A_0" in first_v
    assert "VAL_B_0 -> Answer: VAL_B_0" in first_v
    assert "Answer: wrong_guess" in first_v

    # Check red flags fired cleanly
    codes = [w["code"] for w in d["warnings"]]
    assert "ORACLE_LOW_ACCURACY" in codes
    assert "NEGATIVE_CONTROL_HIT" in codes
    neg_w = [w for w in d["warnings"] if w["code"] == "NEGATIVE_CONTROL_HIT"][0]
    assert neg_w["arm"] == "seam_only"
    assert neg_w["track"] == "track_b_code_qa"
    assert neg_w["examples"][0]["example_id"] == "code_qa:repo_sym_watcher"


# ---------------------------------------------------------------------------
# 4. PLS Hub DC-Mean Baseline & Pythagorean Centered Geometry Audit
# ---------------------------------------------------------------------------


def test_pls_hub_pythagorean_and_high_dc_red_flag() -> None:
    # Construct a pure-Python 2-band grouped PLS dict:
    # Family A: ||mu_A|| = 3.0, sigma_A = 4.0 -> ||mu_A||/sigma_A = 0.75 (<= 1.0), DC_angle = arccos(3/5) = 53.1301 deg
    # Family B: band0 (||mu||=6, sig=3), band1 (||mu||=8, sig=4)
    #   -> ||mu_B|| = 10.0, sigma_B = 5.0 -> ||mu_B||/sigma_B = 2.0 (> 1.0 RED FLAG!),
    #      sqrt(1 + r^2) = sqrt(5), DC_angle = arccos(2/sqrt(5)) = 26.5651 deg
    # Suppose phase0_e2q has rel_l2_k = 0.30 -> centered_rel_l2 = 0.30 * sqrt(5) = 0.670820,
    #   R^2 = 1 - 0.09 * 5 = 0.55, centered_angle = arccos(sqrt(0.55)) = 42.1304 deg
    ckpt = {
        "schema": "kvhawk.v243b_pls_hub/v1",
        "hub_dim": 16,
        "num_bands": 2,
        "pls_k": {
            "num_bands": 2,
            "band_dim": 8,
            "d_a": 2,
            "d_b": 4,
            "n_samples": 1000,
            "mu_A": [3.0, 0.0],
            "band_hubs": [
                {"rank": 8, "effective_rank": 8, "d_b": 2, "sigma_A": 4.0, "mu_B": [6.0, 0.0], "sigma_B": 3.0},
                {"rank": 8, "effective_rank": 8, "d_b": 2, "sigma_A": 4.0, "mu_B": [0.0, 8.0], "sigma_B": 4.0},
            ],
        },
        "phase0_e2q": {
            "angle_deg": 24.0,
            "mean_cos_k": 0.9135,
            "rel_l2_k": 0.30,
            "sigma_active_cross": 0.42,
        },
        "phase0_q2e": {
            "angle_deg": 35.0,
            "mean_cos_k": 0.8192,
            "rel_l2_k": 0.50,
            "sigma_active_cross": 0.41,
        },
    }
    out = aud.audit_pls_hub_dict(ckpt)

    e2q = out["directions"]["phase0_e2q"]
    assert e2q["target_family"] == "B"
    assert e2q["target_mu_over_sigma"] == pytest.approx(2.0, abs=1e-6)
    assert e2q["dc_only_angle_deg"] == pytest.approx(math.degrees(math.acos(2.0 / math.sqrt(5.0))), abs=1e-3)
    assert e2q["pythagorean"]["centered_rel_l2"] == pytest.approx(0.30 * math.sqrt(5.0), abs=1e-5)
    assert e2q["pythagorean"]["centered_r2"] == pytest.approx(0.55, abs=1e-5)
    assert e2q["pythagorean"]["centered_angle_deg"] == pytest.approx(
        math.degrees(math.acos(math.sqrt(0.55))), abs=1e-3
    )

    q2e = out["directions"]["phase0_q2e"]
    assert q2e["target_family"] == "A"
    assert q2e["target_mu_over_sigma"] == pytest.approx(0.75, abs=1e-6)
    assert q2e["pythagorean"]["centered_rel_l2"] == pytest.approx(0.50 * 1.25, abs=1e-5)
    assert q2e["pythagorean"]["centered_r2"] == pytest.approx(1.0 - 0.625**2, abs=1e-5)

    # Red flag MUST fire for Family B (mu/sigma = 2.0 > 1.0) and NOT for Family A (0.75)
    pls_flags = [w for w in out["warnings"] if w["code"] == "PLS_HIGH_DC_MEAN"]
    assert len(pls_flags) == 1
    assert pls_flags[0]["family"] == "family_B"


# ---------------------------------------------------------------------------
# 5. Triton Mount Benchmark Verification
# ---------------------------------------------------------------------------


def _sample_real_triton_bench() -> dict[str, Any]:
    return {
        "schema": "kvhawk.triton_mount_bench/v2.0_real_native_prefill",
        "device": "NVIDIA A100-SXM4-40GB",
        "native_model": {
            "model_id": "google/gemma-4-E2B-it",
            "dtype": "torch.bfloat16",
            "attn_implementation": "sdpa",
            "weights_vram_gib": 9.508,
        },
        "real_seam_tokens": 48,
        "real_seam_ms": 58.941,
        "parity": [{"num_bands": 3, "num_slots": 4096, "max_abs_diff_fp32": 1.43e-6}],
        "rows": [
            {
                "context_len": 4096,
                "eager_unpack_ms": 125.401,
                "eager_h2d_ms": 12.496,
                "eager_spoke_ms": 4.172,
                "eager_ttft_ms": 201.01,
                "parse_ms": 3.777,
                "fused_h2d_ms": 1.25,
                "triton_unpack_ms": 0.295,
                "fused_spoke_ms": 4.113,
                "real_seam_ms": 58.941,
                "fused_gpu_mount_ms": 64.598,
                "fused_total_ttft_ms": 68.375,
                "unpack_speedup_x": 425.61,
                "ttft_speedup_x": 2.94,
                "real_native_prefill_ms": 109.535,
                "native_prefill_mode": "single_shot",
                "vs_native_gpu_x": 1.70,
                "vs_native_total_x": 1.60,
                "triton_unpack_share_pct": 0.43,
            }
        ],
        "speedup_4k_vs_native": 1.70,
        "production_ready": True,
    }


def test_triton_bench_pass_and_tamper_detection() -> None:
    clean = _sample_real_triton_bench()
    ok_res = aud.audit_triton_bench_dict(clean)
    assert ok_res["verified"] is True
    assert ok_res["all_single_shot"] is True
    assert ok_res["zero_synthetic_constants"] is True
    assert ok_res["max_sum_err_ms"] <= 0.01

    # Tamper sum by +0.05 ms -> must fail
    bad_sum = _sample_real_triton_bench()
    bad_sum["rows"][0]["fused_gpu_mount_ms"] += 0.05
    bad_sum_res = aud.audit_triton_bench_dict(bad_sum)
    assert bad_sum_res["verified"] is False
    assert bad_sum_res["max_sum_err_ms"] > 0.01

    # Synthetic constant seam_ms = 4.5 + non-single_shot -> must fail with red flags
    synth = _sample_real_triton_bench()
    synth["real_seam_ms"] = 4.5
    synth["rows"][0]["real_seam_ms"] = 4.5
    synth["rows"][0]["native_prefill_mode"] = "chunked"
    synth_res = aud.audit_triton_bench_dict(synth)
    assert synth_res["verified"] is False
    assert synth_res["all_single_shot"] is False
    assert synth_res["zero_synthetic_constants"] is False
    codes = {w["code"] for w in synth_res["warnings"]}
    assert "TRITON_NOT_SINGLE_SHOT" in codes
    assert "TRITON_SYNTHETIC_CONSTANT" in codes


# ---------------------------------------------------------------------------
# 6. End-to-End CLI JSON & Markdown Output + Locked SHA-256 Check
# ---------------------------------------------------------------------------


def test_cli_json_and_md_output_and_tampered_eval_script(tmp_path: Path) -> None:
    j1 = tmp_path / "row1.jsonl"
    j2 = tmp_path / "row2.jsonl"
    j1.write_text(
        "\n".join(json.dumps(r) for r in _build_synthetic_direction_records("E4B->E2B:3bit", oracle_multiturn_hits=4, seam_codeqa_hits=0))
        + "\n",
        encoding="utf-8",
    )
    j2.write_text(
        "\n".join(json.dumps(r) for r in _build_synthetic_direction_records("E4B->Qwen3-8B:3bit", oracle_multiturn_hits=1, seam_codeqa_hits=1))
        + "\n",
        encoding="utf-8",
    )
    tb = tmp_path / "triton.json"
    tb.write_text(json.dumps(_sample_real_triton_bench()), encoding="utf-8")

    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    eval_script = _REPO_ROOT / "benchmarks" / "v228" / "eval_kvlight_strict.py"

    rc = aud.main(
        [
            "--jsonl",
            str(j1),
            "--jsonl",
            str(j2),
            "--eval-script",
            str(eval_script),
            "--triton-bench",
            str(tb),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--quiet",
        ]
    )
    assert rc == 0
    assert out_json.exists() and out_md.exists()

    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["integrity_ok"] is True
    assert parsed["eval_script"]["verified"] is True
    assert len(parsed["jsonl_audits"]) == 2
    assert len(parsed["triton_bench_audits"]) == 1

    md_text = out_md.read_text(encoding="utf-8")
    assert "Automatic Honesty Red-Flag Warnings" in md_text
    assert "ORACLE_LOW_ACCURACY" in md_text
    assert "NEGATIVE_CONTROL_HIT" in md_text
    assert "True Dual-Directional Counterfactual Flips" in md_text
    assert "Triton Mount Benchmark Verification" in md_text
    assert "E4B->E2B:3bit" in md_text
    assert "E4B->Qwen3-8B:3bit" in md_text

    # Tampered eval script MUST produce exit code 2 and still write report with mismatch flag
    tampered = tmp_path / "tampered_eval.py"
    tampered.write_text("# tampered\n", encoding="utf-8")
    tampered_json = tmp_path / "tampered_audit.json"
    rc_bad = aud.main(
        [
            "--jsonl",
            str(j1),
            "--eval-script",
            str(tampered),
            "--out-json",
            str(tampered_json),
            "--quiet",
        ]
    )
    assert rc_bad == 2
    t_parsed = json.loads(tampered_json.read_text(encoding="utf-8"))
    assert t_parsed["integrity_ok"] is False
    assert t_parsed["eval_script"]["verified"] is False


def test_flat_pls_hub_negative_r2_and_values_dc_flag() -> None:
    """Flat (non-grouped) PLS hub supports `phase0_e2i`/`phase0_i2e` & clamps negative R^2."""
    ckpt = {
        "schema": "kvhawk.v243_pls_hub/v1",
        "hub_dim": 512,
        "num_bands": 1,
        "pls_k": {
            "d_a": 2,
            "d_b": 2,
            "n_samples": 500,
            "mu_A": [1.0, 0.0],
            "mu_B": [3.0, 4.0],  # ||mu_B|| = 5.0
            "sigma_A": 2.0,  # ratio = 0.5
            "sigma_B": 2.5,  # ratio = 2.0 (> 1.0 -> flag)
        },
        "pls_v": {
            "d_a": 2,
            "d_b": 2,
            "n_samples": 500,
            "mu_A": [0.5, 0.0],
            "mu_B": [0.5, 0.0],
            "sigma_A": 2.0,
            "sigma_B": 2.0,
        },
        "phase0_e2i": {
            "angle_deg": 29.0,
            "mean_cos_k": 0.8746,
            "rel_l2_k": 0.55,  # 0.55 * sqrt(5) = 1.2298 > 1 -> R^2 < 0
        },
        "phase0_i2e": {
            "angle_deg": 40.0,
            "mean_cos_k": 0.7660,
            "rel_l2_k": 0.60,
        },
    }
    res = aud.audit_pls_hub_dict(ckpt)
    e2i = res["directions"]["phase0_e2i"]
    assert e2i["target_family"] == "B"
    assert e2i["pythagorean"]["r2_negative"] is True
    assert e2i["pythagorean"]["centered_r2"] < 0.0
    assert e2i["pythagorean"]["centered_angle_deg"] == 90.0
    assert any(w["code"] == "PLS_HIGH_DC_MEAN" for w in res["warnings"])


def test_asymmetric_zero_em_soft_overfit_and_mixed_sku_warnings() -> None:
    recs = []
    for i in range(4):
        eid = f"semantic_cf:t{i}"
        recs.append(_make_record(direction="Qwen3-8B->E4B:bf16", arm="native_oracle", example_id=eid, expected_answer="X", pred_text="Answer: X", normalized_em=1.0, oracle_cont_kl=0.0, oracle_cont_nll=0.50, gpu_sku="NVIDIA A100-SXM4-40GB"))
        recs.append(_make_record(direction="Qwen3-8B->E4B:bf16", arm="mounted", example_id=eid, expected_answer="X", pred_text="Answer: Y", normalized_em=0.0, oracle_cont_kl=5.0, oracle_cont_nll=0.20, gpu_sku="NVIDIA H100 80GB"))
        recs.append(_make_record(direction="Qwen3-8B->E4B:bf16", arm="counterfactual_nonce_swap", example_id=eid, expected_answer="Z", pred_text="Answer: Y", normalized_em=0.0, oracle_cont_kl=4.5, oracle_cont_nll=4.5, gpu_sku="NVIDIA H100 80GB"))
        recs.append(_make_record(direction="Qwen3-8B->E4B:bf16", arm="wrong_cartridge", example_id=eid, expected_answer="X", pred_text="Answer: Y", normalized_em=0.0, oracle_cont_kl=5.1, oracle_cont_nll=5.1, gpu_sku="NVIDIA A100-SXM4-40GB"))
    res = aud.audit_jsonl_records(recs, bootstrap_resamples=200, bootstrap_seed=228)
    codes = {w["code"] for w in res["warnings"]}
    assert "MOUNTED_ZERO_EM" in codes
    assert "SOFT_PROMPT_OVERFIT" in codes
    assert "MIXED_GPU_SKU" in codes


def test_triton_bench_ratio_tamper_fails() -> None:
    bad_ratio = _sample_real_triton_bench()
    bad_ratio["rows"][0]["vs_native_gpu_x"] = 9.99  # wildly false speedup claim
    res = aud.audit_triton_bench_dict(bad_ratio)
    assert res["verified"] is False
    assert any("vs_native_gpu_x" in e for e in res["errors"])

