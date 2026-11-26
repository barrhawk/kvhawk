"""Zero-PyTorch CPU unit tests for Phase 2 Oracle Context-as-Weights (ΔW*) Kill Suite."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
for _p in (str(_ROOT), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.dynamometer.harness import DEFAULT_SUITES_DIR, content_stems_4char  # noqa: E402
from kvhawk.oracle_dw import (  # noqa: E402
    GEMMA4_E2B_HIDDEN_SIZE,
    GEMMA4_E2B_KV_SPLIT,
    GEMMA4_E2B_LOWER_INTERMEDIATE,
    GEMMA4_E2B_NUM_LAYERS,
    GEMMA4_E2B_UPPER_INTERMEDIATE,
    LoRAFactors,
    build_base_if_suite,
    build_perceiver_hypernetwork_spec,
    compose_linear_deltas,
    compose_stacked_factors,
    evaluate_phase2_go_nogo,
    ffn_lora_parameter_budget,
    gemma4_e2b_ffn_specs,
    measure_delta_interference,
    normalize_phase2_answer,
    score_base_if_item,
    score_phase2_prediction,
    tombstone_subtract_weight,
    verify_tombstone_parity,
)


def test_oracle_dw_strict_zero_torch_import() -> None:
    """Importing and running kvhawk.oracle_dw must NEVER import torch or triton."""
    code = (
        f"import sys; sys.path.insert(0, {str(_SRC)!r}); "
        "import kvhawk.oracle_dw as odw; "
        "b = odw.ffn_lora_parameter_budget(16); "
        "assert b['total_params'] == 18800640; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'triton' not in sys.modules, 'triton leaked!'; "
        "print('ZERO_TORCH_P2_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert out.strip() == "ZERO_TORCH_P2_OK"


def test_gemma4_e2b_ffn_geometry_and_param_counts() -> None:
    specs = gemma4_e2b_ffn_specs()
    assert len(specs) == GEMMA4_E2B_NUM_LAYERS * 3 == 105
    # Verify double-wide MLP starts exactly at kv_split=15
    l14_gate = next(s for s in specs if s.layer_idx == 14 and s.proj_name == "gate_proj")
    l15_gate = next(s for s in specs if s.layer_idx == 15 and s.proj_name == "gate_proj")
    assert (l14_gate.in_features, l14_gate.out_features) == (GEMMA4_E2B_HIDDEN_SIZE, GEMMA4_E2B_LOWER_INTERMEDIATE)
    assert (l15_gate.in_features, l15_gate.out_features) == (GEMMA4_E2B_HIDDEN_SIZE, GEMMA4_E2B_UPPER_INTERMEDIATE)

    b8 = ffn_lora_parameter_budget(8)
    b16 = ffn_lora_parameter_budget(16)
    b32 = ffn_lora_parameter_budget(32)
    assert b8["total_params"] == 9_400_320
    assert b16["total_params"] == 18_800_640
    assert b32["total_params"] == 37_601_280
    assert b16["lower_l0_14_params"] == 15 * 3 * 16 * (1536 + 6144)
    assert b16["upper_l15_34_params"] == 20 * 3 * 16 * (1536 + 12288)
    with pytest.raises(ValueError):
        ffn_lora_parameter_budget(0)


def test_linear_delta_composition_and_o1_tombstone_exact_parity() -> None:
    """Verify W + (ΔW_A + ΔW_B) - ΔW_A == W + ΔW_B and zero cross-term corruption."""
    rng = np.random.default_rng(1234)
    w_base = rng.standard_normal((64, 32)).astype(np.float32)
    fac_a = LoRAFactors(
        A=rng.standard_normal((8, 32)).astype(np.float32) * 0.05,
        B=rng.standard_normal((64, 8)).astype(np.float32) * 0.05,
        alpha=16.0,
    )
    fac_b = LoRAFactors(
        A=rng.standard_normal((8, 32)).astype(np.float32) * 0.05,
        B=rng.standard_normal((64, 8)).astype(np.float32) * 0.05,
        alpha=16.0,
    )

    # 1. Exact tombstone parity
    parity = verify_tombstone_parity(w_base, fac_a, fac_b)
    assert parity["exact_parity_lt_1e5"] is True
    assert parity["max_abs_diff"] < 1e-6

    # 2. Stacked rank-concatenation matches exact linear sum (NOT naive (B_A+B_B)@(A_A+A_B))
    w_lin = compose_linear_deltas(w_base, [(1.0, {"k": fac_a}), (1.0, {"k": fac_b})], "k")
    stacked = compose_stacked_factors([(1.0, fac_a), (1.0, fac_b)])
    assert stacked.rank == 16
    assert float(np.max(np.abs((w_base + stacked.materialize()) - w_lin))) < 1e-5

    # Naive factor addition injects huge spurious cross terms B_a@A_b + B_b@A_a
    naive_bad = w_base + fac_a.scale * ((fac_a.B + fac_b.B) @ (fac_a.A + fac_b.A))
    assert float(np.max(np.abs(naive_bad - w_lin))) > 1e-2

    # 3. Tombstone subtraction recovers W + ΔW_B cleanly
    w_tomb = tombstone_subtract_weight(w_lin, fac_a)
    assert float(np.max(np.abs(w_tomb - (w_base + fac_b.materialize())))) < 1e-6

    # 4. Trace-identity Frobenius cosine matches dense inner product exactly!
    interf = measure_delta_interference(fac_a, fac_b)
    da = fac_a.materialize()
    db = fac_b.materialize()
    dense_cos = float(np.sum(da * db) / (np.linalg.norm(da) * np.linalg.norm(db)))
    assert abs(interf["frobenius_cosine"] - dense_cos) < 1e-5

    # 5. Shape mismatches raise ValueError cleanly
    fac_bad = LoRAFactors(
        A=rng.standard_normal((8, 16)).astype(np.float32),
        B=rng.standard_normal((64, 8)).astype(np.float32),
        alpha=16.0,
    )
    with pytest.raises(ValueError):
        compose_stacked_factors([(1.0, fac_a), (1.0, fac_bad)])
    with pytest.raises(ValueError):
        measure_delta_interference(fac_a, fac_bad)


def test_deterministic_verifiers_axis_a_b_and_base_if() -> None:
    # Literal / hex canonicalization (including multiline prefix stripping)
    assert score_phase2_prediction("`0x0040`", "0x0040", "literal")["ok_em"] is True
    assert score_phase2_prediction("0x40", "0x0040", "literal")["ok_em"] is True
    assert score_phase2_prediction("0x40U", "0x0040", "literal")["ok_em"] is True
    assert score_phase2_prediction("64", "0x0040", "literal")["ok_em"] is False  # decimal != hex literal
    assert score_phase2_prediction("ANSWER: 4000", "4000", "literal")["ok_em"] is True
    assert score_phase2_prediction("ANSWER: 0x40\nDefined in header.h", "0x0040", "literal")["ok_em"] is True
    assert score_phase2_prediction("ANSWER:\n0x40\nExtra notes", "0x0040", "literal")["ok_em"] is True

    # Boundary-safe literal ok_sub (rejects substring false positives like '2000' in '0x2000000')
    sc_fp1 = score_phase2_prediction("0x2000000", "2000", "literal")
    assert sc_fp1["ok_em"] is False and sc_fp1["ok_sub"] is False
    sc_fp2 = score_phase2_prediction("0x20000", "0x2000", "literal")
    assert sc_fp2["ok_em"] is False and sc_fp2["ok_sub"] is False
    sc_fp3 = score_phase2_prediction("FLAG_2000", "2000", "literal")
    assert sc_fp3["ok_em"] is False and sc_fp3["ok_sub"] is False
    sc_tp = score_phase2_prediction("The constant value is 0x40U in the header.", "0x0040", "literal")
    assert sc_tp["ok_em"] is False and sc_tp["ok_sub"] is True

    # Basename & symbol verifiers (single & multiline)
    assert score_phase2_prediction("cpython/Include/pycore_token.h", "pycore_token.h", "basename")["ok_em"] is True
    assert score_phase2_prediction("FILE: pycore_token.h\nLine 12", "pycore_token.h", "basename")["ok_em"] is True
    assert score_phase2_prediction("`INV_WRITE`", "INV_WRITE", "symbol")["ok_em"] is True
    assert normalize_phase2_answer("SYMBOL: `FOO_BAR`\nFrom header", "symbol") == "FOO_BAR"

    # Base-IF verifiers (including strict JSON bool != int check!)
    suite = build_base_if_suite()
    assert len(suite) == 20
    j0 = next(x for x in suite if x["id"] == "IF_JSON_01")
    assert score_base_if_item('{"status":"ok","code":200}', j0)["ok"] is True
    assert score_base_if_item('```json\n{"status": "ok", "code": 200}\n```', j0)["ok"] is True
    assert score_base_if_item('{"status": "ok", "code": 201}', j0)["ok"] is False

    j3 = next(x for x in suite if x["id"] == "IF_JSON_03")
    assert score_base_if_item('{"host": "localhost", "port": 5432, "tls": false}', j3)["ok"] is True
    assert score_base_if_item('{"host": "localhost", "port": 5432, "tls": 0}', j3)["ok"] is False
    j4 = next(x for x in suite if x["id"] == "IF_JSON_04")
    assert score_base_if_item('{"tier": true, "active": 1}', j4)["ok"] is False

    a0 = next(x for x in suite if x["id"] == "IF_ABST_01")
    assert score_base_if_item("UNKNOWN", a0)["ok"] is True
    assert score_base_if_item("0x1234", a0)["ok"] is False


def test_go_nogo_gate_and_perceiver_spec() -> None:
    # Case 1: Strict GO
    go_res = evaluate_phase2_go_nogo(
        axis_b_dw_zero_ctx_em=0.45,
        axis_b_base_zero_ctx_em=0.10,
        axis_c_hybrid_structural_em=0.88,
        axis_c_32k_structural_em=0.62,
        axis_c_p1_4k_structural_em=0.75,
        axis_c_hybrid_lexical_em=0.96,
        axis_c_p1_4k_lexical_em=0.95,
        base_if_baseline_acc=0.95,
        base_if_best_dw_acc=0.95,
        axis_d_joint_em=0.60,
        axis_d_additive_em=0.55,
        axis_d_stale_a_bleed=0.0,
        axis_d_b_retention_drop=0.0,
        axis_d_max_overall_interference_drop=0.05,
        axis_d_max_a1_interference_drop=0.08,
        axis_d_additive_base_if_drop=0.0,
        axis_d_tombstone_base_if_drop_vs_b=0.0,
    )
    assert go_res["go_hypernetwork"] is True
    assert go_res["verdict"] == "GO_HYPERNETWORK"
    assert go_res["axis_d_verdict"] == "ADDITIVE_PER_BLOCK_SUPPORTED"
    assert go_res["kill_flags"] == []

    # Case 2: Strict NO-GO (negligible lift over Phase 1 4K + base IF drop)
    nogo_res = evaluate_phase2_go_nogo(
        axis_b_dw_zero_ctx_em=0.12,
        axis_b_base_zero_ctx_em=0.10,
        axis_c_hybrid_structural_em=0.70,
        axis_c_32k_structural_em=0.65,
        axis_c_p1_4k_structural_em=0.80,
        axis_c_hybrid_lexical_em=0.90,
        axis_c_p1_4k_lexical_em=0.96,
        base_if_baseline_acc=0.95,
        base_if_best_dw_acc=0.80,
        axis_d_joint_em=0.50,
        axis_d_additive_em=0.30,
        axis_d_stale_a_bleed=0.0,
        axis_d_b_retention_drop=0.0,
    )
    assert nogo_res["go_hypernetwork"] is False
    assert nogo_res["verdict"] == "NO_GO_KILL_HYPERNETWORK_LOCK_TIER3_TIER1"
    assert nogo_res["axis_d_verdict"] == "MUST_COMPILE_PER_WORKING_SET_NO_ADDITIVE_SPLIT"
    assert len(nogo_res["kill_flags"]) >= 4

    # Case 2b: Axis D must FAIL when mean overall drop <= 0.08 BUT additive Base-IF collapses or A1 collapses!
    masked_d = evaluate_phase2_go_nogo(
        axis_b_dw_zero_ctx_em=0.45,
        axis_b_base_zero_ctx_em=0.10,
        axis_c_hybrid_structural_em=0.88,
        axis_c_32k_structural_em=0.62,
        axis_c_p1_4k_structural_em=0.75,
        axis_c_hybrid_lexical_em=0.96,
        axis_c_p1_4k_lexical_em=0.95,
        base_if_baseline_acc=0.90,
        base_if_best_dw_acc=0.90,
        axis_d_joint_em=0.14,
        axis_d_additive_em=0.09,
        axis_d_stale_a_bleed=0.0,
        axis_d_b_retention_drop=0.0,
        axis_d_max_overall_interference_drop=0.10,
        axis_d_max_a1_interference_drop=0.3333,
        axis_d_additive_base_if_drop=0.20,
        axis_d_tombstone_base_if_drop_vs_b=0.0,
    )
    assert masked_d["axis_d_additive_composable"] is False
    assert masked_d["axis_d_verdict"] == "MUST_COMPILE_PER_WORKING_SET_NO_ADDITIVE_SPLIT"
    assert any("AXIS_D_ADDITIVE_BASE_IF_DEGRADED" in f for f in masked_d["kill_flags"])
    assert any("AXIS_D_ADDITIVE_A1_INTERFERENCE" in f for f in masked_d["kill_flags"])
    assert any("AXIS_D_ADDITIVE_INTERFERENCE" in f for f in masked_d["kill_flags"])

    # Case 3: Perceiver H_theta architectural spec parameter math sanity check
    spec = build_perceiver_hypernetwork_spec(target_rank=16, additive_per_block=False)
    assert spec["emitted_ffn_lora"]["total_params"] == 18_800_640
    assert spec["parameter_breakdown"]["total_h_theta_params"] > 10_000_000
    assert spec["compilation_mode"] == "joint_per_working_set_delta"


def test_frozen_phase2_manifest_and_zero_leakage() -> None:
    """Verify MANIFEST_PHASE2.sha256, zero overlap across WS/halves/prior suites, and zero-stem B3."""
    man_p = DEFAULT_SUITES_DIR / "MANIFEST_PHASE2.sha256"
    assert man_p.is_file()
    exp_sha, fname = man_p.read_text(encoding="utf-8").strip().split(None, 1)
    suite_p = DEFAULT_SUITES_DIR / fname.strip()
    actual_sha = hashlib.sha256(suite_p.read_bytes()).hexdigest()
    assert actual_sha == exp_sha

    suite = json.loads(suite_p.read_text(encoding="utf-8"))
    assert set(suite["working_sets"].keys()) == {"WS_64K", "WS_128K", "WS_256K"}
    assert len(suite["base_instruction_following_suite"]) == 20

    # Verify disjoint files across all 3 working sets and between Half A / Half B
    seen_files: set[str] = set()
    for wsn, ent in suite["working_sets"].items():
        fa = set(ent["files_half_A"])
        fb = set(ent["files_half_B"])
        assert not (fa & fb), f"{wsn} Half A and Half B overlap!"
        assert not ((fa | fb) & seen_files), f"{wsn} overlaps earlier working set!"
        seen_files |= fa | fb
        assert ent["eval_counts"]["total"] == 40
        # Verify EVERY B3 zero-stem query has strictly 0 content-word stem overlap with target symbol
        for q in ent["eval_queries"]:
            if q["subaxis"] == "B3_zero_stem_conceptual":
                sym_stems = {p.lower()[:4] for p in q["target_sym"].split("_") if len(p) >= 4}
                q_stems = content_stems_4char(q["concept_phrase"])
                assert not (sym_stems & q_stems), f"Stem leak in {q['id']}: {sym_stems & q_stems}"

    # Verify ZERO file overlap with Gate A / B / D / Phase 1 MH32 suites
    prior_paths: set[str] = set()
    for pname in (
        "gate_a_code_1b_suite.json",
        "gate_b_qa_1b_suite.json",
        "gate_d_kvlayer_override_suite.json",
        "phase1_multihop_code_32_suite.json",
    ):
        pdata = json.loads((DEFAULT_SUITES_DIR / pname).read_text(encoding="utf-8"))

        def _walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if "path" in k and isinstance(v, str):
                        prior_paths.add(v)
                    else:
                        _walk(v)
            elif isinstance(x, list):
                for it in x:
                    _walk(it)

        _walk(pdata)
    assert not (seen_files & prior_paths), f"Leakage with prior frozen suites: {seen_files & prior_paths}"
    assert "Linux 6.12" in suite["description"] and "llama.cpp" not in suite["description"]

    # If full working-set payload is provided via env var, verify strict 0/48 Axis B & 0/36 Axis A2 const_def zero-leakage
    payload_env = os.environ.get("KVHAWK_PHASE2_PAYLOAD_PATH", "").strip()
    payload_p = Path(payload_env) if payload_env else None
    if payload_p is not None and payload_p.is_file():
        payload = json.loads(payload_p.read_text(encoding="utf-8"))
        assert payload["suite_sha256"] == actual_sha
        for wsn, ent in suite["working_sets"].items():
            forbidden = {
                q["target_sym"]
                for q in ent["eval_queries"]
                if q["subaxis"] == "A2_chunk_only_unqueried" or q["axis"] == "B"
            }
            const_syms = {
                it["sym"]
                for it in payload["working_sets"][wsn]["distill_items"]
                if it["kind"] == "const_def"
            }
            assert not (forbidden & const_syms), f"const_def target leakage in {wsn}: {sorted(forbidden & const_syms)}"


def test_phase2_results_artifact_schema_and_cu_guardrails() -> None:
    """Verify results/phase2_oracle_dw_results.json schema, CU caps, manifests, and NO-GO/GO consistency."""
    res_p = _ROOT / "results" / "phase2_oracle_dw_results.json"
    assert res_p.is_file(), f"Missing Phase 2 report: {res_p}"
    rep = json.loads(res_p.read_text(encoding="utf-8"))
    assert rep["schema"] == "kvhawk.kill_suite_v2.phase2_oracle_dw.v1"

    cu = rep["cu_ledger"]
    assert cu["phase2_spent_cu"] <= 55.0
    assert cu["cumulative_phase0_to_phase2_cu"] <= 85.0
    assert cu["within_phase2_cap"] is True
    assert cu["within_cumulative_cap"] is True
    assert cu["active_colab_sessions"] == 0
    assert cu["active_colab_rate_cu_per_hr"] == 0.0
    assert cu["active_modal_containers"] == 0

    # Verify all 6 frozen manifests recorded inside report match disk SHA-256
    for mf_name in ("MANIFEST.sha256", "MANIFEST_PHASE1.sha256", "MANIFEST_PHASE2.sha256"):
        for ln in (DEFAULT_SUITES_DIR / mf_name).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            exp_h, fn = ln.strip().split(None, 1)
            assert rep["verified_manifests"][fn.strip()] == exp_h

    assert rep["hardware_same_gpu"]["gpu_bucket_pad_exact_diff"] == 0.0
    assert rep["hardware_same_gpu"]["zero_torch_cpu_rss_gib"] > 0.0
    assert set(rep["axes_a_and_b_scaling_sweep"].keys()) == {"WS_64K", "WS_128K", "WS_256K"}
    for wsn in ("WS_64K", "WS_128K", "WS_256K"):
        assert set(rep["axes_a_and_b_scaling_sweep"][wsn].keys()) == {"r8", "r16", "r32"}

    # Recompute go_nogo_gate independently from raw metrics to prevent silent report/gate drift
    ws_names = ("WS_64K", "WS_128K", "WS_256K")
    br = rep["best_rank_by_ws"]
    b_base = float(np.mean([rep["baseline_dw0"]["zero_ctx_by_ws"][w]["axis_B_all"]["em_rate"] for w in ws_names]))
    b_dw = float(np.mean([rep["axes_a_and_b_scaling_sweep"][w][f"r{br[w]}"]["eval_zero_ctx"]["axis_B_all"]["em_rate"] for w in ws_names]))
    bif_base = rep["baseline_dw0"]["base_if"]["acc"]
    bif_dw_min = float(min(rep["axes_a_and_b_scaling_sweep"][w][f"r{br[w]}"]["base_if"]["acc"] for w in ws_names))
    agg_c = rep["axis_c_hybrid_synergy"]["aggregate_120q"]
    ax_d = rep["axis_d_additive_tombstone"]
    recomputed = evaluate_phase2_go_nogo(
        axis_b_dw_zero_ctx_em=b_dw,
        axis_b_base_zero_ctx_em=b_base,
        axis_c_hybrid_structural_em=agg_c["hybrid_dw_plus_4k_rank0_2"]["axis_B_structural"]["em_rate"],
        axis_c_32k_structural_em=agg_c["oneshot_32k_pure_kv"]["axis_B_structural"]["em_rate"],
        axis_c_p1_4k_structural_em=agg_c["phase1_multihop_4k_pure_kv"]["axis_B_structural"]["em_rate"],
        axis_c_hybrid_lexical_em=agg_c["hybrid_dw_plus_4k_rank0_2"]["axis_A_lexical"]["em_rate"],
        axis_c_p1_4k_lexical_em=agg_c["phase1_multihop_4k_pure_kv"]["axis_A_lexical"]["em_rate"],
        base_if_baseline_acc=bif_base,
        base_if_best_dw_acc=bif_dw_min,
        axis_d_joint_em=float(np.mean([ax_d[k]["states"]["W_plus_dW_joint"]["eval"]["overall"]["em_rate"] for k in ax_d])),
        axis_d_additive_em=float(np.mean([ax_d[k]["states"]["W_plus_dWA_plus_dWB"]["eval"]["overall"]["em_rate"] for k in ax_d])),
        axis_d_stale_a_bleed=float(max(ax_d[k]["summary_deltas"]["tombstone_stale_A_bleed_vs_base"] for k in ax_d)),
        axis_d_b_retention_drop=float(max(ax_d[k]["summary_deltas"]["tombstone_B_retention_drop_vs_B_only"] for k in ax_d)),
        axis_d_max_overall_interference_drop=float(max(ax_d[k]["summary_deltas"]["joint_vs_additive_overall_drop"] for k in ax_d)),
        axis_d_max_a1_interference_drop=float(max(ax_d[k]["summary_deltas"]["joint_vs_additive_A1_drop"] for k in ax_d)),
        axis_d_additive_base_if_drop=float(max(ax_d[k]["summary_deltas"]["additive_base_if_drop_vs_base"] for k in ax_d)),
        axis_d_tombstone_base_if_drop_vs_b=float(max(ax_d[k]["summary_deltas"]["tombstone_base_if_drop_vs_B_only"] for k in ax_d)),
    )

    gate = rep["go_nogo_gate"]
    assert gate["verdict"] == recomputed["verdict"]
    assert gate["axis_d_verdict"] == recomputed["axis_d_verdict"]
    assert gate["axis_d_additive_composable"] == recomputed["axis_d_additive_composable"]
    assert gate["kill_flags"] == recomputed["kill_flags"]
    assert rep["kill_flags"] == gate["kill_flags"]

    if gate["go_hypernetwork"]:
        assert rep["perceiver_h_theta_spec_if_go"] is not None
    else:
        assert gate["verdict"] == "NO_GO_KILL_HYPERNETWORK_LOCK_TIER3_TIER1"
        assert rep["perceiver_h_theta_spec_if_go"] is None
        assert len(rep["kill_flags"]) >= 1

