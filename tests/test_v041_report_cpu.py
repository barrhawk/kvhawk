#!/usr/bin/env python3
"""Zero-PyTorch CPU cross-verification & v0.4.1 harness unit tests.

Verifies:
  1. Exact numerical consistency between `results/self_editing_kv_report.json` and
     `results/SELF_EDITING_KV_REPORT.md` (including kernel speedup arithmetic).
  2. Unified `2,652`-vector denominator accounting, matched `15`-module `1,206`-vector
     head-to-head, and full `failure_taxonomy` sum (`== 19`).
  3. Native `sm_120` two-pointer parity & `< 0.1 ms` swap latency.
  4. Proof #2 v2 shortcut-free same-domain WSM hop probe metrics, read-only/size/AUROC
     honesty, Colab-only CU ledger (`<= 12.00 CU`), and zero Modal usage.
  5. Zero-PyTorch import hygiene & unit tests for `benchmarks/v041/build_hop_probe_corpora.py`
     and `benchmarks/v041/run_arm3_self_editing_eval.py` (including `--resume-from`).
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = REPO_ROOT / "results" / "self_editing_kv_report.json"
REPORT_MD = REPO_ROOT / "results" / "SELF_EDITING_KV_REPORT.md"


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v041_report_json_invariants_and_cu_ledger():
    assert REPORT_JSON.is_file(), f"Missing {REPORT_JSON}"
    assert REPORT_MD.is_file(), f"Missing {REPORT_MD}"

    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    assert data["schema"] == "kvhawk.v041.self_editing_kv_report.v1"
    assert data["version"] == "v0.4.1"
    assert data["branch"] == "feat/v041-self-editing-kv"
    assert data["strict_colab_only_zero_modal"] is True
    assert data["modal_used"] is False

    # CU ledger strictly within <= 12.00 CU total, <= 8.00 CU Proof #1, <= 4.00 CU Proof #2
    cu = data["cu_ledger"]
    assert cu["mission_start_cu"] == 2390.19
    assert cu["final_cu"] >= cu["hard_floor_cu"] == 2378.19
    assert round(cu["mission_start_cu"] - cu["final_cu"], 2) == cu["total_incremental_cu_spent"]
    assert cu["total_incremental_cu_spent"] == 7.36
    assert cu["total_incremental_cu_spent"] <= cu["hard_cap_cu"] == 12.0
    assert cu["proof1_g4_cu_spent"] == 6.72 <= cu["proof1_ceiling_cu"] == 8.0
    assert cu["proof2_l4_cu_spent"] == 0.64 <= cu["proof2_ceiling_cu"] == 4.0
    assert round(cu["proof2_v1_l4_cu_spent"] + cu["proof2_v2_l4_cu_spent"], 2) == cu["proof2_l4_cu_spent"]
    assert round(cu["proof1_g4_cu_spent"] + cu["proof2_l4_cu_spent"], 2) == cu["total_incremental_cu_spent"]
    assert round(cu["hard_cap_cu"] - cu["total_incremental_cu_spent"], 2) == cu["remaining_in_cap_cu"]
    assert cu["active_sessions_post_run"] == 0
    assert cu["usage_rate_post_run"] == "0.00/hr"


def test_v041_part1a_sm120_twoptr_parity_and_swap_latency():
    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    md = REPORT_MD.read_text(encoding="utf-8")
    tp = data["silicon_proof_1_part1a_sm120_twoptr"]
    assert tp["sm_arch"] == "sm_120"
    assert tp["all_passed"] is True
    assert set(tp["geometries"].keys()) == {"gemma4_e2b_d256_g4_kneqv", "gemma4_26b_d512_g8_keqv"}

    for gname, g in tp["geometries"].items():
        assert g["single_buffer_verified"] is True, f"{gname} single buffer failed"
        for mode_name in ("fp32_dot", "bf16_dot"):
            m = g["modes"][mode_name]
            assert m["passed"] is True, f"{gname}.{mode_name} failed"
            assert m["packed_diff_vs_single_slab_splitk"] == 0.0, f"{gname}.{mode_name} non-zero Split-K diff"
        sw = g["swap_benchmark"]
        assert sw["passed"] is True
        assert sw["under_0_1ms_target"] is True
        assert sw["median_swap_ms"] < 0.1
        assert sw["p99_swap_ms"] < 0.1
        assert sw["pool1_data_ptr_unchanged"] is True
        assert sw["rollback_exact_diff"] == 0.0

    # Verify exact D=512 K==V speedup math consistency (2.7998 / 1.1642 = 2.40x, never 2.44x)
    g512 = tp["geometries"]["gemma4_26b_d512_g8_keqv"]["modes"]
    packed_speedup = g512["fp32_dot"]["packed_kernel_ms"] / g512["bf16_dot"]["packed_kernel_ms"]
    hybrid_speedup = g512["fp32_dot"]["hybrid_dense_kernel_ms"] / g512["bf16_dot"]["hybrid_dense_kernel_ms"]
    assert f"{packed_speedup:.2f}x" == "2.40x"
    assert f"{hybrid_speedup:.2f}x" == "2.65x"
    assert "2.40x" in md and "2.65x" in md
    assert "2.44x" not in md


def test_v041_part1b_arm3_unified_2652_and_matched_15_consistency():
    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    p1b = data["silicon_proof_1_part1b_arm3"]

    # Frozen weights & zero recomputed tokens
    wv = p1b["weight_verification"]
    assert wv["weight_sha_match"] is True
    assert wv["weight_updates"] == 0
    assert len(wv["weight_sha_before"]) == 64

    tel = p1b["self_editing_telemetry"]
    assert tel["kv_invariants_ok"] is True
    assert tel["recomputed_tokens"] == 0
    assert tel["total_gamma_rejections"] == 6
    assert tel["total_beta_rollbacks"] == 9
    assert tel["n_alpha_promotions"] == 4
    assert tel["blackboard_n_entries"] == 4
    assert len(tel["blackboard_sha256"]) == 64
    assert len(tel["blackboard_json_sha256"]) == 64

    # Failure taxonomy must account for all 19 modules including 4 wall-capped modules
    ftax = p1b["arm3_full_summary"]["overall"]["failure_taxonomy"]
    assert ftax["skipped_wall_cap"] == 4
    assert sum(ftax.values()) == 19

    # Unified 19-module / 2,652-vector denominator
    uni = p1b["unified_19_module_2652_denominator"]
    for arm_k in ("arm1_vanilla_flat", "arm2_kvhawk_v040", "arm3_self_editing_v041"):
        assert uni[arm_k]["vectors_total"] == 2652
    assert uni["arm3_self_editing_v041"]["vectors_passed"] == 724
    assert uni["arm3_self_editing_v041"]["vectors_passed"] > uni["arm2_kvhawk_v040"]["vectors_passed"] == 567
    assert uni["arm3_self_editing_v041"]["vectors_passed"] > uni["arm1_vanilla_flat"]["vectors_passed"] == 531
    assert uni["arm3_self_editing_v041"]["pass_at_3"] == 4
    assert uni["arm3_self_editing_v041"]["pass_at_3"] > uni["arm2_kvhawk_v040"]["pass_at_3"] == 2
    assert uni["arm3_self_editing_v041"]["pass_at_3"] > uni["arm1_vanilla_flat"]["pass_at_3"] == 3

    # Per-module table sums to exact 2,652 vectors and matches 724 Arm 3 vectors
    rows = p1b["per_module_comparison"]
    assert len(rows) == 19
    assert sum(r["vectors_total"] for r in rows) == 2652
    assert sum(r["arm3_diff_passed"] for r in rows) == 724
    assert sum(1 for r in rows if r["evaluated_in_arm3"]) == 15

    # Matched 15-module head-to-head consistency
    m15 = p1b["matched_15_module_1206_head_to_head"]
    assert m15["arm3_self_editing_v041"]["vectors_total"] == 1206
    assert m15["arm3_self_editing_v041"]["vectors_passed"] == 724
    assert m15["arm2_kvhawk_v040"]["vectors_passed"] == 425
    assert m15["arm1_vanilla_flat"]["vectors_passed"] == 398
    assert m15["delta_arm3_vs_arm2"]["vectors_passed_delta"] == 299


def test_v041_proof2_hop_probe_and_markdown_cross_check():
    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    md = REPORT_MD.read_text(encoding="utf-8")

    p2 = data["silicon_proof_2_l4_hop_probe"]
    assert p2["total_trajectories"] == 2640
    assert p2["total_trajectories"] >= 2500
    assert p2["same_domain_absent_targets"] is True
    assert p2["train_heldout_symbol_overlap"] == 0
    assert p2["train_heldout_text_overlap"] == 0

    rd = p2["readonly_drift_check"]
    assert rd["max_abs_logit_diff"] == 0.0
    assert rd["weight_sha_match"] is True
    assert rd["weight_sha_before"] == rd["weight_sha_after"]
    assert len(rd["weight_sha_before"]) == 64

    assert p2["artifact"]["total_bytes"] == 378220
    assert p2["artifact"]["total_bytes"] < 2 * 1024 * 1024
    assert p2["eval_axis_b_heldout"]["cpu_latency_ms"] < 1.0
    assert p2["eval_kvshare_arena"]["cpu_latency_ms"] < 1.0

    # Both held-out splits pass mean AUROC >= 0.82 and p_sufficient / p_escalate >= 0.82
    assert p2["eval_kvshare_arena"]["mean_auroc"] >= 0.82
    assert p2["eval_axis_b_heldout"]["mean_auroc"] >= 0.82
    assert p2["eval_kvshare_arena"]["per_head"]["p_sufficient"]["auroc"] >= 0.82
    assert p2["eval_kvshare_arena"]["per_head"]["p_escalate"]["auroc"] >= 0.82
    assert p2["eval_axis_b_heldout"]["per_head"]["p_sufficient"]["auroc"] >= 0.82
    assert p2["eval_axis_b_heldout"]["per_head"]["p_escalate"]["auroc"] >= 0.82
    # Honest reporting of compositional p_hop_flips miss on shortcut-free same-domain eval
    assert p2["eval_kvshare_arena"]["per_head"]["p_hop_flips"]["auroc"] < 0.82
    assert p2["eval_axis_b_heldout"]["per_head"]["p_hop_flips"]["auroc"] < 0.82
    assert p2["all_heldout_gates_pass"] is False

    # Confirm v2 improved KVShareArena substantially over v1 cross-domain baseline
    v1 = p2["v1_crossdomain_diagnostic_baseline"]
    assert p2["eval_kvshare_arena"]["mean_auroc"] > v1["eval_kvshare_mean_auroc"]
    assert p2["eval_kvshare_arena"]["per_head"]["p_hop_flips"]["auroc"] > v1["eval_kvshare_p_hop_flips_auroc"]
    assert p2["eval_kvshare_arena"]["routing_accuracy"] > v1["eval_kvshare_routing_accuracy"]

    # Cross-verify key headline numbers appear identically in Markdown report
    for expected_token in (
        "7.36 CU",
        "6.72 CU",
        "0.64 CU",
        "0.31 CU",
        "2,382.83 CU",
        "724 / 2,652",
        "27.30%",
        "724 / 1,206",
        "60.03%",
        "0.00041 ms",
        "0.00042 ms",
        "2,640",
        "0.3607 MiB",
        "0.8459",
        "0.8209",
        "0.7623",
        "0.7618",
        "506940fccfbc51fa60eb919bcaf4a64d99bcf51139a281396c6fdac0aee756be",
    ):
        assert expected_token in md, f"Markdown report missing expected verified metric: {expected_token!r}"


def test_build_hop_probe_corpora_same_domain_and_keyword_blacklist():
    mod = _load_module_from_path(
        "build_hop_probe_corpora",
        REPO_ROOT / "benchmarks" / "v041" / "build_hop_probe_corpora.py",
    )
    # Verify C keyword blacklist rejects junk keywords like true/false/void/main
    assert mod._extract_code_symbol("#define true 1\n#define false 0\n") is None
    assert mod._extract_code_symbol("static void main(int argc) {\n  return;\n}\n") is None
    assert mod._extract_code_symbol("#define LUAI_HASHLIMIT 5\n") == "LUAI_HASHLIMIT"

    # Build synthetic same-domain items and verify regime invariants (zero cross-domain shortcuts!)
    items = [
        {
            "key": f"repo_a:file_{i}.c:sym_func_{i:02d}",
            "symbol": f"sym_func_{i:02d}",
            "path": f"repo_a/file_{i}.c",
            "index_label": f"repo_a/file_{i}.c :: sym_func_{i:02d}",
            "text": f"int sym_func_{i:02d}(int x) {{ return x + {i}; }} // unique_payload_{i:02d}",
        }
        for i in range(40)
    ]
    recs = mod._build_records_from_items(
        items,
        corpus_name="unit_code",
        corpus_tag="Unit Code",
        n_target=30,
        seed=123,
        question_templates=["Explain `{symbol}` in `{path}`."],
    )
    assert len(recs) == 30
    for r in recs:
        idx_sec = r["prompt"].split("[MOUNTED ARCHIVE INDEX]\n")[1].split("\n\n[ACTIVE 4K CONTEXT]")[0]
        ctx_sec = r["prompt"].split("[ACTIVE 4K CONTEXT]\n")[1].split("\n\n[QUESTION]")[0]
        q_sec = r["prompt"].split("[QUESTION]\n")[1].split("\n<end_of_turn>")[0]
        assert len(idx_sec.splitlines()) == 12
        assert ctx_sec.count("--- BLOCK ") == 3
        sym = q_sec.split("`")[1]
        if r["regime"] == 0:
            assert sym in idx_sec and sym in ctx_sec
        elif r["regime"] == 1:
            assert sym in idx_sec and sym not in ctx_sec
        else:
            assert sym not in idx_sec and sym not in ctx_sec
            assert "repo_a/" in q_sec  # Strictly same-domain absent target!


def test_arm3_eval_harness_zero_pytorch_import_and_helpers():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT / "benchmarks" / "v041")])
    code = (
        "import sys; "
        "import run_arm3_self_editing_eval as m; "
        "forbidden = ('torch', 'triton', 'transformers', 'modal', 'colab'); "
        "leaked = [x for x in forbidden if any(k == x or k.startswith(x + '.') for k in sys.modules)]; "
        "assert not leaked, f'Leaked: {leaked}'; "
        "ap = m.build_arg_parser(); "
        "args = ap.parse_args(['--out-dir', '/tmp/o', '--resume-from', '/tmp/prev.json', '--dry-run-cpu']); "
        "assert args.resume_from.as_posix() == '/tmp/prev.json'; "
        "diags = m._extract_diagnostic_chunks('error[E0308]: mismatched types\\n --> src/lib.rs:10:5\\n'); "
        "assert len(diags) == 1 and 'E0308' in diags[0]; "
        "print('ARM3_HARNESS_CPU_HYGIENE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ARM3_HARNESS_CPU_HYGIENE_OK" in proc.stdout


def test_v042_completion_addendum_19of19_and_l8_probe_cross_check():
    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    md = REPORT_MD.read_text(encoding="utf-8")

    assert "v0.4.2_completion_addendum" in data
    add = data["v0.4.2_completion_addendum"]

    # 1) Full 19/19 Arm 3 completion assertions
    a19 = add["arm3_19of19_completion"]
    assert a19["completed"] is True
    assert a19["early_stopped_wall_cap"] is False
    assert a19["modules_evaluated"] == 19
    assert a19["modules_total"] == 19
    assert a19["colab_only_zero_modal"] is True
    assert a19["cu_ledger_resume"]["incremental_cu_spent"] == 2.26
    assert a19["weight_verification"]["weight_sha_match"] is True
    assert a19["weight_verification"]["weight_updates"] == 0

    ov = a19["overall"]
    assert ov["forbid_unsafe_compile_passed"] == 19
    assert ov["clippy_passed"] == 12
    assert ov["pass_at_1"] == 2
    assert ov["pass_at_3"] == 5
    assert ov["vectors_passed"] == 1758
    assert ov["vectors_total"] == 2652
    assert ov["vector_pass_rate"] == 0.6629
    assert ov["failure_taxonomy"]["rust_borrow_idiom_errors"] == 0
    assert sum(ov["failure_taxonomy"].values()) == 19

    assert a19["track_b1_cjson"]["vectors_passed"] == 881
    assert a19["track_b1_cjson"]["vectors_total"] == 1206
    assert a19["track_b2_modules"]["vectors_passed"] == 877
    assert a19["track_b2_modules"]["vectors_total"] == 1446
    assert a19["track_b1_cjson"]["vectors_passed"] + a19["track_b2_modules"]["vectors_passed"] == ov["vectors_passed"]

    tel = a19["self_editing_telemetry"]
    assert tel["kv_invariants_ok"] is True
    assert tel["recomputed_tokens"] == 0
    assert tel["total_gamma_rejections"] == 6
    assert tel["total_beta_rollbacks"] == 12
    assert tel["n_alpha_promotions"] == 5
    assert tel["blackboard_n_entries"] == 5

    # 2) Val-selected L-8 hop probe 6/6 PASS assertions
    l8 = add["l8_hop_probe_6of6_pass"]
    assert l8["all_heldout_gates_pass"] is True
    assert l8["p_hop_flips_clears_082_kvshare"] is True
    assert l8["p_hop_flips_clears_082_axis_b"] is True
    assert l8["champion_config"]["config_id"] == "L-8__mlp_b32_adamw__wd1"
    assert l8["champion_config"]["layer_offsets"] == [-8]
    assert l8["artifact"]["total_mib"] == 0.1882
    assert l8["artifact"]["under_2mib"] is True
    assert l8["artifact"]["reload_max_abs_prob_diff"] == 0.0
    assert l8["readonly_drift_check"]["max_abs_logit_diff"] == 0.0
    assert l8["readonly_drift_check"]["weight_sha_match"] is True
    assert l8["eval_kvshare_arena"]["mean_auroc"] == 0.897731
    assert l8["eval_kvshare_arena"]["per_head"]["p_hop_flips"]["auroc"] == 0.844162
    assert l8["eval_axis_b_heldout"]["mean_auroc"] == 0.907376
    assert l8["eval_axis_b_heldout"]["per_head"]["p_hop_flips"]["auroc"] == 0.86238
    assert l8["eval_axis_b_heldout"]["cpu_latency_ms"] < 0.1

    # 3) Markdown cross-check for addendum headline numbers
    for token in (
        "19/19",
        "1,758 / 2,652",
        "66.29%",
        "881 / 1,206",
        "73.05%",
        "877 / 1,446",
        "60.65%",
        "2.26 CU",
        "L-8__mlp_b32_adamw__wd1",
        "0.1882 MiB",
        "0.8977",
        "0.8442",
        "0.9074",
        "0.8624",
    ):
        assert token in md, f"Markdown report missing v0.4.2 addendum token: {token!r}"
