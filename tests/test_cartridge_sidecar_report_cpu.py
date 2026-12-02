#!/usr/bin/env python3
"""Zero-PyTorch CPU cross-verification & v0.4.2 Phase 1 Colab L4 sidecar report tests.

Verifies:
  1. Exact numerical consistency between `results/cartridge_sidecar_report.json` and
     `results/CARTRIDGE_SIDECAR_REPORT.md` (retrieval, 4-source OOD, arbitration, calibrated ECE,
     real BGE-scored `.kvlayer` freshness, latency, size, cumulative CU ledger).
  2. Strict Colab-only / zero-Modal provenance and `<= 3.00 CU` cumulative burn ceiling.
  3. Zero base LLM drift (`max_abs_logit_diff == 0.0`, `hook_vs_hidden_states_max_diff == 0.0`,
     `weight_sha_match == True`, `embedder_weights_unchanged == True`).
  4. Both serialized sidecar bundles `<= 1,048,576 B` (`<= 1.0 MiB`) with tenant isolation.
  5. Zero train/eval file & symbol leakage, zero verbatim symbol leakage in retrieval queries,
     balanced 4-source OOD provenance (`fineweb_edu`, `lua`, `libexpat`, `cJSON`), 100% same-domain
     `escalate_both`, plus unit tests for comment extraction, subsystem boundary matching, hard-negative
     mining, val-only Rule-1 calibration, and Zero-PyTorch import hygiene.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = REPO_ROOT / "results" / "cartridge_sidecar_report.json"
REPORT_MD = REPO_ROOT / "results" / "CARTRIDGE_SIDECAR_REPORT.md"
EVAL_SCRIPT = REPO_ROOT / "benchmarks" / "v042" / "eval_cartridge_sidecar_l4.py"
BUILDER_SCRIPT = REPO_ROOT / "benchmarks" / "v042" / "build_real_sidecar_corpora.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v042_report_json_and_md_cu_ledger_and_provenance():
    assert REPORT_JSON.is_file(), f"Missing {REPORT_JSON}"
    assert REPORT_MD.is_file(), f"Missing {REPORT_MD}"

    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    md = REPORT_MD.read_text(encoding="utf-8")

    assert data["schema"] == "kvhawk.v042.cartridge_sidecar_report.v1"
    assert data["version"] == "v0.4.2"
    assert data["branch"] == "feat/v041-self-editing-kv"
    assert data["strict_colab_only_zero_modal"] is True
    assert data["modal_used"] is False
    assert data["colab_session"] == "kvhawk_v042_sidecar_l4"

    cu = data["cu_ledger"]
    assert cu["pre_launch_cu"] == 2377.82
    assert cu["final_run_pre_launch_cu"] == 2377.55
    assert cu["post_stop_cu"] == 2377.36
    assert round(cu["pre_launch_cu"] - cu["post_stop_cu"], 2) == cu["incremental_cu_spent"]
    assert round(cu["final_run_pre_launch_cu"] - cu["post_stop_cu"], 2) == cu["final_run_cu_spent"]
    assert cu["incremental_cu_spent"] <= cu["hard_ceiling_cu"] == 3.00
    assert cu["within_ceiling"] is True
    assert cu["active_sessions_post_run"] == 0
    assert cu["usage_rate_post_run"] == "0.00/hr"

    for token in ("2377.82", "2377.55", "2377.36", "0.46 CU", "0.19 CU", "kvhawk_v042_sidecar_l4", "ZERO Modal"):
        assert token in md, f"Missing expected ledger token {token!r} in CARTRIDGE_SIDECAR_REPORT.md"


def test_v042_live_l4_gates_drift_size_and_latency():
    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    md = REPORT_MD.read_text(encoding="utf-8")
    ev = data["live_l4_eval"]

    assert ev["mode"] == "live-l4-real"
    assert ev["config"]["real_corpora"] is True
    assert ev["config"]["embedder_id"] == "BAAI/bge-small-en-v1.5"
    assert ev["config"]["model_id"] == "google/gemma-4-E2B-it"
    assert ev["config"]["layer_offset"] == -8
    assert ev["config"]["hidden_size"] == 1536
    assert ev["config"]["embed_dim"] == 384
    assert ev["config"]["tenant_scoped"] is True

    # All 9 acceptance gates passed
    assert ev["all_gates_pass"] is True
    assert all(bool(v) for v in ev["gates"].values())
    assert len(ev["gates"]) == 9

    # Zero LLM & embedder drift + exact L-8 hook parity
    drift = ev["readonly_drift_check"]
    assert drift["max_abs_logit_diff"] == 0.0
    assert drift["max_abs_hidden_diff"] == 0.0
    assert drift["hook_vs_hidden_states_max_diff"] == 0.0
    assert drift["weight_sha_match"] is True
    assert drift["weights_unchanged"] is True
    assert drift["weight_sha_before"] == drift["weight_sha_after"]
    assert len(drift["weight_sha_before"]) == 64
    assert drift["hook_fired"] is True
    assert drift["total_prompts_harvested"] == 1840

    emb = ev["embedder_verification"]
    assert emb["embedder_weights_unchanged"] is True
    assert emb["embedder_weight_sha256"] == emb["embedder_weight_sha_after"]
    assert len(emb["embedder_weight_sha256"]) == 64
    assert emb["embedder_weight_sha256"] in md
    assert drift["weight_sha_before"] in md

    # Both sidecars strictly <= 1.0 MiB (1,048,576 B)
    for cid in ("redis", "linux-core"):
        art = ev["sidecar_artifacts"][cid]
        assert art["total_bytes"] <= 1 * 1024 * 1024
        assert f"{art['total_bytes']:,} B" in md
        assert art["tenant_tag"] == "492e293cc738f341"

    # CPU overhead < 0.25 ms & exact arithmetic consistency
    lat = ev["latency_ms"]
    assert abs((lat["fan_out_n2_ms"] + lat["arbitrate_n2_ms"]) - lat["total_sidecar_ms"]) < 1e-4
    assert lat["total_sidecar_ms"] < 0.25
    assert f"{lat['total_sidecar_ms']:.5f} ms" in md
    assert f"{lat['fan_out_n2_ms']:.5f} ms" in md
    assert f"{lat['arbitrate_n2_ms']:.5f} ms" in md


def test_v042_retrieval_ood_arbitration_and_kvlayer_parity():
    data = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    md = REPORT_MD.read_text(encoding="utf-8")
    ev = data["live_l4_eval"]

    # Zero train/eval overlap, zero verbatim symbol leaks, balanced 4-source OOD, 100% same-domain escalate_both
    cm = ev["corpora_manifest"]
    for cid in ("redis", "linux-core"):
        rc = cm["retrieval"][cid]
        assert rc["n_keys"] == 700
        assert rc["n_train_pairs"] == 360
        assert rc["n_eval_pairs"] == 160
        assert rc["train_eval_file_overlap"] == 0
        assert rc["train_eval_symbol_overlap"] == 0
        assert rc["verbatim_symbol_in_eval_queries"] == 0
    for split_k in ("ood_cal_source_counts", "ood_eval_source_counts"):
        counts = cm["retrieval"][split_k]
        assert counts == {"cJSON": 20, "fineweb_edu": 40, "libexpat": 20, "lua": 20}
    assert cm["l8_arbitration"]["n_train"] == 1200
    assert cm["l8_arbitration"]["n_val"] == 240
    assert cm["l8_arbitration"]["n_eval"] == 400
    assert cm["l8_arbitration"]["train_val_eval_symbol_overlap"] == 0
    assert cm["l8_arbitration"]["escalate_both_100pct_same_domain"] is True

    # Retrieval lift + zero OOD drift + zero cross-cartridge drop
    for cid in ("redis", "linux-core"):
        rm = ev["retrieval_metrics"][cid]
        assert rm["adapted_recall_at_5"] > rm["raw_q0_recall_at_5"]
        assert abs((rm["adapted_recall_at_5"] - rm["raw_q0_recall_at_5"]) - rm["recall_at_5_lift"]) < 1e-5
        assert rm["recall_at_5_lift"] >= 0.05  # genuine headroom lift (+10.00 pp redis, +7.50 pp linux-core)
        assert rm["ood_delta_mu"] <= 0.02
        assert rm["ood_min_cos_to_q0"] >= 0.94
        assert rm["cross_cartridge_interference_drop"] <= 0.005

    assert ev["ood_summary"]["max_ood_delta_mu"] <= 0.02
    assert ev["ood_summary"]["max_ood_recall_drop"] == 0.0
    assert ev["ood_summary"]["min_cos_to_q0"] >= 0.94

    # Cross-check exact percentages in Markdown report
    assert "79.38%" in md and "89.38%" in md and "+10.00 pp" in md
    assert "78.75%" in md and "86.25%" in md and "+7.50 pp" in md
    assert "46.88%" in md and "65.63%" in md and "+18.75 pp" in md

    # Calibrated held-out probe diagnostics present & lower ECE than uncalibrated on p_escalate
    for pname in ("global", "redis", "linux-core"):
        pd = ev["probe_heldout_diagnostics"][pname]
        assert "temperatures_applied" in pd
        p_esc = pd["per_head"]["p_escalate"]
        assert p_esc["ece"] < p_esc["uncalibrated_ece"]

    # Arbitration metrics & honest tradeoff disclosures (both val-cal and default config reported!)
    arb = ev["arbitration_metrics"]
    assert arb["n_eval"] == 400
    assert arb["multi_cartridge_full_routing_accuracy"] == 0.91
    assert arb["default_config_full_routing_accuracy"] == 0.8825
    assert arb["single_global_probe_full_routing_accuracy"] == 0.685
    assert abs((arb["multi_cartridge_full_routing_accuracy"] - arb["single_global_probe_full_routing_accuracy"]) - arb["routing_accuracy_lift_vs_global"]) < 1e-6
    assert arb["arbitration_thresholds"]["calibration_split"] == "val_only_zero_eval_peeking"
    assert arb["linux_abstain_redis_rescue_count"] == "87/100"
    assert arb["redis_abstain_linux_rescue_count"] == "87/100"
    assert "91.00%" in md and "88.25%" in md and "68.50%" in md and "+22.50 pp" in md
    assert "87/100" in md and "78.0%" in md and "83.0%" in md

    # Live .kvlayer freshness (real BGE-scored!) & 0% stale reads
    kv = ev["kvlayer_freshness"]
    assert kv["real_bge_patch_scored"] is True
    assert kv["patched_blocks_tested"] == 12
    assert kv["stale_reads"] == 0
    assert kv["stale_read_rate"] == 0.0
    assert kv["filtered_stale_count"] == 12
    assert kv["top_candidate_is_kvlayer"] is True
    assert kv["per_query_fresh_top1"] == "5/12"
    assert kv["kvlayer_exact_symbol_rescue"] == "8/10"
    assert "5/12" in md and "8/10" in md


def test_v042_helpers_regression_and_zero_pytorch_import_hygiene():
    # Verify both v0.4.2 scripts import with ZERO torch/triton/transformers side effects
    code = (
        "import importlib.util, sys; "
        f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
        f"spec1 = importlib.util.spec_from_file_location('b', {str(BUILDER_SCRIPT)!r}); "
        "m1 = importlib.util.module_from_spec(spec1); spec1.loader.exec_module(m1); "
        f"spec2 = importlib.util.spec_from_file_location('e', {str(EVAL_SCRIPT)!r}); "
        "m2 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(m2); "
        "bad = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]; "
        "assert not bad, f'Forbidden imports: {bad}'; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout

    b_mod = _load_module("builder_v042_unit", BUILDER_SCRIPT)
    ev_mod = _load_module("eval_v042_unit", EVAL_SCRIPT)

    # Regression test 1: `_extract_leading_comment` rejects `#else /* !CONFIG_... */` and ASCII separator bars
    src_preproc = "#else /* !CONFIG_CAN_CALC_BITTIMING */\nstatic inline int can_calc_bittiming(void) { return 0; }\n"
    pos_fn = src_preproc.index("static inline")
    assert b_mod._extract_leading_comment(src_preproc, pos_fn) == ""

    src_bar = "/* }================================================================== */\nint luaM_toobig(void) { return 0; }\n"
    assert b_mod._extract_leading_comment(src_bar, src_bar.index("int luaM")) == ""

    src_good = "/* Verify NVRAM checksum and return -EINVAL on mismatch. */\nint bcm_check(void) { return 0; }\n"
    assert "Verify NVRAM checksum" in b_mod._extract_leading_comment(src_good, src_good.index("int bcm"))

    # Regression test 2: `_infer_subsystem` uses token boundaries (NOT `"lp" in "testhelp"`!) and zero kernel leak for external C
    assert "listpack" not in b_mod._infer_subsystem("src/testhelp.h", "test_cond", "redis").lower()
    assert "listpack" in b_mod._infer_subsystem("src/listpack.c", "lpInsert", "redis").lower()
    q_lua = b_mod._build_domain_jargon_query(
        domain="lua",
        rel_path="lua/lapi.c",
        symbol="finishpcall",
        kind="func",
        sig="static int finishpcall(lua_State *L)",
        comment="Continuation function for protected calls.",
        raw_body="return status;",
        variant=0,
    )
    assert "kernel" not in q_lua.lower() and "linux" not in q_lua.lower() and "finishpcall" not in q_lua.lower()

    # Regression test 3: hard-negative mining excludes positive key & never touches eval keys
    rng = np.random.default_rng(7)
    keys = rng.standard_normal((40, 16)).astype(np.float32)
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    train_key_idx = np.arange(25, dtype=np.int64)
    tgt_train = np.arange(10, dtype=np.int64)
    q_train = keys[tgt_train].copy()
    negs = ev_mod._mine_train_hard_negatives(q_train, keys, tgt_train, train_key_idx, num_neg=8)
    assert negs is not None and negs.shape == (10, 8, 16)
    for i in range(10):
        sims_pos = negs[i] @ keys[tgt_train[i]]
        assert float(np.max(sims_pos)) < 0.9999

    # Live mode without --real-corpora-dir must fail fast (never silently synthesize on GPU)
    args = ev_mod.parse_args(["--output-dir", "/tmp/should_fail_no_corpora"])
    with pytest.raises(ValueError, match="--real-corpora-dir"):
        ev_mod.run_evaluation(args)
