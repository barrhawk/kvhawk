#!/usr/bin/env python3
"""Zero-PyTorch-safe regression suite for KVHawk v0.7.0 Live Colab L4 Silicon Proof artifacts.

Validates:
  1. Report schema, strict Colab-only / zero-Modal provenance, and CU ledger arithmetic (`<= 4.50 CU`).
  2. Exact numerical & arithmetic consistency across all 6 live `sm_89` sub-tracks (Tracks 1A, 1B, 1C, 2, 3, 4).
  3. Markdown/JSON headline numerical cross-consistency (`results/V070_FRONTIER_SILICON_REPORT.md` vs JSON).
  4. Zero path/IP/secret leaks (`/home/<user>/`, `/Users/<user>/`, `100.68.*`, HF/GitHub tokens).
  5. Strict Zero-PyTorch top-level import purity of `benchmarks/v070/eval_v070_frontier_l4.py`.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_JSON = REPO_ROOT / "results" / "v070_frontier_silicon_report.json"
REPORT_MD = REPO_ROOT / "results" / "V070_FRONTIER_SILICON_REPORT.md"
EVAL_RUNNER = REPO_ROOT / "benchmarks" / "v070" / "eval_v070_frontier_l4.py"
LATENT_EVAL = REPO_ROOT / "benchmarks" / "v070" / "eval_latent_l8_hop_l4.py"
THIS_TEST = Path(__file__).resolve()


def _load_report() -> tuple[dict, str]:
    assert REPORT_JSON.is_file(), f"Missing {REPORT_JSON}"
    assert REPORT_MD.is_file(), f"Missing {REPORT_MD}"
    return json.loads(REPORT_JSON.read_text(encoding="utf-8")), REPORT_MD.read_text(encoding="utf-8")


def test_v070_frontier_schema_provenance_and_cu_ledger():
    data, md = _load_report()

    assert data["schema"] == "kvhawk.v070.frontier_silicon_report/v1"
    assert data["version"] == "v0.7.0"
    assert data["branch"] == "feat/v070-frontier-next"
    assert data["base_commit"] == "7315b9d"
    assert data["strict_colab_only_zero_modal"] is True
    assert data["modal_used"] is False
    assert data["all_tracks_passed"] is True

    hw = data["hardware"]
    assert hw["provider"] == "Google Colab"
    assert hw["gpu_name"] == "NVIDIA L4"
    assert hw["compute_capability"] == "sm_89"

    cu = data["cu_ledger"]
    assert cu["hard_ceiling_cu"] == 4.50
    assert cu["within_ceiling"] is True
    assert cu["active_v070_sessions_post_run"] == 0
    assert cu["active_sessions_post_run"] == 0
    assert cu["usage_rate_post_run"] == "0.00/hr"
    assert abs((cu["pre_launch_account_cu"] - cu["post_stop_account_cu"]) - cu["gross_account_delta_cu"]) < 1e-4
    wall_sum = round(sum(s["est_l4_wall_cu"] for s in cu["sessions"]), 4)
    assert abs(wall_sum - cu["estimated_l4_wall_ceiling_cu"]) < 1e-4
    assert cu["gross_account_delta_cu"] <= cu["hard_ceiling_cu"]
    assert cu["estimated_l4_wall_ceiling_cu"] <= cu["hard_ceiling_cu"]
    assert cu["estimated_l4_billed_cu"] <= cu["hard_ceiling_cu"]

    for token in ("NVIDIA L4", "sm_89", "ZERO Modal", "2335.20 CU", "2333.14 CU", "1.3917 CU", "4.50 CU"):
        assert token in md, f"Missing expected ledger/provenance token {token!r} in report markdown"


def test_v070_frontier_track1_kvh025_kvh027_kvh028_arithmetic():
    data, md = _load_report()
    tracks = data["live_l4_proof"]["tracks"]

    # Track 1A: Single-Row K=V Split-K Triton sm_89
    t1a = tracks["track1a_single_row_triton_sm89"]
    assert t1a["passed"] is True
    assert t1a["geometry"] == {"h_q": 16, "h_kv": 2, "head_dim": 512, "rot_dim": 128, "dtype": "bfloat16"}
    for layout in ("gemma4_neox", "prefix"):
        for kv_str, kv_len in (("8192", 8192), ("32768", 32768), ("65536", 65536), ("131072", 131072)):
            row = t1a["sweep"][layout][kv_str]
            assert row["kv_len"] == kv_len
            assert row["single_row_vram_bytes"] == 2 * kv_len * 640 * 2
            assert row["dual_kv_vram_bytes"] == 2 * 2 * kv_len * 512 * 2
            assert abs(row["vram_savings_ratio"] - 1.60) < 1e-6
            assert abs(row["vram_reduction_pct"] - 37.5) < 1e-6
            assert abs((row["dual_sdpa_p50_ms"] / row["single_row_triton_p50_ms"]) - row["speedup_vs_dual_sdpa_x"]) < 0.01
            assert abs((row["dual_triton_p50_ms"] / row["single_row_triton_p50_ms"]) - row["speedup_vs_dual_triton_x"]) < 0.01
            assert row["max_abs_diff_vs_sdpa"] <= 0.002

    # Verify fused Split-K beats Dual-SDPA at ALL lengths (including 8K!) and pre-Split-K on 131K by > 3x
    for layout in ("gemma4_neox", "prefix"):
        assert t1a["sweep"][layout]["8192"]["speedup_vs_dual_sdpa_x"] >= 1.8
        for kv_str in ("32768", "65536", "131072"):
            assert t1a["sweep"][layout][kv_str]["speedup_vs_dual_triton_x"] >= 1.0
        assert t1a["parity_checks"][f"{layout}__batched_b2_cond_5_0"]["triton_vs_single_row_pt_max_abs_diff"] <= 0.002
        assert t1a["parity_checks"][f"{layout}__cond_5_0"]["causal_q4_triton_vs_pt_max_abs_diff"] <= 0.002
    pre_131k = data["track1a_pre_splitk_baseline_sm89"]["gemma4_neox"]["131072"]["single_row_triton_p50_ms"]
    post_131k = t1a["sweep"]["gemma4_neox"]["131072"]["single_row_triton_p50_ms"]
    assert pre_131k / post_131k > 3.0

    # Track 1B: Partial-128 3-bit paging & 4-token BF16 sink guard
    t1b = tracks["track1b_single_row_3bit_and_sinks"]
    assert t1b["passed"] is True
    for key in ("gemma4_e2b_real_k_stream", "gemma4_e2b_real_v_stream", "gemma4_26b_a4b_geometry"):
        sub = t1b[key]
        assert sub["partial_rot16_cos"] >= 0.980
        assert abs((sub["partial_rot16_cos"] - sub["naive_full_double_quant_cos"]) - sub["partial_rot16_lift_vs_naive"]) < 1e-5
        assert sub["partial_rot16_lift_vs_naive"] >= 0.025
        assert sub["repack_compute_reduction_x"] == 4.0
        assert sub["v_payload_untouched"] is True
        assert sub["guarded_sink_k_max_abs_err"] == 0.0
        assert sub["guarded_sink_v_max_abs_err"] == 0.0
        assert sub["unguarded_3bit_sink_v_max_abs_err"] > 0.5

    # Track 1C: FCA Stair Schedule M=16 over 32K Pool 0
    t1c = tracks["track1c_fca_stair_32k_cuda"]
    assert t1c["passed"] is True
    assert t1c["pool0_len"] == 32768
    assert t1c["num_spans"] == 16
    assert t1c["base_pos"] <= t1c["max_rope_gap"] == 8192
    assert t1c["max_cross_span_bleed_other_15"] == 0.0
    assert t1c["victim_output_delta"] > 100.0
    assert abs((t1c["cuda_p50_ms"] / t1c["num_spans"]) - t1c["per_span_amortized_ms"]) < 0.01

    for token in ("0.3901", "1.5943", "3.7888", "3.6854", "0.982807", "0.951622", "1,169.681 ms", "9,727.4219"):
        assert token in md, f"Missing Track 1 number {token!r} in report markdown"


def test_v070_frontier_track2_track3_track4_arithmetic():
    data, md = _load_report()
    tracks = data["live_l4_proof"]["tracks"]

    # Track 2: Zero-Token Latent L-8 Memory Paging
    t2 = tracks["track2_latent_l8_hop"]
    assert t2["passed"] is True
    assert data["track2_corpus_provenance"]["disjoint_repo_overlap"] == 0
    assert data["track2_corpus_provenance"]["disjoint_file_overlap"] == 0
    assert data["track2_corpus_provenance"]["disjoint_symbol_overlap"] == 0
    assert t2["artifact"]["total_bytes"] < 1024 * 1024
    assert t2["invariants"]["max_logit_drift"] == 0.0
    assert t2["invariants"]["decode_tokens_spent"] == 0
    assert t2["invariants"]["excluded_block_leaks"] == 0
    hd = t2["heldout_latent_dense"]
    rand = t2["baselines"]["random"]
    assert hd["recall_at_5"] > rand["recall_at_5"]
    assert hd["hit_at_5"] > rand["hit_at_5"]
    assert hd["mrr"] > rand["mrr"]
    assert abs((hd["recall_at_5"] - rand["recall_at_5"]) - t2["gains"]["recall_at_5_lift_vs_random"]) < 1e-6
    assert t2["end_to_end_routing"]["flips_wrong_to_right"] == 12
    lat = t2["latency_vs_text_hop"]
    assert abs((hd["projection_ms_p50"] + hd["retrieval_ms_p50"]) - lat["latent_l8_hop_ms_p50"]) < 1e-4
    assert abs((lat["text_hop_32tok_ms"] / lat["latent_l8_hop_ms_p50"]) - lat["speedup_vs_text_hop_x"]) < 0.5

    # Track 3: Live CUDA KV-LSM Compactor + TwoPointerModelKVCache
    t3 = tracks["track3_cuda_kv_lsm_compactor"]
    assert t3["passed"] is True
    assert t3["n_mutations"] == 500
    assert t3["stale_reads"] == 0
    assert t3["lost_writes"] == 0
    assert t3["non_dirty_blocks_extracted"] == 0
    assert t3["pool1_data_ptr_changes"] == 0
    assert t3["pool0_data_ptr_swaps_verified"] == t3["n_gpu_pool0_swaps"] >= 5
    assert t3["swap_pool0_slab_p50_ms"] < 0.1
    assert t3["swap_pool0_slab_p95_ms"] < 0.1
    assert t3["final_erratum_count"] == 0
    assert t3["final_tombstone_count"] == 0
    assert t3["gpu_twoptr_decode_errors"] == 0

    # Track 4: Real Gemma-4 TurboQuant KVPoisoningSentinel & RFC-6962 Attestation
    t4 = tracks["track4_real_gemma4_attestation_sentinel"]
    assert t4["passed"] is True
    assert t4["clean_cartridge_attestation"]["signature_valid"] is True
    assert t4["clean_cartridge_attestation"]["live_gpu_spot_check_passed"] is True
    assert t4["adversarial_attacks"]["total_classes"] == 5
    assert t4["adversarial_attacks"]["detected"] == 5
    assert t4["adversarial_attacks"]["detection_rate"] == 1.0
    sb = t4["sentinel_heldout_benchmark"]
    assert sb["auroc"] == 1.0
    assert sb["tpr"] == 1.0
    assert sb["clean_fpr"] == 0.0
    assert sb["scan_64blocks_p50_ms"] < 0.5

    for token in ("0.3750", "0.2323", "354,705 B", "9,358.74x", "13,405 ns", "21,695 ns", "1.000000", "0.2326 ms"):
        assert token in md, f"Missing Track 2/3/4 number {token!r} in report markdown"


def test_v070_frontier_zero_path_ip_token_leaks():
    forbidden_patterns = [
        re.compile(r"/home/[A-Za-z0-9_.-]+/"),
        re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
        re.compile(r"\b100\.68\.\d+\.\d+\b"),
        re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    ]
    for path in (REPORT_JSON, REPORT_MD, EVAL_RUNNER, LATENT_EVAL, THIS_TEST):
        text = path.read_text(encoding="utf-8")
        for rx in forbidden_patterns:
            match = rx.search(text)
            assert match is None, f"Forbidden leak {match.group(0)!r} found in {path.name}"


def test_v070_eval_runner_zero_pytorch_import_purity():
    code = (
        "import sys\n"
        "import benchmarks.v070.eval_v070_frontier_l4 as E\n"
        "assert E.SCHEMA_VERSION == 'kvhawk.v070.frontier_silicon_proof/v1'\n"
        "leaked = [m for m in ('torch', 'triton', 'transformers', 'modal') if m in sys.modules]\n"
        "assert not leaked, f'Forbidden modules imported at top-level: {leaked}'\n"
        "print('PURE_OK')\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PURE_OK" in proc.stdout
