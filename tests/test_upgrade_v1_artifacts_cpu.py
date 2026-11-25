"""Zero-GPU artifact integrity tests for KVHawk Upgrade v1 (Tracks 1, 2 & 3)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_upgrade_v1_report_json_and_md_integrity():
    rep_json = REPO_ROOT / "results" / "kvhawk_upgrade_v1_report.json"
    rep_md = REPO_ROOT / "results" / "KVHAWK_UPGRADE_V1_REPORT.md"
    assert rep_json.is_file(), f"Missing {rep_json}"
    assert rep_md.is_file(), f"Missing {rep_md}"

    data = json.loads(rep_json.read_text(encoding="utf-8"))
    assert data["report_id"] == "kvhawk_upgrade_v1_tracks_1_2_3"
    assert data["compute_spend"]["active_sessions_after"] == 0
    assert data["compute_spend"]["total_cu_spent"] <= data["compute_spend"]["budget_cap_cu"]

    # Track 1 assertions
    t1 = data["track1_tier15_bge_reranker_graph"]
    assert t1["live_cuda_a100"]["synthesis_mode"] == "verbatim_select_tier15_reranker_graph"
    assert t1["live_cuda_a100"]["pos_abstained"] is False
    assert t1["live_cuda_a100"]["neg_abstained"] is True
    assert t1["live_cuda_a100"]["neg_selected_blocks"] == 0

    # Track 2 assertions
    t2 = data["track2_fused_triton_rope_paging"]
    assert t2["microbench_a100"]["parity"]["idx_byte_match"] == 1.0
    assert t2["microbench_a100"]["parity"]["inner_product_cos_sim"] == 1.0
    assert t2["before_vs_after_128k_a100"]["crossover_3x_cold_tokens"] == 32768
    assert t2["before_vs_after_128k_a100"]["cold_speedup_vs_flash2_128k"] >= 15.0
    assert t2["hunt3_a100_vs_fused_triton_flash2"]["raw_attn_backend_benchmark"]["chosen_global_backend"] == "triton_flash_d512"

    # Track 3 assertions
    t3 = data["track3_sovereign_stitch_v1_compiler"]
    assert t3["model_name"] == "kvhawk-e2b-stitch-v1"
    assert len(t3["artifact"]["safetensors_sha256"]) == 64
    assert t3["eval"]["unseen64"]["bid_f1"] >= 0.77
    assert t3["eval"]["abstention_neg24"]["abstention_rate"] == 1.0
    assert t3["eval"]["bench_b_qa"]["paged_3bit_kv_em"] >= 0.97
    assert t3["eval"]["stitch_v1_long_needle_3bit"]["65536"]["substring_acc"] == 1.0
    assert t3["eval"]["stitch_v1_long_needle_3bit"]["65536"]["strict_exact_acc"] >= 0.875

    # Pure artifact verification must never import GPU libraries
    for mod in ("torch", "transformers", "triton"):
        assert mod not in sys.modules
