"""Zero-PyTorch CPU schema, cross-artifact parity, and hygiene tests for Kill Suite v2 Phase 3."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_RESULTS = _ROOT / "results"
_SUITES = _ROOT / "benchmarks" / "dynamometer" / "suites"


def _load_json(path: Path) -> dict:
    assert path.is_file(), f"Missing required artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_phase3_json_schema_and_cross_artifact_parity() -> None:
    """Verify whole_picture_kill_suite_report.json matches Phase 0, 1, 2, and Stage 1 source JSONs."""
    rep = _load_json(_RESULTS / "whole_picture_kill_suite_report.json")
    p0 = _load_json(_RESULTS / "phase0_dynamometer_results.json")
    p1 = _load_json(_RESULTS / "phase1_multihop_4k_results.json")
    p2 = _load_json(_RESULTS / "phase2_oracle_dw_results.json")
    s1 = _load_json(_RESULTS / "op_trillion_stage1_report.json")

    assert rep["schema"] == "kvhawk.kill_suite_v2.whole_picture_report.v1"
    assert rep["release_anchor_target"] == "v0.3.0-rc1"
    assert rep["repository_visibility_required"] == "private"

    # Exact CU Ledger parity & arithmetic
    cu = rep["cu_ledger"]
    assert cu["starting_balance_cu"] == p0["cu_ledger"]["start_balance_cu"] == 2437.59
    assert cu["phase0_spent_cu"] == p0["cu_ledger"]["phase0_spent_cu"] == 14.69
    assert cu["phase1_spent_cu"] == p1["cu_ledger"]["phase1_spent_cu"] == 0.0
    assert cu["phase2_spent_cu"] == p2["cu_ledger"]["phase2_spent_cu"] == 6.97
    assert cu["phase3_spent_cu"] == 0.0
    assert round(
        cu["phase0_spent_cu"] + cu["phase1_spent_cu"] + cu["phase2_spent_cu"] + cu["phase3_spent_cu"],
        2,
    ) == cu["total_kill_suite_v2_spent_cu"] == 21.66
    assert cu["total_kill_suite_v2_cap_cu"] == 85.0
    assert cu["within_cap"] is True
    assert round(cu["starting_balance_cu"] - cu["total_kill_suite_v2_spent_cu"], 2) == cu["remaining_colab_balance_cu"]
    assert cu["remaining_colab_balance_cu"] == p2["cu_ledger"]["phase2_end_balance_cu"] == 2415.93
    assert cu["active_colab_sessions"] == 0
    assert cu["active_colab_rate_cu_per_hr"] == 0.0
    assert cu["active_modal_containers"] == 0

    # Verified 1.0T TPU v5e-1 streaming build economics parity
    tpu = cu["verified_1t_tpu_v5e1_build_economics"]
    s1_tpu = s1["verified_1t_build_economics"]
    assert tpu["embed_pack_1t_cu"] == s1_tpu["arms"]["colab_tpu_v5e1_jax_bf16_b2048"]["projected_1t_colab_cu"] == 599.4
    assert tpu["full_build_1p4x_cu"] == s1_tpu["arms"]["colab_tpu_v5e1_full_build_conservative_1p4x"]["projected_1t_colab_cu"] == 839.1
    assert tpu["verified_1t_cu_range"] == [599.4, 839.1]
    assert tpu["fits_remaining_colab_balance"] is True
    assert tpu["full_build_1p4x_cu"] < cu["remaining_colab_balance_cu"]
    assert tpu["mode_a_plus_index_bytes_per_token"] == s1_tpu["mode_a_plus_index_bytes_per_token"] == 1.1773

    # Master Scorecard cross-checks against Phase 0, 1, 2, and Stage 1 (exhaustive, not spot checks)
    ms = rep["master_scorecard"]
    ga = ms["gate_a_1b_routing_head_to_head"]
    p0_ga = p0["gate_a_1b_head_to_head"]
    for eng in ("incumbent_rrf_static", "incumbent_rrf_bgem3"):
        assert ga[eng]["top5_recall_at_5"] == p0_ga[eng]["top5_recall_at_5"]
        assert ga[eng]["top5_mrr_at_5"] == p0_ga[eng]["top5_mrr_at_5"]
        assert ga[eng]["stage_a_recall_at_96"] == p0_ga[eng]["stage_a_recall_at_96"]
        assert ga[eng]["class_a_r5"] == p0_ga[eng]["per_class"]["class_A_exact"]["top5_recall_at_5"]
        assert ga[eng]["class_b_r5"] == p0_ga[eng]["per_class"]["class_B_zero_stem_nl"]["top5_recall_at_5"]
        assert ga[eng]["class_c_r5"] == p0_ga[eng]["per_class"]["class_C_multihop_ast"]["top5_recall_at_5"]
        assert ga[eng]["class_c_dep_recall"] == p0_ga[eng]["per_class"]["class_C_multihop_ast"]["multihop_dep_recall"]
        assert ga[eng]["class_d_override_hit_rate"] == p0_ga[eng]["per_class"]["class_D_kvlayer_override"]["override_hit_rate"]
        assert ga[eng]["class_d_stale_hits"] == p0_ga[eng]["per_class"]["class_D_kvlayer_override"]["stale_hits"]
        assert ga[eng]["abstention_recall"] == p0_ga[eng]["abstention_recall"]
        assert ga[eng]["abstention_precision"] == p0_ga[eng]["abstention_precision"]
        assert ga[eng]["kill_flags"] == p0_ga[eng]["kill_flags"]
    assert ga["kvhawk_stage1_reference"]["top5_recall_at_5"] == p0_ga["kvhawk_stage1_reference"]["top5_recall_at_5"]
    assert ga["kvhawk_stage1_reference"]["abstention_recall"] == p0_ga["kvhawk_stage1_reference"]["abstention_recall"] == 0.9583
    assert ga["kvhawk_stage1_reference"]["class_c_dep_recall"] == p0_ga["kvhawk_stage1_reference"]["per_class"]["class_C_multihop_ast"]["multihop_dep_recall"] == 0.625

    # Gate B L4 + Stage 1 G4 + Phase 1 A10 causal isolation parity
    gb = ms["gate_b_1b_e2e_qa_8q"]
    p0_gb = p0["gate_b_1b_e2e_head_to_head"]
    p0_iso = p0_gb["same_gpu_l4_post_routing_isolation"]
    assert gb["incumbent_full_cold_l4"]["e2e_p50_ms"] == p0_gb["incumbent_full_cold_l4"]["latency_e2e"]["p50_ms"]
    assert gb["incumbent_full_cold_l4"]["post_route_p50_ms"] == p0_iso["incumbent_full_cold_l4"]["p50_ms"]
    assert gb["incumbent_full_warm_l4"]["post_route_p50_ms"] == p0_iso["incumbent_full_warm_l4"]["p50_ms"]
    assert gb["same_context_raw_bf16_control_l4"]["post_route_p50_ms"] == p0_iso["same_context_raw_bf16_control_l4"]["p50_ms"]
    assert gb["kvhawk_oneshot_32k_swtail_l4"]["e2e_p50_ms"] == p0_gb["kvhawk_3bit_triton_swtail_l4"]["med_e2e_total_ms"]
    assert gb["kvhawk_oneshot_32k_swtail_l4"]["post_route_p50_ms"] == p0_iso["kvhawk_3bit_triton_swtail_l4"]["p50_ms"]
    assert gb["kvhawk_oneshot_32k_swtail_l4"]["speedup_vs_same_ctx_bf16_post_route_p50"] == p0_iso["kvhawk_speedup_vs_same_ctx_bf16_post_route_p50"] == 10.62
    assert gb["kvhawk_oneshot_32k_swtail_l4"]["speedup_vs_incumbent_cold_post_route_p50"] == p0_iso["kvhawk_speedup_vs_incumbent_cold_post_route_p50"] == 10.0
    assert gb["kvhawk_oneshot_32k_swtail_l4"]["context_load_speedup_page_in_only_p50"] == p0_iso["kvhawk_context_load_speedup_page_in_only_p50"] == 203.1
    assert gb["kvhawk_oneshot_32k_swtail_l4"]["context_load_speedup_incl_cold_nvme_p50"] == p0_iso["kvhawk_context_load_speedup_incl_cold_nvme_p50"] == 155.6

    p1_gb_dst = gb["phase1_a10_gate_b_causal_ablation"]
    assert p1_gb_dst["oneshot_32k_global_only"]["e2e_p50_ms"] == p1["gate_b_8q"]["oneshot_32k_global_only"]["latency_e2e"]["p50_ms"]
    assert p1_gb_dst["oneshot_32k_swtail"]["e2e_p50_ms"] == p1["gate_b_8q"]["oneshot_32k_swtail"]["latency_e2e"]["p50_ms"]
    assert p1_gb_dst["multihop_4k_global_only"]["e2e_p50_ms"] == p1["gate_b_8q"]["multihop_4k_global_only"]["latency_e2e"]["p50_ms"]
    assert p1_gb_dst["multihop_4k_active_adaptive"]["e2e_p50_ms"] == p1["gate_b_8q"]["multihop_4k_active"]["latency_e2e"]["p50_ms"]
    assert p1_gb_dst["multihop_4k_forced_2hop"]["e2e_p50_ms"] == p1["gate_b_8q"]["multihop_4k_forced_2hop"]["latency_e2e"]["p50_ms"]

    # Gate C Real FineWeb-Edu prose & Stage 1 502M reference parity
    gc = ms["gate_c_real_fineweb_prose_transparent_columns"]
    p0_gc = p0["gate_c_class_b_transparent_columns"]["phase0_real_fineweb_matched_prose_186m"]
    gc_p = gc["phase0_186m_matched_real_fineweb_prose_30"]
    assert gc_p["actual_unique_tokens"] == p0_gc["corpus_stats"]["actual_unique_tokens"] == 186096238
    assert gc_p["actual_unique_blocks"] == p0_gc["corpus_stats"]["actual_unique_blocks"] == 471425
    assert gc_p["index_bytes_per_token"] == p0_gc["corpus_stats"]["index_bytes_per_token"] == 1.3495
    assert gc_p["stage_a_q4_recall_at_96"] == p0_gc["matched_domain_real_fineweb_prose_30"]["stage_a_q4_recall_at_96"] == 0.5
    assert gc_p["stage_a_fp32_exact_recall_at_96"] == p0_gc["matched_domain_real_fineweb_prose_30"]["stage_a_fp32_exact_recall_at_96"] == 0.4667
    assert gc_p["q4_vs_fp32_target_mae"] == p0_gc["matched_domain_real_fineweb_prose_30"]["q4_vs_fp32_target_mae"] == 0.00443
    assert gc_p["tier15_recall_at_5"] == p0_gc["matched_domain_real_fineweb_prose_30"]["tier15_recall_at_5"] == 0.1667
    assert gc_p["tier15_mrr_at_5"] == p0_gc["matched_domain_real_fineweb_prose_30"]["tier15_mrr_at_5"] == 0.0789
    assert gc_p["query_p50_ms"] == p0_gc["matched_domain_real_fineweb_prose_30"]["latency_query"]["p50_ms"] == 257.88

    gc_c = gc["phase0_186m_cross_domain_c_stub_25"]
    p0_gc_c = p0_gc["cross_domain_c_stub_25"]
    assert gc_c["stage_a_q4_recall_at_96"] == p0_gc_c["stage_a_q4_recall_at_96"] == 0.36
    assert gc_c["q4_vs_fp32_target_mae"] == p0_gc_c["q4_vs_fp32_target_mae"] == 0.00516
    assert gc_c["tier15_mrr_at_5"] == p0_gc_c["tier15_mrr_at_5"] == 0.04
    assert gc_c["query_p50_ms"] == p0_gc_c["latency_query"]["p50_ms"] == 257.81
    assert gc_c["kill_flags"] == p0_gc_c["kill_flags"] == []

    gc_s1 = gc["stage1_502m_reference"]
    assert gc_s1["actual_unique_tokens"] == s1["gate_c_500m_voronoi_q4_fineweb"]["real_l3_voronoi_eval"]["actual_unique_tokens"] == 502036272
    assert gc_s1["index_bytes_per_token"] == s1["gate_c_500m_voronoi_q4_fineweb"]["real_l3_voronoi_eval"]["index_bytes_per_token"] == 1.1773
    assert gc_s1["query_p50_ms_all_100_probes"] == s1["gate_c_500m_voronoi_q4_fineweb"]["real_l3_voronoi_eval"]["query_p50_ms"] == 150.68

    # Phase 1 MultiHop-32Q & Kill Flag 4 Raw BF16 4K Control parity
    mh = ms["phase1_multihop_code_32q_same_gpu_a10"]
    assert mh["oneshot_32k_swtail"]["strict_em"] == "3/32"
    assert mh["multihop_4k_active"]["strict_em"] == "32/32"
    assert mh["multihop_4k_active"]["e2e_p50_ms"] == p1["multihop_code_32q"]["multihop_4k_active"]["latency_e2e"]["p50_ms"]
    assert mh["paired_significance"] == p1["multihop_code_32q"]["paired_significance"]
    assert mh["kill_flag_4_raw_bf16_4k_control"]["gate_b_4k_active"]["diagnosis_counts"] == p1["kill_flag_4_raw_bf16_4k_control"]["gate_b_4k_active"]["diagnosis_counts"]
    assert mh["kill_flag_4_raw_bf16_4k_control"]["gate_b_4k_global_misses"]["diagnosis_counts"]["KV_3BIT_QUANT_NOISE"] == 1
    assert mh["kill_flag_4_raw_bf16_4k_control"]["multihop_32q_misses_and_hex"]["diagnosis_counts"]["BOTH_PASS"] == 5
    assert mh["kill_flags"] == []

    # Phase 2 full 9-cell (WS, r) sweep, Axis C + McNemar, Axis D, and Go/No-Go parity
    p2_sc = ms["phase2_oracle_dw_vs_pure_kv_120q_same_gpu_l4"]
    for ws_id in ("WS_64K", "WS_128K", "WS_256K"):
        for rk in ("r8", "r16", "r32"):
            src = p2["axes_a_and_b_scaling_sweep"][ws_id][rk]
            dst = p2_sc["axes_a_and_b_zero_ctx_sweep"][ws_id][rk]
            assert dst["total_params"] == src["distill"]["param_budget"]["total_params"]
            assert dst["compile_wall_s"] == src["distill"]["compile_wall_s"]
            assert dst["kl_start"] == src["distill"]["kl_start"]
            assert dst["kl_end"] == src["distill"]["kl_end"]
            assert dst["fuse_ms"] == src["fuse_ms"]
            assert dst["overall_em_rate"] == src["eval_zero_ctx"]["overall"]["em_rate"]
            assert dst["axis_a1_em_rate"] == src["eval_zero_ctx"]["axis_A1_distilled"]["em_rate"]
            assert dst["axis_a2_em_rate"] == src["eval_zero_ctx"]["axis_A2_chunk_only"]["em_rate"]
            assert dst["axis_b_em_rate"] == src["eval_zero_ctx"]["axis_B_all"]["em_rate"]
            assert dst["base_if_acc"] == src["base_if"]["acc"]

    ac = p2_sc["axis_c_aggregate_120q"]
    p2_agg = p2["axis_c_hybrid_synergy"]["aggregate_120q"]
    for arm in ("oneshot_32k_pure_kv", "rank0_2_4k_pure_kv", "phase1_multihop_4k_pure_kv", "hybrid_dw_plus_4k_rank0_2"):
        assert ac[arm]["overall_em_rate"] == p2_agg[arm]["overall"]["em_rate"]
        assert ac[arm]["axis_a_em_rate"] == p2_agg[arm]["axis_A_lexical"]["em_rate"]
        assert ac[arm]["axis_b_em_rate"] == p2_agg[arm]["axis_B_structural"]["em_rate"]
        assert ac[arm]["e2e_p50_ms"] == p2_agg[arm]["latency_e2e"]["p50_ms"]
        assert ac[arm]["e2e_p95_ms"] == p2_agg[arm]["latency_e2e"]["p95_ms"]
    for mk in ("hybrid_vs_32k_all", "hybrid_vs_p1_4k_all", "hybrid_vs_4k_r02_all", "hybrid_vs_32k_axis_B", "hybrid_vs_p1_4k_axis_B"):
        assert ac["mcnemar_comparisons"][mk] == p2_agg[f"mcnemar_{mk}"]

    # Axis D & Go/No-Go machine verdicts
    assert set(p2_sc["axis_d_additive_unlearning"].keys()) == {"WS_64K_r16", "WS_64K_r32", "WS_128K_r16"}
    for cfg in ("WS_64K_r16", "WS_64K_r32", "WS_128K_r16"):
        assert p2_sc["axis_d_additive_unlearning"][cfg]["summary_deltas"] == p2["axis_d_additive_tombstone"][cfg]["summary_deltas"]
        assert p2_sc["axis_d_additive_unlearning"][cfg]["tombstone_parity"] == p2["axis_d_additive_tombstone"][cfg]["tombstone_parity"]
    assert p2_sc["go_nogo_gate"] == p2["go_nogo_gate"]
    assert p2_sc["go_nogo_gate"]["verdict"] == "NO_GO_KILL_HYPERNETWORK_LOCK_TIER3_TIER1"
    assert p2_sc["go_nogo_gate"]["axis_d_verdict"] == "MUST_COMPILE_PER_WORKING_SET_NO_ADDITIVE_SPLIT"
    assert len(p2_sc["go_nogo_gate"]["kill_flags"]) == 6

    # Ship/Sequencing verdict & internal consistency guards
    verdict = rep["ship_sequencing_verdict"]
    assert verdict["recommended_track"] == "TRACK_A"
    assert verdict["track_a"]["recommended"] is True
    assert verdict["track_b"]["recommended"] is False
    assert len(rep["hardware_disclosures"]) >= 5
    rep_serialized = json.dumps(rep)
    assert "1.1772" not in rep_serialized, "Stale 1.1772 B/tok typo must not appear; authoritative Stage 1 density is 1.1773 B/tok"
    assert "exact FP32 oracle" not in rep_serialized, "Gate C harvested TPU oracle was fp16->bf16 downcast and must not be labeled 'exact FP32 oracle'"


def test_phase3_markdown_report_completeness() -> None:
    """Verify WHOLE_PICTURE_KILL_SUITE_REPORT.md includes all required tables, CU numbers, disclosures, and Track A/B verdict."""
    md_path = _RESULTS / "WHOLE_PICTURE_KILL_SUITE_REPORT.md"
    assert md_path.is_file(), f"Missing Phase 3 markdown brief: {md_path}"
    text = md_path.read_text(encoding="utf-8")

    required_tokens = [
        "v0.3.0-rc1",
        "results/whole_picture_kill_suite_report.json",
        "14.69",
        "0.00",
        "6.97",
        "21.66",
        "85.00",
        "2,415.93",
        "599.4",
        "839.1",
        "85.71%",
        "69.64%",
        "95.83%",
        "32/32",
        "3/32",
        "96/120",
        "80/120",
        "BOTH_PASS",
        "KV_3BIT_QUANT_NOISE",
        "BF16-downcast",
        "NO_GO_KILL_HYPERNETWORK_LOCK_TIER3_TIER1",
        "MUST_COMPILE_PER_WORKING_SET_NO_ADDITIVE_SPLIT",
        "Track A",
        "Track B",
        "Honest Misses",
        "Kill Flag",
        "Hardware",
    ]
    for tok in required_tokens:
        assert tok in text, f"Missing required content in WHOLE_PICTURE_KILL_SUITE_REPORT.md: {tok!r}"
    assert "1.1772" not in text, "Stale 1.1772 B/tok typo must not appear in WHOLE_PICTURE_KILL_SUITE_REPORT.md"
    assert "exact brute-force oracle" not in text.lower(), "Must qualify Gate C harvested oracle as BF16-downcast"
    assert "exact fp32 oracle" not in text.lower(), "Must qualify Gate C harvested oracle as BF16-downcast"


def test_frozen_sha256sums_and_six_dynamometer_manifests() -> None:
    """Verify 26/26 frozen SHA256SUMS entries and 6/6 dynamometer manifests match disk."""
    rep = _load_json(_RESULTS / "whole_picture_kill_suite_report.json")

    total_frozen = 0
    for sum_file in (_RESULTS / "SHA256SUMS.txt", _RESULTS / "SHA256SUMS_v02.txt"):
        assert sum_file.is_file(), f"Missing frozen checksum file: {sum_file}"
        for ln in sum_file.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            expected_sha, rel_path = ln.split(None, 1)
            target = _ROOT / rel_path.strip()
            assert target.is_file(), f"Missing frozen file: {rel_path}"
            actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
            assert actual_sha == expected_sha, f"Frozen SHA-256 drift in {rel_path}"
            total_frozen += 1
    assert total_frozen == 26
    assert rep["integrity_audit"]["frozen_sha256_files_verified"] == 26

    disk_manifests: dict[str, str] = {}
    for mf_name in ("MANIFEST.sha256", "MANIFEST_PHASE1.sha256", "MANIFEST_PHASE2.sha256"):
        mf_path = _SUITES / mf_name
        assert mf_path.is_file(), f"Missing dynamometer manifest: {mf_path}"
        for ln in mf_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            expected_sha, fname = ln.split()
            actual_sha = hashlib.sha256((_SUITES / fname).read_bytes()).hexdigest()
            assert actual_sha == expected_sha, f"Manifest SHA-256 drift in {fname}"
            disk_manifests[fname] = actual_sha
    assert len(disk_manifests) == 6
    assert rep["integrity_audit"]["dynamometer_manifests_verified"] == 6
    assert rep["integrity_audit"]["verified_manifests"] == disk_manifests


def test_phase0_to_phase3_hygiene_no_local_home_or_token_leaks() -> None:
    """Ensure no local home paths or credentials leak into Phase 0-3 reports, scripts, or modules."""
    patterns = [
        ("local_linux_home", re.compile(r"/" + "home/" + r"(?!kvhawk\b|runner\b|ubuntu\b)[A-Za-z0-9._-]+/")),
        ("local_macos_home", re.compile(r"/" + "Users/" + r"[A-Za-z0-9._-]+/")),
        ("local_win_home", re.compile(r"[A-Za-z]:\\" + "Users\\" + r"[A-Za-z0-9._-]+\\")),
        ("aws_access_key", re.compile(r"\b" + "AKIA" + r"[0-9A-Z]{16}\b")),
        ("github_pat", re.compile(r"\b(?:" + "ghp_" + r"[A-Za-z0-9]{30,}|" + "github_pat_" + r"[A-Za-z0-9_]{20,})\b")),
        ("openai_key", re.compile(r"\b" + "sk-" + r"(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
        ("hf_token", re.compile(r"\b" + "hf_" + r"[A-Za-z0-9]{24,}\b")),
        ("pem_private_key", re.compile(r"-----BEGIN " + r"(?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
    ]

    targets: list[Path] = [
        _RESULTS / "phase0_dynamometer_results.json",
        _RESULTS / "phase1_multihop_4k_results.json",
        _RESULTS / "phase2_oracle_dw_results.json",
        _RESULTS / "whole_picture_kill_suite_report.json",
        _RESULTS / "WHOLE_PICTURE_KILL_SUITE_REPORT.md",
        _ROOT / "src" / "kvhawk" / "multihop_4k.py",
        _ROOT / "src" / "kvhawk" / "oracle_dw.py",
        _ROOT / "tests" / "test_dynamometer_harness_cpu.py",
        _ROOT / "tests" / "test_phase1_multihop_4k_cpu.py",
        _ROOT / "tests" / "test_phase2_oracle_dw_cpu.py",
        _ROOT / "tests" / "test_phase3_whole_picture_report_cpu.py",
    ]
    for p in sorted((_ROOT / "benchmarks" / "dynamometer").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            targets.append(p)

    findings: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), 1):
            for name, rx in patterns:
                if rx.search(line):
                    findings.append(f"{path.relative_to(_ROOT)}:{line_no}: {name}")
    assert not findings, f"Hygiene leak detected: {findings[:20]}"


def test_zero_pytorch_import_for_kill_suite_modules() -> None:
    """Verify importing Kill Suite v2 core modules never pulls torch, transformers, or triton."""
    code = (
        "import sys; "
        "from pathlib import Path; "
        "sys.path.insert(0, str(Path('src').resolve())); "
        "import kvhawk.multihop_4k, kvhawk.oracle_dw; "
        "leaked = [m for m in ('torch', 'transformers', 'triton') if m in sys.modules]; "
        "assert not leaked, f'GPU deps leaked: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-PyTorch check failed: {proc.stderr or proc.stdout}"
