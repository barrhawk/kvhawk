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

    # Master Scorecard cross-checks against Phase 0, 1, 2
    ms = rep["master_scorecard"]
    ga = ms["gate_a_1b_routing_head_to_head"]
    assert ga["incumbent_rrf_bgem3"]["top5_recall_at_5"] == p0["gate_a_1b_head_to_head"]["incumbent_rrf_bgem3"]["top5_recall_at_5"]
    assert ga["kvhawk_stage1_reference"]["top5_recall_at_5"] == p0["gate_a_1b_head_to_head"]["kvhawk_stage1_reference"]["top5_recall_at_5"]

    gb = ms["gate_b_1b_e2e_qa_8q"]
    assert gb["incumbent_full_cold_l4"]["e2e_p50_ms"] == p0["gate_b_1b_e2e_head_to_head"]["incumbent_full_cold_l4"]["latency_e2e"]["p50_ms"]
    assert gb["kvhawk_oneshot_32k_swtail_l4"]["e2e_p50_ms"] == p0["gate_b_1b_e2e_head_to_head"]["kvhawk_3bit_triton_swtail_l4"]["med_e2e_total_ms"]
    assert gb["kvhawk_oneshot_32k_swtail_l4"]["speedup_vs_same_ctx_bf16_post_route_p50"] == 10.62

    mh = ms["phase1_multihop_code_32q_same_gpu_a10"]
    assert mh["oneshot_32k_swtail"]["strict_em"] == "3/32"
    assert mh["multihop_4k_active"]["strict_em"] == "32/32"
    assert mh["multihop_4k_active"]["e2e_p50_ms"] == p1["multihop_code_32q"]["multihop_4k_active"]["latency_e2e"]["p50_ms"]
    assert mh["kill_flags"] == []

    p2_sc = ms["phase2_oracle_dw_vs_pure_kv_120q_same_gpu_l4"]
    ac = p2_sc["axis_c_aggregate_120q"]
    p2_agg = p2["axis_c_hybrid_synergy"]["aggregate_120q"]
    assert ac["oneshot_32k_pure_kv"]["overall_em_rate"] == p2_agg["oneshot_32k_pure_kv"]["overall"]["em_rate"] == 0.6417
    assert ac["rank0_2_4k_pure_kv"]["overall_em_rate"] == p2_agg["rank0_2_4k_pure_kv"]["overall"]["em_rate"] == 0.65
    assert ac["phase1_multihop_4k_pure_kv"]["overall_em_rate"] == p2_agg["phase1_multihop_4k_pure_kv"]["overall"]["em_rate"] == 0.8
    assert ac["hybrid_dw_plus_4k_rank0_2"]["overall_em_rate"] == p2_agg["hybrid_dw_plus_4k_rank0_2"]["overall"]["em_rate"] == 0.6667
    assert ac["phase1_multihop_4k_pure_kv"]["axis_b_em_rate"] == 0.5208
    assert ac["hybrid_dw_plus_4k_rank0_2"]["axis_b_em_rate"] == 0.2917

    # Axis D & Go/No-Go machine verdicts
    assert set(p2_sc["axis_d_additive_unlearning"].keys()) == {"WS_64K_r16", "WS_64K_r32", "WS_128K_r16"}
    assert p2_sc["go_nogo_gate"]["verdict"] == "NO_GO_KILL_HYPERNETWORK_LOCK_TIER3_TIER1"
    assert p2_sc["go_nogo_gate"]["axis_d_verdict"] == "MUST_COMPILE_PER_WORKING_SET_NO_ADDITIVE_SPLIT"
    assert len(p2_sc["go_nogo_gate"]["kill_flags"]) == 6

    # Ship/Sequencing verdict
    verdict = rep["ship_sequencing_verdict"]
    assert verdict["recommended_track"] == "TRACK_A"
    assert verdict["track_a"]["recommended"] is True
    assert verdict["track_b"]["recommended"] is False
    assert len(rep["hardware_disclosures"]) >= 5


def test_phase3_markdown_report_completeness() -> None:
    """Verify WHOLE_PICTURE_KILL_SUITE_REPORT.md includes all required tables, CU numbers, and Track A/B verdict."""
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
        "32/32",
        "3/32",
        "96/120",
        "80/120",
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
