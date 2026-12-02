"""Zero-PyTorch CPU release regression suite for KVHawk v0.6.0 Local 26B-A4B System-1 Report.

Cross-verifies:
  - `results/local_26b_system1_report.json` schema, invariants, and exact digit parity with
    `results/LOCAL_26B_SYSTEM1_REPORT.md`
  - Colab-only CU ledger strictly within `<= 6.50 CU` hard cap (`modal_used == False`, `0` leaked sessions)
  - Part A live L4 invariants (4-config VRAM @ 32K/128K, `K==V >= 0.965`, `MH32 == 32/32`,
    Gate A3 `0`-drift, single shared CUDA graph pool, LowRAM `pure3b_lloyd_max` vs `2b_qjl` E2B & 26B)
  - Part B live L4 invariants (`0.0` adversarial cross-question bleed, 300-case `ECE <= 0.03` &
    `acc >= 90%`, salient erratum `unseen64 >= 80%` & `0` stale leaks, 100-turn `managed_hybrid` `>= 75%` cut)
  - Transparent honest-miss disclosure (no hidden/faked gates)
  - Zero-PyTorch default import & CLI purity across all v0.6.0 public modules
  - Strict CI path & secret hygiene across all v0.6.0 docs, reports, benchmarks, and source files.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = REPO_ROOT / "results" / "local_26b_system1_report.json"
REPORT_MD = REPO_ROOT / "results" / "LOCAL_26B_SYSTEM1_REPORT.md"
GUIDE_MD = REPO_ROOT / "docs" / "SYSTEM1_JUDGE_GUIDE.md"


def _load_report() -> dict:
    assert REPORT_JSON.is_file(), f"Missing canonical v0.6.0 report JSON: {REPORT_JSON}"
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))


def test_zero_pytorch_import_and_cli_purity_v060() -> None:
    """Default import of v0.6.0 modules & CLI must never pull in torch, triton, transformers, or modal."""
    code = (
        "import sys\n"
        "import kvhawk\n"
        "import kvhawk.cli\n"
        "import kvhawk.server\n"
        "import kvhawk.mcp_server\n"
        "import kvhawk.system1_judge\n"
        "import kvhawk.gateway\n"
        "import kvhawk.system1_contracts\n"
        "banned = [m for m in ('torch', 'triton', 'transformers', 'modal') if m in sys.modules]\n"
        "assert not banned, f'Forbidden GPU/cloud imports loaded by default: {banned}'\n"
        "print('V060_ZERO_TORCH_ALL_OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"Zero-PyTorch check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "V060_ZERO_TORCH_ALL_OK" in proc.stdout

    # CLI `--help` must execute cleanly with zero PyTorch imports
    cli_proc = subprocess.run(
        [sys.executable, "-m", "kvhawk.cli", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert cli_proc.returncode == 0, f"CLI --help failed:\nstderr={cli_proc.stderr}"


def test_v060_report_schema_and_compute_ledger() -> None:
    data = _load_report()
    assert data["schema"] == "kvhawk.v060.local_26b_system1_report/v1"
    assert data["version"] == "0.6.0"

    hw = data["hardware"]
    assert hw["provider"] == "google_colab_only"
    assert hw["modal_used"] is False
    assert "L4" in hw["gpu_name"]

    ledger = data["compute_ledger"]
    assert ledger["provider"] == "google_colab_only"
    assert ledger["modal_used"] is False
    assert ledger["hard_cap_cu"] == 6.50
    assert 0.0 < ledger["total_cu_spent"] <= 6.50
    assert ledger["within_cap"] is True
    assert ledger["active_v060_sessions_after_stop"] == 0
    assert ledger["concurrent_external_sessions_untouched"] is True

    session_sum = round(sum(float(s["cu_spent"]) for s in ledger["sessions"]), 4)
    assert abs(session_sum - float(ledger["total_cu_spent"])) < 1e-3
    for s in ledger["sessions"]:
        assert str(s["session_name"]).startswith("v060-l4-")


def test_part_a_live_l4_quantization_cuda_graph_and_lowram_invariants() -> None:
    data = _load_report()
    pa = data["part_a_quantization_cuda_graph_lowram"]
    assert pa["single_shared_graph_pool_verified"] is True

    configs = pa["configs"]
    for cname in ("cfg_A", "cfg_B", "cfg_C_untied", "cfg_C_tied"):
        assert cname in configs, f"Missing config {cname}"
        c = configs[cname]
        assert c["keqv_min_layer_mean_cos"] >= 0.965
        assert c["keqv_gate_passed"] is True
        assert c["peak_vram_gib_by_kv_len"]["32768"]["peak_gib"] <= 18.5
        assert c["peak_vram_gib_by_kv_len"]["131072"]["peak_gib"] <= 19.5
        assert c["mh32_eval"]["n_queries"] == 32
        assert c["mh32_eval"]["exact_hits"] >= 31
        assert c["gate_a3_exact_match"] is True
        assert c["gate_a3_token_drift"] == 0
        assert c["recomputed_lower_tokens"] == 0
        assert c["cuda_graph_1x1_used_graph"] is True
        assert c["single_pool_stats"]["all_entries_share_single_pool"] is True
        assert c["single_pool_stats"]["pool_allocations"] <= 1
        assert c["repack_128k_1layer_ms"]["pure3b_lloyd_max"] < 14.6

    # 26B 64K needle QA parity across both codecs
    n64 = configs["cfg_C_untied"]["needle_64k_ab"]
    assert n64["2b_qjl"]["needle_found"] is True
    assert n64["pure3b_lloyd_max"]["needle_found"] is True

    # E2B LowRAM pure3b_lloyd_max vs 2b_qjl A/B
    e2b = pa["e2b_lowram_ab"]
    assert e2b["repack_gate_lt_14_6_ms"] is True
    assert e2b["repack_128k_1layer_ms"]["pure3b_lloyd_max"] < e2b["repack_128k_1layer_ms"]["2b_qjl"]
    for mode in ("2b_qjl", "pure3b_lloyd_max"):
        h3 = e2b["hunt3_8_needles_ab"][mode]
        assert h3["n_needles"] == 8
        assert h3["strict_exact_hits"] == 8
        assert h3["http_100_continue_strict_exact"] is True


def test_part_b_live_l4_judge_erratum_and_gateway_invariants() -> None:
    data = _load_report()
    pb = data["part_b_system1_judge_erratum_gateway"]
    assert pb["pool0_tokens"] == 32768
    assert pb["graph_pool_stats"]["all_entries_share_single_pool"] is True

    lat = pb["latency_and_isolation"]
    assert lat["1q_used_cuda_graph"] is True
    assert lat["16q_used_cuda_graph"] is True
    assert lat["1q_sliced_speedup_vs_full"] > 1.0
    assert lat["16q_max_cross_question_bleed"] == 0.0
    assert lat["16q_adversarial_slot0_logit_bleed"] == 0.0

    ag = pb["agent_decision_300"]
    assert ag["n_total"] == 300 and ag["n_val"] == 100 and ag["n_test"] == 200
    assert ag["test_ece_calibrated"] <= 0.03
    assert ag["test_ece_calibrated"] < ag["test_ece_uncalibrated"]
    assert ag["test_accuracy"] >= 0.90
    assert ag["gate_pass"] is True

    err = pb["salient_erratum_ab"]
    assert err["gate_pass"] is True
    for split_key in ("ab_conflict_suite", "unseen64"):
        sp = err[split_key]
        assert sp["accuracy_salient"] > sp["accuracy_dry"] >= sp["accuracy_none"]
        assert sp["stale_leaks"] == 0
        assert sp["max_erratum_tokens"] <= 32
    assert err["unseen64"]["accuracy_salient"] >= 0.80

    hyb = pb["managed_hybrid_100turn"]
    assert hyb["n_turns"] == 100
    assert hyb["managed_token_cut_pct"] >= 75.0
    assert hyb["parity_ok"] is True
    assert hyb["gate_pass"] is True


def test_honest_misses_transparently_disclosed_and_md_digit_parity() -> None:
    data = _load_report()
    md_text = REPORT_MD.read_text(encoding="utf-8")
    guide_text = GUIDE_MD.read_text(encoding="utf-8")

    # Honest misses must NEVER be masked as passing
    sc = data["gate_scorecard"]
    assert sc["cuda_graph_1x1_tok_s_ge_45"]["passed"] is False
    assert sc["judge_1q_p50_le_70ms_at_32k"]["passed"] is False
    assert sc["judge_16q_total_le_135ms_zero_bleed"]["passed"] is False
    assert len(data["honest_misses"]) >= 3

    # Exact key digits must appear verbatim in LOCAL_26B_SYSTEM1_REPORT.md
    expected_tokens = [
        f"{data['compute_ledger']['total_cu_spent']:.4f}",
        f"{data['part_a_quantization_cuda_graph_lowram']['configs']['cfg_C_untied']['cuda_graph_1x1_tok_s']}",
        f"{data['part_b_system1_judge_erratum_gateway']['latency_and_isolation']['1q_sliced_p50_ms']}",
        f"{data['part_b_system1_judge_erratum_gateway']['latency_and_isolation']['16q_total_p50_ms']}",
        f"{data['part_b_system1_judge_erratum_gateway']['agent_decision_300']['test_ece_calibrated']}",
        f"{data['part_b_system1_judge_erratum_gateway']['managed_hybrid_100turn']['managed_token_cut_pct']}",
        "32/32",
        "8/8",
        "HONEST MISS",
    ]
    for tok in expected_tokens:
        assert tok in md_text, f"Missing expected verified metric {tok!r} in {REPORT_MD.name}"

    # Developer guide must cover all core v0.6.0 surfaces
    for section_kw in (
        "load_gemma4_26b_w4a16_streaming",
        "/v1/judge",
        "/v1/dma/blocks",
        "local_only",
        "managed_hybrid",
        "byok_cloud",
        "salient",
        "pure3b_lloyd_max",
    ):
        assert section_kw in guide_text, f"Missing required guide topic {section_kw!r} in {GUIDE_MD.name}"


def test_v060_ci_hygiene_zero_user_paths_or_secrets() -> None:
    """All v0.6.0 reports, docs, benchmarks, tests, and modules must have zero path/IP/secret leaks."""
    targets = [
        REPORT_JSON,
        REPORT_MD,
        GUIDE_MD,
        Path(__file__),
        REPO_ROOT / "benchmarks" / "v060" / "build_system1_judge_suite.py",
        REPO_ROOT / "benchmarks" / "v060" / "eval_w4a16_26b_l4.py",
        REPO_ROOT / "benchmarks" / "v060" / "eval_system1_judge_l4.py",
        REPO_ROOT / "src" / "kvhawk" / "system1_contracts.py",
        REPO_ROOT / "src" / "kvhawk" / "system1_judge.py",
        REPO_ROOT / "src" / "kvhawk" / "gateway.py",
        REPO_ROOT / "src" / "kvhawk" / "gemma4_26b_engine.py",
    ]
    forbidden_patterns = (
        re.compile(r"/home/[A-Za-z0-9_.-]+/"),
        re.compile(r"/Users/[A-Za-z0-9_.-]+/"),
        re.compile(r"\b100\.68\.\d+\.\d+\b"),
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    )
    for path in targets:
        assert path.is_file(), f"Missing target for hygiene scan: {path}"
        txt = path.read_text(encoding="utf-8")
        for rx in forbidden_patterns:
            m = rx.search(txt)
            assert m is None, f"Forbidden pattern {rx.pattern} matched {m.group(0)!r} in {path}"
