"""Zero-PyTorch CPU verification suite for KVHawk v0.5.0 Block Speculation & Omarchy Ship-Back Report.

Cross-verifies:
  - JSON vs Markdown digit consistency (`results/block_spec_omarchy_report.json` vs `results/BLOCK_SPEC_OMARCHY_REPORT.md`)
  - Track A live CUDA invariants (`exact_token_match == True` on E2B Gate A3 & 26B-A4B Track B3,
    `recomputed_lower_tokens == 0`, `stale_tombstone_drafts == 0`)
  - Track B1/B2/B3/B4 deterministic kernel gates (`checkpatch_errors == 0`, `kbuild_rc == 0`,
    `unit_tests_passed == 5`, `auto_pr_opened == False`, `lkml_emailed == False`)
  - Colab-only CU hard cap (`total_cu_spent <= 5.00`, `ending_balance_cu >= 2370.10`, `modal_used == False`)
  - `docs/OMARCHY_QUICKSTART.md` explicit separation between `kvhawk-mcp` and native GPU `.kvimage` paging
  - Strict CI hygiene (ZERO `/home/<user>/`, `/Users/<user>/`, `100.68.*`, or token leaks).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = REPO_ROOT / "results" / "block_spec_omarchy_report.json"
REPORT_MD = REPO_ROOT / "results" / "BLOCK_SPEC_OMARCHY_REPORT.md"
QUICKSTART_MD = REPO_ROOT / "docs" / "OMARCHY_QUICKSTART.md"


def _load_report() -> dict:
    assert REPORT_JSON.is_file(), f"Missing canonical report JSON: {REPORT_JSON}"
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))


def test_zero_pytorch_import_for_v050_report_checks() -> None:
    """Validating v0.5.0 reports and importing CLI/MCP/block_speculation must never load PyTorch."""
    data = _load_report()
    assert data["schema"] == "kvhawk.v050.block_spec_omarchy_report/v1"
    assert data["version"] == "0.5.0"
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import kvhawk.cli, kvhawk.mcp_server, kvhawk.server, kvhawk.block_speculation\n"
        f"d = json.loads(Path({str(REPORT_JSON)!r}).read_text(encoding='utf-8'))\n"
        "assert d['version'] == '0.5.0'\n"
        "banned = [m for m in ('torch', 'triton', 'transformers', 'modal') if m in sys.modules]\n"
        "assert not banned, f'Forbidden modules imported: {banned}'\n"
        "print('V050_ZERO_PYTORCH_SUBPROCESS_OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "V050_ZERO_PYTORCH_SUBPROCESS_OK" in proc.stdout


def test_compute_ledger_strictly_colab_only_within_5cu_cap() -> None:
    data = _load_report()
    ledger = data["compute_ledger"]
    assert ledger["provider"] == "google_colab_only"
    assert ledger["modal_used"] is False
    assert ledger["total_cu_spent"] <= 5.00
    assert ledger["ending_balance_cu"] >= ledger["hard_floor_cu"]
    assert ledger["within_cap"] is True
    assert ledger["active_assignments_after_stop"] == 0
    assert ledger["usage_rate_after_stop_cu_per_hr"] == 0.0
    assert round(ledger["starting_balance_cu"] - ledger["ending_balance_cu"], 2) == round(
        ledger["total_cu_spent"], 2
    )


def test_track_a_live_cuda_invariants() -> None:
    data = _load_report()
    e2b = data["track_a_gate_a3_live_cuda"]["gemma4_e2b_it"]
    m26 = data["track_a_gate_a3_live_cuda"]["gemma4_26b_a4b_it"]

    # E2B full Gate A3 pass across all 3 prompts + K in {16, 64}
    assert e2b["gate_a3_pass"] is True
    assert e2b["exact_token_match"] is True
    assert e2b["k_sweep_exact_token_match"] is True
    assert e2b["recomputed_lower_tokens"] == 0
    assert e2b["stale_tombstone_drafts"] == 0
    assert len(e2b["prompts"]) == 3
    for p in e2b["prompts"]:
        assert p["exact_token_match"] is True
        assert p["recomputed_lower_tokens"] == 0
        assert p["stale_tombstone_drafts"] == 0
        assert p["speedup_vs_1by1"] >= 2.0
    assert any(p["kvlayer_tombstone_active"] for p in e2b["prompts"])
    assert e2b["median_draft_lookup_us_p50"] < 20.0

    # 26B-A4B O(1) rollback + zero tombstone leaks + Track B3 exact match
    assert m26["attention_k_eq_v"] is True
    assert m26["num_hidden_layers"] == 30
    assert m26["num_experts"] == 128
    assert m26["recomputed_lower_tokens"] == 0
    assert m26["stale_tombstone_drafts"] == 0
    assert m26["track_b3_exact_token_match"] is True
    assert m26["mean_speedup_vs_1by1"] >= 2.0


def test_track_b_cartridge_kernel_and_shipback_gates() -> None:
    data = _load_report()
    b1 = data["track_b1_toolchain_and_shortlist"]
    b2 = data["track_b2_omarchy_cartridge_and_mcp"]
    b3 = data["track_b3_synthesis_and_kernel_verification"]
    b4 = data["track_b4_shipback_manifest"]

    # B1
    assert b1["linux_upstream_tag"] == "v7.3.6"
    assert len(b1["shortlisted_targets"]) == 3
    assert b1["selected_target_id"] == "T1_BRCMFMAC_PCIE_D3_RESUME_WEDGE"

    # B2
    assert b2["n_blocks"] == 5778
    assert b2["image_verified"] is True
    assert len(b2["namespaces"]) == 5
    assert b2["sidecar_v1"]["under_1mib"] is True
    assert b2["sidecar_v1"]["total_bytes"] <= 1_048_576
    assert b2["mcp_session"]["sidecar_loaded"] is True
    assert b2["mcp_session"]["zero_pytorch_ok"] is True
    assert len(b2["cross_layer_queries"]) == 3
    assert all(q["cross_layer_verified"] for q in b2["cross_layer_queries"])

    # B3 deterministic kernel verification
    assert b3["telemetry"]["exact_token_match"] is True
    assert b3["telemetry"]["recomputed_lower_tokens"] == 0
    assert b3["telemetry"]["stale_tombstone_drafts"] == 0
    assert b3["git_apply_check_rc"] == 0
    assert b3["pkgbuild_diff_apply_check_rc"] == 0
    assert b3["checkpatch_rc"] == 0
    assert b3["checkpatch_errors"] == 0
    assert b3["checkpatch_warnings"] == 0
    assert b3["checkpatch_checks"] == 0
    assert b3["kbuild_rc"] == 0
    assert b3["kbuild_object_bytes"] > 0
    assert b3["unit_test_rc"] == 0
    assert b3["unit_tests_passed"] == 5
    assert b3["unit_tests_total"] == 5

    # B4 ship-back safety
    assert b4["auto_pr_opened"] is False
    assert b4["lkml_emailed"] is False
    assert b4["human_review_required"] is True
    for req in (
        "0681-wifi-brcmfmac-pcie-require-d3-ack-and-valid-intmask-on-resume.patch",
        "PR_DRAFT.md",
        "PKGBUILD.diff",
        "provenance_trace.json",
        "kbuild_pcie.log",
        "checkpatch.log",
        "unit_test.log",
        "test_brcmfmac_d3_resume_unit.c",
    ):
        assert req in b4["staged_artifacts"]


def test_json_vs_markdown_digits_exact_cross_verification() -> None:
    data = _load_report()
    md = REPORT_MD.read_text(encoding="utf-8")

    e2b = data["track_a_gate_a3_live_cuda"]["gemma4_e2b_it"]
    m26 = data["track_a_gate_a3_live_cuda"]["gemma4_26b_a4b_it"]
    b2 = data["track_b2_omarchy_cartridge_and_mcp"]
    b3 = data["track_b3_synthesis_and_kernel_verification"]
    ledger = data["compute_ledger"]

    must_appear = [
        f"{ledger['total_cu_spent']:.2f} CU",
        f"{ledger['starting_balance_cu']:.2f}",
        f"{ledger['ending_balance_cu']:.2f}",
        f"{e2b['mean_speedup_vs_1by1']}x",
        f"{e2b['mean_alpha_bar']}",
        f"{e2b['median_draft_lookup_us_p50']}",
        f"{e2b['logit_diff_probe']['max_abs_logit_diff']}",
        f"{m26['mean_speedup_vs_1by1']}x",
        f"{m26['logit_diff_probe_default_bf16']['max_abs_logit_diff']}",
        f"{m26['run3_harvested_gate_a3_26b_json']['logit_diff_probe']['max_abs_logit_diff']}",
        f"{m26['run3_harvested_gate_a3_26b_json']['margin_1e3_mean_speedup_vs_1by1']}x",
        f"{m26['run3_harvested_gate_a3_26b_json']['margin_5_0_router_0_04_mean_speedup_vs_1by1']}x",
        f"{b2['n_blocks']:,}",
        f"{b2['sidecar_v1']['total_bytes']:,}",
        f"{b2['content_sha256']}",
        f"{b3['patch_sha256']}",
        f"{b3['kbuild_object_sha256']}",
        f"{b3['kbuild_object_bytes']:,}",
        f"{b3['telemetry']['alpha_bar']}",
        f"{b3['telemetry']['draft_lookup_us_p50']}",
        f"{b3['unit_tests_passed']}/{b3['unit_tests_total']}",
    ]
    for token in must_appear:
        assert token in md, f"JSON metric {token!r} missing from {REPORT_MD.name}"


def test_omarchy_quickstart_architecture_separation_and_ci_hygiene() -> None:
    assert QUICKSTART_MD.is_file(), f"Missing quickstart doc: {QUICKSTART_MD}"
    qs = QUICKSTART_MD.read_text(encoding="utf-8")

    # Explicit distinction between kvhawk-mcp System-1 CPU oracle and native GPU .kvimage paging
    assert "kvhawk-mcp" in qs
    assert "System-1" in qs
    assert "Pre-RoPE" in qs
    assert "zero pytorch" in qs.lower()
    assert "omarchy-kernel.kvimage" in qs
    assert "KVHAWK_OMARCHY_WORK" in qs
    for ns in ("linux-patches", "omarchy", "omarchy-pkgs", "issues", "linux-upstream"):
        assert ns in qs

    # Zero hardcoded user home paths, Tailscale IPs, or token leaks across all 3 v0.5.0 docs/reports
    leak_re = re.compile(r"(/home/[A-Za-z0-9_.-]+/|/Users/[A-Za-z0-9_.-]+/|100\.68\.\d+\.\d+|hf_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,})")
    for p in (REPORT_JSON, REPORT_MD, QUICKSTART_MD):
        txt = p.read_text(encoding="utf-8")
        m = leak_re.search(txt)
        assert m is None, f"CI hygiene leak {m.group(0)!r} found in {p}"


def test_omarchy_quickstart_mcp_snippets_match_live_server_schema(tmp_path: Path) -> None:
    """Every JSON MCP tool snippet in docs/OMARCHY_QUICKSTART.md must conform to MCPServer TOOLS_SPEC."""
    from kvhawk.images import KVImageStore
    from kvhawk.mcp_server import MCPServer, TOOLS_SPEC
    from kvhawk.workspace import KVHawkWorkspace

    qs = QUICKSTART_MD.read_text(encoding="utf-8")
    tool_schemas = {t["name"]: t["inputSchema"] for t in TOOLS_SPEC}
    json_blocks = re.findall(r"```json\s*\n(.*?)```", qs, flags=re.DOTALL)
    assert json_blocks, "Expected JSON snippets in docs/OMARCHY_QUICKSTART.md"

    tool_calls = []
    for raw in json_blocks:
        obj = json.loads(raw)
        if "name" in obj and "arguments" in obj:
            tool_calls.append(obj)
    assert any(tc["name"] == "kvhawk_mount_image" for tc in tool_calls)
    assert any(tc["name"] == "kvhawk_search" for tc in tool_calls)

    mount_call = None
    for tc in tool_calls:
        tname = tc["name"]
        assert tname in tool_schemas, f"Unknown MCP tool {tname!r} in {QUICKSTART_MD}"
        schema = tool_schemas[tname]
        args = tc["arguments"]
        for req in schema.get("required", []):
            assert req in args, f"Quickstart snippet for {tname!r} missing required arg {req!r}: {args}"
        known_props = set(schema.get("properties", {}).keys())
        for k in args:
            assert k in known_props, f"Quickstart snippet for {tname!r} uses unknown arg {k!r} (valid: {sorted(known_props)})"
        if tname == "kvhawk_mount_image":
            mount_call = tc

    # Execute the quickstart mount call shape against a real MCPServer + .kvimage fixture
    assert mount_call is not None
    repo_dir = tmp_path / "mini_repo"
    repo_dir.mkdir()
    (repo_dir / "pcie.c").write_text("static int brcmf_pcie_pm_leave_D3(void *dev) { return 0; }\n", encoding="utf-8")
    store = KVImageStore(tmp_path / "store")
    store.build_image(repo_dir, "omarchy-qs:test", mode="lexical")
    img_dir = store.image_dir_for("omarchy-qs:test")

    live_args = dict(mount_call["arguments"])
    live_args["image"] = str(img_dir)
    ws = KVHawkWorkspace(repo_path=None, mode="lexical", persist=False)
    try:
        mcp = MCPServer(ws)
        resp = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "kvhawk_mount_image", "arguments": live_args},
            }
        )
        assert not resp["result"]["isError"], f"Quickstart kvhawk_mount_image failed: {resp}"
    finally:
        ws.close()
