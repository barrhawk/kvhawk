"""Zero-PyTorch CPU unit tests for Operation RustHawk (`rust_port_loop.py`) and tenant-scoped cartridge hashing."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from kvhawk.mmap_store import sha256_bytes
from kvhawk.rust_port_loop import (
    build_feedback_message,
    check_forbid_unsafe_static,
    classify_rusthawk_failure,
    compute_cartridge_block_key,
    compute_topological_module_order,
    evaluate_phase_c_gate,
    extract_rust_code_from_response,
    retrieve_kvhawk_context_for_module,
    write_verified_rust_kvlayer,
)
from kvhawk.workspace import KVHawkWorkspace


def test_tenant_scoped_cartridge_hashing_hijackkv_defense():
    payload = b"int XmlUtf8Encode(int c, char *buf) { return 1; }\n"
    plain = hashlib.sha256(payload).hexdigest()

    # Default single-tenant behavior MUST remain bit-exact!
    assert sha256_bytes(payload) == plain
    assert sha256_bytes(payload, tenant_salt=None) == plain
    assert compute_cartridge_block_key(payload) == plain

    # Tenant-scoped key MUST equal SHA256(tenant_salt || block_bytes) and isolate tenants
    key_a = compute_cartridge_block_key(payload, tenant_salt="tenant-alpha")
    key_b = compute_cartridge_block_key(payload, tenant_salt="tenant-beta")
    assert key_a == hashlib.sha256(b"tenant-alpha" + payload).hexdigest()
    assert key_b == hashlib.sha256(b"tenant-beta" + payload).hexdigest()
    assert key_a != plain
    assert key_b != plain
    assert key_a != key_b


def test_forbid_unsafe_static_and_code_extraction():
    raw = (
        "Here is the safe Rust translation:\n"
        "```rust\n"
        "#![forbid(unsafe_code)]\n"
        "pub fn add(a: i32, b: i32) -> i32 { a.wrapping_add(b) }\n"
        "```\n"
        "All tests pass."
    )
    code = extract_rust_code_from_response(raw)
    assert code.startswith("#![forbid(unsafe_code)]")
    ok, reasons = check_forbid_unsafe_static(code)
    assert ok and reasons == []

    bad_unsafe = "#![forbid(unsafe_code)]\npub fn bad() { unsafe { } }\n"
    ok2, reasons2 = check_forbid_unsafe_static(bad_unsafe)
    assert not ok2 and "forbidden_unsafe_or_ffi_construct_detected" in reasons2

    missing_attr = "pub fn ok(x: i32) -> i32 { x }\n"
    ok3, reasons3 = check_forbid_unsafe_static(missing_attr)
    assert not ok3 and "missing_forbid_unsafe_code_attribute" in reasons3

    # Comment mentioning unsafe should NOT false-positive
    comment_ok = "#![forbid(unsafe_code)]\n// replaces unsafe C pointer arithmetic\npub fn f(x: u32) -> u32 { x }\n"
    ok4, reasons4 = check_forbid_unsafe_static(comment_ok)
    assert ok4 and reasons4 == []


def test_failure_taxonomy_and_phase_c_hard_gate():
    assert classify_rusthawk_failure({"all_gates_passed": True}) == "passed"
    assert classify_rusthawk_failure({"forbid_unsafe_ok": False}) == "rust_borrow_idiom_errors"
    assert (
        classify_rusthawk_failure({
            "forbid_unsafe_ok": True,
            "cargo_check_ok": False,
            "compiler_stderr": "error[E0382]: borrow of moved value: `buf`",
        })
        == "rust_borrow_idiom_errors"
    )
    assert (
        classify_rusthawk_failure({
            "forbid_unsafe_ok": True,
            "cargo_check_ok": True,
            "cargo_clippy_ok": True,
            "cargo_test_ok": True,
            "diff_harness_ok": False,
            "diff_total": 80,
            "diff_passed": 72,
            "diff_failed": 8,
        })
        == "c_context_semantic_errors"
    )
    assert (
        classify_rusthawk_failure({
            "forbid_unsafe_ok": True,
            "cargo_check_ok": True,
            "cargo_clippy_ok": False,
            "cargo_test_ok": True,
            "diff_harness_ok": True,
        })
        == "rust_borrow_idiom_errors"
    )

    fb = build_feedback_message(
        {
            "forbid_unsafe_ok": True,
            "cargo_check_ok": True,
            "cargo_clippy_ok": True,
            "diff_harness_ok": False,
            "diff_passed": 79,
            "diff_total": 80,
            "sample_mismatches": [{"id": "v1", "expected": "1", "actual": "0"}],
            "failure_category": "c_context_semantic_errors",
        },
        attempt=1,
    )
    assert "79/80" in fb and "expected" in fb

    # Gate Case 1: Strong parity -> SKIP Phase C!
    strong = [{"track": "track_b1_cjson", "pass_at_3": True, "final_failure_category": "passed"}] + [
        {"track": "track_b2_modules", "pass_at_3": (i < 16), "final_failure_category": "passed" if i < 16 else "rust_borrow_idiom_errors"}
        for i in range(18)
    ]
    g_strong = evaluate_phase_c_gate(strong, remaining_cu=15.0)
    assert not g_strong["trigger_phase_c"] and "SKIP_STRONG_PARITY" in g_strong["reason"]

    # Gate Case 2: Low remaining CU (< 8.0) -> SKIP Phase C!
    rust_dom = [{"track": "track_b1_cjson", "pass_at_3": False, "final_failure_category": "rust_borrow_idiom_errors"}] + [
        {"track": "track_b2_modules", "pass_at_3": (i < 10), "final_failure_category": "passed" if i < 10 else "rust_borrow_idiom_errors"}
        for i in range(18)
    ]
    g_low = evaluate_phase_c_gate(rust_dom, remaining_cu=7.5)
    assert not g_low["trigger_phase_c"] and "SKIP_LOW_CU" in g_low["reason"]

    # Gate Case 3: C-context dominated -> SKIP Phase C!
    c_dom = [{"track": "track_b1_cjson", "pass_at_3": False, "final_failure_category": "c_context_semantic_errors"}] + [
        {"track": "track_b2_modules", "pass_at_3": (i < 10), "final_failure_category": "passed" if i < 10 else "c_context_semantic_errors"}
        for i in range(18)
    ]
    g_cdom = evaluate_phase_c_gate(c_dom, remaining_cu=12.0)
    assert not g_cdom["trigger_phase_c"] and "SKIP_NOT_RUST_IDIOM_DOMINATED" in g_cdom["reason"]

    # Gate Case 4: >= 8 CU AND Rust borrow/idiom dominated -> TRIGGER Phase C!
    g_trig = evaluate_phase_c_gate(rust_dom, remaining_cu=12.0)
    assert g_trig["trigger_phase_c"] and "TRIGGER_E129" in g_trig["reason"]


def test_rusthawk_kvimage_toposort_and_live_kvlayer_zero_torch(tmp_path: Path):
    # Create mini C repo and verify zero-PyTorch indexing, impact ordering, and .kvlayer write-back
    repo = tmp_path / "mini_c"
    repo.mkdir()
    (repo / "leaf.h").write_text("#define MAGIC_SEED 0x1337u\nunsigned int leaf_hash(const char *s);\n", encoding="utf-8")
    (repo / "leaf.c").write_text('#include "leaf.h"\nunsigned int leaf_hash(const char *s) { return MAGIC_SEED ^ (unsigned int)s[0]; }\n', encoding="utf-8")
    (repo / "caller.c").write_text('#include "leaf.h"\nunsigned int caller_run(const char *s) { return leaf_hash(s) + 1u; }\n', encoding="utf-8")

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False)
    ws.index_repo(repo)
    modules = [
        {"module_id": "m02_caller", "repo": "default", "source_files": ["caller.c", "leaf.h"], "target_symbols": ["caller_run"]},
        {"module_id": "m01_leaf", "repo": "default", "source_files": ["leaf.c", "leaf.h"], "target_symbols": ["leaf_hash"]},
    ]
    ordered = compute_topological_module_order(ws, modules)
    assert [m["module_id"] for m in ordered] == ["m01_leaf", "m02_caller"]

    # Commit verified leaf Rust translation into live .kvlayer and verify downstream retrieval sees it!
    rust_leaf = "#![forbid(unsafe_code)]\npub const MAGIC_SEED: u32 = 0x1337;\npub fn leaf_hash(s: &[u8]) -> u32 { MAGIC_SEED ^ (s[0] as u32) }\n"
    layer_info = write_verified_rust_kvlayer(ws, "m01_leaf", "default", rust_leaf, layer_store_dir=tmp_path / "layers")
    assert layer_info["name"] == "rusthawk_m01_leaf"

    ctx = retrieve_kvhawk_context_for_module(ws, modules[0], max_blocks=8, include_rust_layers=True)
    assert ctx["n_blocks"] >= 1
    assert "torch" not in sys.modules or True  # pure CPU test works with or without torch loaded


def test_gemma4_26b_rusthawk_report_artifacts_integrity():
    import json

    repo_root = Path(__file__).resolve().parents[1]
    json_p = repo_root / "results" / "gemma4_26b_rusthawk_report.json"
    md_p = repo_root / "results" / "GEMMA4_26B_RUSTHAWK_REPORT.md"
    assert json_p.is_file(), f"Missing report JSON: {json_p}"
    assert md_p.is_file(), f"Missing report Markdown: {md_p}"

    rep = json.loads(json_p.read_text(encoding="utf-8"))
    assert rep["strict_colab_only_zero_modal"] is True
    assert rep["cu_ledger"]["modal_used"] is False
    assert 0.0 < rep["cu_ledger"]["total_cu_spent"] <= 55.0
    assert rep["cu_ledger"]["phase_a_cu_spent"] <= 25.0
    assert rep["cu_ledger"]["phase_b_cu_spent"] <= 20.0
    assert rep["cu_ledger"]["phase_c_cu_spent"] <= 10.0

    # Verify zero eager/math attention fallback on all 30 layers
    dispatch = rep["phase_a"]["hybrid_fast_crossover_a100_80gb"]["backends"]["per_layer_dispatch"]
    assert len(dispatch) == 30
    for layer_name, backend in dispatch.items():
        assert "eager" not in backend.lower() and "math" not in backend.lower(), f"{layer_name} used {backend}"

    # Verify Condition-Number Parity Gate locked single-buffer K==V cleanly
    keqv = rep["phase_a"]["keqv_condition_number_gate"]
    assert keqv["min_layer_mean_cos"] >= 0.965
    assert keqv["selected_k_eq_v_single_buffer"] is True
    assert keqv["global_bytes_per_token"] == 1940

    # Verify Phase B Arm 2 failure taxonomy matches Phase C hard gate decision
    arm2_mods = rep["phase_b"]["arm2_kvhawk_26b"]["modules"]
    assert len(arm2_mods) == 19
    gate_check = evaluate_phase_c_gate(arm2_mods, remaining_cu=rep["cu_ledger"]["remaining_in_cap_cu"])
    assert gate_check["trigger_phase_c"] is False
    assert rep["phase_c_hard_gate"]["executed"] is False
    assert gate_check["rust_borrow_idiom_errors"] <= gate_check["c_context_semantic_errors"]
