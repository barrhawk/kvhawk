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
    is_better_attempt,
    retrieve_kvhawk_context_for_module,
    summarize_rusthawk_arm,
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

    # Comment or string literal mentioning unsafe/extern should NOT false-positive
    comment_ok = (
        "#![forbid(unsafe_code)]\n"
        "// replaces unsafe C pointer arithmetic\n"
        'pub fn f(x: u32) -> &\'static str { let _ = x; "unsafe fn fake() { extern \\"C\\" {} }" }\n'
    )
    ok4, reasons4 = check_forbid_unsafe_static(comment_ok)
    assert ok4 and reasons4 == []

    # Any FFI ABI or Rust 2024 unsafe attribute MUST be rejected
    for bad_src in (
        '#![forbid(unsafe_code)]\nextern "C" { fn foo(); }\n',
        '#![forbid(unsafe_code)]\nextern "system" fn bar() {}\n',
        '#![forbid(unsafe_code)]\nextern "C-unwind" fn baz() {}\n',
        "#![forbid(unsafe_code)]\n#[unsafe(no_mangle)]\npub fn qux() {}\n",
    ):
        ok_b, r_b = check_forbid_unsafe_static(bad_src)
        assert not ok_b and "forbidden_unsafe_or_ffi_construct_detected" in r_b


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

    # Panic feedback (diff_total==0 when compiled) must prominently surface runtime crash
    fb_panic = build_feedback_message(
        {
            "forbid_unsafe_ok": True,
            "cargo_check_ok": True,
            "cargo_clippy_ok": True,
            "diff_harness_ok": False,
            "diff_passed": 0,
            "diff_total": 0,
            "diff_stderr": "thread 'main' panicked at translated_core/src/lib.rs:21:15:\nattempt to divide with overflow",
            "failure_category": "c_context_semantic_errors",
        },
        attempt=1,
    )
    assert "RUNTIME PANIC" in fb_panic and "attempt to divide with overflow" in fb_panic

    # Clippy-only failure on 100% passing diff must emit surgical clippy-only prompt
    fb_clippy = build_feedback_message(
        {
            "forbid_unsafe_ok": True,
            "cargo_check_ok": True,
            "cargo_clippy_ok": False,
            "diff_harness_ok": True,
            "diff_passed": 80,
            "diff_total": 80,
            "clippy_stderr": "error: usage of `contains_key` followed by `insert`",
            "failure_category": "rust_borrow_idiom_errors",
        },
        attempt=1,
    )
    assert "ALREADY PASSED 100%" in fb_clippy and "minimal surgical edits" in fb_clippy

    # Best-attempt ranking must preserve 80/80 clippy-fail over regressed 5/80 or compile-fail
    vr_80 = {"all_gates_passed": False, "diff_harness_ok": True, "forbid_unsafe_ok": True, "cargo_check_ok": True, "diff_passed": 80, "cargo_clippy_ok": False}
    vr_5 = {"all_gates_passed": False, "diff_harness_ok": False, "forbid_unsafe_ok": True, "cargo_check_ok": True, "diff_passed": 5, "cargo_clippy_ok": True}
    vr_pass = {"all_gates_passed": True, "diff_harness_ok": True, "forbid_unsafe_ok": True, "cargo_check_ok": True, "diff_passed": 80, "cargo_clippy_ok": True}
    assert not is_better_attempt(vr_5, vr_80)
    assert is_better_attempt(vr_pass, vr_80)

    # summarize_rusthawk_arm must NEVER drop failed/non-compiling modules from vector denominator
    agg = summarize_rusthawk_arm([
        {
            "track": "track_b1_cjson", "repo": "cJSON", "pass_at_1": False, "pass_at_3": False,
            "forbid_unsafe_compile_ok": False, "clippy_ok": False, "diff_passed": 0, "diff_total": 1206,
            "final_failure_category": "rust_borrow_idiom_errors", "e2e_s": 10.0, "paged_tokens": 4000, "peak_vram_gib": 48.0, "attempts": [],
        },
        {
            "track": "track_b2_modules", "repo": "lua", "pass_at_1": True, "pass_at_3": True,
            "forbid_unsafe_compile_ok": True, "clippy_ok": True, "diff_passed": 80, "diff_total": 80,
            "final_failure_category": "passed", "e2e_s": 5.0, "paged_tokens": 4200, "peak_vram_gib": 48.0, "attempts": [],
        },
    ])
    assert agg["overall"]["vectors_total"] == 1286
    assert agg["overall"]["vectors_passed"] == 80
    assert agg["overall"]["vector_pass_rate"] == round(80 / 1286, 4)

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
    # Create mini C repo (including noise Makefile and vendored deps/) and verify zero-PyTorch indexing,
    # macro extraction, noise filtering, impact ordering, and .kvlayer write-back
    repos_root = tmp_path / "repos"
    repo = repos_root / "default"
    (repo / "deps" / "hiredis").mkdir(parents=True)
    (repo / "Makefile").write_text("all:\n\tgcc leaf.c caller.c -o out\n", encoding="utf-8")
    (repo / "deps" / "hiredis" / "leaf.c").write_text("/* vendored duplicate leaf_hash */\n", encoding="utf-8")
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

    # Verify pinned_focus + macro_defs always pull MAGIC_SEED and exclude Makefile noise!
    ctx_leaf = retrieve_kvhawk_context_for_module(
        ws, modules[1], repos_root=repos_root, max_blocks=4, include_rust_layers=False, tenant_salt="tenant-1"
    )
    leaf_joined = "\n".join(b["text"] for b in ctx_leaf["blocks"])
    assert "#define MAGIC_SEED 0x1337u" in leaf_joined
    assert "unsigned int leaf_hash" in leaf_joined
    assert all(Path(b["rel_path"]).name.lower() != "makefile" for b in ctx_leaf["blocks"])

    # Commit verified leaf Rust translation into live .kvlayer and verify downstream retrieval sees it!
    rust_leaf = "#![forbid(unsafe_code)]\npub const MAGIC_SEED: u32 = 0x1337;\npub fn leaf_hash(s: &[u8]) -> u32 { MAGIC_SEED ^ (s[0] as u32) }\n"
    layer_info = write_verified_rust_kvlayer(ws, "m01_leaf", "default", rust_leaf, layer_store_dir=tmp_path / "layers")
    assert layer_info["name"] == "rusthawk_m01_leaf"

    ctx = retrieve_kvhawk_context_for_module(ws, modules[0], repos_root=repos_root, max_blocks=8, include_rust_layers=True)
    assert ctx["n_blocks"] >= 1
    assert "torch" not in sys.modules


def test_gemma4_26b_rusthawk_report_artifacts_integrity():
    import json
    import re

    repo_root = Path(__file__).resolve().parents[1]
    json_p = repo_root / "results" / "gemma4_26b_rusthawk_report.json"
    md_p = repo_root / "results" / "GEMMA4_26B_RUSTHAWK_REPORT.md"
    assert json_p.is_file(), f"Missing report JSON: {json_p}"
    assert md_p.is_file(), f"Missing report Markdown: {md_p}"

    rep = json.loads(json_p.read_text(encoding="utf-8"))
    md_text = md_p.read_text(encoding="utf-8")
    assert rep["strict_colab_only_zero_modal"] is True
    assert rep["cu_ledger"]["modal_used"] is False
    assert 0.0 < rep["cu_ledger"]["total_cu_spent"] <= 55.0
    assert rep["cu_ledger"]["phase_a_cu_spent"] <= 25.0
    assert rep["cu_ledger"]["phase_b_cu_spent"] <= 20.0
    assert rep["cu_ledger"]["phase_c_cu_spent"] <= 10.0

    # Verify zero eager/math attention fallback on all 30 layers for BOTH A100 and G4 Blackwell!
    for label, dispatch in (
        ("a100", rep["phase_a"]["hybrid_fast_crossover_a100_80gb"]["backends"]["per_layer_dispatch"]),
        ("g4", rep["phase_a"]["hybrid_fast_crossover_g4_blackwell"]["per_layer_dispatch"]),
    ):
        assert len(dispatch) == 30, f"{label} expected 30 layers, got {len(dispatch)}"
        for layer_name, backend in dispatch.items():
            assert "eager" not in backend.lower() and "math" not in backend.lower(), f"{label} {layer_name} used {backend}"

    # Verify Condition-Number Parity Gate locked single-buffer K==V cleanly
    keqv = rep["phase_a"]["keqv_condition_number_gate"]
    assert keqv["min_layer_mean_cos"] >= 0.965
    assert keqv["selected_k_eq_v_single_buffer"] is True
    assert keqv["global_bytes_per_token"] == 1940

    # Verify KVShareArena Markdown table matches JSON per category (zero table-drift!)
    zs_cats = rep["phase_a"]["zero_shot_base_26b"]["kvsharearena"]["by_category"]
    ps_cats = rep["phase_a"]["post_stitch_v1_eval"]["kvsharearena"]["by_category"]
    for cat_name in ("same_prefix_multiturn", "reordered_virtual_rope", "cross_session_doc_reuse", "position_shifted_composition"):
        zs_val = f"{zs_cats[cat_name]['kvhawk_exact']}/{zs_cats[cat_name]['n']}"
        ps_val = f"{ps_cats[cat_name]['kvhawk_exact']}/{ps_cats[cat_name]['n']}"
        rx = re.compile(rf"\|\s*`{cat_name}`.*\|\s*6/6\s*\|\s*{re.escape(zs_val)}\s*\|\s*{re.escape(ps_val)}\s*\|")
        assert rx.search(md_text), f"Markdown KVShareArena row mismatch for {cat_name}: expected ZS={zs_val}, PS={ps_val}"

    # Verify Phase B vector denominators cover all 2,652 frozen vectors (1,206 B1 + 1,446 B2) on BOTH arms!
    for arm_key in ("arm1_vanilla_flat", "arm2_kvhawk_26b"):
        s = rep["phase_b"][arm_key]["summary"]
        assert s["overall"]["vectors_total"] == 2652, f"{arm_key} overall vectors_total != 2652"
        assert s["track_b1_cjson"]["vectors_total"] == 1206
        assert s["track_b2_modules"]["vectors_total"] == 1446
        assert s["overall"]["vector_pass_rate"] == round(s["overall"]["vectors_passed"] / 2652, 4)

    # Verify Phase B Arm 2 failure taxonomy matches Phase C hard gate decision
    arm2_mods = rep["phase_b"]["arm2_kvhawk_26b"]["modules"]
    assert len(arm2_mods) == 19
    gate_check = evaluate_phase_c_gate(arm2_mods, remaining_cu=rep["cu_ledger"]["remaining_in_cap_cu"])
    assert gate_check["trigger_phase_c"] is False
    assert rep["phase_c_hard_gate"]["executed"] is False
    assert gate_check["rust_borrow_idiom_errors"] <= gate_check["c_context_semantic_errors"]
