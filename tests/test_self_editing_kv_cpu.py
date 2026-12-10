#!/usr/bin/env python3
"""Zero-PyTorch CPU tests for KVHawk v0.4.1 Self-Editing KV Context API, (α, β, γ) Gate, and Bandit Router."""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from kvhawk.bandit_router import KVLayerBanditRouter, verifier_reward_from_verdict
from kvhawk.kv_context_api import (
    KVBlock,
    KVContextSession,
    KVInvariantViolationError,
    TenantIsolationError,
    compute_block_hash,
    make_kv_block,
)
from kvhawk.mcp_server import AGENT_TOOLS_SPEC, KV_EDIT_TOOLS_SPEC, TOOLS_SPEC, MCPServer
from kvhawk.phase_contract_gate import (
    AlphaBlackboardPromoter,
    BetaMonotonicController,
    BetaScore,
    CandidateVerification,
    SharedKVLayerBlackboard,
    gamma_sanitize_rust,
)
from kvhawk.workspace import KVHawkWorkspace

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

SAFE_RUST_TEMPLATE = """#![forbid(unsafe_code)]

pub fn intern_string<'a>(input: &'a str) -> &'a str {
    // Comments mentioning unsafe or extern "C" must not trigger false positives.
    let _quote = '\\'';
    let _brace = b'{';
    let _note = "unsafe { extern \\"C\\" }";
    input
}
"""


# ----------------------------------------------------------------------
# 1. Zero-PyTorch / Zero-GPU / Zero-Cloud Import Isolation
# ----------------------------------------------------------------------


def test_zero_pytorch_and_zero_gpu_imports_subprocess():
    code = (
        "import sys, json\n"
        "import kvhawk\n"
        "import kvhawk.kv_context_api\n"
        "import kvhawk.phase_contract_gate\n"
        "import kvhawk.bandit_router\n"
        "import kvhawk.mcp_server\n"
        "forbidden = ['torch', 'triton', 'transformers', 'modal', 'colab']\n"
        "leaked = [m for m in forbidden if m in sys.modules]\n"
        "print(json.dumps({'leaked': leaked}))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["leaked"] == [], f"Forbidden modules leaked on import: {payload['leaked']}"


# ----------------------------------------------------------------------
# 2. KVContextSession Prefix/Suffix Preservation + Tenant Salt Isolation
# ----------------------------------------------------------------------


def test_kv_context_prefix_suffix_invariants_and_o1_verbs():
    session = KVContextSession(
        session_id="sess-invariants",
        active_tail_tokens=["<|user|>", "translate", "lstring.c", "to", "safe", "rust"],
    )

    # Register base .kvimage (pinned prefix)
    reg = session.register_kvimage(
        "lua54_base",
        [
            {"block_id": "base_lstring_h", "text": "#define MAXSHORTLEN 40\nstruct TString { int hash; };"},
            {"block_id": "base_ltable_h", "text": "struct Table { unsigned int alimit; };"},
            {"block_id": "base_lobject_h", "text": "typedef union Value { int i; double n; } Value;"},
        ],
        pin_blocks=True,
    )
    assert reg["ok"] and reg["recomputed_tokens"] == 0

    initial_pinned = {p["block_id"]: p["content_hash"] for p in session.list_pinned_blocks()}
    initial_prefix_epoch = session.verify_invariants().prefix_epoch
    initial_tail = session.get_active_tail()
    initial_tail_digest = session.verify_invariants().tail_digest
    initial_tail_epoch = session.verify_invariants().tail_epoch

    # Mount layer 1
    m1 = session.mount_kvlayer(
        "attempt_1",
        [
            {"block_id": "att1_code", "text": "fn hash_str() -> u32 { 42 }"},
            {"block_id": "att1_notes", "text": "short string cache note"},
        ],
        checkpoint_id="ckpt_att1",
    )
    assert m1["ok"] and m1["recomputed_tokens"] == 0
    assert m1["prefix_preserved"] and m1["suffix_preserved"]
    assert m1["checkpoint_id"] == "ckpt_att1"

    # Pin a block from layer 1 explicitly
    pin_res = session.pin_block("att1_notes", reason="keep_macro_note")
    assert pin_res["ok"] and pin_res["recomputed_tokens"] == 0
    assert pin_res["source_kind"] == "kvlayer"
    assert not pin_res["already_pinned"]
    # Idempotent re-pin
    pin_again = session.pin_block("att1_notes")
    assert pin_again["already_pinned"] is True and pin_again["recomputed_tokens"] == 0

    # Snapshot pinned state after explicit pin
    pinned_after_explicit = {p["block_id"]: p["content_hash"] for p in session.list_pinned_blocks()}
    assert set(initial_pinned.keys()).issubset(pinned_after_explicit.keys())
    for bid, h in initial_pinned.items():
        assert pinned_after_explicit[bid] == h

    # Page from .kvimage into an overlay .kvlayer
    pg = session.page_from_kvimage("lua54_base", "MAXSHORTLEN TString", top_k=2, mount_as_layer="paged_lstring")
    assert pg["ok"] and pg["recomputed_tokens"] == 0
    assert pg["prefix_preserved"] and pg["suffix_preserved"]
    assert pg["hits"][0]["block_id"] == "base_lstring_h"
    assert "paged_lstring" in [l["layer_id"] for l in session.list_mounted_layers()]

    # Mount layer 2
    m2 = session.mount_kvlayer(
        "attempt_2",
        [{"block_id": "att2_code", "text": "fn hash_str() -> u32 { 999 }"}],
    )
    assert m2["ok"] and m2["recomputed_tokens"] == 0

    # Drop layer 1: unpinned block dropped, explicitly pinned block preserved!
    dr = session.drop_kvlayer("attempt_1")
    assert dr["ok"] and dr["recomputed_tokens"] == 0
    assert "att1_code" in dr["dropped_block_ids"]
    assert "att1_notes" in dr["preserved_pinned_block_ids"]
    assert "att1_notes" in session.active_block_ids()
    assert "att1_code" not in session.active_block_ids()

    # Rollback to ckpt_att1 in O(1): attempt_2 and paged_lstring gone, attempt_1 restored!
    rb = session.rollback_kvlayer("ckpt_att1")
    assert rb["ok"] and rb["recomputed_tokens"] == 0
    assert rb["prefix_preserved"] and rb["suffix_preserved"]
    assert rb["restored_layers"] == ["attempt_1"]
    assert "attempt_2" not in [l["layer_id"] for l in session.list_mounted_layers()]
    assert "att1_code" in session.active_block_ids()

    # Verify prefix (all pinned base blocks) and suffix (active tail) remained 100% untouched
    final_inv = session.verify_invariants()
    assert final_inv.ok
    assert final_inv.recomputed_tokens == 0
    assert final_inv.prefix_epoch >= initial_prefix_epoch
    assert session.get_active_tail() == initial_tail
    assert final_inv.tail_digest == initial_tail_digest
    assert final_inv.tail_epoch == initial_tail_epoch
    final_pinned = {p["block_id"]: p["content_hash"] for p in session.list_pinned_blocks()}
    for bid, h in initial_pinned.items():
        assert final_pinned[bid] == h

    # Error edge cases
    with pytest.raises(KeyError):
        session.drop_kvlayer("does_not_exist")
    with pytest.raises(KeyError):
        session.rollback_kvlayer("ckpt_unknown")
    with pytest.raises(KeyError):
        session.pin_block("unknown_block_xyz")
    with pytest.raises(KeyError):
        session.page_from_kvimage("unknown_image", "query")
    with pytest.raises(ValueError):
        session.mount_kvlayer("", [])


def test_tenant_salt_hijackkv_isolation_and_backward_compat():
    raw = b"struct Table { unsigned int alimit; };"
    unsalted = compute_block_hash(raw, tenant_salt=None)
    assert unsalted == hashlib.sha256(raw).hexdigest()

    salt_a = compute_block_hash(raw, tenant_salt="tenant-alpha")
    salt_b = compute_block_hash(raw, tenant_salt="tenant-beta")
    assert salt_a == hashlib.sha256(b"tenant-alpha" + raw).hexdigest()
    assert salt_b == hashlib.sha256(b"tenant-beta" + raw).hexdigest()
    assert len({unsalted, salt_a, salt_b}) == 3

    sess = KVContextSession()
    sess.register_kvimage(
        "secret_repo",
        [{"block_id": "b1", "text": "secret_symbol_alpha = 0xdeadbeef"}],
        tenant_salt="tenant-alpha",
    )

    # Matching tenant succeeds
    ok_res = sess.page_from_kvimage("secret_repo", "secret_symbol_alpha", top_k=1, tenant_salt="tenant-alpha")
    assert ok_res["ok"] and ok_res["hits"][0]["block_id"] == "b1"
    assert ok_res["recomputed_tokens"] == 0

    # Cross-tenant or unsalted read MUST fail with TenantIsolationError
    with pytest.raises(TenantIsolationError):
        sess.page_from_kvimage("secret_repo", "secret_symbol_alpha", top_k=1, tenant_salt="tenant-beta")
    with pytest.raises(TenantIsolationError):
        sess.page_from_kvimage("secret_repo", "secret_symbol_alpha", top_k=1, tenant_salt=None)

    # Identical content mounted under different tenants yields distinct salted hashes
    m_a = sess.mount_kvlayer("lyr_a", [{"block_id": "x", "text": "same"}], tenant_salt="tenant-alpha")
    m_b = sess.mount_kvlayer("lyr_b", [{"block_id": "x", "text": "same"}], tenant_salt="tenant-beta")
    m_0 = sess.mount_kvlayer("lyr_0", [{"block_id": "x", "text": "same"}], tenant_salt=None)
    assert len({m_a["block_hashes"]["x"], m_b["block_hashes"]["x"], m_0["block_hashes"]["x"]}) == 3


# ----------------------------------------------------------------------
# 3. γ Pre-Write Sanitizer Tests
# ----------------------------------------------------------------------


def test_gamma_sanitizer_rejects_violations_and_accepts_safe_rust():
    # Valid safe Rust (including comments, strings, lifetimes, escaped chars, raw strings)
    ok_v = gamma_sanitize_rust(SAFE_RUST_TEMPLATE)
    assert ok_v.ok, f"Unexpected violations: {ok_v.violations}"
    assert ok_v.violations == ()
    assert "#![forbid(unsafe_code)]" in ok_v.sanitized_code

    # Valid Rust wrapped in balanced markdown code fences
    fenced = f"Here is the clean Rust module:\n```rust\n{SAFE_RUST_TEMPLATE}\n```\n"
    fenced_v = gamma_sanitize_rust(fenced)
    assert fenced_v.ok and fenced_v.sanitized_code.startswith("#![forbid(unsafe_code)]")

    # Reject unsafe block / fn / impl / trait / extern
    for label, snippet, expected_v in [
        ("unsafe block", "#![forbid(unsafe_code)]\nfn f() { unsafe { let _ = 1; } }", "unsafe_block"),
        ("unsafe fn", "#![forbid(unsafe_code)]\nunsafe fn f() {}", "unsafe_fn"),
        ("unsafe impl", "#![forbid(unsafe_code)]\nstruct S;\nunsafe impl Send for S {}", "unsafe_impl"),
        ("unsafe trait", "#![forbid(unsafe_code)]\nunsafe trait T {}", "unsafe_trait"),
        ("unsafe extern", '#![forbid(unsafe_code)]\nunsafe extern "C" { fn c_fn(); }', "unsafe_extern"),
        ("extern C", '#![forbid(unsafe_code)]\nextern "C" fn bridge() {}', "extern_c_ffi"),
        ("bare extern block", "#![forbid(unsafe_code)]\nextern { fn raw_c(); }", "extern_c_ffi"),
        ("missing forbid", "pub fn safe_ish() -> i32 { 1 }", "missing_forbid_unsafe_code"),
        ("allow unsafe override", "#![forbid(unsafe_code)]\n#[allow(unsafe_code)]\nfn f() {}", "allow_unsafe_code_override"),
        ("unclosed fence", "```rust\n#![forbid(unsafe_code)]\nfn f() {}", "unclosed_code_fence"),
        ("unbalanced braces", "#![forbid(unsafe_code)]\nfn f() { if true { }", "unbalanced_braces"),
        ("unclosed string", '#![forbid(unsafe_code)]\nfn f() { let _ = "oops; }', "unclosed_literal_or_comment"),
    ]:
        verdict = gamma_sanitize_rust(snippet)
        assert not verdict.ok, f"Expected γ rejection for {label}"
        assert expected_v in verdict.violations, f"Expected {expected_v} for {label}, got {verdict.violations}"
        assert verdict.sanitized_code == ""

    # Reject immutable harness edit attempts (both target_path and embedded patch headers)
    v_path = gamma_sanitize_rust(SAFE_RUST_TEMPLATE, target_path="Cargo.toml")
    assert not v_path.ok and "immutable_harness_edit" in v_path.violations

    v_diff_harness = gamma_sanitize_rust(SAFE_RUST_TEMPLATE, target_path="tests/diff_harness.rs")
    assert not v_diff_harness.ok and "immutable_harness_edit" in v_diff_harness.violations

    v_golden = gamma_sanitize_rust(SAFE_RUST_TEMPLATE, target_path="tests/golden/lua_03.json")
    assert not v_golden.ok and "immutable_harness_edit" in v_golden.violations

    v_embedded = gamma_sanitize_rust(f"+++ b/Cargo.toml\n{SAFE_RUST_TEMPLATE}")
    assert not v_embedded.ok and "immutable_harness_edit" in v_embedded.violations

    # Adversarial edge cases: commented-out forbid, comment-split unsafe/extern, brace underflow
    v_commented_forbid = gamma_sanitize_rust("// #![forbid(unsafe_code)]\npub fn f() -> i32 { 1 }")
    assert not v_commented_forbid.ok and "missing_forbid_unsafe_code" in v_commented_forbid.violations

    v_sneaky_unsafe = gamma_sanitize_rust("#![forbid(unsafe_code)]\nfn f() { unsafe /* comment */ { } }")
    assert not v_sneaky_unsafe.ok and "unsafe_block" in v_sneaky_unsafe.violations

    v_sneaky_extern = gamma_sanitize_rust('#![forbid(unsafe_code)]\nextern /* c */ "C" fn f() {}')
    assert not v_sneaky_extern.ok and "extern_c_ffi" in v_sneaky_extern.violations

    v_underflow = gamma_sanitize_rust("#![forbid(unsafe_code)]\nfn f() { } } {")
    assert not v_underflow.ok and "unbalanced_braces" in v_underflow.violations

    v_raw_str = gamma_sanitize_rust('#![forbid(unsafe_code)]\npub fn f() -> &\'static str { r#"unsafe { extern "C" }"# }')
    assert v_raw_str.ok, f"Raw string should not false-positive: {v_raw_str.violations}"


def test_gamma_rejection_never_touches_kvlayer():
    sess = KVContextSession(active_tail_tokens=["generate", "rust"])
    sess.register_kvimage("base", [{"block_id": "p0", "text": "base contract"}], pin_blocks=True)
    ctrl = BetaMonotonicController(sess, module_id="lua_01_guard")

    before_stats = sess.stats()
    bad_cand = CandidateVerification(
        attempt_id="att_bad",
        code='#![forbid(unsafe_code)]\nextern "C" fn nope() { unsafe { } }',
        forbid_unsafe_ok=False,
        cargo_check_ok=False,
        diff_passed=0,
        diff_total=80,
        clippy_ok=False,
    )
    dec = ctrl.evaluate_attempt(bad_cand)
    assert not dec.accepted and not dec.gamma_verdict.ok
    assert dec.repair_mode == "gamma_violations"
    assert "extern_c_ffi" in dec.gamma_verdict.violations
    assert "unsafe_block" in dec.gamma_verdict.violations

    # Strictly zero writes touched .kvlayer
    after_stats = sess.stats()
    assert after_stats["layer_epoch"] == before_stats["layer_epoch"]
    assert after_stats["edit_ops_count"] == before_stats["edit_ops_count"]
    assert after_stats["n_mounted_layers"] == 0
    assert after_stats["recomputed_tokens"] == 0


# ----------------------------------------------------------------------
# 4. β Monotonic Controller — Exact Phase B Trajectory Replays
# ----------------------------------------------------------------------


def test_beta_lexicographic_scoring_priority_and_dense_reward():
    s_80_noclip = BetaScore(True, True, 80, 80, False)
    s_5_noclip = BetaScore(True, True, 5, 80, False)
    s_79_clip = BetaScore(True, True, 79, 80, True)
    s_60_clip = BetaScore(True, True, 60, 80, True)
    s_80_clip = BetaScore(True, True, 80, 80, True)
    s_nocheck = BetaScore(True, False, 0, 80, False)
    s_unsafe = BetaScore(False, True, 80, 80, True)

    assert s_80_noclip.as_tuple() == (1, 1, 80, 0)
    assert s_5_noclip.as_tuple() == (1, 1, 5, 0)
    assert s_79_clip.as_tuple() == (1, 1, 79, 1)
    assert s_60_clip.as_tuple() == (1, 1, 60, 1)

    assert s_80_clip.comparison_key() > s_80_noclip.comparison_key()
    assert s_80_noclip.comparison_key() > s_79_clip.comparison_key()
    assert s_80_noclip.comparison_key() > s_5_noclip.comparison_key()
    assert s_79_clip.comparison_key() > s_60_clip.comparison_key()
    assert s_5_noclip.comparison_key() > s_nocheck.comparison_key()
    assert s_nocheck.comparison_key() > s_unsafe.comparison_key()

    # Dense reward preserves strict monotonic ordering
    assert (
        s_unsafe.dense_reward()
        < s_nocheck.dense_reward()
        < s_5_noclip.dense_reward()
        < s_60_clip.dense_reward()
        < s_79_clip.dense_reward()
        < s_80_noclip.dense_reward()
        < s_80_clip.dense_reward()
        == 1.0
    )


def test_beta_replay_phase_b_lua_02_lstring_intern_and_lua_03_ltable_ops():
    # --- Trajectory 1: lua_02_lstring_intern (80/80 clippy=False -> 5/80 regression -> rollback -> 80/80 full green) ---
    sess_02 = KVContextSession(active_tail_tokens=["module", "lua_02_lstring_intern"])
    sess_02.register_kvimage("lua_c", [{"block_id": "lstring_c", "text": "TString *luaS_newlstr(...)"}], pin_blocks=True)
    ctrl_02 = BetaMonotonicController(sess_02, module_id="lua_02_lstring_intern")

    code_02_att1 = "#![forbid(unsafe_code)]\npub fn lua_s_intern(s: &[u8]) -> usize { s.len() as usize }\n"
    code_02_att2_regressed = "#![forbid(unsafe_code)]\npub fn lua_s_intern(_s: &[u8]) -> usize { 0 }\n"
    code_02_att3_green = "#![forbid(unsafe_code)]\npub fn lua_s_intern(s: &[u8]) -> usize { s.len() }\n"

    d1 = ctrl_02.evaluate_attempt(
        CandidateVerification(
            attempt_id="att1",
            code=code_02_att1,
            forbid_unsafe_ok=True,
            cargo_check_ok=True,
            diff_passed=80,
            diff_total=80,
            clippy_ok=False,
            clippy_diagnostics=("warning: casting to the same type is unnecessary (`usize` as `usize`)",),
        )
    )
    assert d1.accepted and d1.improved and not d1.rolled_back and not d1.full_green
    assert d1.score.as_tuple() == (1, 1, 80, 0)
    assert d1.repair_mode == "clippy_only"
    assert d1.recomputed_tokens == 0

    d2 = ctrl_02.evaluate_attempt(
        CandidateVerification(
            attempt_id="att2",
            code=code_02_att2_regressed,
            forbid_unsafe_ok=True,
            cargo_check_ok=True,
            diff_passed=5,
            diff_total=80,
            clippy_ok=False,
            failing_diff_vectors=({"id": "vec_bad_att2", "expected": "42", "actual": "0"},),
        )
    )
    assert not d2.accepted and d2.rolled_back
    assert d2.best_attempt_id == "att1"
    assert d2.best_score is not None and d2.best_score.as_tuple() == (1, 1, 80, 0)
    assert d2.recomputed_tokens == 0
    assert d2.rollback_result is not None and d2.rollback_result["checkpoint_id"] == d1.checkpoint_id
    # Active .kvlayer must contain att1 (NOT regressed att2!)
    assert sess_02.get_mounted_layer(ctrl_02.layer_id).blocks[0].text == code_02_att1.strip()
    # Targeted delta prompt must be clippy-only relative to att1 (NOT att2's discarded diff failure!)
    assert d2.repair_mode == "clippy_only"
    assert "casting to the same type is unnecessary" in d2.repair_delta_prompt
    assert "vec_bad_att2" not in d2.repair_delta_prompt

    d3 = ctrl_02.evaluate_attempt(
        CandidateVerification(
            attempt_id="att3",
            code=code_02_att3_green,
            forbid_unsafe_ok=True,
            cargo_check_ok=True,
            diff_passed=80,
            diff_total=80,
            clippy_ok=True,
        )
    )
    assert d3.accepted and d3.improved and d3.full_green and d3.repair_mode == "none"
    assert d3.score.as_tuple() == (1, 1, 80, 1)
    assert sess_02.verify_invariants().recomputed_tokens == 0

    # --- Trajectory 2: lua_03_ltable_ops (60/80 -> 79/80 -> 60/80 regression -> rollback to att2 + 1-vector delta) ---
    sess_03 = KVContextSession(active_tail_tokens=["module", "lua_03_ltable_ops"])
    sess_03.register_kvimage("lua_c", [{"block_id": "ltable_c", "text": "int luaH_getn(Table *t)"}], pin_blocks=True)
    ctrl_03 = BetaMonotonicController(sess_03, module_id="lua_03_ltable_ops")

    code_03_att1 = "#![forbid(unsafe_code)]\npub fn lua_h_getn(xs: &[i64]) -> usize { xs.len() }\n"
    code_03_att2 = "#![forbid(unsafe_code)]\npub fn lua_h_getn(xs: &[i64]) -> usize { xs.iter().take_while(|&&v| v != 0).count() }\n"
    code_03_att3_regressed = "#![forbid(unsafe_code)]\npub fn lua_h_getn(_xs: &[i64]) -> usize { 1 }\n"

    t1 = ctrl_03.evaluate_attempt(
        CandidateVerification(
            attempt_id="att1",
            code=code_03_att1,
            forbid_unsafe_ok=True,
            cargo_check_ok=True,
            diff_passed=60,
            diff_total=80,
            clippy_ok=True,
        )
    )
    assert t1.accepted and t1.score.as_tuple() == (1, 1, 60, 1)

    t2 = ctrl_03.evaluate_attempt(
        CandidateVerification(
            attempt_id="att2",
            code=code_03_att2,
            forbid_unsafe_ok=True,
            cargo_check_ok=True,
            diff_passed=79,
            diff_total=80,
            clippy_ok=True,
            failing_diff_vectors=(
                {"id": "vec_42_sparse_boundary", "input": "[1, 0, 2]", "expected": "3", "actual": "1"},
            ),
        )
    )
    assert t2.accepted and t2.improved and t2.score.as_tuple() == (1, 1, 79, 1)

    t3 = ctrl_03.evaluate_attempt(
        CandidateVerification(
            attempt_id="att3",
            code=code_03_att3_regressed,
            forbid_unsafe_ok=True,
            cargo_check_ok=True,
            diff_passed=60,
            diff_total=80,
            clippy_ok=True,
        )
    )
    assert not t3.accepted and t3.rolled_back
    assert t3.best_attempt_id == "att2"
    assert t3.best_score is not None and t3.best_score.as_tuple() == (1, 1, 79, 1)
    assert t3.recomputed_tokens == 0
    assert sess_03.get_mounted_layer(ctrl_03.layer_id).blocks[0].text == code_03_att2.strip()
    assert t3.repair_mode == "diff_vectors_only"
    assert "vec_42_sparse_boundary" in t3.repair_delta_prompt
    assert "Fix ONLY the 1 failing diff vector" in t3.repair_delta_prompt

    # --- Trajectory 3: Compile regression (chk=True -> chk=False) ---
    t4_compile_reg = ctrl_03.evaluate_attempt(
        CandidateVerification(
            attempt_id="att4_broken_compile",
            code="#![forbid(unsafe_code)]\npub fn lua_h_getn(xs: &[i64]) -> usize { xs }\n",
            forbid_unsafe_ok=True,
            cargo_check_ok=False,
            diff_passed=0,
            diff_total=80,
            clippy_ok=False,
            compiler_diagnostics=("error[E0308]: mismatched types: expected `usize`, found `&[i64]`",),
        )
    )
    assert not t4_compile_reg.accepted and t4_compile_reg.rolled_back
    assert t4_compile_reg.best_attempt_id == "att2"
    assert t4_compile_reg.recomputed_tokens == 0
    assert sess_03.get_mounted_layer(ctrl_03.layer_id).blocks[0].text == code_03_att2.strip()
    assert "E0308" in t4_compile_reg.repair_delta_prompt
    assert "vec_42_sparse_boundary" in t4_compile_reg.repair_delta_prompt
    assert sess_03.verify_invariants().ok


# ----------------------------------------------------------------------
# 5. α Blackboard Promotion & `rusthawk_exp.kvlayer` Persistence/Tamper Check
# ----------------------------------------------------------------------


def test_alpha_promotion_gating_persistence_tamper_and_tenant_isolation(tmp_path: Path):
    bb_dir = tmp_path / "rusthawk_exp.kvlayer"
    bb = SharedKVLayerBlackboard(storage_path=bb_dir, tenant_salt="tenant-rusthawk")
    promoter = AlphaBlackboardPromoter(bb)

    # Non-green candidates MUST NEVER pollute the blackboard
    non_green_cases = [
        ("clippy_failed", CandidateVerification("a1", SAFE_RUST_TEMPLATE, True, True, 80, 80, False)),
        ("diff_79_of_80", CandidateVerification("a2", SAFE_RUST_TEMPLATE, True, True, 79, 80, True)),
        ("compile_failed", CandidateVerification("a3", SAFE_RUST_TEMPLATE, True, False, 0, 80, False)),
        ("unsafe_failed", CandidateVerification("a4", "#![forbid(unsafe_code)]\nfn f(){unsafe{}}", False, True, 80, 80, True)),
    ]
    for label, cand in non_green_cases:
        res = promoter.promote(
            f"mod_{label}",
            cand,
            rust_idioms=["should not land"],
            c_contracts=["NO_POLLUTION"],
            domain="lua",
        )
        assert not res.promoted, f"Non-green candidate {label} must not promote"
        assert res.entry is None
        assert len(bb) == 0

    # Full-green candidate promotes cleanly and persists to disk
    green_cand = CandidateVerification(
        attempt_id="att3_green",
        code=SAFE_RUST_TEMPLATE,
        forbid_unsafe_ok=True,
        cargo_check_ok=True,
        diff_passed=80,
        diff_total=80,
        clippy_ok=True,
    )
    ok_prom = promoter.promote(
        "lua_02_lstring_intern",
        green_cand,
        rust_idioms=["Use HashMap<Vec<u8>, StringId> arena for short-string interning"],
        c_contracts=["MAXSHORTLEN == 40", "TString::shrlen <= 40 => interned"],
        domain="lua_string",
    )
    assert ok_prom.promoted and ok_prom.entry is not None
    assert len(bb) == 1
    assert (bb_dir / "blackboard.json").is_file()
    assert (bb_dir / "layer_manifest.json").is_file()

    # Reload from disk with SHA-256 verification and tenant-salt matching
    reloaded = SharedKVLayerBlackboard.load(bb_dir, verify=True, tenant_salt="tenant-rusthawk")
    assert len(reloaded) == 1
    hits = reloaded.query("MAXSHORTLEN interning", top_k=3)
    assert len(hits) == 1 and hits[0].module_id == "lua_02_lstring_intern"

    # Cross-tenant query returns empty (isolated by tenant_tag)
    assert reloaded.query("MAXSHORTLEN", tenant_salt="other-tenant") == []
    assert reloaded.query("MAXSHORTLEN", tenant_salt=None) == []

    # Export to Pre-RoPE KVBlocks and mount into a downstream KVContextSession
    downstream_sess = KVContextSession(tenant_salt="tenant-rusthawk")
    kv_blocks = reloaded.to_kv_blocks()
    assert len(kv_blocks) == 1
    m_res = downstream_sess.mount_kvlayer("rusthawk_exp.kvlayer", kv_blocks)
    assert m_res["ok"] and m_res["recomputed_tokens"] == 0

    # Tamper detection on disk fails SHA-256 verification
    bb_file = bb_dir / "blackboard.json"
    bb_file.write_text(bb_file.read_text(encoding="utf-8") + "\n ", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        SharedKVLayerBlackboard.load(bb_dir, verify=True)


# ----------------------------------------------------------------------
# 6. KVLayerBanditRouter — UCB1 & Discounted Thompson Regret, Save/Load, O(1) Unlearn
# ----------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["ucb1", "discounted_thompson"])
def test_bandit_router_stationary_regret_convergence(policy: str):
    router = KVLayerBanditRouter(policy=policy, seed=1337, ucb_c=1.0, discount_gamma=0.98)
    pages = ["exp_poor_a", "exp_mid_b", "exp_best_c", "exp_poor_d"]
    true_means = {"exp_poor_a": 0.15, "exp_mid_b": 0.45, "exp_best_c": 0.92, "exp_poor_d": 0.20}
    env_rng = random.Random(42)

    second_half_best = 0
    total_steps = 240
    for step in range(total_steps):
        chosen = router.select_page(pages, context_bucket="lua_table")
        # Simulate dense (β, α) verifier reward drawn around true page utility
        reward = 1.0 if env_rng.random() < true_means[chosen] else 0.05
        router.update(chosen, reward, context_bucket="lua_table")
        if step >= total_steps // 2 and chosen == "exp_best_c":
            second_half_best += 1

    best_rate = second_half_best / (total_steps // 2)
    assert best_rate >= 0.80, f"{policy} failed to converge: best_rate={best_rate:.3f}"


def test_bandit_router_non_stationary_adaptation_buckets_save_load_and_unlearn(tmp_path: Path):
    router = KVLayerBanditRouter(policy="discounted_thompson", seed=77, discount_gamma=0.92)
    pages = ["page_old_winner", "page_new_winner", "page_distractor"]
    env_rng = random.Random(99)

    # Phase 1: page_old_winner is best
    for _ in range(100):
        p = router.select_page(pages, context_bucket="c_macro")
        prob = 0.92 if p == "page_old_winner" else 0.12
        router.update(p, 1.0 if env_rng.random() < prob else 0.05, context_bucket="c_macro")

    # Phase 2: Regime flip! page_new_winner becomes best
    late_new_winner = 0
    for step in range(140):
        p = router.select_page(pages, context_bucket="c_macro")
        prob = 0.95 if p == "page_new_winner" else 0.10
        router.update(p, 1.0 if env_rng.random() < prob else 0.05, context_bucket="c_macro")
        if step >= 80 and p == "page_new_winner":
            late_new_winner += 1

    assert late_new_winner / 60.0 >= 0.75, f"Discounted TS failed non-stationary flip: {late_new_winner}/60"

    # Context bucket isolation: separate optimal arm in "borrow_fix"
    for _ in range(30):
        router.update("page_distractor", 0.98, context_bucket="borrow_fix")
        router.update("page_new_winner", 0.05, context_bucket="borrow_fix")
    top_borrow = router.select_top_k(2, pages, context_bucket="borrow_fix")
    assert top_borrow[0] == "page_distractor"

    # Exact JSON save/load preserving RNG state & deterministic continuation
    save_path = tmp_path / "bandit_router.json"
    router.save(save_path)
    loaded = KVLayerBanditRouter.load(save_path)
    seq_orig = [router.select_page(pages, context_bucket="c_macro") for _ in range(20)]
    seq_loaded = [loaded.select_page(pages, context_bucket="c_macro") for _ in range(20)]
    assert seq_orig == seq_loaded

    # O(1) reset_page and delete_page / unlearn_page
    assert loaded.reset_page("page_old_winner", context_bucket="c_macro") is True
    assert loaded.stats(context_bucket="c_macro")["arms"]["page_old_winner"]["pulls"] == 0
    assert loaded.unlearn_page("page_old_winner", context_bucket="c_macro") is True
    assert "page_old_winner" not in loaded.list_pages(context_bucket="c_macro")
    assert loaded.unlearn_page("page_old_winner", context_bucket="c_macro") is False

    # Global delete across remaining buckets
    assert loaded.delete_page("page_distractor") is True
    assert "page_distractor" not in loaded.list_pages(context_bucket="c_macro")
    assert "page_distractor" not in loaded.list_pages(context_bucket="borrow_fix")

    # Helper sanity check
    assert verifier_reward_from_verdict(
        forbid_unsafe_ok=True, cargo_check_ok=True, diff_passed=80, diff_total=80, clippy_ok=True, alpha_promoted=True
    ) == 1.0
    assert verifier_reward_from_verdict(
        forbid_unsafe_ok=False, cargo_check_ok=True, diff_passed=80, diff_total=80, clippy_ok=True
    ) == 0.0

    # Validation & deterministic seed repeatability edge cases
    with pytest.raises(ValueError):
        KVLayerBanditRouter(policy="invalid_policy")
    with pytest.raises(ValueError):
        KVLayerBanditRouter(discount_gamma=0.0)
    with pytest.raises(ValueError):
        KVLayerBanditRouter(discount_gamma=1.5)
    with pytest.raises(ValueError):
        loaded.select_page([])
    with pytest.raises(ValueError):
        KVLayerBanditRouter().select_page()
    with pytest.raises(ValueError):
        loaded.update("p", float("nan"))

    r1 = KVLayerBanditRouter(policy="discounted_thompson", seed=2026)
    r2 = KVLayerBanditRouter(policy="discounted_thompson", seed=2026)
    for _ in range(15):
        c1 = r1.select_page(["a", "b", "c"])
        c2 = r2.select_page(["a", "b", "c"])
        assert c1 == c2
        r1.update(c1, 0.8 if c1 == "b" else 0.1)
        r2.update(c2, 0.8 if c2 == "b" else 0.1)


# ----------------------------------------------------------------------
# 7. MCP Opt-In Surface Verification (Default 5-tool Agent Profile Unchanged)
# ----------------------------------------------------------------------


def test_mcp_default_5_tool_surface_unchanged_and_opt_in_kv_edit(tmp_path: Path):
    repo = tmp_path / "sample_repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "lstring.h").write_text("#define MAXSHORTLEN 40\nstruct TString { int hash; };\n", encoding="utf-8")

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    try:
        # Minimal 5-tool agent profile (chief_of_staff=False): EXACT 5 tools, zero KV-edit leakage
        assert len(AGENT_TOOLS_SPEC) == 5
        mcp_agent_min = MCPServer(ws, profile="agent", enable_chief_of_staff=False)
        listed_min = mcp_agent_min.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert [t["name"] for t in listed_min["result"]["tools"]] == [t["name"] for t in AGENT_TOOLS_SPEC]

        # Default agent profile (v2.7.0): 5 core + 9 Chief-of-Staff/A2A/read_many = 14 tools, zero KV-edit leakage
        mcp_agent_default = MCPServer(ws, profile="agent")
        listed_agent = mcp_agent_default.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        agent_names = [t["name"] for t in listed_agent["result"]["tools"]]
        assert len(agent_names) == 14
        assert agent_names[:5] == [t["name"] for t in AGENT_TOOLS_SPEC]

        # Default full profile: EXACT len(TOOLS_SPEC)
        mcp_full_default = MCPServer(ws, profile="full")
        listed_full = mcp_full_default.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert len(listed_full["result"]["tools"]) == len(TOOLS_SPEC)

        # Calling a KV edit verb when opt-in is False MUST fail with isError=True
        denied = mcp_agent_default.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_mount_kvlayer",
                    "arguments": {"layer_id": "l1", "blocks": [{"block_id": "b1", "text": "x"}]},
                },
            }
        )
        assert denied["result"]["isError"] is True

        # Opt-in enable_kv_edit=True on agent profile (with chief_of_staff=False) exposes 5 + 5 = 10 tools
        mcp_edit = MCPServer(ws, profile="agent", enable_kv_edit=True, enable_chief_of_staff=False)
        listed_edit = mcp_edit.handle_message({"jsonrpc": "2.0", "id": 4, "method": "tools/list"})
        edit_names = {t["name"] for t in listed_edit["result"]["tools"]}
        expected_kv_verbs = {t["name"] for t in KV_EDIT_TOOLS_SPEC}
        assert len(listed_edit["result"]["tools"]) == 5 + len(KV_EDIT_TOOLS_SPEC)
        assert expected_kv_verbs == {
            "kvhawk_mount_kvlayer",
            "kvhawk_pin_block",
            "kvhawk_drop_kvlayer",
            "kvhawk_rollback_kvlayer",
            "kvhawk_page_from_kvimage",
        }
        assert expected_kv_verbs <= edit_names

        # Exercise all 5 MCP KV edit verbs end-to-end
        r_m1 = mcp_edit.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_mount_kvlayer",
                    "arguments": {
                        "layer_id": "att1",
                        "blocks": [{"block_id": "att1_b", "text": "fn safe_v1() {}"}],
                        "checkpoint_id": "mcp_ckpt_1",
                    },
                },
            }
        )
        assert not r_m1["result"]["isError"]
        p_m1 = json.loads(r_m1["result"]["content"][0]["text"])
        assert p_m1["ok"] and p_m1["recomputed_tokens"] == 0

        r_pin = mcp_edit.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "kvhawk_pin_block", "arguments": {"block_id": "att1_b"}},
            }
        )
        assert not r_pin["result"]["isError"]
        assert json.loads(r_pin["result"]["content"][0]["text"])["recomputed_tokens"] == 0

        r_page = mcp_edit.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_page_from_kvimage",
                    "arguments": {"image_id": "default", "query": "MAXSHORTLEN", "top_k": 2},
                },
            }
        )
        assert not r_page["result"]["isError"]
        p_page = json.loads(r_page["result"]["content"][0]["text"])
        assert p_page["ok"] and p_page["recomputed_tokens"] == 0 and p_page["n_paged_blocks"] >= 1

        r_drop = mcp_edit.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "kvhawk_drop_kvlayer", "arguments": {"layer_id": p_page["mounted_layer_id"]}},
            }
        )
        assert not r_drop["result"]["isError"]
        assert json.loads(r_drop["result"]["content"][0]["text"])["recomputed_tokens"] == 0

        r_rb = mcp_edit.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "kvhawk_rollback_kvlayer", "arguments": {"checkpoint_id": "mcp_ckpt_1"}},
            }
        )
        assert not r_rb["result"]["isError"]
        p_rb = json.loads(r_rb["result"]["content"][0]["text"])
        assert p_rb["ok"] and p_rb["recomputed_tokens"] == 0 and p_rb["restored_layers"] == ["att1"]

        # Live CLI stdio subprocess verification: default --profile agent vs --enable-kv-edit
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        req_msgs = (
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            + "\n"
        )
        proc_def = subprocess.run(
            [sys.executable, "-m", "kvhawk.mcp_server", "--repo", str(repo), "--mode", "lexical", "--profile", "agent", "--no-chief-of-staff"],
            input=req_msgs,
            text=True,
            capture_output=True,
            env=env,
            timeout=20,
            check=True,
        )
        def_tools = json.loads(proc_def.stdout.strip().splitlines()[-1])["result"]["tools"]
        assert len(def_tools) == 5

        proc_opt = subprocess.run(
            [
                sys.executable,
                "-m",
                "kvhawk.mcp_server",
                "--repo",
                str(repo),
                "--mode",
                "lexical",
                "--profile",
                "agent",
                "--no-chief-of-staff",
                "--enable-kv-edit",
            ],
            input=req_msgs,
            text=True,
            capture_output=True,
            env=env,
            timeout=20,
            check=True,
        )
        opt_tools = json.loads(proc_opt.stdout.strip().splitlines()[-1])["result"]["tools"]
        assert len(opt_tools) == 10
    finally:
        ws.close()


# ----------------------------------------------------------------------
# 8. Adversarial Regression Tests (Tenant Isolation, Scoped Rollback, γ Bypasses, Monotonicity)
# ----------------------------------------------------------------------


def test_kv_context_tenant_isolation_on_pin_mount_drop_and_atomic_kvimage():
    sess = KVContextSession()
    sess.register_kvimage(
        "secret_img",
        [{"block_id": "sec_unpinned", "text": "secret payload"}],
        tenant_salt="tenant-secret",
        pin_blocks=False,
    )
    sess.register_kvimage(
        "secret_pinned_img",
        [{"block_id": "sec_pinned", "text": "pinned secret"}],
        tenant_salt="tenant-secret",
        pin_blocks=True,
    )

    # Unsalted or wrong-tenant pin_block MUST NOT steal or inspect salted tenant blocks
    with pytest.raises(TenantIsolationError):
        sess.pin_block("sec_unpinned", tenant_salt=None)
    with pytest.raises(TenantIsolationError):
        sess.pin_block("sec_unpinned", tenant_salt="tenant-other")
    with pytest.raises(TenantIsolationError):
        sess.pin_block("sec_pinned", tenant_salt=None)
    with pytest.raises(TenantIsolationError):
        sess.pin_block("sec_pinned", tenant_salt="tenant-other")

    # Matching tenant succeeds
    ok_pin = sess.pin_block("sec_unpinned", tenant_salt="tenant-secret")
    assert ok_pin["ok"] and ok_pin["recomputed_tokens"] == 0

    # Cross-tenant overwrite or drop of a mounted .kvlayer MUST fail
    sess.mount_kvlayer("tenant_layer", [{"block_id": "tb1", "text": "v1"}], tenant_salt="tenant-secret")
    with pytest.raises(TenantIsolationError):
        sess.mount_kvlayer("tenant_layer", [{"block_id": "tb1", "text": "hijack"}], tenant_salt="tenant-other")
    with pytest.raises(TenantIsolationError):
        sess.mount_kvlayer("tenant_layer", [{"block_id": "tb1", "text": "hijack"}], tenant_salt=None)
    with pytest.raises(TenantIsolationError):
        sess.drop_kvlayer("tenant_layer", tenant_salt="tenant-other")
    with pytest.raises(TenantIsolationError):
        sess.drop_kvlayer("tenant_layer", tenant_salt=None)
    assert sess.drop_kvlayer("tenant_layer", tenant_salt="tenant-secret")["ok"]

    # Atomic register_kvimage: colliding with an existing pinned block must NOT corrupt session state
    sess.register_kvimage("base_a", [{"block_id": "shared_id", "text": "immutable_v1"}], pin_blocks=True)
    orig_hash = next(p["content_hash"] for p in sess.list_pinned_blocks() if p["block_id"] == "shared_id")
    with pytest.raises(KVInvariantViolationError):
        sess.register_kvimage("base_b", [{"block_id": "shared_id", "text": "mutated_v2"}], pin_blocks=True)
    after_hash = next(p["content_hash"] for p in sess.list_pinned_blocks() if p["block_id"] == "shared_id")
    assert after_hash == orig_hash
    assert sess.verify_invariants().ok

    # Whitespace-only KVBlock.block_id rejected consistently
    with pytest.raises(ValueError):
        make_kv_block(KVBlock(block_id="   ", text="x"))


def test_beta_multi_module_shared_session_scoped_rollback_and_large_diff_monotonicity():
    sess = KVContextSession(active_tail_tokens=["multi", "module"])
    sess.register_kvimage("lua_base", [{"block_id": "hdr", "text": "struct TString;"}], pin_blocks=True)
    ctrl_a = BetaMonotonicController(sess, module_id="lua_02_lstring")
    ctrl_b = BetaMonotonicController(sess, module_id="lua_03_ltable")

    code_a1 = "#![forbid(unsafe_code)]\npub fn a() -> i32 { 1 }\n"
    code_a2_bad = "#![forbid(unsafe_code)]\npub fn a() -> i32 { 0 }\n"
    code_b1 = "#![forbid(unsafe_code)]\npub fn b() -> i32 { 2 }\n"

    d_a1 = ctrl_a.evaluate_attempt(CandidateVerification("att1", code_a1, True, True, 80, 80, False))
    d_b1 = ctrl_b.evaluate_attempt(CandidateVerification("att1", code_b1, True, True, 80, 80, True))
    assert d_a1.accepted and d_b1.accepted and d_b1.full_green

    n_ckpts_before = len(sess._checkpoints)
    d_a2 = ctrl_a.evaluate_attempt(CandidateVerification("att2", code_a2_bad, True, True, 5, 80, False))
    assert d_a2.rolled_back and d_a2.recomputed_tokens == 0
    assert d_a2.rollback_result is not None and d_a2.rollback_result["scoped_layer_id"] == ctrl_a.layer_id

    # Sibling module's mounted layer MUST remain untouched and no regressed checkpoint leaked
    mounted_ids = [l["layer_id"] for l in sess.list_mounted_layers()]
    assert ctrl_a.layer_id in mounted_ids
    assert ctrl_b.layer_id in mounted_ids
    assert sess.get_mounted_layer(ctrl_a.layer_id).blocks[0].text == code_a1.strip()
    assert sess.get_mounted_layer(ctrl_b.layer_id).blocks[0].text == code_b1.strip()
    assert len(sess._checkpoints) == n_ckpts_before

    # forbid_unsafe=False + cargo_check=True produces explicit repair prompt instead of empty "none"
    ctrl_c = BetaMonotonicController(sess, module_id="mod_unsafe_gate")
    d_c = ctrl_c.evaluate_attempt(CandidateVerification("a1", code_a1, False, True, 80, 80, True))
    assert not d_c.full_green
    assert d_c.repair_mode == "forbid_unsafe_only"
    assert "forbid(unsafe_code)" in d_c.repair_delta_prompt

    # Strict dense_reward & verifier_reward monotonicity for large diff_total (200 & 1000)
    for total in (1, 10, 80, 200, 1000):
        prev = -1.0
        for passed in range(total + 1):
            for clippy in (False, True):
                r_beta = BetaScore(True, True, passed, total, clippy).dense_reward()
                r_bandit = verifier_reward_from_verdict(
                    forbid_unsafe_ok=True,
                    cargo_check_ok=True,
                    diff_passed=passed,
                    diff_total=total,
                    clippy_ok=clippy,
                )
                assert r_beta == r_bandit
                assert r_beta > prev, f"Monotonicity broken at {passed}/{total} clippy={clippy}"
                prev = r_beta
        assert prev == 1.0


def test_gamma_adversarial_bypasses_and_exotic_valid_rust():
    for label, snippet, expected_v in [
        ("cfg_attr allow unsafe", "#![forbid(unsafe_code)]\n#[cfg_attr(all(), allow(unsafe_code))]\npub fn f() {}", "allow_unsafe_code_override"),
        ("forbid nested in fn", "pub fn f() {\n    #![forbid(unsafe_code)]\n}", "missing_forbid_unsafe_code"),
        ("extern sysv64", '#![forbid(unsafe_code)]\nextern "sysv64" fn f() {}', "extern_c_ffi"),
        ("extern efiapi", '#![forbid(unsafe_code)]\nextern "efiapi" fn f() {}', "extern_c_ffi"),
        ("double opening fence", "```rust\n#![forbid(unsafe_code)]\npub fn f() {}\n```rust\npub fn g() {}", "unclosed_code_fence"),
        ("md header Cargo.toml", '### Cargo.toml\n```toml\n[package]\nname = "x"\n```\n```rust\n#![forbid(unsafe_code)]\npub fn f() {}\n```', "immutable_harness_edit"),
        ("include! diff_harness", '#![forbid(unsafe_code)]\ninclude!("tests/diff_harness.rs");\npub fn f() {}', "immutable_harness_edit"),
        ("multi-hunk Cargo.toml", "--- a/src/lib.rs\n+++ b/src/lib.rs\n#![forbid(unsafe_code)]\npub fn f() {}\n--- a/Cargo.toml\n+++ b/Cargo.toml\n[dependencies]\n", "immutable_harness_edit"),
    ]:
        v = gamma_sanitize_rust(snippet)
        assert not v.ok, f"Expected γ rejection for {label}"
        assert expected_v in v.violations, f"Expected {expected_v} for {label}, got {v.violations}"

    exotic_valid = (
        "#![forbid(unsafe_code)]\n"
        'extern "Rust" fn native_ok<\'a>(s: &\'a str) -> (&\'a str, char, &\'static [u8]) {\n'
        "    let emoji = '\\u{1F600}';\n"
        '    let raw = br##"unsafe { extern "C" } "# still inside"##;\n'
        "    (s, emoji, raw)\n"
        "}\n"
    )
    v_ok = gamma_sanitize_rust(exotic_valid)
    assert v_ok.ok, f"False positive on exotic valid Rust: {v_ok.violations}"


def test_bandit_and_blackboard_corrupt_serialization_and_stress(tmp_path: Path):
    # Corrupt bandit payloads rejected
    for bad in [
        {"schema": "evil/v999", "policy": "ucb1"},
        {"schema": "kvhawk.bandit_router/v1", "policy": "ucb1", "buckets": {"default": {"p1": {"page_id": "p1", "pulls": -5}}}},
        {"schema": "kvhawk.bandit_router/v1", "policy": "discounted_thompson", "buckets": {"default": {"p1": {"page_id": "p1", "discounted_successes": -1.0}}}},
        {"schema": "kvhawk.bandit_router/v1", "policy": "ucb1", "rng_state": [3, "bad", None]},
    ]:
        with pytest.raises(ValueError):
            KVLayerBanditRouter.from_dict(bad)

    router = KVLayerBanditRouter(policy="discounted_thompson", seed=7, discount_gamma=0.995)
    with pytest.raises(ValueError):
        router.select_top_k(0, ["a"])

    # 10,000-step discounted_thompson underflow/stability check
    router.update("stale_page", 1.0)
    for _ in range(10_000):
        router.update("active_page", 0.5)
    assert router.select_page(["stale_page", "active_page"]) in ("stale_page", "active_page")

    # Corrupt blackboard schema rejected even if content_sha256 matches
    bb_json = tmp_path / "bad_bb.json"
    bad_payload = {"schema": "wrong/v99", "layer_name": "x", "entries": []}
    bad_payload["content_sha256"] = hashlib.sha256(
        json.dumps(bad_payload, sort_keys=True, indent=2).encode("utf-8")
    ).hexdigest()
    bb_json.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        SharedKVLayerBlackboard.load(bb_json, verify=True)

    # Per-entry entry_hash tamper rejected even if outer content_sha256 is recomputed
    bb_valid_path = tmp_path / "good_bb.json"
    bb = SharedKVLayerBlackboard(storage_path=bb_valid_path, tenant_salt="t-sec")
    bb.add_entry(
        module_id="m1",
        rust_idioms=["safe"],
        c_contracts=["c1"],
        verified_code=SAFE_RUST_TEMPLATE,
        beta_score=BetaScore(True, True, 80, 80, True),
    )
    raw_bb = json.loads(bb_valid_path.read_text(encoding="utf-8"))
    raw_bb["entries"][0]["verified_code"] = "#![forbid(unsafe_code)]\npub fn tampered() {}\n"
    inner = {"schema": raw_bb["schema"], "layer_name": raw_bb["layer_name"], "entries": raw_bb["entries"]}
    raw_bb["content_sha256"] = hashlib.sha256(json.dumps(inner, sort_keys=True, indent=2).encode("utf-8")).hexdigest()
    bb_valid_path.write_text(json.dumps(raw_bb, sort_keys=True, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="entry_hash"):
        SharedKVLayerBlackboard.load(bb_valid_path, verify=True, tenant_salt="t-sec")
