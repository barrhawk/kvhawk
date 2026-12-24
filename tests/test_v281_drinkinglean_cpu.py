"""Zero-PyTorch CPU test suite for v2.8.1 DrinkingLean (Lean 4 / Mathlib4 MCP + Windows CI fixes)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from kvhawk.ast_chunker import chunk_file_ast, detect_language
from kvhawk.ast_skeleton import skeletonize_source
from kvhawk.mcp_server import MCPServer
from kvhawk.onnx_embedder import (
    ONNX_MODEL_METADATA,
    ONNX_MODEL_PRESETS,
    ONNX_MODELS,
    OnnxInt8Embedder,
    _select_onnx_candidates,
    has_local_onnx_model,
    resolve_onnx_model_spec,
)
from kvhawk.ops import init_mcp_config, pull_onnx_model
from kvhawk.secret_scrubber import scrub_secrets
from kvhawk.symbol_edit import edit_symbol_in_file, find_symbol_references
from kvhawk.symbol_graph import LightweightSymbolGraph, extract_file_symbol_defs
from kvhawk.workspace import KVHawkWorkspace


class _SimpleTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [sum(ord(ch) for ch in w) % 997 + 1 for w in text.split()] or [1]


def _assert_zero_torch() -> None:
    assert "torch" not in sys.modules


_LEAN_RING_BASIC = """\
import Mathlib.Data.Nat.Basic

namespace RingTheory

/-- Commutative square expansion in `Nat`. -/
@[simp]
theorem add_comm_sq (a b : Nat) :
    (a + b) * (a + b) = a * a + 2 * a * b + b * b := by
  have h1 : (a + b) * (a + b) = a * (a + b) + b * (a + b) := by
    rw [Nat.add_mul]
  have h2 : a * (a + b) = a * a + a * b := by
    rw [Nat.mul_add]
  have h3 : b * (a + b) = b * a + b * b := by
    rw [Nat.mul_add]
  have h4 : a * b + b * a = 2 * a * b := by
    omega
  rw [h1, h2, h3]
  omega

private def helper_double (x : Nat) : Nat :=
  let step1 := x + x
  let step2 := step1 + 0
  step2

protected theorem double_eq_two_mul (x : Nat) : helper_double x = 2 * x := by
  unfold helper_double
  have h0 : x + x + 0 = x + x := by
    omega
  have h1 : x + x = 2 * x := by
    omega
  omega

noncomputable def scale_real (r : Float) : Float :=
  r * 2.0

abbrev RingId := Nat

structure RingSpec (α : Type) where
  zero : α
  one : α

class HasNorm (α : Type) extends RingSpec α where
  norm : α → Nat

instance instHasNormNat : HasNorm Nat where
  zero := 0
  one := 1
  norm n := n

inductive Expr where
  | lit : Nat → Expr
  | add : Expr → Expr → Expr

axiom extensionality_ax : ∀ (x y : Nat), x = y → y = x

opaque hidden_hash : Nat → Nat

end RingTheory
"""

_LEAN_MAIN = """\
import Mathlib.Algebra.Ring.Basic

namespace ClientProofs

open RingTheory

lemma use_ring_sq (u v : Nat) :
    (u + v) * (u + v) = u * u + 2 * u * v + v * v := by
  exact RingTheory.add_comm_sq u v

-- Mention add_comm_sq in a line comment: should be ignored by find_references!
/- Block comment mentioning RingTheory.add_comm_sq should also be ignored! -/
theorem via_open_ns (x : Nat) : helper_double x = 2 * x := by
  exact double_eq_two_mul x

end ClientProofs
"""


def _build_lean_repo(repo: Path) -> None:
    (repo / "Mathlib" / "Algebra" / "Ring").mkdir(parents=True, exist_ok=True)
    (repo / "Mathlib" / "Algebra" / "Ring" / "Basic.lean").write_text(_LEAN_RING_BASIC, encoding="utf-8")
    (repo / "Main.lean").write_text(_LEAN_MAIN, encoding="utf-8")


def test_lean_declaration_chunking_and_namespace_resolution() -> None:
    assert detect_language("Mathlib/Algebra/Ring/Basic.lean") == "lean"
    chunks, used_ast = chunk_file_ast(
        "Mathlib/Algebra/Ring/Basic.lean",
        _LEAN_RING_BASIC,
        _SimpleTok(),
        block_size=128,
    )
    assert used_ast is True
    assert chunks

    by_sym = {c.symbol_name: c for c in chunks if c.symbol_name}
    expected_syms = {
        "add_comm_sq": "theorem",
        "helper_double": "def",
        "double_eq_two_mul": "theorem",
        "scale_real": "def",
        "RingId": "abbrev",
        "RingSpec": "structure",
        "HasNorm": "class",
        "instHasNormNat": "instance",
        "Expr": "inductive",
        "extensionality_ax": "axiom",
        "hidden_hash": "opaque",
    }
    for sym, kind in expected_syms.items():
        assert sym in by_sym, f"Missing Lean declaration {sym!r} in {sorted(by_sym)}"
        assert by_sym[sym].ast_kind == kind
        assert by_sym[sym].enclosing_scope == "RingTheory"
        assert f"RingTheory.{sym}" in by_sym[sym].defined_symbols

    assert "Mathlib.Data.Nat.Basic" in chunks[0].imports
    assert "RingSpec" in by_sym["HasNorm"].inherits
    assert "HasNorm" in by_sym["instHasNormNat"].inherits

    # Nested namespace Foo.Bar ... end Foo.Bar
    nested_src = (
        "namespace Foo.Bar\n"
        "lemma nested_lem (x : Nat) : x = x := by\n"
        "  rfl\n"
        "end Foo.Bar\n"
    )
    info = extract_file_symbol_defs("Nested.lean", nested_src)
    assert len(info["symbols"]) == 1
    sd = info["symbols"][0]
    assert sd.name == "nested_lem"
    assert sd.scope == "Foo::Bar"
    assert sd.kind == "lemma"
    _assert_zero_torch()


def test_lean_skeletonizer_focused_and_skeleton_modes() -> None:
    sk = skeletonize_source("Mathlib/Algebra/Ring/Basic.lean", _LEAN_RING_BASIC, detail="skeleton")
    assert sk["tier"] == 1
    assert sk["collapsed_lines"] > 0
    assert sk["tokens_saved"] > 0
    assert "L7: theorem add_comm_sq (a b : Nat) :" in sk["text"]
    assert "L8:     (a + b) * (a + b) = a * a + 2 * a * b + b * b := by" in sk["text"]
    assert "-- ... (" in sk["text"] and "lines collapsed)" in sk["text"]
    assert "have h1" not in sk["text"]
    collapsed_names = {c["name"] for c in sk["collapsed_symbols"]}
    assert "RingTheory.add_comm_sq" in collapsed_names
    assert "RingTheory.double_eq_two_mul" in collapsed_names

    focused = skeletonize_source(
        "Mathlib/Algebra/Ring/Basic.lean",
        _LEAN_RING_BASIC,
        detail="focused",
        match_symbols=["RingTheory.add_comm_sq"],
    )
    assert "have h1" in focused["text"]
    assert "unfold helper_double" not in focused["text"]
    focused_collapsed = {c["name"] for c in focused["collapsed_symbols"]}
    assert "RingTheory.add_comm_sq" not in focused_collapsed
    assert "RingTheory.double_eq_two_mul" in focused_collapsed
    _assert_zero_torch()


def test_lean_symbol_graph_imports_and_1hop_stubs(tmp_path: Path) -> None:
    repo = tmp_path / "lean_proj"
    _build_lean_repo(repo)

    files = {
        "Mathlib/Algebra/Ring/Basic.lean": _LEAN_RING_BASIC,
        "Main.lean": _LEAN_MAIN,
    }
    lsg = LightweightSymbolGraph(files)
    assert "Mathlib/Algebra/Ring/Basic.lean" in lsg.outgoing.get("Main.lean", set())
    stubs_direct = lsg.get_1hop_stubs("Main.lean", max_stubs=8)
    assert stubs_direct
    assert any(s["rel_path"] == "Mathlib/Algebra/Ring/Basic.lean" and ":" in s["location"] for s in stubs_direct)

    ws = KVHawkWorkspace(repo, mode="lexical", secret_firewall=False)
    try:
        rm = ws.read_many(
            symbol="ClientProofs.use_ring_sq",
            detail="skeleton",
            include_graph_stubs=True,
        )
        assert rm["n_spans"] == 1
        span = rm["spans"][0]
        assert span["rel_path"] == "Main.lean"
        assert span["symbol"] == "ClientProofs.use_ring_sq"
        assert "-- ... (" in span["text"]
        stubs = rm.get("graph_stubs") or []
        assert stubs, f"Expected 1-hop Lean stubs, got {rm}"
        assert any(
            st["rel_path"] == "Mathlib/Algebra/Ring/Basic.lean"
            and isinstance(st.get("line_start"), int)
            and st["location"] == f"Mathlib/Algebra/Ring/Basic.lean:{st['line_start']}"
            and st["symbol"] == "add_comm_sq"
            for st in stubs
        ), f"Missing expected add_comm_sq 1-hop stub in {stubs}"
    finally:
        ws.close()
    _assert_zero_torch()


def test_lean_mcp_read_many_find_references_and_edit_symbol(tmp_path: Path) -> None:
    repo = tmp_path / "lean_mcp_repo"
    _build_lean_repo(repo)

    ws = KVHawkWorkspace(repo, mode="lexical", secret_firewall=False)
    try:
        srv = MCPServer(ws, profile="daily", log_dogfood=False)

        # 1) kvhawk_read_many(symbol="RingTheory.add_comm_sq")
        res_read = srv.handle_message({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "kvhawk_read_many",
                "arguments": {
                    "symbol": "RingTheory.add_comm_sq",
                    "detail": "skeleton",
                    "include_graph_stubs": True,
                },
            },
        })["result"]
        read_payload = json.loads(res_read["content"][0]["text"])
        assert read_payload["spans"][0]["symbol"] == "RingTheory.add_comm_sq"
        assert "-- ... (" in read_payload["spans"][0]["text"]

        # 2) kvhawk_find_references(symbol_name="RingTheory.add_comm_sq") ignores -- and /- -/ comments
        res_refs = srv.handle_message({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "kvhawk_find_references",
                "arguments": {"symbol_name": "RingTheory.add_comm_sq"},
            },
        })["result"]
        refs_payload = json.loads(res_refs["content"][0]["text"])
        assert refs_payload["ok"] is True
        hits = refs_payload["references"]
        defs = [r for r in hits if r["is_definition"]]
        uses = [r for r in hits if not r["is_definition"]]
        assert len(defs) == 1 and defs[0]["path"] == "Mathlib/Algebra/Ring/Basic.lean"
        assert any(u["path"] == "Main.lean" and "exact RingTheory.add_comm_sq" in u["snippet"] for u in uses)
        assert not any("comment" in u["snippet"].lower() for u in uses)

        # 2b) open RingTheory reference resolution for double_eq_two_mul
        open_refs = find_symbol_references(repo, "RingTheory.double_eq_two_mul")
        assert any(
            not r["is_definition"] and r["path"] == "Main.lean" and "double_eq_two_mul" in r["snippet"]
            for r in open_refs["references"]
        )

        # 3) kvhawk_edit_symbol on qualified Lean theorem
        new_thm = (
            "@[simp]\n"
            "theorem add_comm_sq (a b : Nat) :\n"
            "    (a + b) * (a + b) = a * a + 2 * a * b + b * b := by\n"
            "  ring\n"
        )
        res_edit = srv.handle_message({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "kvhawk_edit_symbol",
                "arguments": {
                    "rel_path": "Mathlib/Algebra/Ring/Basic.lean",
                    "symbol_name": "RingTheory.add_comm_sq",
                    "new_source": new_thm,
                    "mode": "replace",
                },
            },
        })["result"]
        edit_payload = json.loads(res_edit["content"][0]["text"])
        assert edit_payload["ok"] is True
        assert edit_payload["symbol"] == "RingTheory.add_comm_sq"
        updated_disk = (repo / "Mathlib" / "Algebra" / "Ring" / "Basic.lean").read_text(encoding="utf-8")
        assert "  ring\n" in updated_disk
        assert "rw [Nat.add_mul]" not in updated_disk

        # Direct edit_symbol_in_file dry_run check on another Lean symbol
        dry = edit_symbol_in_file(
            repo,
            "Main.lean",
            "ClientProofs.via_open_ns",
            "theorem via_open_ns (x : Nat) : helper_double x = 2 * x := by\n  simp [double_eq_two_mul]",
            dry_run=True,
        )
        assert dry["ok"] is True and dry["symbol"] == "ClientProofs.via_open_ns"
    finally:
        ws.close()
    _assert_zero_torch()


def test_lean_onnx_preset_metadata_and_offline_local_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_repo = "hawktalktech/hawk-embed-lean4-32m-v2"
    expected_v1_repo = "hawktalktech/hawk-embed-lean4-32m"
    for alias in ("lean", "lean4", "lean-v2", "lean4-v2", "hawk-lean4-v2", "mathlib", "hawk-lean"):
        assert alias in ONNX_MODEL_PRESETS
        assert alias in ONNX_MODELS
        assert ONNX_MODEL_PRESETS[alias] == (expected_repo, 512)
        assert resolve_onnx_model_spec(alias) == (expected_repo, 512)
        meta = ONNX_MODEL_METADATA[alias]
        assert meta["repo_id"] == expected_repo
        assert meta["onnx_file"] == "onnx/model_dense_fp16.onnx"
        assert meta["vector_dim"] == 384
        assert meta["mrl_dim"] == 256
        assert meta["matryoshka_dims"] == (384, 256, 128)
        assert meta["input_format"] == "goal_first"
        assert meta["unk_rate_lean4_unicode"] == "0.000%"

    assert ONNX_MODEL_PRESETS["lean-v1"] == (expected_v1_repo, 256)
    assert resolve_onnx_model_spec("lean-v1") == (expected_v1_repo, 256)
    assert resolve_onnx_model_spec(expected_v1_repo) == (expected_v1_repo, 256)
    assert ONNX_MODEL_METADATA["lean-v1"]["repo_id"] == expected_v1_repo
    assert ONNX_MODEL_METADATA["lean-v1"]["max_tokens"] == 256

    cands = _select_onnx_candidates(prefer_fp16_gpu=False, model_id=expected_repo)
    assert cands[0] == "onnx/model_dense_fp16.onnx"

    # Local directory override with HF_HUB_OFFLINE=1 (zero network)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    fake_lean_dir = tmp_path / "local_hawk_lean4"
    (fake_lean_dir / "onnx").mkdir(parents=True)
    (fake_lean_dir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (fake_lean_dir / "onnx" / "model_dense_fp16.onnx").write_bytes(b"FAKE_LEAN4_FP16_ONNX")

    assert has_local_onnx_model(str(fake_lean_dir)) is True
    emb = OnnxInt8Embedder(model_id=str(fake_lean_dir))
    tok_p, onnx_p, _cfg_p, selected_name = emb._resolve_model_files(prefer_fp16_gpu=False)
    assert tok_p == fake_lean_dir / "tokenizer.json"
    assert onnx_p == fake_lean_dir / "onnx" / "model_dense_fp16.onnx"
    assert selected_name == "onnx/model_dense_fp16.onnx"

    pin_cache = tmp_path / "lean_pins"
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(ONNX_MODEL_PRESETS, "lean", (str(fake_lean_dir), 512))
        receipt = pull_onnx_model("lean", cache_dir=pin_cache)
        assert receipt["preset"] == "lean"
        assert receipt["selected_onnx"] == "onnx/model_dense_fp16.onnx"
        assert Path(receipt["receipt_path"]).is_file()

    # KVHAWK_DENSE_MODEL=lean and kvhawk init --dense-model lean
    monkeypatch.setenv("KVHAWK_DENSE_MODEL", "lean")
    ws = KVHawkWorkspace(repo_path=None, mode="lexical")
    try:
        assert ws.dense_model == expected_repo
        assert ws.dense_max_tokens == 512
    finally:
        ws.close()

    init_res = init_mcp_config(tmp_path / "mcp_out", project_dir=tmp_path, dense_model="lean", write=False)
    assert init_res["dense_model"] == "lean"
    assert init_res["entry"]["args"][-2:] == ["--dense-model", "lean"]
    _assert_zero_torch()


def test_windows_crlf_secret_scrubber_regression(tmp_path: Path) -> None:
    gh_tok = "gh" + "p_1234567890abcdefGHIJ"
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    api_key = "sk" + "-proj-AbCdEf1234567890XyZ"
    priv_key = "-----BEGIN " + "RSA PRIVATE KEY-----\r\nMIIEowIBAAKCAQEA\r\n-----END " + "RSA PRIVATE KEY-----"
    jwt_tok = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    env_sec = "super_prod_secret_987"

    crlf_doc = (
        f"GH={gh_tok}\r\n"
        f"AWS={aws_key}\r\n"
        f"OPENAI={api_key}\r\n"
        f"{priv_key}\r\n"
        f"JWT={jwt_tok}\r\n"
        f'DB_PASSWORD="{env_sec}"\r\n'
        f"API_SECRET={env_sec}  # trailing comment\r\n"
        "SAFE_PLACEHOLDER=changeme\r\n"
    )
    scrubbed, findings = scrub_secrets(crlf_doc)
    for raw_secret in (gh_tok, aws_key, api_key, "MIIEowIBAAKCAQEA", jwt_tok, env_sec):
        assert raw_secret not in scrubbed
    assert 'DB_PASSWORD="[REDACTED:ENV_SECRET]"\r\n' in scrubbed
    assert "API_SECRET=[REDACTED:ENV_SECRET]  # trailing comment\r\n" in scrubbed
    assert {f["kind"] for f in findings} == {
        "GITHUB_TOKEN",
        "AWS_KEY",
        "API_KEY",
        "PRIVATE_KEY",
        "JWT",
        "ENV_SECRET",
    }

    # Also verify double-CR (`\r\r\n`) produced by naive Windows text-mode CRLF re-encoding is scrubbed cleanly
    double_cr_doc = f'TOKEN = "{gh_tok}"\r\r\nPASSWORD = "{env_sec}"\r\r\n'
    scrubbed_dcr, findings_dcr = scrub_secrets(double_cr_doc)
    assert gh_tok not in scrubbed_dcr
    assert env_sec not in scrubbed_dcr
    assert {f["kind"] for f in findings_dcr} == {"GITHUB_TOKEN", "ENV_SECRET"}

    ws = KVHawkWorkspace(repo_path=None, mode="lexical", secret_firewall=False)
    try:
        ws.index_files({"cfg.py": f'TOKEN = "{gh_tok}"\r\nPASSWORD = "{env_sec}"\r\n'})
        res = ws.read_many([{"rel_path": "cfg.py"}], detail="full")
        assert res["secrets_redacted"] >= 2
        assert gh_tok not in res["spans"][0]["text"]
        assert env_sec not in res["spans"][0]["text"]
    finally:
        ws.close()

    # Exact CRLF fixture written via write_bytes on disk
    crlf_repo = tmp_path / "crlf_repo"
    crlf_repo.mkdir()
    (crlf_repo / "cfg.py").write_bytes(f'TOKEN = "{gh_tok}"\r\nPASSWORD = "{env_sec}"\r\n'.encode("utf-8"))
    ws_disk = KVHawkWorkspace(repo_path=crlf_repo, mode="lexical", secret_firewall=False)
    try:
        res_disk = ws_disk.read_many([{"rel_path": "cfg.py"}], detail="full")
        assert res_disk["secrets_redacted"] >= 2
        assert gh_tok not in res_disk["spans"][0]["text"]
        assert env_sec not in res_disk["spans"][0]["text"]
    finally:
        ws_disk.close()
    _assert_zero_torch()


def test_has_local_onnx_model_hf_repo_id_and_embedder_attrs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    from kvhawk.onnx_embedder import QUANT_DTYPE_INT8

    # 1) Embedder domain and quant_dtype metadata attributes
    emb_lean = OnnxInt8Embedder(model_id="lean")
    assert emb_lean.domain == "lean4"
    assert emb_lean.quant_dtype == "fp16"
    assert emb_lean.input_format == "goal_first"

    emb_lean_repo = OnnxInt8Embedder(model_id="hawktalktech/hawk-embed-lean4-32m-v2")
    assert emb_lean_repo.domain == "lean4"
    assert emb_lean_repo.quant_dtype == "fp16"
    assert emb_lean_repo.max_tokens == 512

    emb_lean_v1 = OnnxInt8Embedder(model_id="lean-v1")
    assert emb_lean_v1.domain == "lean4"
    assert emb_lean_v1.quant_dtype == "fp16"
    assert emb_lean_v1.max_tokens == 256
    assert emb_lean_v1.input_format is None

    emb_code = OnnxInt8Embedder(model_id="code")
    assert emb_code.domain == "code"
    assert emb_code.quant_dtype == QUANT_DTYPE_INT8

    emb_bge = OnnxInt8Embedder(model_id="bge-small")
    assert emb_bge.domain == "general"
    assert emb_bge.quant_dtype == QUANT_DTYPE_INT8

    # 2) has_local_onnx_model("org/repo") checks HF local cache instead of treating '/' as filesystem sep
    hf_cache_dir = tmp_path / "hf_cache"
    (hf_cache_dir / "onnx").mkdir(parents=True)
    tok_f = hf_cache_dir / "tokenizer.json"
    onnx_f = hf_cache_dir / "onnx" / "model_dense_fp16.onnx"
    bge_f = hf_cache_dir / "onnx" / "model_quantized.onnx"
    tok_f.write_text("{}", encoding="utf-8")
    onnx_f.write_bytes(b"FP16")
    bge_f.write_bytes(b"INT8")

    seen_calls: list[tuple[str, str, bool]] = []

    def _fake_hf_hub_download(repo_id: str, filename: str, *, local_files_only: bool = False, **_kw) -> str:
        seen_calls.append((repo_id, filename, local_files_only))
        assert local_files_only is True
        if repo_id in ("hawktalktech/hawk-embed-lean4-32m", "hawktalktech/hawk-embed-lean4-32m-v2"):
            if filename == "tokenizer.json":
                return str(tok_f)
            if filename == "onnx/model_dense_fp16.onnx":
                return str(onnx_f)
        if repo_id == "BAAI/bge-small-en-v1.5":
            if filename == "tokenizer.json":
                return str(tok_f)
            if filename == "onnx/model_quantized.onnx":
                return str(bge_f)
        raise FileNotFoundError(f"not cached: {repo_id}/{filename}")

    fake_hf_mod = types.ModuleType("huggingface_hub")
    fake_hf_mod.hf_hub_download = _fake_hf_hub_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_mod)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    assert has_local_onnx_model("lean") is True
    assert has_local_onnx_model("lean-v1") is True
    assert has_local_onnx_model("hawktalktech/hawk-embed-lean4-32m-v2") is True
    assert has_local_onnx_model("hawktalktech/hawk-embed-lean4-32m") is True
    assert has_local_onnx_model("BAAI/bge-small-en-v1.5") is True
    assert ("hawktalktech/hawk-embed-lean4-32m-v2", "tokenizer.json", True) in seen_calls
    assert ("hawktalktech/hawk-embed-lean4-32m", "tokenizer.json", True) in seen_calls
    assert ("BAAI/bge-small-en-v1.5", "onnx/model_quantized.onnx", True) in seen_calls

    # Explicit local paths that do not exist must still return False without hitting HF cache
    calls_before = len(seen_calls)
    for missing_local in (
        "./does_not_exist",
        "../does_not_exist",
        "~/does_not_exist_kvhawk",
        "/tmp/kvhawk_definitely_missing_dir",
        "models/sub/missing",
        r"C:\models\missing",
    ):
        assert has_local_onnx_model(missing_local) is False
    assert len(seen_calls) == calls_before

    # Offline mode="auto" + dense_model="lean" stays in hybrid_cpu when cached in HF Hub
    ws_auto = KVHawkWorkspace(repo_path=None, mode="auto", dense_model="lean")
    try:
        assert ws_auto.mode == "hybrid_cpu"
        assert ws_auto.dense_model == "hawktalktech/hawk-embed-lean4-32m-v2"
        assert ws_auto._embedder is not None
        assert ws_auto._embedder.domain == "lean4"
        assert ws_auto._embedder.quant_dtype == "fp16"
    finally:
        ws_auto.close()
    _assert_zero_torch()


def test_lean4_retrieval_routing_profile_and_rrf_weights() -> None:
    from kvhawk.retrieval_rrf import has_lean4_signals, is_lean4_tactic_state, route_retrieval_experts

    tactic_q = "R : Type u\ninst✝ : CommRing R\n⊢ ∀ x y : R, (x + y) = (y + x)"
    assert has_lean4_signals(tactic_q) is True
    assert is_lean4_tactic_state(tactic_q) is True
    assert is_lean4_tactic_state("RingTheory.add_comm_sq") is False

    # Triggered by dense_domain="lean4"
    r_dense = route_retrieval_experts("commutativity of ring addition", has_dense=True, has_ast=True, dense_domain="lean4")
    assert r_dense["domain"] == "lean4"
    assert r_dense["dense_expert"] == "lean4"
    assert r_dense["weights"]["lexical"] >= 1.15
    assert r_dense["weights"]["dense"] > 0.0
    assert r_dense["rrf_k"] <= 15.0

    # Triggered by Lean 4 Unicode/tactic signals even without dense_domain="lean4"
    r_sig = route_retrieval_experts(tactic_q, has_dense=True, has_ast=True, dense_domain="general")
    assert r_sig["domain"] == "lean4"
    assert r_sig["primary_lane"] == "lane2_lean4"
    assert r_sig["is_lean4_tactic_state"] is True
    assert r_sig["weights"]["exact"] == 0.0
    assert r_sig["weights"]["lexical"] >= 1.15

    # Triggered by has_lean_corpus=True on non-docs queries
    r_corp = route_retrieval_experts("even_add helper lemma", has_dense=True, has_ast=True, has_lean_corpus=True)
    assert r_corp["domain"] == "lean4"
    assert r_corp["weights"]["lexical"] >= 1.15

    # Docs queries and non-Lean code queries remain unaffected
    r_docs = route_retrieval_experts("installation guide documentation", has_dense=True, has_ast=True, dense_domain="lean4")
    assert r_docs["domain"] == "docs"
    r_code = route_retrieval_experts("verify_session_hmac", has_dense=True, has_ast=True, dense_domain="code")
    assert r_code["domain"] == "code"
    assert r_code["dense_expert"] == "code"
    _assert_zero_torch()
