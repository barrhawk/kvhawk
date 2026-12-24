"""Zero-PyTorch CPU tests for v2.9.0 hawktalktech/hawk-embed-lean4-32m-v2 integration."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from kvhawk.onnx_embedder import (
    ONNX_MODEL_METADATA,
    ONNX_MODEL_PRESETS,
    ONNX_MODELS,
    QUANT_DTYPE_INT8,
    OnnxDenseEmbedder,
    OnnxInt8Embedder,
    _select_onnx_candidates,
    format_goal_first_fields,
    format_goal_first_premise,
    format_goal_first_query,
    has_local_onnx_model,
    resolve_onnx_model_spec,
    slice_mrl,
)
from kvhawk.workspace import KVHawkWorkspace


def _assert_zero_torch() -> None:
    assert "torch" not in sys.modules


def _local_v2_model_dir() -> Path:
    return Path.home() / ".cache" / "kvhawk" / "models" / "hawk-embed-lean4-32m-v2"


def test_lean_v2_preset_aliases_and_v1_pin() -> None:
    assert OnnxDenseEmbedder is OnnxInt8Embedder
    v2_repo = "hawktalktech/hawk-embed-lean4-32m-v2"
    v1_repo = "hawktalktech/hawk-embed-lean4-32m"

    for alias in ("lean", "lean4", "lean-v2", "lean4-v2", "hawk-lean4-v2", "mathlib", "hawk-lean"):
        assert alias in ONNX_MODEL_PRESETS
        assert alias in ONNX_MODELS
        assert ONNX_MODEL_PRESETS[alias] == (v2_repo, 512)
        assert resolve_onnx_model_spec(alias) == (v2_repo, 512)
        meta = ONNX_MODEL_METADATA[alias]
        assert meta["repo_id"] == v2_repo
        assert meta["onnx_file"] == "onnx/model_dense_fp16.onnx"
        assert meta["max_tokens"] == 512
        assert meta["vector_dim"] == 384
        assert meta["dim"] == 384
        assert meta["matryoshka_dims"] == (384, 256, 128)
        assert meta["quant_dtype"] == "fp16"
        assert meta["input_format"] == "goal_first"

    assert resolve_onnx_model_spec(v2_repo) == (v2_repo, 512)
    assert ONNX_MODEL_PRESETS["lean-v1"] == (v1_repo, 256)
    assert resolve_onnx_model_spec("lean-v1") == (v1_repo, 256)
    assert resolve_onnx_model_spec(v1_repo) == (v1_repo, 256)
    assert ONNX_MODEL_METADATA["lean-v1"]["max_tokens"] == 256
    assert ONNX_MODEL_METADATA["lean-v1"].get("input_format") is None

    emb_v2 = OnnxInt8Embedder(model_id="lean-v2")
    assert emb_v2.model_id == v2_repo
    assert emb_v2.max_tokens == 512
    assert emb_v2.vector_dim == 384
    assert emb_v2.matryoshka_dims == (384, 256, 128)
    assert emb_v2.quant_dtype == "fp16"
    assert emb_v2.domain == "lean4"
    assert emb_v2.input_format == "goal_first"

    emb_v2_256 = OnnxInt8Embedder(model_id="lean-v2", dim=256)
    assert emb_v2_256.vector_dim == 256
    assert emb_v2_256.base_vector_dim == 384
    with pytest.raises(ValueError, match="Matryoshka"):
        OnnxInt8Embedder(model_id="lean-v2", dim=192)

    emb_v1 = OnnxInt8Embedder(model_id="lean-v1")
    assert emb_v1.model_id == v1_repo
    assert emb_v1.max_tokens == 256
    assert emb_v1.input_format is None
    _assert_zero_torch()


def test_goal_first_formatting_and_mrl_slice() -> None:
    q_raw = "α : Type u\nxs ys : List α\n⊢ (xs ++ ys).length = xs.length + ys.length"
    q_fmt = format_goal_first_query(q_raw, theorem_full_name="List.goal_test", file_path="Mathlib/Data/List/Basic.lean")
    assert q_fmt.startswith("[CONCLUSION] (xs ++ ys).length = xs.length + ys.length\n")
    assert "[NAMESPACE] List | Mathlib/Data/List/Basic.lean\n" in q_fmt
    assert "[NAME] List.goal_test\n" in q_fmt
    assert q_fmt.endswith("[HYPOTHESES] α : Type u ; xs ys : List α")
    assert format_goal_first_query(q_fmt) == q_fmt

    legacy = "[NAME] Nat.add_comm\n[HYPOTHESES] (n m : ℕ)\n[CONCLUSION] n + m = m + n\n[NAMESPACE] Nat"
    assert format_goal_first_query(legacy) == format_goal_first_fields("n + m = m + n", "Nat", "Nat.add_comm", "(n m : ℕ)")

    chunk_txt = (
        "[FILE: Mathlib/Data/List/Basic.lean | SYM: List.length_append]\n"
        "/* === FILE: Mathlib/Data/List/Basic.lean:1-5 | List::length_append (theorem) === */\n"
        "/-- Doc comment before declaration. -/\n"
        "namespace List\n"
        "theorem length_append {α : Type u} (s t : List α) : (s ++ t).length = s.length + t.length := by\n"
        "  simp\n"
    )
    p_fmt = format_goal_first_premise(chunk_txt)
    assert "[CONCLUSION] (s ++ t).length = s.length + t.length" in p_fmt
    assert "[NAMESPACE] List | Mathlib/Data/List/Basic.lean" in p_fmt
    assert "[NAME] List.length_append" in p_fmt
    assert "[HYPOTHESES] {α : Type u} (s t : List α)" in p_fmt

    raw = np.arange(2 * 384, dtype=np.float32).reshape(2, 384) + 1.0
    for d in (384, 256, 128):
        sliced = slice_mrl(raw, dim=d, allowed_dims=(384, 256, 128))
        assert sliced.shape == (2, d)
        assert sliced.dtype == np.float32
        assert np.allclose(np.linalg.norm(sliced, axis=-1), 1.0, atol=1e-5)
    with pytest.raises(ValueError, match="Matryoshka"):
        slice_mrl(raw, dim=64, allowed_dims=(384, 256, 128))
    _assert_zero_torch()


def test_local_dir_auto_detection_offline_and_workspace_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    local_dir = tmp_path / "custom_v2_dir"
    (local_dir / "onnx").mkdir(parents=True)
    (local_dir / "onnx" / "config.json").write_text(
        json.dumps(
            {
                "schema": "hawktalk.hawk_embed_lean4_v2/v1",
                "architecture": "HawkEmbedLean4V2",
                "dense_onnx_fp16": "model_dense_fp16.onnx",
                "dense_dim": 384,
                "mrl_dims": [384, 256, 128],
                "max_length": 512,
                "input_format": "goal_first",
            }
        ),
        encoding="utf-8",
    )
    (local_dir / "onnx" / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (local_dir / "onnx" / "model_dense_fp16.onnx").write_bytes(b"FAKE_FP16_V2")

    assert resolve_onnx_model_spec(str(local_dir)) == (str(local_dir), 512)
    assert has_local_onnx_model(str(local_dir)) is True
    cands = _select_onnx_candidates(prefer_fp16_gpu=False, model_id=str(local_dir))
    assert cands[0] == "onnx/model_dense_fp16.onnx"

    emb = OnnxInt8Embedder(model_id=str(local_dir), dim=256)
    assert emb.max_tokens == 512
    assert emb.quant_dtype == "fp16"
    assert emb.domain == "lean4"
    assert emb.input_format == "goal_first"
    assert emb.matryoshka_dims == (384, 256, 128)
    assert emb.vector_dim == 256

    tok_p, onnx_p, cfg_p, selected_name = emb._resolve_model_files(prefer_fp16_gpu=False)
    assert tok_p == local_dir / "onnx" / "tokenizer.json"
    assert onnx_p == local_dir / "onnx" / "model_dense_fp16.onnx"
    assert cfg_p == local_dir / "onnx" / "config.json"
    assert selected_name == "onnx/model_dense_fp16.onnx"

    # Existing non-lean models keep their default quant_dtype / domain / max_tokens
    emb_bge = OnnxInt8Embedder(model_id="bge-small")
    assert emb_bge.quant_dtype == QUANT_DTYPE_INT8
    assert emb_bge.max_tokens == 512
    assert emb_bge.input_format is None
    emb_minilm = OnnxInt8Embedder(model_id="minilm")
    assert emb_minilm.max_tokens == 128
    assert emb_minilm.input_format is None

    # Workspace dense_dim wiring with zero-network hash_int8_test
    ws = KVHawkWorkspace(repo_path=None, mode="hybrid_cpu", dense_model="hash_int8_test", dense_dim=64, secret_firewall=False)
    try:
        assert ws.dense_dim == 64
        assert ws._embedder is not None
        assert ws._embedder.vector_dim == 64
        assert ws.stats()["dense_dim"] == 64
        ws.index_files({"Main.lean": "theorem t1 (n : ℕ) : n = n := by rfl\n"})
        res = ws.search("n = n", top_k=5)
        assert res["hits"]
    finally:
        ws.close()
    _assert_zero_torch()


def test_live_lean4_v2_parity_and_workspace_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = _local_v2_model_dir()
    if not (model_dir / "onnx" / "model_dense_fp16.onnx").is_file():
        pytest.skip(f"Local staged v2 model not present at {model_dir}")
    ref_script = model_dir / "hawk_lean4_embed_v2.py"
    if not ref_script.is_file():
        pytest.skip(f"Reference helper not present at {ref_script}")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    spec = importlib.util.spec_from_file_location("_ref_hawk_lean4_v2", ref_script)
    assert spec is not None and spec.loader is not None
    ref_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_mod)

    ref = ref_mod.HawkLean4EmbedderV2ONNX(model_dir)
    emb = OnnxInt8Embedder(model_id=str(model_dir))
    assert emb.max_tokens == 512
    assert emb.quant_dtype == "fp16"
    assert emb.domain == "lean4"
    assert emb.input_format == "goal_first"
    emb.ensure_loaded()
    assert emb.onnx_variant == "onnx/model_dense_fp16.onnx"

    # Long (>256-token) theorem & tactic state + Unicode + adversarial inputs
    long_hyps = "\n".join(f"h{i} : x{i} ∈ Set.univ ∧ ∀ y : ℕ, y ≤ x{i} → y ∈ ℕ" for i in range(45))
    long_query = f"{long_hyps}\n⊢ ∀ (a b : ℝ), a ∈ ℕ → a ≤ b ↔ a < b ∨ a = b"
    long_thm = (
        "theorem Mathlib.Long.big_sum_bound "
        + " ".join(f"(x{i} : ℕ)" for i in range(90))
        + " : ∑ i ∈ Finset.range x0, i ≤ x0 * x0 := by omega"
    )
    queries = [
        "α : Type u\nxs ys : List α\n⊢ (xs ++ ys).length = xs.length + ys.length",
        long_query,
        "a b : ℝ\n⊢ a ≤ b ↔ a < b ∨ a = b",
        "h : x = 0\x00\n⊢ x = 0",
        "h : s = '\ud800'\n⊢ True",
        "",
    ]
    premises = [
        "theorem List.length_append {α : Type u} (s t : List α) : (s ++ t).length = s.length + t.length",
        "theorem Real.le_iff_lt_or_eq (a b : ℝ) : a ≤ b ↔ a < b ∨ a = b",
        long_thm,
        "theorem List.reverse_append {α : Type u} (s t : List α) : (s ++ t).reverse = t.reverse ++ s.reverse",
    ]

    # Verify >256 tokens actually exceeds v1's 256-token window while fitting within 512
    assert emb._tok is not None
    assert len(emb._tok.encode(format_goal_first_query(long_query)).ids) > 256
    assert len(emb._tok.encode(format_goal_first_premise(long_thm)).ids) > 256

    # Verify 0.0% [UNK] on Unicode Lean 4 probes (after canonical sanitization/formatting)
    unk_id = emb._tok.token_to_id("[UNK]")
    unk_cnt = 0
    for txt in [format_goal_first_query(q) for q in queries] + [format_goal_first_premise(p) for p in premises]:
        ids = emb._tok.encode(txt).ids
        if unk_id is not None:
            unk_cnt += sum(1 for tid in ids if tid == unk_id)
    assert unk_cnt == 0

    for dim in (384, 256, 128):
        ref_q = ref.encode_queries(queries, dim=dim)
        got_q = emb.encode_texts(queries, is_query=True, dim=dim)
        ref_p = ref.encode_premises(premises, dim=dim)
        got_p = emb.encode_texts(premises, is_query=False, dim=dim)
        assert got_q.shape == (len(queries), dim)
        assert got_p.shape == (len(premises), dim)
        assert np.all(np.isfinite(got_q)) and np.all(np.isfinite(got_p))
        assert np.allclose(np.linalg.norm(got_q, axis=-1), 1.0, atol=1e-4)
        assert np.allclose(np.linalg.norm(got_p, axis=-1), 1.0, atol=1e-4)
        max_vec_diff = max(float(np.max(np.abs(ref_q - got_q))), float(np.max(np.abs(ref_p - got_p))))
        max_sim_diff = float(np.max(np.abs((ref_q @ ref_p.T) - (got_q @ got_p.T))))
        assert max_vec_diff < 1e-4, f"dim={dim} max_vec_diff={max_vec_diff}"
        assert max_sim_diff < 1e-4, f"dim={dim} max_sim_diff={max_sim_diff}"

    # End-to-end KVHawkWorkspace multi-file .lean fixture at 384d and MRL 256d
    lean_repo = tmp_path / "lean_e2e_repo"
    (lean_repo / "Mathlib" / "Data" / "List").mkdir(parents=True)
    (lean_repo / "Mathlib" / "Data" / "Real").mkdir(parents=True)
    (lean_repo / "Mathlib" / "Data" / "List" / "Basic.lean").write_text(
        "namespace List\n"
        "theorem length_append {α : Type u} (s t : List α) : (s ++ t).length = s.length + t.length := by\n"
        "  induction s <;> simp [*]\n"
        "theorem reverse_append {α : Type u} (s t : List α) : (s ++ t).reverse = t.reverse ++ s.reverse := by\n"
        "  induction s <;> simp [*]\n"
        "end List\n",
        encoding="utf-8",
    )
    (lean_repo / "Mathlib" / "Data" / "Real" / "Basic.lean").write_text(
        "namespace Real\n"
        "theorem le_iff_lt_or_eq (a b : ℝ) : a ≤ b ↔ a < b ∨ a = b := by\n"
        "  exact le_iff_lt_or_eq\n"
        "end Real\n",
        encoding="utf-8",
    )

    for dim in (384, 256):
        ws = KVHawkWorkspace(
            lean_repo,
            mode="hybrid_cpu",
            dense_model=str(model_dir),
            dense_dim=dim,
            secret_firewall=False,
        )
        try:
            st = ws.stats()
            assert st["mode"] == "hybrid_cpu"
            assert st["dense_dim"] == dim
            assert st["dense_max_tokens"] == 512
            assert st["n_symbols"] >= 3
            res = ws.search("α : Type u\nxs ys : List α\n⊢ (xs ++ ys).length = xs.length + ys.length", top_k=3)
            hits = res.get("hits") or []
            assert hits
            assert hits[0]["rel_path"] == "Mathlib/Data/List/Basic.lean"
            assert "length_append" in hits[0]["text"]
        finally:
            ws.close()
    _assert_zero_torch()
