"""Deterministic Zero-PyTorch CPU tests + optional live parity/two-stage E2E for Lean 4 ColBERT v2."""
from __future__ import annotations

import importlib.abc
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class _BlockTorchImports(importlib.abc.MetaPathFinder):
    BLOCKED = ("torch", "triton", "transformers")

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        root = fullname.split(".", 1)[0]
        if root in self.BLOCKED:
            raise ImportError(f"Blocked forbidden heavy ML import: {fullname}")
        return None


@pytest.fixture(autouse=True)
def _enforce_zero_pytorch(monkeypatch: pytest.MonkeyPatch):
    blocker = _BlockTorchImports()
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])
    for mod in ("torch", "triton", "transformers"):
        assert mod not in sys.modules
    yield
    for mod in ("torch", "triton", "transformers"):
        assert mod not in sys.modules


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    def _rank(a: np.ndarray) -> np.ndarray:
        r = np.empty_like(a, dtype=np.float64)
        r[np.argsort(-a, kind="mergesort")] = np.arange(len(a), dtype=np.float64)
        return r

    rx, ry = _rank(x), _rank(y)
    rxc, ryc = rx - rx.mean(), ry - ry.mean()
    return float(np.dot(rxc, ryc) / max(1e-12, np.linalg.norm(rxc) * np.linalg.norm(ryc)))


def _install_synthetic_lean_encoder(reranker: Any) -> None:
    """Patch `ensure_loaded` and `_encode_tokens_raw` on `ColBertLeanReranker` for offline unit tests."""
    reranker._sess = object()
    reranker._tok = object()
    reranker.last_status = "ready"

    def _fake_ensure_loaded() -> bool:
        return True

    def _fake_encode_tokens_raw(
        texts: list[str], *, batch_size: int = 32
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        del batch_size
        embs_out: list[np.ndarray] = []
        weights_out: list[np.ndarray] = []
        buckets = (
            ("length_append", "append", "++", "list"),
            ("add_comm", "n + m", "nat", "omega"),
            ("inter_subset", "∩", "⊆", "set"),
            ("sqrt_mul", "sqrt", "real", "ℝ"),
        )
        for raw in texts:
            low = raw.lower()
            tokens = [tok for tok in raw.split() if tok][:24] or ["empty"]
            n_tok = len(tokens)
            mat = np.zeros((n_tok, 128), dtype=np.float32)
            wts = np.full((n_tok,), 0.55, dtype=np.float32)
            for ti, tok in enumerate(tokens):
                tlow = tok.lower()
                if tok in ("[CONCLUSION]", "[NAMESPACE]", "[NAME]", "[HYPOTHESES]"):
                    wts[ti] = 0.0
                    mat[ti, 120] = 1.0
                else:
                    matched = False
                    for b_idx, kws in enumerate(buckets):
                        if any(k in tlow for k in kws):
                            mat[ti, b_idx * 8] = 1.0
                            mat[ti, b_idx * 8 + 1] = 0.5
                            wts[ti] = 0.85
                            matched = True
                            break
                    if not matched:
                        mat[ti, 64 + (sum(ord(c) for c in tlow) % 32)] = 1.0
                # Deterministic micro-variation
                mat[ti, 100 + (ti % 16)] += 0.05
            norms = np.maximum(np.linalg.norm(mat, axis=-1, keepdims=True), 1e-12)
            mat = (mat / norms).astype(np.float32)
            # Also encode overall topic in token 1 for query/doc alignment
            for b_idx, kws in enumerate(buckets):
                if any(k in low for k in kws) and n_tok > 1:
                    mat[1, b_idx * 8] += 0.4
                    mat[1] /= max(1e-12, float(np.linalg.norm(mat[1])))
            embs_out.append(mat)
            weights_out.append(wts)
        return embs_out, weights_out

    reranker.ensure_loaded = _fake_ensure_loaded
    reranker._encode_tokens_raw = _fake_encode_tokens_raw


# ---------------------------------------------------------------------------
# 1. Preset & factory dispatch (all existing presets unbroken)
# ---------------------------------------------------------------------------
def test_preset_and_factory_dispatch() -> None:
    from kvhawk.colbert_reranker import ColBertCodeReranker
    from kvhawk.lean_colbert_reranker import DEFAULT_LEAN_COLBERT_MODEL_ID, ColBertLeanReranker
    from kvhawk.onnx_reranker import (
        ONNX_RERANKER_METADATA,
        ONNX_RERANKER_PRESETS,
        OnnxCrossEncoderReranker,
        create_onnx_reranker,
        is_colbert_reranker_spec,
        is_lean_colbert_reranker_spec,
        resolve_onnx_reranker_spec,
    )

    for key in ("hawk-colbert-lean", "lean-colbert", "lean-colbert-v2", "hawk-lean-colbert"):
        assert ONNX_RERANKER_PRESETS[key] == (DEFAULT_LEAN_COLBERT_MODEL_ID, 512)
        assert resolve_onnx_reranker_spec(key) == (DEFAULT_LEAN_COLBERT_MODEL_ID, 512)
        meta = ONNX_RERANKER_METADATA[key]
        assert meta["repo_id"] == DEFAULT_LEAN_COLBERT_MODEL_ID
        assert meta["kind"] == "colbert_lean_tok"
        assert meta["onnx_file"] == "onnx/model_colbert_v2_fp16.onnx"
        assert meta["max_tokens"] == 512
        assert meta["quant_dtype"] == "fp16"
        assert meta["domain"] == "lean4"
        assert is_lean_colbert_reranker_spec(key)
        assert not is_colbert_reranker_spec(key)

    assert resolve_onnx_reranker_spec(DEFAULT_LEAN_COLBERT_MODEL_ID) == (DEFAULT_LEAN_COLBERT_MODEL_ID, 512)
    assert is_lean_colbert_reranker_spec(DEFAULT_LEAN_COLBERT_MODEL_ID)
    assert isinstance(create_onnx_reranker("hawk-colbert-lean"), ColBertLeanReranker)
    assert isinstance(create_onnx_reranker("lean-colbert-v2"), ColBertLeanReranker)
    assert isinstance(create_onnx_reranker(DEFAULT_LEAN_COLBERT_MODEL_ID), ColBertLeanReranker)

    # Existing rerankers remain untouched
    assert isinstance(create_onnx_reranker("minilm"), OnnxCrossEncoderReranker)
    assert isinstance(create_onnx_reranker("bge-base"), OnnxCrossEncoderReranker)
    assert isinstance(create_onnx_reranker("hawk-colbert-code"), ColBertCodeReranker)
    assert is_colbert_reranker_spec("hawk-colbert-code")
    assert not is_lean_colbert_reranker_spec("hawk-colbert-code")

    with pytest.raises(ValueError, match="quant"):
        ColBertLeanReranker("hawk-colbert-lean", quant="int4")
    with pytest.raises(ValueError, match="fusion_mode"):
        ColBertLeanReranker("hawk-colbert-lean", fusion_mode="bad")


# ---------------------------------------------------------------------------
# 2. SQ8 pack/unpack accuracy & weighted MaxSim math + Goal-First formatting
# ---------------------------------------------------------------------------
def test_sq8_quantization_weighted_maxsim_and_goal_first_formatting() -> None:
    from kvhawk.lean_colbert_reranker import (
        dequantize_doc_sq8,
        format_lean_colbert_candidate,
        normalized_weighted_maxsim,
        normalized_weighted_maxsim_sq8,
        quantize_doc_sq8,
        unnormalized_weighted_maxsim,
    )

    rng = np.random.default_rng(7)
    q_embs = rng.standard_normal((12, 128)).astype(np.float32)
    q_embs /= np.linalg.norm(q_embs, axis=-1, keepdims=True)
    q_weights = rng.uniform(0.05, 0.95, size=(12,)).astype(np.float32)
    q_weights[0] = 0.0  # [CLS] zero weight

    docs_fp16: list[np.ndarray] = []
    docs_sq8: list[tuple[np.ndarray, np.ndarray]] = []
    for n_tok in (18, 35, 64, 9, 42, 0, 27):
        if n_tok == 0:
            mat_f16 = np.zeros((0, 128), dtype=np.float16)
        else:
            m = rng.standard_normal((n_tok, 128)).astype(np.float32)
            m /= np.linalg.norm(m, axis=-1, keepdims=True)
            mat_f16 = m.astype(np.float16)
        docs_fp16.append(mat_f16)
        q_i8, sc = quantize_doc_sq8(mat_f16)
        assert q_i8.dtype == np.int8 and sc.dtype == np.float16
        if n_tok > 0:
            rec = dequantize_doc_sq8(q_i8, sc)
            assert float(np.max(np.abs(rec - mat_f16.astype(np.float32)))) < 0.015
        docs_sq8.append((q_i8, sc))

    s_fp16 = normalized_weighted_maxsim(q_embs, q_weights, docs_fp16)
    s_sq8 = normalized_weighted_maxsim_sq8(q_embs, q_weights, docs_sq8)
    s_unnorm = unnormalized_weighted_maxsim(q_embs, q_weights, docs_fp16)
    assert s_fp16[5] == 0.0 and s_sq8[5] == 0.0
    assert np.allclose(s_unnorm / float(np.sum(q_weights)), s_fp16, atol=1e-6)
    assert float(np.max(np.abs(s_fp16 - s_sq8))) < 0.002
    assert _spearman(s_fp16, s_sq8) >= 0.999

    # KVHawk hit dict unwrapping + surrogate/NUL sanitization
    kvhawk_hit = {
        "block_id": 3,
        "rel_path": "corpus/0000__List.length_append.lean",
        "symbol_name": "length_append",
        "enclosing_scope": "List",
        "text": (
            "/* === FILE: corpus/0000__List.length_append.lean:1-4 | List::length_append (theorem) === */\n"
            "-- source: Mathlib/Data/List/Basic.lean | sym: List.length_append\n"
            "namespace List\n"
            "theorem length_append {α : Type u} (s t : List α) : (s ++ t).length = s.length + t.length := by\n"
            "  simp\n"
            "end List\n"
        ),
        "score": 0.9,
    }
    fmt_hit = format_lean_colbert_candidate(kvhawk_hit)
    assert fmt_hit.startswith("[CONCLUSION] (s ++ t).length = s.length + t.length\n")
    assert "[NAMESPACE] List | Mathlib/Data/List/Basic.lean\n" in fmt_hit
    assert "[NAME] List.length_append\n" in fmt_hit
    assert "[HYPOTHESES] {α : Type u} (s t : List α)" in fmt_hit

    nasty_fmt = format_lean_colbert_candidate("theorem bad\x00 : '\ud800\udfff' = '\ud800\udfff'")
    assert "\x00" not in nasty_fmt
    nasty_fmt.encode("utf-8")  # must be valid UTF-8


# ---------------------------------------------------------------------------
# 3. Lazy variable-length SQ8 disk cache: hit/miss, invalidation, corrupt recovery
# ---------------------------------------------------------------------------
def test_lazy_variable_length_sq8_cache_and_corrupt_recovery(tmp_path: Path) -> None:
    from kvhawk.lean_colbert_reranker import ColBertLeanReranker, lean_chunk_cache_key

    docs = [
        {"path": "Mathlib/Data/List/Basic.lean", "full_name": f"List.thm_{i}", "code": f"theorem List.thm_{i} (n : ℕ) : n + {i} = {i} + n"}
        for i in range(15)
    ]
    # Include variable length docs (longer theorem)
    docs.append(
        {
            "path": "Mathlib/Data/Nat/Basic.lean",
            "full_name": "Nat.long_lemma",
            "code": "theorem Nat.long_lemma " + " ".join(f"(x{i} : ℕ)" for i in range(12)) + " : x0 + x1 = x1 + x0",
        }
    )

    sq8_cache = tmp_path / ".kvhawk" / "colbert_lean_v2_cache.npz"
    rr_sq8 = ColBertLeanReranker("mock-lean-colbert", quant="sq8", cache_path=sq8_cache)
    _install_synthetic_lean_encoder(rr_sq8)

    warm = rr_sq8.warm_chunks(docs)
    assert warm["total"] == 16
    assert warm["misses"] == 16
    assert warm["hits"] == 0
    assert sq8_cache.is_file()
    assert [p.name for p in sq8_cache.parent.iterdir()] == ["colbert_lean_v2_cache.npz"]

    st_sq8 = rr_sq8.cache_stats()
    assert st_sq8["quant"] == "sq8"
    assert st_sq8["bytes_per_token"] == 130
    assert st_sq8["cached_chunks"] == 16
    assert st_sq8["cached_tokens"] > 16

    with np.load(sq8_cache, allow_pickle=False) as d_sq8:
        assert d_sq8["vecs_i8"].dtype == np.int8
        assert d_sq8["scales_fp16"].dtype == np.float16
        assert d_sq8["offsets"].dtype == np.int64
        assert int(d_sq8["offsets"][0]) == 0
        assert int(d_sq8["offsets"][-1]) == d_sq8["vecs_i8"].shape[0]

    # Reload into a fresh instance -> 100% cache hits, 0 encode calls
    rr_reload = ColBertLeanReranker("mock-lean-colbert", quant="sq8", cache_path=sq8_cache)
    _install_synthetic_lean_encoder(rr_reload)
    encode_calls = 0
    orig_encode = rr_reload.encode_docs

    def _counting_encode(*args, **kwargs):
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(*args, **kwargs)

    rr_reload.encode_docs = _counting_encode  # type: ignore[method-assign]
    scores = rr_reload.score_maxsim("⊢ (s ++ t).length = s.length + t.length", docs[:8])
    assert scores is not None and scores.shape == (8,)
    assert encode_calls == 0
    assert rr_reload.cache_hits == 8
    assert rr_reload.cache_misses == 0

    # Content invalidation when one premise changes
    mod_docs = list(docs[:8])
    mod_docs[0] = {"path": "Mathlib/Data/List/Basic.lean", "full_name": "List.thm_0", "code": "theorem List.thm_0 (n : ℕ) : n * 1 = n"}
    assert lean_chunk_cache_key("mock-lean-colbert", "sq8", 512, "a") != lean_chunk_cache_key("mock-lean-colbert", "sq8", 512, "b")
    rr_reload.score_maxsim("⊢ n * 1 = n", mod_docs)
    assert encode_calls == 1
    assert rr_reload.cache_misses == 1
    assert rr_reload.cache_hits == 15

    # Compare FP16 cache size vs SQ8 cache size
    fp16_cache = tmp_path / ".kvhawk" / "colbert_lean_v2_fp16_cache.npz"
    rr_fp16 = ColBertLeanReranker("mock-lean-colbert", quant="fp16", cache_path=fp16_cache)
    _install_synthetic_lean_encoder(rr_fp16)
    rr_fp16.warm_chunks(docs)
    st_fp16 = rr_fp16.cache_stats()
    assert st_fp16["bytes_per_token"] == 256
    assert st_sq8["disk_bytes"] < st_fp16["disk_bytes"]

    # Corrupt cache recovery
    corrupt = tmp_path / "corrupt_lean.npz"
    corrupt.write_bytes(b"PK\x03\x04corrupt-truncated-zip")
    rr_corrupt = ColBertLeanReranker("mock-lean-colbert", quant="sq8", cache_path=corrupt)
    _install_synthetic_lean_encoder(rr_corrupt)
    sc_corrupt = rr_corrupt.score_maxsim("⊢ True", docs[:3])
    assert sc_corrupt is not None and sc_corrupt.shape == (3,)
    assert rr_corrupt.cache_corrupt_resets == 1

    rr_repaired = ColBertLeanReranker("mock-lean-colbert", quant="sq8", cache_path=corrupt)
    _install_synthetic_lean_encoder(rr_repaired)
    assert rr_repaired.cache_stats()["cached_chunks"] == 3
    assert rr_repaired.cache_corrupt_resets == 0


# ---------------------------------------------------------------------------
# 4. Z-score fusion modes: z50 / z25 / z75 / standalone / rrf
# ---------------------------------------------------------------------------
def test_zscore_fusion_modes() -> None:
    from kvhawk.lean_colbert_reranker import ColBertLeanReranker

    rr = ColBertLeanReranker("mock-lean-colbert", fusion_mode="z50")
    # Candidate 0: strong Stage-1 (3.0), weak ColBERT (0.20)
    # Candidate 1: weak Stage-1 (0.5), strong ColBERT (0.90)
    # Candidate 2: mid Stage-1 (2.0), mid ColBERT (0.60)
    s1 = np.array([3.0, 0.5, 2.0, 0.1], dtype=np.float64)
    cb = np.array([0.20, 0.90, 0.60, 0.10], dtype=np.float64)

    f_z25, _, _ = rr.fuse_scores(s1, cb, fusion_mode="z25")
    f_z50, _, _ = rr.fuse_scores(s1, cb, fusion_mode="z50")
    f_z75, _, _ = rr.fuse_scores(s1, cb, fusion_mode="z75")
    f_stand, _, _ = rr.fuse_scores(s1, cb, fusion_mode="standalone")
    f_rrf, _, _ = rr.fuse_scores(s1, cb, fusion_mode="rrf")

    def _z(x: np.ndarray) -> np.ndarray:
        return (x - x.mean()) / x.std()

    assert np.allclose(f_z25, 0.75 * _z(s1) + 0.25 * _z(cb))
    assert np.allclose(f_z50, 0.50 * _z(s1) + 0.50 * _z(cb))
    assert np.allclose(f_z75, 0.25 * _z(s1) + 0.75 * _z(cb))
    assert np.allclose(f_stand, cb)
    assert int(np.argmax(f_z25)) == 0  # Stage-1 dominated
    assert int(np.argmax(f_z75)) == 1  # ColBERT dominated
    assert int(np.argmax(f_stand)) == 1
    assert f_rrf.shape == (4,) and np.all(np.isfinite(f_rrf))


# ---------------------------------------------------------------------------
# 5. Workspace wiring + local dir auto-detection offline
# ---------------------------------------------------------------------------
def test_local_dir_detection_and_workspace_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvhawk.lean_colbert_reranker import ColBertLeanReranker
    from kvhawk.onnx_reranker import create_onnx_reranker, is_lean_colbert_reranker_spec
    from kvhawk.workspace import KVHawkWorkspace

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    local_dir = tmp_path / "custom_lean_colbert"
    (local_dir / "onnx").mkdir(parents=True)
    (local_dir / "colbert_config.json").write_text(
        json.dumps(
            {
                "schema": "hawktalk.hawk_colbert_lean4_v2/v1",
                "architecture": "HawkColBERTLean4V2",
                "token_dim": 128,
                "max_seq_length": 512,
            }
        ),
        encoding="utf-8",
    )
    assert is_lean_colbert_reranker_spec(local_dir)
    rr_local = create_onnx_reranker(local_dir)
    assert isinstance(rr_local, ColBertLeanReranker)
    # Missing onnx weights degrades gracefully offline
    assert rr_local.score_pairs("⊢ True", ["theorem t : True"]) is None
    assert rr_local.status == "unavailable"

    repo = tmp_path / "lean_ws"
    (repo / "Mathlib" / "Data" / "List").mkdir(parents=True)
    (repo / "Mathlib" / "Data" / "List" / "Basic.lean").write_text(
        "namespace List\n"
        "theorem length_append {α : Type u} (s t : List α) : (s ++ t).length = s.length + t.length := by simp\n"
        "end List\n",
        encoding="utf-8",
    )
    (repo / "Mathlib" / "Data" / "List" / "Notes.lean").write_text(
        "namespace List\n"
        "theorem reverse_append {α : Type u} (s t : List α) : (s ++ t).reverse = t.reverse ++ s.reverse := by simp\n"
        "end List\n",
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        reranker="hawk-colbert-lean",
        persist=True,
        watch=False,
    )
    try:
        assert isinstance(ws._reranker, ColBertLeanReranker)
        assert ws._reranker.cache_path == repo / ".kvhawk" / "colbert_lean_v2_cache.npz"
        _install_synthetic_lean_encoder(ws._reranker)

        res = ws.locate(
            "α : Type u\nxs ys : List α\n⊢ (xs ++ ys).length = xs.length + ys.length",
            top_k=4,
            expand_graph=False,
            rerank_top_k=10,
        )
        assert res["reranker_applied"] is True
        assert res["reranker_status"] == "applied"
        assert "hawk-colbert-lean" in str(res["reranker_model"])
        assert res["hits"][0]["rel_path"] == "Mathlib/Data/List/Basic.lean"
        assert "colbert_maxsim" in res["hits"][0]
        assert res["hits"][0]["fusion_mode"] == "z50"
        assert (repo / ".kvhawk" / "colbert_lean_v2_cache.npz").is_file()
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 6. Live model parity (<1e-4 FP16 & SQ8 Spearman >= 0.999) + Two-Stage E2E
#    Auto-skips cleanly if local staged models are absent.
# ---------------------------------------------------------------------------
def _find_local_lean_colbert_dir() -> Path | None:
    env_dir = os.environ.get("KVHAWK_LEAN_COLBERT_TEST_DIR")
    if env_dir:
        p = Path(env_dir).expanduser()
        if (p / "onnx" / "model_colbert_v2_fp16.onnx").is_file():
            return p
    cand = Path.home() / ".cache" / "kvhawk" / "models" / "hawk-colbert-lean4-32m-v2"
    if (cand / "onnx" / "model_colbert_v2_fp16.onnx").is_file():
        return cand
    return None


def _find_local_lean_embed_dir() -> Path | None:
    cand = Path.home() / ".cache" / "kvhawk" / "models" / "hawk-embed-lean4-32m-v2"
    if (cand / "onnx" / "model_dense_fp16.onnx").is_file():
        return cand
    return None


@pytest.mark.skipif(
    _find_local_lean_colbert_dir() is None
    or importlib.util.find_spec("onnxruntime") is None
    or importlib.util.find_spec("tokenizers") is None,
    reason="Local hawk-colbert-lean4-32m-v2 ONNX model or onnxruntime/tokenizers not installed",
)
def test_live_lean_colbert_v2_parity_and_two_stage_workspace_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kvhawk.lean_colbert_reranker import ColBertLeanReranker
    from kvhawk.workspace import KVHawkWorkspace

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cb_dir = _find_local_lean_colbert_dir()
    assert cb_dir is not None

    ref_path = cb_dir / "hawk_lean4_colbert_v2.py"
    spec = importlib.util.spec_from_file_location("hawk_lean4_colbert_v2_ref", ref_path)
    assert spec is not None and spec.loader is not None
    ref_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_mod)

    ref_engine = ref_mod.HawkLean4ColBERTv2(cb_dir)
    kv_fp16 = ColBertLeanReranker(cb_dir, quant="fp16")
    kv_sq8 = ColBertLeanReranker(cb_dir, quant="sq8", cache_path=tmp_path / "live_sq8.npz")

    # Include standard theorems and a >256-token theorem
    long_hyps = " ".join(f"(h{i} : x{i} ∈ Set.univ ∧ ∀ y : ℕ, y ≤ x{i} → y ∈ ℕ)" for i in range(28))
    premises = [
        {
            "path": "Mathlib/Data/List/Basic.lean",
            "full_name": "List.length_append",
            "code": "theorem List.length_append {α : Type u} (s t : List α) : (s ++ t).length = s.length + t.length",
        },
        {
            "path": "Mathlib/Data/List/Basic.lean",
            "full_name": "List.reverse_append",
            "code": "theorem List.reverse_append {α : Type u} (s t : List α) : (s ++ t).reverse = t.reverse ++ s.reverse",
        },
        {
            "path": "Mathlib/Data/Set/Basic.lean",
            "full_name": "Set.inter_subset_left",
            "code": "theorem Set.inter_subset_left (s t : Set α) : s ∩ t ⊆ s",
        },
        {
            "path": "Mathlib/Data/Real/Basic.lean",
            "full_name": "Real.sqrt_mul",
            "code": "theorem Real.sqrt_mul {x : ℝ} (hx : 0 ≤ x) (y : ℝ) : Real.sqrt (x * y) = Real.sqrt x * Real.sqrt y",
        },
        {
            "path": "Mathlib/Algebra/BigOperators/Group/Finset.lean",
            "full_name": "Finset.sum_nonneg",
            "code": "theorem Finset.sum_nonneg {ι : Type*} (s : Finset ι) (f : ι → ℝ) : (∀ i ∈ s, 0 ≤ f i) → 0 ≤ ∑ i ∈ s, f i",
        },
        {
            "path": "Mathlib/Data/Nat/Basic.lean",
            "full_name": "Nat.long_chain_lemma",
            "code": f"theorem Nat.long_chain_lemma {long_hyps} : x0 + x1 = x1 + x0",
        },
    ]
    long_q_hyps = "\n".join(f"h{i} : x{i} ∈ Set.univ ∧ ∀ y : ℕ, y ≤ x{i} → y ∈ ℕ" for i in range(25))
    queries = [
        ("α : Type u\nxs ys : List α\n⊢ (xs ++ ys).length = xs.length + ys.length", "List.goal", "Mathlib/Data/List/Basic.lean", 0),
        ("s t : Set α\n⊢ s ∩ t ⊆ s", "Set.goal", "Mathlib/Data/Set/Basic.lean", 2),
        (f"{long_q_hyps}\n⊢ x0 + x1 = x1 + x0", "Nat.long_goal", "Mathlib/Data/Nat/Basic.lean", 5),
    ]

    ref_docs_fp16 = ref_engine.encode_docs(premises, index_dtype="fp16")
    kv_docs_fp16 = kv_fp16.encode_docs(premises, index_dtype="fp16")
    assert len(ref_docs_fp16) == len(kv_docs_fp16)
    for r_d, k_d in zip(ref_docs_fp16, kv_docs_fp16):
        assert r_d.shape == k_d.shape
        assert float(np.max(np.abs(r_d.astype(np.float32) - k_d.astype(np.float32)))) < 1e-4

    max_score_diff = 0.0
    for q_txt, thm, fp, exp_idx in queries:
        rq_e, rq_w = ref_engine.encode_query(q_txt, theorem_full_name=thm, file_path=fp)
        kq_e, kq_w = kv_fp16.encode_query(q_txt, theorem_full_name=thm, file_path=fp)
        assert float(np.max(np.abs(rq_e - kq_e))) < 1e-4
        assert float(np.max(np.abs(rq_w - kq_w))) < 1e-4

        ref_sc = ref_engine.score_candidates(rq_e, rq_w, ref_docs_fp16, index_dtype="fp16")
        kv_sc_fp16 = kv_fp16.score_maxsim(q_txt, premises, theorem_full_name=thm, file_path=fp)
        kv_sc_sq8 = kv_sq8.score_maxsim(q_txt, premises, theorem_full_name=thm, file_path=fp)
        assert kv_sc_fp16 is not None and kv_sc_sq8 is not None

        max_score_diff = max(max_score_diff, float(np.max(np.abs(ref_sc - kv_sc_fp16))))
        assert float(np.max(np.abs(ref_sc - kv_sc_fp16))) < 1e-4
        assert _spearman(ref_sc, kv_sc_sq8) >= 0.999
        assert int(np.argmax(kv_sc_fp16)) == exp_idx
        assert int(np.argmax(kv_sc_sq8)) == exp_idx

    # Two-stage KVHawkWorkspace E2E (if Stage-1 v2 embedder is also staged locally)
    embed_dir = _find_local_lean_embed_dir()
    if embed_dir is not None:
        ws_repo = tmp_path / "live_two_stage_ws"
        ws_repo.mkdir()
        for idx, p in enumerate(premises):
            rel = f"corpus/{idx:02d}__{p['full_name'].replace('.', '_')}.lean"
            (ws_repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (ws_repo / rel).write_text(
                f"-- source: {p['path']} | sym: {p['full_name']}\n{p['code']} := by sorry\n",
                encoding="utf-8",
            )
        ws = KVHawkWorkspace(
            repo_path=ws_repo,
            mode="hybrid_cpu",
            dense_model=str(embed_dir),
            reranker=str(cb_dir),
            persist=True,
            watch=False,
            secret_firewall=False,
        )
        try:
            res1 = ws.locate(queries[0][0], top_k=5, expand_graph=False, rerank_top_k=12)
            assert res1["reranker_applied"] is True
            assert "List_length_append" in res1["hits"][0]["rel_path"]
            assert (ws_repo / ".kvhawk" / "colbert_lean_v2_cache.npz").is_file()
            misses_after_first = ws._reranker.cache_misses
            assert misses_after_first > 0

            res2 = ws.locate(queries[1][0], top_k=5, expand_graph=False, rerank_top_k=12)
            assert res2["reranker_applied"] is True
            assert "Set_inter_subset_left" in res2["hits"][0]["rel_path"]
            assert ws._reranker.cache_misses == misses_after_first
            assert ws._reranker.cache_hits > 0
        finally:
            ws.close()
