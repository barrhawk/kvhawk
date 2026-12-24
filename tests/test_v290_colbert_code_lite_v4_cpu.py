"""Deterministic Zero-PyTorch CPU tests + optional live parity/integration for ColBERT-Lite v4."""
from __future__ import annotations

import importlib.abc
import importlib.util
import json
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


def _install_synthetic_encoder(reranker: Any, dim: int) -> None:
    """Patch `ensure_loaded` and `_encode_raw` on a `ColBertCodeReranker` for offline unit tests."""
    reranker._sess = object()
    reranker._query_tok = object()
    reranker._chunk_tok = object()
    reranker.last_status = "ready"

    def _fake_ensure_loaded() -> bool:
        return True

    def _fake_encode_raw(texts: list[str], *, use_query_tok: bool) -> np.ndarray:
        del use_query_tok
        out = np.zeros((len(texts), 4, 128), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            # Deterministic semantic buckets across 4 views
            if any(k in low for k in ("jwt", "hmac", "signature", "token")):
                out[i, :, 0] = 1.0
                out[i, :, 4] = 0.6
            elif any(k in low for k in ("backoff", "retry", "exponential", "5xx")):
                out[i, :, 1] = 1.0
                out[i, :, 5] = 0.6
            elif any(k in low for k in ("quota", "sliding", "cap", "limit")):
                out[i, :, 2] = 1.0
                out[i, :, 6] = 0.6
            else:
                out[i, :, 3] = 1.0
            # Tie-breaker micro-variation from length/hash
            out[i, :, 10] = (len(low) % 17) * 0.01
            norms = np.linalg.norm(out[i], axis=-1, keepdims=True)
            out[i] = out[i] / np.maximum(norms, 1e-9)
        return out

    reranker.ensure_loaded = _fake_ensure_loaded
    reranker._encode_raw = _fake_encode_raw
    assert reranker.dim == dim


# ---------------------------------------------------------------------------
# 1. 4-view splitter, candidate formatting, edge-case safety
# ---------------------------------------------------------------------------
def test_4view_splitting_and_candidate_formatting() -> None:
    from kvhawk.colbert_reranker import (
        VIEW_NAMES,
        format_colbert_candidate,
        split_code_4views,
    )

    py_src = '''# file: src/auth/jwt.py | sym: verify_jwt
import hmac
import hashlib

def verify_jwt(token: str, secret: bytes) -> dict:
    """Validate HS256 JWT token signature."""
    if "." not in token:
        raise ValueError("Malformed token")
    return {"ok": True}
'''
    views = split_code_4views(py_src)
    assert tuple(views.keys()) == VIEW_NAMES
    assert views["signature"].startswith("[SIG] ")
    assert "file:src/auth/jwt.py" in views["signature"]
    assert "def verify_jwt(token, secret) -> dict" in views["signature"]
    assert views["docstring"].startswith("[DOC] ")
    assert "Validate HS256 JWT token signature." in views["docstring"]
    assert views["imports_types"].startswith("[IMP] ")
    assert "hmac" in views["imports_types"]
    assert "token:str" in views["imports_types"]
    assert views["body_errors"].startswith("[BODY] ")
    assert "ValueError" in views["body_errors"]

    go_src = '''package netutil
import "net/http"
// RetryBackoff retries transient 5xx responses.
func RetryBackoff(req *http.Request) error {
    return nil
}'''
    go_views = split_code_4views(go_src)
    assert "func RetryBackoff" in go_views["signature"]
    assert "RetryBackoff retries transient 5xx" in go_views["docstring"]
    assert 'import "net/http"' in go_views["imports_types"]

    # Edge cases: empty, NUL bytes, lone UTF-8 surrogates
    for nasty in ("", "   \n\t ", "def f():\x00return 'αβγ'", "def s():\n    return '\ud800\udfff'\n"):
        v = split_code_4views(nasty)
        assert set(v.keys()) == set(VIEW_NAMES)
        assert all(isinstance(val, str) and len(val) > 0 for val in v.values())

    # format_colbert_candidate preserves clean AST-parseable body + # file header
    formatted = format_colbert_candidate(
        {
            "rel_path": "src/auth/jwt.py",
            "symbol_name": "verify_jwt",
            "enclosing_scope": "AuthService",
            "text": "/* === FILE: src/auth/jwt.py:1-8 === */\ndef verify_jwt(token: str) -> bool:\n    return True\n",
        }
    )
    assert formatted.startswith("# file: src/auth/jwt.py | sym: AuthService.verify_jwt\n")
    assert "/* === FILE:" not in formatted
    v_fmt = split_code_4views(formatted)
    assert "def verify_jwt(token) -> bool" in v_fmt["signature"]


# ---------------------------------------------------------------------------
# 2. Content-hashed lazy disk cache: hit/miss, atomic save, invalidation,
#    corrupt cache recovery, 64d vs 128d disk footprint, warm_chunks()
# ---------------------------------------------------------------------------
def test_lazy_disk_cache_invalidation_corrupt_recovery_and_matryoshka_sizes(tmp_path: Path) -> None:
    from kvhawk.colbert_reranker import ColBertCodeReranker, chunk_cache_key

    cands = [f"def fn_{i}(x: int) -> int:\n    return x + {i}\n" for i in range(40)]

    # 128d cache (1,024 B/chunk FP16 payload)
    cache_128 = tmp_path / ".kvhawk" / "colbert_code_v4_cache.npz"
    rr_128 = ColBertCodeReranker("mock-colbert-v4", dim=128, cache_path=cache_128)
    _install_synthetic_encoder(rr_128, 128)

    warm_res = rr_128.warm_chunks(cands)
    assert warm_res["total"] == 40
    assert warm_res["misses"] == 40
    assert warm_res["hits"] == 0
    assert cache_128.is_file()
    # No stray temp files left behind after atomic replace
    assert [p.name for p in cache_128.parent.iterdir()] == ["colbert_code_v4_cache.npz"]

    stats_128 = rr_128.cache_stats()
    assert stats_128["bytes_per_chunk_fp16"] == 1024
    assert stats_128["cached_chunks"] == 40

    # Reload into a fresh instance -> 100% cache hits, 0 misses
    rr_128_reload = ColBertCodeReranker("mock-colbert-v4", dim=128, cache_path=cache_128)
    _install_synthetic_encoder(rr_128_reload, 128)
    encode_calls = 0
    orig_encode_chunks = rr_128_reload.encode_chunks

    def _counting_encode(*args, **kwargs):
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode_chunks(*args, **kwargs)

    rr_128_reload.encode_chunks = _counting_encode  # type: ignore[method-assign]
    scores = rr_128_reload.score_maxsim("verify jwt signature", cands[:10])
    assert scores is not None and scores.shape == (10,)
    assert encode_calls == 0
    assert rr_128_reload.cache_hits == 10
    assert rr_128_reload.cache_misses == 0

    # Content invalidation when candidate text changes
    modified = list(cands[:10])
    modified[0] = "def verify_jwt_modified(token: str):\n    raise ValueError('bad')\n"
    assert chunk_cache_key("mock-colbert-v4", 128, modified[0]) != chunk_cache_key("mock-colbert-v4", 128, cands[0])
    rr_128_reload.score_maxsim("verify jwt signature", modified)
    assert encode_calls == 1
    assert rr_128_reload.cache_misses == 1
    assert rr_128_reload.cache_hits == 19  # 10 + 9

    # 64d Matryoshka cache (512 B/chunk FP16 payload)
    cache_64 = tmp_path / ".kvhawk" / "colbert_code_v4_d64_cache.npz"
    rr_64 = ColBertCodeReranker("mock-colbert-v4", dim=64, cache_path=cache_64)
    _install_synthetic_encoder(rr_64, 64)
    rr_64.warm_chunks(cands)
    stats_64 = rr_64.cache_stats()
    assert stats_64["bytes_per_chunk_fp16"] == 512
    assert stats_64["disk_bytes"] < stats_128["disk_bytes"]
    with np.load(cache_128, allow_pickle=False) as d128, np.load(cache_64, allow_pickle=False) as d64:
        # 40 initial warmed chunks + 1 modified chunk = 41 cached entries in cache_128
        assert d128["vecs"].dtype == np.float16 and d128["vecs"].nbytes == 41 * 1024
        assert d64["vecs"].dtype == np.float16 and d64["vecs"].nbytes == 40 * 512

    # Corrupt / truncated cache file must recover cleanly without crashing
    corrupt_path = tmp_path / "corrupt_cache.npz"
    corrupt_path.write_bytes(b"PK\x03\x04truncated-corrupt-zip-bytes")
    rr_corrupt = ColBertCodeReranker("mock-colbert-v4", dim=128, cache_path=corrupt_path)
    _install_synthetic_encoder(rr_corrupt, 128)
    res_corrupt = rr_corrupt.score_maxsim("verify jwt", cands[:3])
    assert res_corrupt is not None and res_corrupt.shape == (3,)
    assert rr_corrupt.cache_corrupt_resets == 1
    # Saving repairs the cache on disk
    rr_repaired = ColBertCodeReranker("mock-colbert-v4", dim=128, cache_path=corrupt_path)
    _install_synthetic_encoder(rr_repaired, 128)
    assert rr_repaired.cache_stats()["cached_chunks"] == 3
    assert rr_repaired.cache_corrupt_resets == 0


# ---------------------------------------------------------------------------
# 3. Fusion modes: standalone vs rrf vs adaptive
# ---------------------------------------------------------------------------
def test_fusion_modes_standalone_rrf_adaptive() -> None:
    from kvhawk.colbert_reranker import ColBertCodeReranker

    rr = ColBertCodeReranker("mock-colbert-v4", dim=128, fusion_mode="adaptive")

    # Case A: Stage-1 lexical ranking is weak/misleading:
    # Distractor D (idx 0) ranked #1 by Stage-1, low ColBERT MaxSim (0.35 -> prob ~0.007)
    # True target T (idx 4) ranked #5 by Stage-1, strong ColBERT MaxSim (0.80 -> prob ~0.90)
    # Semi-related S (idx 1) ranked #2 by Stage-1, ColBERT MaxSim (0.45 -> prob ~0.03)
    stage1_weak = [1.05, 1.02, 1.01, 1.00, 0.99]
    cb_strong = [0.35, 0.45, 0.30, 0.25, 0.80]

    f_standalone, _, _ = rr.fuse_scores(stage1_weak, cb_strong, fusion_mode="standalone")
    f_rrf, _, _ = rr.fuse_scores(stage1_weak, cb_strong, fusion_mode="rrf")
    f_adaptive, _, _ = rr.fuse_scores(stage1_weak, cb_strong, fusion_mode="adaptive")
    assert int(np.argmax(f_standalone)) == 4
    assert int(np.argmax(f_adaptive)) == 4
    assert int(np.argmax(f_rrf)) == 1  # fixed RRF gets fooled by Stage-1 rank 2!

    # Adversarial check where Stage-1 puts semi-related D at #1 and T at #15 while D is ColBERT #2
    # with much lower Platt prob (0.45 -> ~0.03 vs 0.72 -> ~0.71): fixed RRF gets fooled, adaptive wins!
    s1_adv = [10.0] + [5.0 - 0.1 * i for i in range(13)] + [1.0]
    cb_adv = [0.45] + [0.20] * 13 + [0.72]
    adv_rrf, _, _ = rr.fuse_scores(s1_adv, cb_adv, fusion_mode="rrf")
    adv_adap, _, _ = rr.fuse_scores(s1_adv, cb_adv, fusion_mode="adaptive")
    assert int(np.argmax(adv_rrf)) == 0  # fixed RRF dragged down by Stage-1 #1
    assert int(np.argmax(adv_adap)) == 14  # adaptive preserves strong ColBERT hit!

    # Case B: Stage-1 is confident (clear margin + plausible ColBERT score) and ColBERT is nearly tied
    # idx 0 has Stage-1=10.0 (rank 1) and ColBERT=0.64; idx 1 has Stage-1=1.0 (rank 4) and ColBERT=0.65
    s1_conf = [10.0, 1.0, 4.0, 3.0]
    cb_tied = [0.64, 0.65, 0.30, 0.20]
    conf_adap, _, _ = rr.fuse_scores(s1_conf, cb_tied, fusion_mode="adaptive")
    conf_stand, _, _ = rr.fuse_scores(s1_conf, cb_tied, fusion_mode="standalone")
    assert int(np.argmax(conf_stand)) == 1
    assert int(np.argmax(conf_adap)) == 0  # preserves Stage-1 lift when Stage-1 is confident


# ---------------------------------------------------------------------------
# 4. Preset wiring, factory dispatch, offline missing-path fallback, Workspace
# ---------------------------------------------------------------------------
def test_preset_dispatch_and_workspace_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvhawk.colbert_reranker import ColBertCodeReranker
    from kvhawk.onnx_reranker import (
        ONNX_RERANKER_METADATA,
        ONNX_RERANKER_PRESETS,
        OnnxCrossEncoderReranker,
        create_onnx_reranker,
        is_colbert_reranker_spec,
    )
    from kvhawk.workspace import KVHawkWorkspace

    for key in ("hawk-code", "hawk-colbert-code", "colbert-lite"):
        assert ONNX_RERANKER_PRESETS[key][0] == "hawktalktech/hawk-colbert-code-lite-v4"
        assert ONNX_RERANKER_METADATA[key]["kind"] == "colbert_4view"
        assert ONNX_RERANKER_METADATA[key]["onnx_file"] == "onnx/model_fp16.onnx"
        assert is_colbert_reranker_spec(key)

    assert not is_colbert_reranker_spec("minilm")
    assert not is_colbert_reranker_spec("bge-base")
    assert isinstance(create_onnx_reranker("minilm"), OnnxCrossEncoderReranker)
    assert isinstance(create_onnx_reranker("bge-base"), OnnxCrossEncoderReranker)
    assert isinstance(create_onnx_reranker("hawk-colbert-code"), ColBertCodeReranker)

    # Local directory detection via config.json schema
    local_dir = tmp_path / "local_colbert_dir"
    (local_dir / "onnx").mkdir(parents=True)
    (local_dir / "config.json").write_text(
        json.dumps({"schema": "hawktalk.hawk_colbert_code_lite_v4/v1", "architecture": "HawkEmbedColBERTLite"}),
        encoding="utf-8",
    )
    assert is_colbert_reranker_spec(local_dir)
    rr_local = create_onnx_reranker(local_dir)
    assert isinstance(rr_local, ColBertCodeReranker)
    # Missing onnx weights degrades gracefully without network calls
    assert rr_local.score_pairs("jwt", ["def f(): pass"]) is None
    assert rr_local.status == "unavailable"

    # Workspace wiring with synthetic ColBertCodeReranker + persisted cache path
    repo = tmp_path / "ws_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "notes.py").write_text(
        '"""Token signature legacy docs."""\n'
        'def describe_signature() -> str:\n'
        '    return "verify jwt token signature notes"\n',
        encoding="utf-8",
    )
    (repo / "src" / "auth_jwt.py").write_text(
        '"""JWT HS256 verifier."""\n'
        "import hmac\n"
        "def verify_jwt_signature(token: str, secret: bytes) -> bool:\n"
        '    """Verify HS256 JWT token signature."""\n'
        "    return bool(hmac)\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("KVHAWK_OFFLINE", "1")
    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        reranker="hawk-colbert-code",
        persist=True,
        watch=False,
    )
    try:
        assert isinstance(ws._reranker, ColBertCodeReranker)
        assert ws._reranker.cache_path == repo / ".kvhawk" / "colbert_code_v4_cache.npz"
        _install_synthetic_encoder(ws._reranker, 128)

        res = ws.locate("verify jwt token signature", top_k=4, expand_graph=False)
        assert res["reranker_applied"] is True
        assert res["reranker_status"] == "applied"
        assert "hawk-colbert-code" in str(res["reranker_model"])
        assert res["hits"][0]["rel_path"] == "src/auth_jwt.py"
        assert "colbert_maxsim" in res["hits"][0]
        assert res["hits"][0]["fusion_mode"] == "adaptive"
        assert (repo / ".kvhawk" / "colbert_code_v4_cache.npz").is_file()
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 5. Live model parity (< 1e-4 vs hawk_colbert_infer.py) & Workspace E2E
#    Auto-skips cleanly if local model directory is absent in CI.
# ---------------------------------------------------------------------------
def _find_local_colbert_dir() -> Path | None:
    import os

    env_dir = os.environ.get("KVHAWK_COLBERT_TEST_DIR")
    if env_dir:
        p = Path(env_dir).expanduser()
        if (p / "onnx" / "model_fp16.onnx").is_file():
            return p
    cand = Path.home() / ".cache" / "kvhawk" / "models" / "hawk-colbert-code-lite-v4"
    if (cand / "onnx" / "model_fp16.onnx").is_file():
        return cand
    return None


@pytest.mark.skipif(
    _find_local_colbert_dir() is None
    or importlib.util.find_spec("onnxruntime") is None
    or importlib.util.find_spec("tokenizers") is None,
    reason="Local hawk-colbert-code-lite-v4 ONNX model or onnxruntime/tokenizers not installed",
)
def test_live_colbert_v4_parity_and_workspace_e2e(tmp_path: Path) -> None:
    from kvhawk.colbert_reranker import ColBertCodeReranker, split_code_4views
    from kvhawk.workspace import KVHawkWorkspace

    model_dir = _find_local_colbert_dir()
    assert model_dir is not None

    infer_path = model_dir / "hawk_colbert_infer.py"
    spec = importlib.util.spec_from_file_location("hawk_colbert_infer_ref", infer_path)
    assert spec is not None and spec.loader is not None
    ref_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_mod)

    ref_engine = ref_mod.ColBERTLiteONNX(model_dir)
    kv_engine = ColBertCodeReranker(model_dir, dim=128)
    kv_engine_64 = ColBertCodeReranker(model_dir, dim=64)

    samples = [
        '''# file: src/jwt.py | sym: verify_jwt
import hmac, hashlib
def verify_jwt(token: str, secret: bytes) -> dict:
    """Validate HS256 JWT token signature."""
    if "." not in token:
        raise ValueError("Malformed JWT")
    return {"ok": True}
''',
        '''package netutil
import ("context"; "net/http")
// DoWithBackoff retries 5xx responses with context cancellation.
func DoWithBackoff(ctx context.Context, client *http.Client) error {
    return ctx.Err()
}
''',
        '''export function debounce(fn, waitMs) {
  let timerId = null;
  return (...args) => {
    clearTimeout(timerId);
    timerId = setTimeout(() => fn(...args), waitMs);
  };
}
''',
    ]
    queries = [
        "verify HS256 JWT token signature in Python",
        "retry HTTP requests with context cancellation in Go",
        "debounce JavaScript callback with setTimeout",
    ]

    for s in samples:
        assert split_code_4views(s) == ref_mod.split_code_4views(s)

    ref_vecs = ref_engine.encode_chunks(samples, dim=128)
    kv_vecs = kv_engine.encode_chunks(samples, dim=128)
    assert float(np.max(np.abs(ref_vecs - kv_vecs))) < 1e-4

    ref_vecs_64 = ref_engine.encode_chunks(samples, dim=64)
    kv_vecs_64 = kv_engine_64.encode_chunks(samples, dim=64)
    assert float(np.max(np.abs(ref_vecs_64 - kv_vecs_64))) < 1e-4

    for idx, q in enumerate(queries):
        ref_q = ref_engine.encode_query(q, dim=128)
        kv_q = kv_engine.encode_query(q, dim=128)
        assert float(np.max(np.abs(ref_q - kv_q))) < 1e-4
        ref_scores = ref_mod.maxsim(ref_q, ref_vecs)
        kv_scores = kv_engine.score_maxsim(q, samples)
        assert kv_scores is not None
        assert float(np.max(np.abs(ref_scores - kv_scores))) < 1e-4
        assert int(np.argmax(kv_scores)) == idx

    # Live KVHawkWorkspace E2E across Python + Go + JS fixture
    repo = tmp_path / "live_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "jwt_auth.py").write_text(samples[0], encoding="utf-8")
    (repo / "src" / "retry_http.go").write_text(samples[1], encoding="utf-8")
    (repo / "src" / "debounce.js").write_text(samples[2], encoding="utf-8")
    (repo / "src" / "notes_distractor.py").write_text(
        '"""Verify HS256 JWT token signature debounce retry notes."""\n'
        'NOTES = "verify HS256 JWT token signature in Python"\n',
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        reranker=str(model_dir),
        persist=True,
        watch=False,
    )
    try:
        res1 = ws.locate("verify HS256 JWT token signature in Python", top_k=4, expand_graph=False)
        assert res1["reranker_applied"] is True
        assert res1["hits"][0]["rel_path"] == "src/jwt_auth.py"
        cache_file = repo / ".kvhawk" / "colbert_code_v4_cache.npz"
        assert cache_file.is_file()
        assert ws._reranker.cache_misses > 0

        # Second call hits cached chunks directly (0 new misses)
        misses_before = ws._reranker.cache_misses
        res2 = ws.locate("retry HTTP requests with context cancellation in Go", top_k=4, expand_graph=False)
        assert res2["reranker_applied"] is True
        assert res2["hits"][0]["rel_path"] == "src/retry_http.go"
        assert ws._reranker.cache_misses == misses_before
        assert ws._reranker.cache_hits > 0
    finally:
        ws.close()
