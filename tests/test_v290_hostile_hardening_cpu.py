"""Regression tests for all 10 hostile adversarial audit findings on v2.9.0 (zero PyTorch)."""
from __future__ import annotations

import builtins
import importlib.abc
import json
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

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


def _install_synthetic_code_encoder(reranker: Any) -> None:
    reranker._sess = object()
    reranker._query_tok = object()
    reranker._chunk_tok = object()
    reranker.last_status = "ready"
    reranker.ensure_loaded = lambda: True

    def _fake_encode_raw(texts: list[str], *, use_query_tok: bool) -> np.ndarray:
        del use_query_tok
        out = np.zeros((len(texts), 4, 128), dtype=np.float32)
        for i, raw in enumerate(texts):
            h = sum(ord(c) for c in raw)
            out[i, :, h % 16] = 1.0
            out[i, :, (h + 3) % 16] = 0.5
            norms = np.linalg.norm(out[i], axis=-1, keepdims=True)
            out[i] = out[i] / np.maximum(norms, 1e-9)
        return out

    reranker._encode_raw = _fake_encode_raw


def _install_synthetic_lean_encoder(reranker: Any) -> None:
    reranker._sess = object()
    reranker._tok = object()
    reranker.last_status = "ready"
    reranker.ensure_loaded = lambda: True

    def _fake_encode_tokens_raw(
        texts: list[str], *, batch_size: int = 32
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        del batch_size
        embs_out: list[np.ndarray] = []
        weights_out: list[np.ndarray] = []
        for raw in texts:
            toks = [t for t in raw.split() if t][:12] or ["empty"]
            mat = np.zeros((len(toks), 128), dtype=np.float32)
            wts = np.full((len(toks),), 0.7, dtype=np.float32)
            for ti, tok in enumerate(toks):
                mat[ti, sum(ord(c) for c in tok) % 64] = 1.0
            norms = np.maximum(np.linalg.norm(mat, axis=-1, keepdims=True), 1e-12)
            embs_out.append((mat / norms).astype(np.float32))
            weights_out.append(wts)
        return embs_out, weights_out

    reranker._encode_tokens_raw = _fake_encode_tokens_raw


# ---------------------------------------------------------------------------
# Finding #1 (HIGH): Offline KVHAWK_MODEL_CACHE / ~/.cache/kvhawk/models + onnx/ fallbacks
# ---------------------------------------------------------------------------
def test_fix1_offline_model_cache_discovery_and_onnx_subdir_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kvhawk.onnx_embedder import OnnxInt8Embedder, has_local_onnx_model

    monkeypatch.setenv("KVHAWK_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # Isolate HOME / USERPROFILE and cache env vars so we strictly test KVHAWK_MODEL_CACHE and ~/.cache/kvhawk/models
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.delenv("KVHAWK_CACHE", raising=False)
    monkeypatch.delenv("KVHAWK_ONNX_CACHE", raising=False)

    # 1a. KVHAWK_MODEL_CACHE discovery for preset "lean" -> hawk-embed-lean4-32m-v2
    mc_root = tmp_path / "model_cache"
    lean_dir = mc_root / "models" / "hawk-embed-lean4-32m-v2"
    (lean_dir / "onnx").mkdir(parents=True)
    (lean_dir / "onnx" / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (lean_dir / "onnx" / "config.json").write_text('{"hidden_size": 384}', encoding="utf-8")
    (lean_dir / "onnx" / "model_dense_fp16.onnx").write_bytes(b"FAKE_FP16")

    monkeypatch.setenv("KVHAWK_MODEL_CACHE", str(mc_root))
    assert has_local_onnx_model("lean") is True
    emb = OnnxInt8Embedder(model_id="lean")
    tok_p, onnx_p, cfg_p, selected = emb._resolve_model_files(prefer_fp16_gpu=False)
    assert tok_p == lean_dir / "onnx" / "tokenizer.json"
    assert onnx_p == lean_dir / "onnx" / "model_dense_fp16.onnx"
    assert cfg_p == lean_dir / "onnx" / "config.json"
    assert selected == "onnx/model_dense_fp16.onnx"

    # 1b. ~/.cache/kvhawk/models/<dirname> discovery when KVHAWK_MODEL_CACHE is unset
    monkeypatch.delenv("KVHAWK_MODEL_CACHE", raising=False)
    home_model = fake_home / ".cache" / "kvhawk" / "models" / "hawk-embed-lean4-32m-v2"
    (home_model / "onnx").mkdir(parents=True)
    (home_model / "onnx" / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (home_model / "onnx" / "model_dense_fp16.onnx").write_bytes(b"FAKE_HOME_FP16")
    assert has_local_onnx_model("lean") is True

    # 1c. HF download fallback to "onnx/tokenizer.json" and "onnx/config.json"
    hf_stage = tmp_path / "hf_onnx_subdir"
    hf_stage.mkdir()
    (hf_stage / "tok.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (hf_stage / "cfg.json").write_text('{"hidden_size": 384}', encoding="utf-8")
    (hf_stage / "m.onnx").write_bytes(b"FAKE_HF")

    def _fake_hf(repo_id: str, filename: str, local_files_only: bool = False) -> str:
        assert repo_id == "custom-org/custom-onnx-repo"
        if filename == "onnx/tokenizer.json":
            return str(hf_stage / "tok.json")
        if filename == "onnx/config.json":
            return str(hf_stage / "cfg.json")
        if filename in ("onnx/model_quantized.onnx", "onnx/model.onnx", "model.onnx"):
            return str(hf_stage / "m.onnx")
        raise FileNotFoundError(filename)

    emb_hf = OnnxInt8Embedder(model_id="custom-org/custom-onnx-repo")
    with mock.patch("huggingface_hub.hf_hub_download", side_effect=_fake_hf):
        tok_dl, onnx_dl, cfg_dl, _ = emb_hf._resolve_model_files(prefer_fp16_gpu=False)
    assert tok_dl == hf_stage / "tok.json"
    assert cfg_dl == hf_stage / "cfg.json"
    assert onnx_dl == hf_stage / "m.onnx"


# ---------------------------------------------------------------------------
# Finding #2 (HIGH): Read-only (0o555) cache dir preserves availability & vectors
# ---------------------------------------------------------------------------
def test_fix2_readonly_cache_dir_does_not_fail_or_disable_colbert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kvhawk.colbert_reranker import ColBertCodeReranker
    from kvhawk.lean_colbert_reranker import ColBertLeanReranker

    ro_dir_code = tmp_path / "ro_code_cache"
    ro_dir_code.mkdir()

    ro_dir_lean = tmp_path / "ro_lean_cache"
    ro_dir_lean.mkdir()

    if os.name != "nt":
        ro_dir_code.chmod(0o555)
        ro_dir_lean.chmod(0o555)
    else:
        # Windows NTFS ignores POSIX 0o555 for owner writes; simulate the exact PermissionError on cache write.
        real_open = builtins.open
        ro_roots = (ro_dir_code.resolve(), ro_dir_lean.resolve())

        def _deny_ro_write(file: Any, mode: str = "r", *args: Any, **kwargs: Any):
            if isinstance(file, (str, os.PathLike)) and any(m in mode for m in ("w", "a", "x", "+")):
                try:
                    resolved = Path(file).resolve()
                    if any(resolved == r or r in resolved.parents for r in ro_roots):
                        raise PermissionError(f"Simulated read-only cache dir write blocked: {file}")
                except PermissionError:
                    raise
                except OSError:
                    pass
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", _deny_ro_write)

    try:
        rr_code = ColBertCodeReranker(
            "mock-code", cache_path=ro_dir_code / "colbert_code_v4_cache.npz", auto_save_cache=True
        )
        _install_synthetic_code_encoder(rr_code)
        hits = [
            {"rel_path": "a.py", "symbol_name": "foo", "score": 2.0, "text": "def foo(): return 1"},
            {"rel_path": "b.py", "symbol_name": "bar", "score": 1.0, "text": "def bar(): return 2"},
        ]
        res_code = rr_code.rerank("foo", hits, top_k=2)
        assert rr_code.is_available is True
        assert rr_code.last_status == "applied"
        assert rr_code.auto_save_cache is False
        assert rr_code.cache_save_errors == 1
        assert len(res_code) == 2
        assert rr_code.cache_stats()["cached_chunks"] == 2

        rr_lean = ColBertLeanReranker(
            "mock-lean", cache_path=ro_dir_lean / "colbert_lean_v2_cache.npz", auto_save_cache=True
        )
        _install_synthetic_lean_encoder(rr_lean)
        lean_hits = [
            {"rel_path": "A.lean", "symbol_name": "Nat.add", "score": 2.0, "text": "theorem add : True"},
            {"rel_path": "B.lean", "symbol_name": "Nat.mul", "score": 1.0, "text": "theorem mul : True"},
        ]
        res_lean = rr_lean.rerank("⊢ True", lean_hits, top_k=2)
        assert rr_lean.is_available is True
        assert rr_lean.last_status == "applied"
        assert rr_lean.auto_save_cache is False
        assert rr_lean.cache_save_errors == 1
        assert len(res_lean) == 2
        assert rr_lean.cache_stats()["cached_chunks"] == 2
    finally:
        if os.name != "nt":
            ro_dir_code.chmod(0o755)
            ro_dir_lean.chmod(0o755)


# ---------------------------------------------------------------------------
# Finding #3 (HIGH): cli search --use-daemon --reranker + server /v1/search + pull_onnx_model
# ---------------------------------------------------------------------------
def test_fix3_cli_daemon_reranker_server_search_and_pull_presets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from kvhawk.cli import main as cli_main
    from kvhawk.ops import pull_onnx_model
    from kvhawk.server import create_server
    from kvhawk.workspace import KVHawkWorkspace

    # 3a. cli search --use-daemon --reranker forwarding
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("def verify_jwt(): return True\n", encoding="utf-8")

    captured_ensure: dict[str, Any] = {}
    captured_post: dict[str, Any] = {}

    class _FakeUDSClient:
        def __init__(self, sock_p, token=None):
            self.sock_p = sock_p
            self.token = token

        def request(self, method: str, path: str, payload: dict[str, Any]):
            captured_post["method"] = method
            captured_post["path"] = path
            captured_post["payload"] = payload
            return {"hits": [], "reranker_status": "applied"}

    def _fake_ensure_daemon(**kwargs):
        captured_ensure.update(kwargs)
        return {"started": False, "already_running": True}

    with mock.patch("kvhawk.local_daemon.ensure_local_daemon", side_effect=_fake_ensure_daemon), mock.patch(
        "kvhawk.local_daemon.UnixSocketKVHawkClient", _FakeUDSClient
    ):
        cli_main([
            "search",
            str(repo),
            "verify jwt",
            "--use-daemon",
            "--reranker",
            "hawk-colbert-code",
            "--dense-dim",
            "256",
        ])
    capsys.readouterr()
    assert captured_ensure["reranker"] == "hawk-colbert-code"
    assert captured_ensure["dense_dim"] == 256
    assert captured_post["path"] == "/v1/search"
    assert captured_post["payload"]["reranker"] == "hawk-colbert-code"

    # 3b. server.py /v1/search forwards "reranker" cleanly into ws.search -> ws.locate
    import http.client

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", secret_firewall=False)
    srv = create_server(ws, host="127.0.0.1", port=0)
    import threading

    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        port = srv.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        body = json.dumps({"query": "verify_jwt", "top_k": 3, "reranker": "off"}).encode("utf-8")
        conn.request("POST", "/v1/search", body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200
        assert data["reranker_status"] == "disabled"
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()

    # 3c. ops.pull_onnx_model resolves embedding + reranker presets with onnx/ & optional calibration files
    stage = tmp_path / "hf_pull_stage"
    stage.mkdir()
    (stage / "tok.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (stage / "cfg.json").write_text('{"schema":"test"}', encoding="utf-8")
    (stage / "platt.json").write_text('{"platt_a": 16.0, "platt_b": -10.0}', encoding="utf-8")
    (stage / "cb_cfg.json").write_text('{"token_dim": 128}', encoding="utf-8")
    (stage / "weights.onnx").write_bytes(b"MOCK_WEIGHTS")

    expected_repos = {
        "hawk-colbert-code": ("hawktalktech/hawk-colbert-code-lite-v4", "onnx/model_fp16.onnx", "onnx/tokenizer.json", "onnx/config.json"),
        "hawk-colbert-lean": ("hawktalktech/hawk-colbert-lean4-32m-v2", "onnx/model_colbert_v2_fp16.onnx", "onnx/tokenizer.json", "onnx/config.json"),
        "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "onnx/model_quantized.onnx", "tokenizer.json", "config.json"),
        "bge-base": ("BAAI/bge-reranker-base", "onnx/model_quantized.onnx", "tokenizer.json", "config.json"),
        "lean": ("hawktalktech/hawk-embed-lean4-32m-v2", "onnx/model_dense_fp16.onnx", "onnx/tokenizer.json", "onnx/config.json"),
        "lean-v2": ("hawktalktech/hawk-embed-lean4-32m-v2", "onnx/model_dense_fp16.onnx", "onnx/tokenizer.json", "onnx/config.json"),
        "lean-v1": ("hawktalktech/hawk-embed-lean4-32m", "onnx/model_dense_fp16.onnx", "onnx/tokenizer.json", "onnx/config.json"),
    }

    for preset, (exp_repo, exp_onnx, exp_tok, exp_cfg) in expected_repos.items():
        def _fake_pull_hf(repo_id: str, filename: str, cache_dir: str | None = None) -> str:
            if repo_id != exp_repo:
                raise FileNotFoundError(repo_id)
            if filename == exp_tok:
                return str(stage / "tok.json")
            if filename == exp_cfg:
                return str(stage / "cfg.json")
            if filename == exp_onnx:
                return str(stage / "weights.onnx")
            if filename == "platt_calibration.json":
                return str(stage / "platt.json")
            if filename == "colbert_config.json":
                return str(stage / "cb_cfg.json")
            raise FileNotFoundError(filename)

        with mock.patch("huggingface_hub.hf_hub_download", side_effect=_fake_pull_hf):
            rec = pull_onnx_model(preset, cache_dir=tmp_path / f"cache_{preset}")
        assert rec["model_id"] == exp_repo
        assert rec["selected_onnx"] == exp_onnx
        assert rec["config_path"] is not None
        assert rec["platt_calibration_path"] is not None
        assert rec["colbert_config_path"] is not None


# ---------------------------------------------------------------------------
# Finding #4 (MEDIUM): --dense-dim wiring & updated --reranker/--dense-model help strings
# ---------------------------------------------------------------------------
def test_fix4_dense_dim_cli_wiring_and_help_strings(tmp_path: Path) -> None:
    from kvhawk.images import KVImageStore
    from kvhawk.local_daemon import ensure_local_daemon

    import re

    # Check --help output across cli.py (build, init, run, search), cli_daily.py, mcp_server.py, server.py
    def _norm_help(txt: str) -> str:
        return re.sub(r"([a-z0-9])-\s+([a-z0-9])", r"\1-\2", " ".join(txt.split()))

    env = {"PYTHONPATH": str(SRC_DIR)}
    for cmd_args in (
        ["-m", "kvhawk.cli", "build", "--help"],
        ["-m", "kvhawk.cli", "init", "--help"],
        ["-m", "kvhawk.cli", "run", "--help"],
        ["-m", "kvhawk.cli", "search", "--help"],
        ["-m", "kvhawk.mcp_server", "--help"],
        ["-m", "kvhawk.server", "--help"],
    ):
        proc = subprocess.run(
            [sys.executable, *cmd_args],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        norm_out = _norm_help(proc.stdout)
        assert "--dense-dim" in norm_out
        assert "lean-v2" in norm_out
        assert "lean-v1" in norm_out
        if cmd_args[2] in ("run", "search") or cmd_args[1] in ("kvhawk.mcp_server", "kvhawk.server"):
            assert "hawk-colbert-code" in norm_out
            assert "hawk-colbert-lean" in norm_out

    proc_daily = subprocess.run(
        [sys.executable, "-m", "kvhawk.cli", "bench", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    norm_daily = _norm_help(proc_daily.stdout)
    assert "hawk-colbert-code" in norm_daily
    assert "hawk-colbert-lean" in norm_daily

    # Check KVImageStore.build_image accepts dense_dim and propagates vector_dim
    repo = tmp_path / "img_repo"
    repo.mkdir()
    (repo / "main.py").write_text("def hello(): return 1\n", encoding="utf-8")
    store = KVImageStore(tmp_path / "img_store")
    res = store.build_image(
        repo,
        "test-mrl:v1",
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        dense_dim=64,
        secret_firewall=False,
    )
    assert res["vector_dim"] == 64

    # Check ensure_local_daemon accepts dense_dim and forwards --dense-dim
    import inspect

    assert "dense_dim" in inspect.signature(ensure_local_daemon).parameters


# ---------------------------------------------------------------------------
# Finding #5 (MEDIUM): NaN / Inf / -Inf Stage-1 scores sanitized cleanly
# ---------------------------------------------------------------------------
def test_fix5_nonfinite_stage1_scores_sanitized_no_warnings(tmp_path: Path) -> None:
    from kvhawk.colbert_reranker import ColBertCodeReranker, FUSION_MODES
    from kvhawk.lean_colbert_reranker import ColBertLeanReranker, LEAN_FUSION_MODES

    rr_code = ColBertCodeReranker("mock-code")
    _install_synthetic_code_encoder(rr_code)
    rr_lean = ColBertLeanReranker("mock-lean")
    _install_synthetic_lean_encoder(rr_lean)

    bad_hits = [
        {"rel_path": "a.py", "symbol_name": "a", "score": float("nan"), "text": "def a(): pass"},
        {"rel_path": "b.py", "symbol_name": "b", "score": float("inf"), "text": "def b(): pass"},
        {"rel_path": "c.py", "symbol_name": "c", "score": float("-inf"), "text": "def c(): pass"},
        {"rel_path": "d.py", "symbol_name": "d", "score": 1.25, "text": "def d(): pass"},
        # Tail items with non-finite Stage-1 scores
        {"rel_path": "e.py", "symbol_name": "e", "score": float("nan"), "text": "def e(): pass"},
        {"rel_path": "f.py", "symbol_name": "f", "score": float("inf"), "text": "def f(): pass"},
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for fm in FUSION_MODES:
            res_c = rr_code.rerank("def a", bad_hits, top_k=4, fusion_mode=fm)
            dumped_c = json.dumps(res_c, allow_nan=False)
            assert "NaN" not in dumped_c and "Infinity" not in dumped_c
            fused_c, logits_c, probs_c = rr_code.fuse_scores(
                [float("nan"), float("inf"), float("-inf"), 1.0],
                [0.2, 0.5, float("nan"), 0.8],
                fusion_mode=fm,
            )
            assert np.all(np.isfinite(fused_c))
            assert np.all(np.isfinite(logits_c))
            assert np.all(np.isfinite(probs_c))

        for fm in LEAN_FUSION_MODES:
            res_l = rr_lean.rerank("⊢ True", bad_hits, top_k=4, fusion_mode=fm)
            dumped_l = json.dumps(res_l, allow_nan=False)
            assert "NaN" not in dumped_l and "Infinity" not in dumped_l
            fused_l, z_l, raw_l = rr_lean.fuse_scores(
                [float("nan"), float("inf"), float("-inf"), 1.0],
                [0.2, 0.5, float("nan"), 0.8],
                fusion_mode=fm,
            )
            assert np.all(np.isfinite(fused_l))
            assert np.all(np.isfinite(z_l))
            assert np.all(np.isfinite(raw_l))

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warns]}"


# ---------------------------------------------------------------------------
# Finding #6 (MEDIUM): Bounded LRU cache, two-instance merge, index_repo rebind
# ---------------------------------------------------------------------------
def test_fix6_bounded_lru_two_instance_merge_and_index_repo_rebind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kvhawk.colbert_reranker import ColBertCodeReranker
    from kvhawk.lean_colbert_reranker import ColBertLeanReranker
    from kvhawk.workspace import KVHawkWorkspace

    # 6a. Bounded LRU eviction via KVHAWK_COLBERT_CACHE_MAX and explicit param
    monkeypatch.setenv("KVHAWK_COLBERT_CACHE_MAX", "3")
    rr_code = ColBertCodeReranker("mock-code")
    assert rr_code.max_cache_entries == 3
    _install_synthetic_code_encoder(rr_code)
    rr_code.score_maxsim("q", ["c0", "c1", "c2", "c3", "c4"])
    assert len(rr_code._mem_cache) == 3

    rr_lean = ColBertLeanReranker("mock-lean", max_cache_entries=4)
    assert rr_lean.max_cache_entries == 4
    _install_synthetic_lean_encoder(rr_lean)
    rr_lean.score_maxsim("q", ["p0", "p1", "p2", "p3", "p4", "p5"])
    assert len(rr_lean._mem_cache) == 4
    monkeypatch.delenv("KVHAWK_COLBERT_CACHE_MAX", raising=False)

    # 6b. Two-instance merge safety (Code + Lean)
    shared_code_cache = tmp_path / "shared_code.npz"
    c_a = ColBertCodeReranker("mock-code", cache_path=shared_code_cache)
    c_b = ColBertCodeReranker("mock-code", cache_path=shared_code_cache)
    _install_synthetic_code_encoder(c_a)
    _install_synthetic_code_encoder(c_b)
    # Prime both instances so both have _disk_loaded=True before either writes
    c_a._ensure_cache_loaded()
    c_b._ensure_cache_loaded()
    c_a.score_maxsim("q", ["chunk_alpha"])
    c_b.score_maxsim("q", ["chunk_beta"])

    c_check = ColBertCodeReranker("mock-code", cache_path=shared_code_cache)
    _install_synthetic_code_encoder(c_check)
    assert c_check.cache_stats()["cached_chunks"] == 2

    shared_lean_cache = tmp_path / "shared_lean.npz"
    l_a = ColBertLeanReranker("mock-lean", cache_path=shared_lean_cache)
    l_b = ColBertLeanReranker("mock-lean", cache_path=shared_lean_cache)
    _install_synthetic_lean_encoder(l_a)
    _install_synthetic_lean_encoder(l_b)
    l_a._ensure_cache_loaded()
    l_b._ensure_cache_loaded()
    l_a.score_maxsim("q", ["theorem alpha : True"])
    l_b.score_maxsim("q", ["theorem beta : True"])

    l_check = ColBertLeanReranker("mock-lean", cache_path=shared_lean_cache)
    _install_synthetic_lean_encoder(l_check)
    assert l_check.cache_stats()["cached_chunks"] == 2

    # 6c. ws.index_repo(d2) rebinds workspace-managed ColBERT cache_path
    d1 = tmp_path / "repo_one"
    d2 = tmp_path / "repo_two"
    d1.mkdir()
    d2.mkdir()
    (d1 / "one.py").write_text("def alpha_fn(): return 1\n", encoding="utf-8")
    (d1 / "other1.py").write_text("def helper_one(): return 10\n", encoding="utf-8")
    (d2 / "two.py").write_text("def beta_fn(): return 2\n", encoding="utf-8")
    (d2 / "other2.py").write_text("def helper_two(): return 20\n", encoding="utf-8")

    ws = KVHawkWorkspace(
        repo_path=d1,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        reranker="hawk-colbert-code",
        persist=True,
        watch=False,
    )
    try:
        assert ws._reranker.cache_path == d1 / ".kvhawk" / "colbert_code_v4_cache.npz"
        _install_synthetic_code_encoder(ws._reranker)
        ws.locate("find the alpha helper function", top_k=2, expand_graph=False, rerank=True)
        assert (d1 / ".kvhawk" / "colbert_code_v4_cache.npz").is_file()

        ws.index_repo(d2)
        assert ws._reranker.cache_path == d2 / ".kvhawk" / "colbert_code_v4_cache.npz"
        assert ws._reranker.cache_stats()["cached_chunks"] == 0
        ws.locate("find the beta helper function", top_k=2, expand_graph=False, rerank=True)
        assert (d2 / ".kvhawk" / "colbert_code_v4_cache.npz").is_file()
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# Finding #7 (LOW): max_chunk_tokens included in chunk_cache_key + bumped schema
# ---------------------------------------------------------------------------
def test_fix7_max_chunk_tokens_cache_key_isolation() -> None:
    from kvhawk.colbert_reranker import CACHE_SCHEMA, ColBertCodeReranker, chunk_cache_key

    assert CACHE_SCHEMA == "kvhawk.colbert_code_v4_cache/v2"
    k32 = chunk_cache_key("m", 128, "def f(): pass", max_chunk_tokens=32)
    k128 = chunk_cache_key("m", 128, "def f(): pass", max_chunk_tokens=128)
    assert k32 != k128

    rr32 = ColBertCodeReranker("mock-code", max_chunk_tokens=32)
    rr128 = ColBertCodeReranker("mock-code", max_chunk_tokens=128)
    _install_synthetic_code_encoder(rr32)
    _install_synthetic_code_encoder(rr128)
    rr32.score_maxsim("q", ["def f(): pass"])
    rr128.score_maxsim("q", ["def f(): pass"])
    assert set(rr32._mem_cache.keys()) != set(rr128._mem_cache.keys())


# ---------------------------------------------------------------------------
# Finding #8 (LOW): Custom cache_dir does NOT nest extra .kvhawk/
# ---------------------------------------------------------------------------
def test_fix8_custom_cache_dir_no_nested_dot_kvhawk(tmp_path: Path) -> None:
    from kvhawk.workspace import KVHawkWorkspace

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "mod.py").write_text("def foo(): return 1\n", encoding="utf-8")

    custom_code_cache = tmp_path / "custom_code_cache"
    ws_code = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        reranker="hawk-colbert-code",
        persist=True,
        cache_dir=custom_code_cache,
        watch=False,
    )
    try:
        assert ws_code._reranker.cache_path == custom_code_cache / "colbert_code_v4_cache.npz"
        assert not (custom_code_cache / ".kvhawk").exists()
    finally:
        ws_code.close()

    custom_lean_cache = tmp_path / "custom_lean_cache"
    ws_lean = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        reranker="hawk-colbert-lean",
        persist=True,
        cache_dir=custom_lean_cache,
        watch=False,
    )
    try:
        assert ws_lean._reranker.cache_path == custom_lean_cache / "colbert_lean_v2_cache.npz"
        assert not (custom_lean_cache / ".kvhawk").exists()
    finally:
        ws_lean.close()


# ---------------------------------------------------------------------------
# Finding #9 (LOW): ColBertLeanReranker.encode_queries() length validation
# ---------------------------------------------------------------------------
def test_fix9_lean_encode_queries_length_validation() -> None:
    from kvhawk.lean_colbert_reranker import ColBertLeanReranker

    rr = ColBertLeanReranker("mock-lean")
    _install_synthetic_lean_encoder(rr)
    with pytest.raises(ValueError, match="theorem_names"):
        rr.encode_queries(["q1", "q2"], theorem_names=["t1"])
    with pytest.raises(ValueError, match="file_paths"):
        rr.encode_queries(["q1", "q2"], file_paths=["a.lean", "b.lean", "c.lean"])
    with pytest.raises(ValueError, match="theorem_names"):
        rr.encode_queries([], theorem_names=["t1"])


# ---------------------------------------------------------------------------
# Finding #10 (LOW): Remove stale alias + is_loaded + reranker_loaded in ws.stats()
# ---------------------------------------------------------------------------
def test_fix10_stale_alias_removed_and_is_loaded_offline_availability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kvhawk.colbert_reranker import ColBertCodeReranker
    from kvhawk.lean_colbert_reranker import ColBertLeanReranker
    from kvhawk.onnx_reranker import _PRESET_ALIASES
    from kvhawk.workspace import KVHawkWorkspace

    stale_alias = "barrhawk/" + "hawk-rerank-code-v1"
    assert stale_alias not in _PRESET_ALIASES

    # Offline with no local model cache -> is_loaded=False and is_available=False cleanly
    fake_home = tmp_path / "empty_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("KVHAWK_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("KVHAWK_MODEL_CACHE", str(tmp_path / "no_models_here"))
    monkeypatch.setenv("KVHAWK_CACHE", str(tmp_path / "no_cache_here"))

    rr_c = ColBertCodeReranker("hawktalktech/hawk-colbert-code-lite-v4")
    rr_l = ColBertLeanReranker("hawktalktech/hawk-colbert-lean4-32m-v2")
    assert rr_c.is_loaded is False
    assert rr_l.is_loaded is False
    assert rr_c.is_available is False
    assert rr_l.is_available is False

    repo = tmp_path / "ws_stats_repo"
    repo.mkdir()
    (repo / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        reranker="hawk-colbert-code",
        persist=False,
        watch=False,
    )
    try:
        st_before = ws.stats()
        assert st_before["reranker_loaded"] is False
        assert st_before["reranker_active"] is False

        _install_synthetic_code_encoder(ws._reranker)
        st_after = ws.stats()
        assert st_after["reranker_loaded"] is True
        assert st_after["reranker_active"] is True
    finally:
        ws.close()
