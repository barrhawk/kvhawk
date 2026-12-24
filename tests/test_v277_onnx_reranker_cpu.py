"""Deterministic Zero-PyTorch CPU tests for Step 1 ONNX Cross-Encoder Reranker & Git-Commit Eval."""
from __future__ import annotations

import importlib.abc
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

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


def _build_rerank_test_repo(root: Path) -> Path:
    repo = root / "rerank_repo"
    (repo / "src").mkdir(parents=True, exist_ok=True)

    # Distractor shares high-frequency keywords ("token", "budget", "limit", "check")
    (repo / "src" / "legacy_notes.py").write_text(
        '"""Token budget limit check notes and legacy validation constants."""\n\n'
        "def describe_token_budget_limit() -> str:\n"
        '    """Token budget limit check overview for operators."""\n'
        '    return "token budget limit check token budget limit check"\n',
        encoding="utf-8",
    )

    # True implementation for semantic/concept query ("enforce sliding window quota cap")
    (repo / "src" / "quota_enforcer.py").write_text(
        '"""Sliding window quota cap enforcement."""\n\n'
        "class QuotaCapViolation(Exception):\n"
        "    pass\n\n"
        "def enforce_sliding_quota(used_units: int, window_cap: int) -> int:\n"
        '    """Reject requests that exceed the sliding window quota cap."""\n'
        "    if used_units > window_cap:\n"
        '        raise QuotaCapViolation("quota cap exceeded")\n'
        "    return window_cap - used_units\n",
        encoding="utf-8",
    )

    # Distractor for session retry backoff
    (repo / "src" / "session_docs.py").write_text(
        '"""Session retry backoff configuration defaults."""\n\n'
        "DEFAULT_RETRY_ATTEMPTS = 3\n"
        "DEFAULT_SESSION_LABEL = 'session retry backoff'\n",
        encoding="utf-8",
    )

    # True implementation for exponential jitter backoff
    (repo / "src" / "backoff_scheduler.py").write_text(
        '"""Exponential jitter delay calculator for transient reconnects."""\n\n'
        "def compute_exponential_delay(attempt: int, base_ms: int = 50) -> float:\n"
        '    """Compute bounded exponential backoff with deterministic jitter."""\n'
        "    capped = min(attempt, 6)\n"
        "    return float(base_ms * (1 << capped)) * 1.1\n",
        encoding="utf-8",
    )

    # Exact-lookup target for Lane-1 fastpath tests
    (repo / "src" / "checksum_util.py").write_text(
        '"""Deterministic checksum helper."""\n\n'
        "def compute_frame_crc32(payload: bytes) -> int:\n"
        '    """Compute frame CRC32 digest."""\n'
        "    acc = 0xFFFFFFFF\n"
        "    for b in payload:\n"
        "        acc ^= int(b)\n"
        "    return acc & 0xFFFFFFFF\n",
        encoding="utf-8",
    )
    return repo


class _SemanticMockReranker:
    """Protocol-compatible mock cross-encoder that rewards semantic/implementation matches."""

    model_id = "mock-hawk-code-reranker"

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        q_low = query.lower()
        scores: list[float] = []
        for t in texts:
            tl = t.lower()
            if "quota" in q_low and "enforce_sliding_quota" in tl:
                scores.append(6.0)
            elif ("backoff" in q_low or "reconnect" in q_low) and "compute_exponential_delay" in tl:
                scores.append(6.0)
            elif "quota" in q_low and "legacy_notes" in tl:
                scores.append(-4.0)
            elif "backoff" in q_low and "session_docs" in tl:
                scores.append(-4.0)
            else:
                scores.append(-1.0)
        return scores


# ---------------------------------------------------------------------------
# 1. Preset registry, candidate formatting, score blending, graceful fallback
# ---------------------------------------------------------------------------
def test_presets_formatting_blending_and_unavailable_fallback(tmp_path: Path) -> None:
    from kvhawk.onnx_reranker import (
        ONNX_RERANKER_METADATA,
        ONNX_RERANKER_PRESETS,
        OnnxCrossEncoderReranker,
        blend_rerank_scores,
        format_rerank_candidate,
        resolve_onnx_reranker_spec,
    )

    assert ONNX_RERANKER_PRESETS["minilm"][0] == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert ONNX_RERANKER_PRESETS["bge-base"][0] == "BAAI/bge-reranker-base"
    assert ONNX_RERANKER_PRESETS["hawk-code"][0] == "hawktalktech/hawk-colbert-code-lite-v4"
    assert ONNX_RERANKER_PRESETS["hawk-colbert-code"][0] == "hawktalktech/hawk-colbert-code-lite-v4"
    assert ONNX_RERANKER_PRESETS["colbert-lite"][0] == "hawktalktech/hawk-colbert-code-lite-v4"
    for key in ("minilm", "bge-base", "hawk-code", "hawk-colbert-code", "colbert-lite"):
        assert key in ONNX_RERANKER_METADATA
        assert ONNX_RERANKER_METADATA[key]["repo_id"] == ONNX_RERANKER_PRESETS[key][0]

    # Single-file .onnx + tokenizer.json path resolution
    model_dir = tmp_path / "custom_hawk"
    model_dir.mkdir()
    onnx_file = model_dir / "hawk_rerank_code.onnx"
    tok_file = model_dir / "tokenizer.json"
    onnx_file.write_bytes(b"not-a-real-onnx-payload")
    tok_file.write_text("{}", encoding="utf-8")

    spec = resolve_onnx_reranker_spec(str(onnx_file))
    assert spec is not None and spec[0] == str(onnx_file)
    rr_local = OnnxCrossEncoderReranker(str(onnx_file))
    resolved_tok, resolved_onnx, selected_name = rr_local._resolve_files()
    assert resolved_tok == tok_file
    assert resolved_onnx == onnx_file
    assert selected_name == "hawk_rerank_code.onnx"
    # Invalid ONNX bytes must degrade gracefully without throwing
    assert rr_local.score_pairs("query", ["cand"]) is None
    assert rr_local.status == "unavailable"

    # Missing local .onnx path must degrade gracefully with zero network calls
    missing_onnx = tmp_path / "missing" / "model.onnx"
    rr_missing = OnnxCrossEncoderReranker(str(missing_onnx))
    sample_hits = [
        {"rank": 1, "rel_path": "a.py", "symbol_name": "foo", "score": 10.0, "text": "def foo():\n    return 1\n"},
        {"rank": 2, "rel_path": "b.py", "symbol_name": "bar", "score": 5.0, "text": "def bar():\n    return 2\n"},
    ]
    unchanged = rr_missing.rerank("find bar", sample_hits, top_k=16, alpha=0.75)
    assert rr_missing.status == "unavailable"
    assert [h["rel_path"] for h in unchanged] == ["a.py", "b.py"]
    assert unchanged[0]["score"] == 10.0

    # format_rerank_candidate builds AST breadcrumb + signature + focused snippet <= max_chars
    long_body = "def enforce_sliding_quota(used_units: int, window_cap: int) -> int:\n    " + ("x = 1\n    " * 200)
    formatted = format_rerank_candidate(
        {
            "rel_path": "src/quota_enforcer.py",
            "symbol_name": "enforce_sliding_quota",
            "enclosing_scope": "QuotaManager",
            "ast_kind": "function_definition",
            "text": "/* === FILE: src/quota_enforcer.py === */\n" + long_body,
        },
        max_chars=240,
    )
    assert len(formatted) <= 240
    assert "[FILE: src/quota_enforcer.py | SYM: QuotaManager.enforce_sliding_quota]" in formatted
    assert "def enforce_sliding_quota(used_units: int, window_cap: int) -> int:" in formatted

    # blend_rerank_scores promotes higher cross-encoder logit cleanly
    blended = blend_rerank_scores(sample_hits, rerank_logits=[-4.0, 5.0], alpha=0.75)
    assert blended[0]["rel_path"] == "b.py"
    assert blended[0]["rank"] == 1
    assert blended[1]["rank"] == 2
    assert blended[0]["stage1_score"] == 5.0
    assert blended[0]["rerank_logit"] == 5.0
    assert 0.0 <= blended[0]["score"] <= 1.0


# ---------------------------------------------------------------------------
# 2. KVHawkWorkspace.locate() wiring: Recall@1/MRR lift + Rule 1 bypass + env
# ---------------------------------------------------------------------------
def test_workspace_locate_reranker_lift_and_lane1_bypass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kvhawk.workspace import KVHawkWorkspace

    repo = _build_rerank_test_repo(tmp_path)
    ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test", persist=False, watch=False)
    try:
        eval_cases = [
            (
                "token budget limit check enforce sliding window quota cap violation",
                "src/quota_enforcer.py",
            ),
            (
                "session retry backoff defaults exponential jitter delay reconnects",
                "src/backoff_scheduler.py",
            ),
        ]

        # Baseline (no reranker)
        base_rr_sum = 0.0
        base_r1 = 0
        for q, exp in eval_cases:
            res = ws.locate(q, top_k=5, expand_graph=False)
            assert res["reranker_applied"] is False
            paths = [h["rel_path"] for h in res["hits"]]
            if paths and paths[0] == exp:
                base_r1 += 1
            if exp in paths:
                base_rr_sum += 1.0 / (paths.index(exp) + 1)

        # With custom cross-encoder reranker (Protocol)
        mock_rr = _SemanticMockReranker()
        reranked_rr_sum = 0.0
        reranked_r1 = 0
        for q, exp in eval_cases:
            res = ws.locate(q, top_k=5, expand_graph=False, reranker=mock_rr, rerank_top_k=16, rerank_alpha=0.75)
            assert res["reranker_applied"] is True
            assert res["reranker_status"] == "applied"
            assert res["reranker_skipped"] is None
            assert res["reranker_model"] == "mock-hawk-code-reranker"
            assert res["reranker_ms"] >= 0.0
            paths = [h["rel_path"] for h in res["hits"]]
            if paths and paths[0] == exp:
                reranked_r1 += 1
            if exp in paths:
                reranked_rr_sum += 1.0 / (paths.index(exp) + 1)

        assert reranked_r1 >= base_r1
        assert reranked_r1 == len(eval_cases)
        assert reranked_rr_sum >= base_rr_sum
        assert reranked_rr_sum / len(eval_cases) == 1.0

        # Callable reranker also works directly
        callable_calls = 0

        def _callable_rr(q: str, texts: list[str]) -> list[float]:
            nonlocal callable_calls
            callable_calls += 1
            return [5.0 if "enforce_sliding_quota" in t else -2.0 for t in texts]

        res_fn = ws.locate(
            "how do we reject quota cap violations in sliding window",
            top_k=4,
            reranker=_callable_rr,
        )
        assert callable_calls == 1
        assert res_fn["reranker_applied"] is True
        assert res_fn["hits"][0]["rel_path"] == "src/quota_enforcer.py"

        # Rule 1 (Fast-path bypass): stacktrace `file:line` skips cross-encoder completely!
        calls_before = len(mock_rr.calls)
        res_stack = ws.locate("ValueError at src/checksum_util.py:4", top_k=4, reranker=mock_rr)
        assert res_stack["hits"][0]["rel_path"] == "src/checksum_util.py"
        assert res_stack["reranker_applied"] is False
        assert res_stack["reranker_skipped"] == "lane1_exact"
        assert res_stack["reranker_status"] == "skipped"
        assert len(mock_rr.calls) == calls_before

        # Rule 1 (Fast-path bypass): unambiguous exact symbol hit skips cross-encoder completely!
        res_sym = ws.locate("compute_frame_crc32", top_k=4, reranker=mock_rr)
        assert res_sym["hits"][0]["rel_path"] == "src/checksum_util.py"
        assert res_sym["reranker_applied"] is False
        assert res_sym["reranker_skipped"] == "lane1_exact"
        assert len(mock_rr.calls) == calls_before

        # Explicit skip_rerank_on_exact_hit=False runs reranker even on exact hit
        res_forced = ws.locate(
            "compute_frame_crc32",
            top_k=4,
            reranker=mock_rr,
            skip_rerank_on_exact_hit=False,
        )
        assert res_forced["reranker_applied"] is True
        assert len(mock_rr.calls) == calls_before + 1

        # Env var KVHAWK_RERANKER_MODEL pointing to missing file degrades gracefully
        missing_env = str(tmp_path / "env_missing.onnx")
        monkeypatch.setenv("KVHAWK_RERANKER_MODEL", missing_env)
        res_env = ws.locate("how does quota cap enforcement work", top_k=4)
        assert res_env["reranker_applied"] is False
        assert res_env["reranker_status"] == "unavailable"
        assert res_env["hits"]
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 3. Git-commit localization task miner + eval + hard-negative JSONL + CLI
# ---------------------------------------------------------------------------
def _git(repo: Path, *args: str, env_extra: dict[str, str] | None = None) -> str:
    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_NAME": "Test Author",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test Author",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
    )
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_git_commit_miner_eval_hard_negatives_and_cli_cp1252(tmp_path: Path) -> None:
    from kvhawk.git_commit_eval import mine_git_localization_tasks, run_git_localization_eval

    repo = tmp_path / "git_eval_repo"
    (repo / "src").mkdir(parents=True)
    _git(repo, "init", "-b", "main")

    # Seed baseline files
    (repo / "src" / "alpha.py").write_text("def alpha_base():\n    return 1\n", encoding="utf-8")
    (repo / "src" / "beta.py").write_text("def beta_base():\n    return 2\n", encoding="utf-8")
    (repo / "src" / "gamma.py").write_text("def gamma_base():\n    return 3\n", encoding="utf-8")
    (repo / "package-lock.json").write_text('{"lockfileVersion": 3}\n', encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "chore: initial repository scaffold")

    # Task 1: real feature commit modifying 1 file
    (repo / "src" / "ratelimit.py").write_text(
        "def enforce_token_bucket_rate_limit(tokens: int, capacity: int) -> bool:\n"
        "    return tokens <= capacity\n",
        encoding="utf-8",
    )
    _git(repo, "add", "src/ratelimit.py")
    _git(repo, "commit", "-m", "feat: add token bucket rate limit enforcement helper")

    # Noise 1: pure lockfile commit (must be skipped)
    (repo / "package-lock.json").write_text('{"lockfileVersion": 3, "rev": 2}\n', encoding="utf-8")
    _git(repo, "add", "package-lock.json")
    _git(repo, "commit", "-m", "chore(deps): update package-lock dependencies")

    # Noise 2: version bump commit (must be skipped)
    (repo / "VERSION").write_text("1.2.3\n", encoding="utf-8")
    _git(repo, "add", "VERSION")
    _git(repo, "commit", "-m", "chore(release): bump version v1.2.3")

    # Noise 3: huge refactor > 6 files (must be skipped when max_files_per_commit=6)
    for idx in range(7):
        p = repo / "src" / f"bulk_{idx}.py"
        p.write_text(f"def bulk_fn_{idx}():\n    return {idx}\n", encoding="utf-8")
    _git(repo, "add", "src")
    _git(repo, "commit", "-m", "refactor: bulk migrate seven generated modules")

    # Task 2: real bugfix commit modifying 1 file
    (repo / "src" / "auth_sig.py").write_text(
        "def verify_hmac_digest(secret: bytes, payload: bytes) -> bool:\n"
        "    return bool(secret and payload)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "src/auth_sig.py")
    _git(repo, "commit", "-m", "fix: validate hmac digest secret and payload inputs")

    # Noise 4: real merge commit (must be skipped)
    _git(repo, "checkout", "-b", "feature/side")
    (repo / "src" / "side.py").write_text("def side_fn():\n    return 9\n", encoding="utf-8")
    _git(repo, "add", "src/side.py")
    _git(repo, "commit", "-m", "feat: add side branch helper module")
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "feature/side", "-m", "Merge branch 'feature/side'")

    tasks = mine_git_localization_tasks(repo, max_commits=25, max_files_per_commit=6)
    subjects = [t["subject"] for t in tasks]
    assert "feat: add token bucket rate limit enforcement helper" in subjects
    assert "fix: validate hmac digest secret and payload inputs" in subjects
    assert "feat: add side branch helper module" in subjects
    assert not any("package-lock" in s for s in subjects)
    assert not any("bump version" in s for s in subjects)
    assert not any("bulk migrate" in s for s in subjects)
    assert not any(s.startswith("Merge ") for s in subjects)

    t_ratelimit = next(t for t in tasks if "rate limit" in t["subject"])
    assert t_ratelimit["modified_files"] == ["src/ratelimit.py"]
    assert "enforce_token_bucket_rate_limit" in t_ratelimit["modified_symbols"]

    # Run eval + hard-negative export
    hn_jsonl = tmp_path / "hard_negatives.jsonl"
    report = run_git_localization_eval(
        repo,
        max_commits=25,
        top_k=10,
        export_hard_negatives=hn_jsonl,
    )
    assert report["ok"] is True
    assert report["tasks_evaluated"] == len(tasks)
    assert 0.0 <= report["recall_at_1"] <= report["recall_at_3"] <= report["recall_at_5"] <= 1.0
    assert 0.0 <= report["mrr"] <= 1.0
    assert report["p50_ms"] >= 0.0
    assert report["p95_ms"] >= report["p50_ms"]
    assert hn_jsonl.is_file()

    rows = [json.loads(ln) for ln in hn_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == len(tasks)
    for row in rows:
        assert {"commit", "query", "positives", "hard_negatives", "candidates"}.issubset(row.keys())
        pos_set = set(row["positives"])
        assert len(row["hard_negatives"]) <= 20
        assert all(hn["rel_path"] not in pos_set for hn in row["hard_negatives"])

    # CLI execution: `kvhawk bench --git-eval --json` and cp1252 ASCII-safe card
    env_cp1252 = dict(os.environ)
    env_cp1252["PYTHONPATH"] = str(SRC_DIR)
    env_cp1252["PYTHONIOENCODING"] = "cp1252"
    env_cp1252["OPENBLAS_NUM_THREADS"] = "1"

    cli_json = subprocess.run(
        [
            sys.executable,
            "-m",
            "kvhawk.cli",
            "bench",
            str(repo),
            "--git-eval",
            "--commits",
            "10",
            "--json",
        ],
        env=env_cp1252,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_data = json.loads(cli_json.stdout)
    assert cli_data["benchmark"] == "git_eval"
    assert cli_data["tasks_evaluated"] == len(tasks)

    cli_card = subprocess.run(
        [
            sys.executable,
            "-m",
            "kvhawk.cli",
            "bench",
            str(repo),
            "--git-eval",
            "--commits",
            "10",
        ],
        env=env_cp1252,
        capture_output=True,
        text=True,
        encoding="cp1252",
        check=True,
    )
    assert "Recall@1=" in cli_card.stdout
    assert "MRR=" in cli_card.stdout


# ---------------------------------------------------------------------------
# 4. Session Caching, Platt Calibration, rank_rrf & tokenizers>=1.0 Compat
# ---------------------------------------------------------------------------
def test_step1_reranker_session_caching_platt_calibration_and_rank_rrf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    import numpy as np
    from kvhawk.onnx_embedder import _load_hf_tokenizer
    from kvhawk.onnx_reranker import OnnxCrossEncoderReranker, blend_rerank_scores
    from kvhawk.workspace import KVHawkWorkspace

    # 1. Verify rank_rrf blend mode promotes high rerank logit cleanly and keeps scores in (0, 1]
    hits = [
        {"rank": 1, "rel_path": "a.py", "symbol_name": "alpha", "score": 10.0, "text": "def alpha(): pass"},
        {"rank": 2, "rel_path": "b.py", "symbol_name": "beta", "score": 5.0, "text": "def beta(): pass"},
        {"rank": 3, "rel_path": "c.py", "symbol_name": "gamma", "score": 1.0, "text": "def gamma(): pass"},
    ]
    rrf_blended = blend_rerank_scores(hits, rerank_logits=[-3.0, 1.0, 6.0], alpha=0.8, blend_mode="rank_rrf")
    assert [h["rel_path"] for h in rrf_blended] == ["c.py", "b.py", "a.py"]
    assert [h["rank"] for h in rrf_blended] == [1, 2, 3]
    assert all(0.0 < h["score"] <= 1.0 for h in rrf_blended)

    # Platt scaling inside blend_rerank_scores: (logit - b) / T before sigmoid
    cal_blended = blend_rerank_scores(hits[:2], rerank_logits=[3.0, 5.0], alpha=0.75, platt_T=2.0, platt_b=1.0)
    assert cal_blended[0]["rerank_logit"] == pytest.approx(2.0, abs=1e-4)
    assert cal_blended[1]["rerank_logit"] == pytest.approx(1.0, abs=1e-4)

    # 2. Verify OnnxCrossEncoderReranker reads platt_T / platt_b from ONNX model metadata
    model_dir = tmp_path / "platt_rr"
    model_dir.mkdir()
    onnx_path = model_dir / "model_int8.onnx"
    tok_path = model_dir / "tokenizer.json"
    onnx_path.write_bytes(b"fake-onnx")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tok = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "quota": 2, "cap": 3}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tok_path))

    class _FakeIO:
        def __init__(self, name: str):
            self.name = name

    class _FakeMeta:
        def __init__(self, cmap: dict[str, str]):
            self.custom_metadata_map = cmap

    class _FakeOrtSession:
        load_count = 0

        def __init__(self, path, sess_options=None, providers=None):
            type(self).load_count += 1
            self._cmap = {"platt_T": "2.0", "platt_b": "1.0"}

        def get_inputs(self):
            return [_FakeIO("input_ids"), _FakeIO("attention_mask")]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_modelmeta(self):
            return _FakeMeta(self._cmap)

        def run(self, _out, feed):
            bs = feed["input_ids"].shape[0]
            # Raw logit = 5.0 -> calibrated = (5.0 - 1.0) / 2.0 = 2.0
            return [np.full((bs, 1), 5.0, dtype=np.float32)]

    import onnxruntime as ort

    monkeypatch.setattr(ort, "InferenceSession", _FakeOrtSession)

    rr = OnnxCrossEncoderReranker(str(onnx_path))
    scores = rr.score_pairs("quota", ["quota cap", "other"])
    assert scores is not None
    assert rr.platt_T == pytest.approx(2.0)
    assert rr.platt_b == pytest.approx(1.0)
    assert scores == pytest.approx([2.0, 2.0], abs=1e-5)

    # Absent platt metadata defaults safely to T=1.0, b=0.0
    class _NoMetaSession(_FakeOrtSession):
        def get_modelmeta(self):
            return _FakeMeta({})

    monkeypatch.setattr(ort, "InferenceSession", _NoMetaSession)
    rr_default = OnnxCrossEncoderReranker(str(onnx_path))
    raw_scores = rr_default.score_pairs("quota", ["quota cap"])
    assert rr_default.platt_T == pytest.approx(1.0)
    assert rr_default.platt_b == pytest.approx(0.0)
    assert raw_scores == pytest.approx([5.0], abs=1e-5)

    # 3. Verify Workspace caches Step1OnnxReranker across repeated locate(..., reranker="<path>") calls
    _FakeOrtSession.load_count = 0
    monkeypatch.setattr(ort, "InferenceSession", _FakeOrtSession)
    repo = _build_rerank_test_repo(tmp_path)
    ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test", persist=False, watch=False)
    try:
        res1 = ws.locate("enforce sliding window quota cap", top_k=4, expand_graph=False, reranker=str(onnx_path))
        res2 = ws.locate("exponential backoff reconnect delay", top_k=4, expand_graph=False, reranker=str(onnx_path))
        res3 = ws.locate("token budget limit notes", top_k=4, expand_graph=False, reranker=str(onnx_path))
        assert res1["reranker_applied"] is True
        assert res2["reranker_applied"] is True
        assert res3["reranker_applied"] is True
        assert _FakeOrtSession.load_count == 1
        assert len(ws._reranker_cache) == 1
    finally:
        ws.close()

    # 4. Verify _load_hf_tokenizer handles tokenizers >= 1.0.0 API (Truncation + .compile(), no enable_truncation)
    compiled_calls: list[dict[str, Any]] = []

    class _FakeTokV1:
        def __init__(self) -> None:
            self.truncation = None
            self.padding = "sentinel"

        @classmethod
        def from_file(cls, _path: str) -> "_FakeTokV1":
            return cls()

        def compile(self) -> dict[str, Any]:
            compiled_calls.append({"truncation": self.truncation, "padding": self.padding})
            return {"compiled": True, "truncation": self.truncation, "padding": self.padding}

    class _FakeTruncation:
        def __init__(self, max_length: int) -> None:
            self.max_length = max_length

    fake_mod = types.ModuleType("tokenizers")
    fake_mod.Tokenizer = _FakeTokV1  # type: ignore[attr-defined]
    fake_mod.Truncation = _FakeTruncation  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tokenizers", fake_mod)

    loaded = _load_hf_tokenizer(tok_path, max_tokens=192)
    assert loaded["compiled"] is True
    assert loaded["padding"] is None
    assert loaded["truncation"].max_length == 192
    assert len(compiled_calls) == 1
