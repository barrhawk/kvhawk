"""Zero-PyTorch CPU unit & integration tests for KVHawk v0.6.0 Open System-1 `/v1/judge` & Gear-1 DMA."""
from __future__ import annotations

import http.client
import json
import os
import socket
import statistics
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest

from kvhawk.hop_probe import ReadOnlyHopProbe
from kvhawk.mcp_server import (
    AGENT_TOOLS_SPEC,
    SYSTEM1_TOOLS_SPEC,
    TOOLS_SPEC,
    MCPServer,
    _RemoteKVHawkClient,
)
from kvhawk.server import READ_ROUTES, create_server
from kvhawk.system1_contracts import (
    DMABlockRequest,
    EngineForwardSpec,
    JudgeEngineProtocol,
    JudgeQuestion,
    JudgeRequest,
    System1ForwardBackend,
)
from kvhawk.system1_judge import (
    System1JudgeEngine,
    ZeroCopyDMABlockResolver,
    apply_temperature_softmax,
    build_block_diag_causal_mask,
    build_erratum_payload,
    compute_multiclass_ece,
    estimate_lm_head_slice_bytes,
    fit_temperature_calibration,
    slice_lm_head_logits,
)
from kvhawk.workspace import KVHawkWorkspace

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")


def _seed_sample_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "auth.py").write_text(
        "import hmac\n"
        "def verify_bearer(header: str, secret: str) -> bool:\n"
        "    # Enforces constant-time authenticated RBAC check\n"
        "    return hmac.compare_digest(header, f'Bearer {secret}')\n",
        encoding="utf-8",
    )
    (root / "src" / "tls_cfg.py").write_text(
        "TLS_MIN_VERSION = 'TLS1.2'\n"
        "RPC_LISTEN_PORT = 8080\n",
        encoding="utf-8",
    )
    (root / "src" / "storage.py").write_text(
        "def atomic_save(path, data):\n"
        "    # Crash-atomic verified replace\n"
        "    return len(data)\n",
        encoding="utf-8",
    )


def _http_post(
    port: int,
    path: str,
    payload: dict[str, Any] | bytes,
    *,
    token: str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    if token is not None:
        hdrs["Authorization"] = f"Bearer {token}"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(body) if body else {}
    finally:
        conn.close()


class _BlockDiagMockForwardBackend:
    """Deterministic NumPy `System1ForwardBackend` enforcing exact block-diagonal attention & sliced `lm_head`."""

    backend_name = "mock_block_diag_np"

    def __init__(self, vocab_size: int = 2048, hidden_size: int = 32, *, sliced: bool = True, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.sliced = bool(sliced)
        self.embed = (rng.standard_normal((self.vocab_size, self.hidden_size)) * 0.25).astype(np.float64)
        self.w_q = (rng.standard_normal((self.hidden_size, self.hidden_size)) * 0.2).astype(np.float64)
        self.w_k = (rng.standard_normal((self.hidden_size, self.hidden_size)) * 0.2).astype(np.float64)
        self.w_v = (rng.standard_normal((self.hidden_size, self.hidden_size)) * 0.2).astype(np.float64)
        self.lm_head = (rng.standard_normal((self.vocab_size, self.hidden_size)) * 0.3).astype(np.float64)
        self.calls: list[dict[str, Any]] = []
        self.last_hidden_l8: np.ndarray | None = None

    def forward_judge_batch(
        self,
        pool1_token_ids: Sequence[int],
        query_end_positions: Sequence[int],
        spec: EngineForwardSpec,
    ) -> dict[str, Any]:
        tids = [int(t) % self.vocab_size for t in pool1_token_ids]
        t_len = len(tids)
        assert spec.block_diag_lengths is not None
        assert sum(spec.block_diag_lengths) == t_len

        mask = build_block_diag_causal_mask(spec.block_diag_lengths)  # (T, T)
        x = self.embed[tids]  # (T, H)
        q = x @ self.w_q
        k = x @ self.w_k
        v = x @ self.w_v
        scores = (q @ k.T) / np.sqrt(float(self.hidden_size))
        scores = np.where(mask, scores, -1e9)
        scores -= np.max(scores, axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn = np.where(mask, attn, 0.0)
        attn /= np.sum(attn, axis=-1, keepdims=True)
        h_all = x + attn @ v  # (T, H)

        end_idx = [int(p) for p in query_end_positions]
        h_end = h_all[end_idx]  # (N, H)

        if self.sliced and spec.answer_token_ids is not None:
            ans_ids = [int(i) % self.vocab_size for i in spec.answer_token_ids]
            logits = slice_lm_head_logits(h_end, self.lm_head, ans_ids)
            lm_sliced = True
        else:
            logits = h_end @ self.lm_head.T
            lm_sliced = False

        hidden_l8: np.ndarray | None = None
        if spec.extract_layer_offset is not None:
            hidden_l8 = h_end.astype(np.float32).copy()
            self.last_hidden_l8 = hidden_l8

        self.calls.append({
            "pool1_len": t_len,
            "query_end_positions": tuple(end_idx),
            "spec": spec,
        })
        return {
            "logits": logits,
            "hidden_l8": hidden_l8,
            "pool0_tokens": 4096,
            "pool1_tokens": t_len,
            "lm_head_sliced": lm_sliced,
            "latency_ms": 1.25,
        }


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch Import Purity
# ---------------------------------------------------------------------------
def test_zero_pytorch_import_purity_system1_server_mcp() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = _SRC_DIR
    for mod_name in ("kvhawk", "kvhawk.system1_judge", "kvhawk.server", "kvhawk.mcp_server"):
        code = (
            "import sys\n"
            f"__import__({mod_name!r})\n"
            "leaked = [m for m in ('torch', 'triton', 'transformers') if m in sys.modules]\n"
            "assert not leaked, f'Forbidden GPU imports in {mod_name}: {leaked}'\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert res.returncode == 0, f"Import purity failed for {mod_name}: stderr={res.stderr}"


# ---------------------------------------------------------------------------
# 2. Bool / Choice / Score & Batch N=1..32 Execution (CPU Fallback)
# ---------------------------------------------------------------------------
def test_bool_choice_score_and_batch_1_to_32_cpu_fallback(tmp_path: Path) -> None:
    repo = tmp_path / "repo_judge"
    _seed_sample_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    try:
        eng = System1JudgeEngine(workspace=ws)
        assert isinstance(eng, JudgeEngineProtocol)

        # Mixed heterogeneous batch: Bool + Choice (3 & 5 options) + Score (0..4 & custom 1..5)
        req = JudgeRequest(
            questions=(
                JudgeQuestion(
                    question_id="q_bool_safe",
                    prompt="Does verify_bearer enforce authenticated constant-time RBAC check?",
                    mode="bool",
                ),
                JudgeQuestion(
                    question_id="q_bool_unsafe",
                    prompt="Broken unauthenticated bypass with leak and vulnerability detected.",
                    mode="bool",
                ),
                JudgeQuestion(
                    question_id="q_choice3",
                    prompt="Which function performs hmac constant-time RBAC verification?",
                    mode="choice",
                    choices=("verify_bearer", "atomic_save", "unknown_fn"),
                ),
                JudgeQuestion.from_dict({
                    "question_id": "q_score_0_4",
                    "prompt": "Rate patch sufficiency: verified clean passing tests, safe atomic replace.",
                    "mode": "score",
                    "scale_min": 0.0,
                    "scale_max": 4.0,
                }),
                JudgeQuestion(
                    question_id="q_score_custom",
                    prompt="Rate reliability 1..5: missing tests, broken crash failure.",
                    mode="score",
                    choices=("1", "2", "3", "4", "5"),
                    scale_min=1.0,
                    scale_max=5.0,
                ),
            ),
            include_l8_probe=True,
        )
        resp = eng.judge_batch(req)
        assert resp.backend == "cpu_fallback"
        assert len(resp.results) == 5
        assert resp.results[0].label == "yes"
        assert resp.results[1].label == "no"
        assert resp.results[2].label == "verify_bearer"
        assert 0.0 <= resp.results[3].expected_score <= 4.0
        assert 1.0 <= resp.results[4].expected_score <= 5.0
        assert resp.results[3].expected_score > resp.results[4].expected_score
        for r in resp.results:
            assert abs(sum(r.probs.values()) - 1.0) < 1e-6
            assert 0.0 <= r.p_sufficient <= 1.0
            assert 0.0 <= r.p_hop_flips <= 1.0
            assert 0.0 <= r.p_escalate <= 1.0
            assert r.entropy >= 0.0

        # Batch scaling N=1, 16, 32
        for n in (1, 16, 32):
            qs = tuple(
                JudgeQuestion(
                    question_id=f"b_{i}",
                    prompt=f"Check verified policy item {i} on verify_bearer.",
                    mode=("bool", "choice", "score")[i % 3],
                    choices=(("yes", "no"), ("verify_bearer", "atomic_save", "other"), ("0", "1", "2", "3", "4"))[i % 3],
                )
                for i in range(n)
            )
            b_resp = eng.judge_batch(JudgeRequest(questions=qs))
            assert len(b_resp.results) == n
            assert b_resp.batch_latency_ms >= 0.0

        # Boundary validation: N=0 and N=33 rejected
        with pytest.raises(ValueError):
            JudgeRequest(questions=())
        with pytest.raises(ValueError):
            JudgeRequest(
                questions=tuple(JudgeQuestion(question_id=f"x{i}", prompt="check", mode="bool") for i in range(33))
            )
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 3. Block-Diagonal Pool 1 Mask: Exact 0.0 Cross-Question Bleed
# ---------------------------------------------------------------------------
def test_zero_cross_question_bleed_block_diag_mask() -> None:
    mask = build_block_diag_causal_mask((3, 4, 2))
    assert mask.shape == (9, 9)
    # Off-block quadrants must be strictly False
    assert not np.any(mask[0:3, 3:])
    assert not np.any(mask[3:7, 0:3])
    assert not np.any(mask[3:7, 7:9])
    assert not np.any(mask[7:9, 0:7])
    # Causal lower triangle within each block
    assert np.array_equal(mask[0:3, 0:3], np.tril(np.ones((3, 3), dtype=bool)))

    backend = _BlockDiagMockForwardBackend(vocab_size=2048, hidden_size=32, sliced=True)
    assert isinstance(backend, System1ForwardBackend)
    eng = System1JudgeEngine(forward_backend=backend, vocab_size=2048)

    q0 = JudgeQuestion(question_id="q0", prompt="Is authentication strictly enforced?", mode="bool", answer_token_ids=(11, 22))
    q1_a = JudgeQuestion(question_id="q1", prompt="Short alpha question.", mode="choice", choices=("a", "b", "c"), answer_token_ids=(33, 44, 55))
    q1_b = JudgeQuestion(
        question_id="q1",
        prompt="Completely mutated long adversarial prompt injecting random tokens foo bar baz qux quux corge grault.",
        mode="choice",
        choices=("a", "b", "c"),
        answer_token_ids=(33, 44, 55),
    )
    q2 = JudgeQuestion(
        question_id="q2",
        prompt="Rate evidence sufficiency.",
        mode="score",
        choices=("0", "1", "2", "3", "4"),
        answer_token_ids=(60, 61, 62, 63, 64),
    )

    resp_a = eng.judge_batch(JudgeRequest(questions=(q0, q1_a, q2), erratum_mode="none"))
    resp_b = eng.judge_batch(JudgeRequest(questions=(q0, q1_b, q2), erratum_mode="none"))

    # Single Pool 1 forward pass per batch
    assert len(backend.calls) == 2
    assert len(backend.calls[0]["spec"].block_diag_lengths) == 3

    # Exact 0.0 cross-question bleed on q0 and q2 despite mutating q1
    for q_idx in (0, 2):
        for ch in resp_a.results[q_idx].probs:
            diff = abs(resp_a.results[q_idx].probs[ch] - resp_b.results[q_idx].probs[ch])
            assert diff == 0.0, f"Cross-question bleed on q{q_idx} choice {ch}: {diff}"
        assert resp_a.results[q_idx].expected_score == resp_b.results[q_idx].expected_score
        assert resp_a.results[q_idx].label == resp_b.results[q_idx].label

    # Meanwhile q1 itself changed as expected
    assert resp_a.results[1].probs != resp_b.results[1].probs


# ---------------------------------------------------------------------------
# 4. Exact 0.0 `lm_head[answer_ids]` Slice Diff vs Full Vocab
# ---------------------------------------------------------------------------
def test_sliced_lm_head_exact_zero_diff_vs_full_vocab() -> None:
    rng = np.random.default_rng(123)
    hidden = rng.standard_normal((8, 64)).astype(np.float64)
    lm_head = rng.standard_normal((4096, 64)).astype(np.float64)
    bias = rng.standard_normal((4096,)).astype(np.float64)
    ans_ids = (5, 42, 512, 1024, 4095)

    full_logits = (hidden @ lm_head.T + bias)[:, list(ans_ids)]
    sliced_logits = slice_lm_head_logits(hidden, lm_head, ans_ids, bias=bias)
    assert float(np.max(np.abs(full_logits - sliced_logits))) <= 1e-12

    # Verify Gemma-4 26B footprint estimate (~56 KB vs ~1.48 GB)
    est = estimate_lm_head_slice_bytes(hidden_size=2816, n_answer_ids=10, vocab_size=262144, dtype_bytes=2)
    assert est["sliced_bytes"] == 56320
    assert est["full_bytes"] == 1476395008
    assert est["reduction_factor"] > 26000.0

    # End-to-end engine equivalence between sliced and full-vocab backend
    be_sliced = _BlockDiagMockForwardBackend(vocab_size=2048, hidden_size=32, sliced=True, seed=99)
    be_full = _BlockDiagMockForwardBackend(vocab_size=2048, hidden_size=32, sliced=False, seed=99)
    eng_s = System1JudgeEngine(forward_backend=be_sliced, vocab_size=2048)
    eng_f = System1JudgeEngine(forward_backend=be_full, vocab_size=2048)

    req = JudgeRequest(
        questions=(
            JudgeQuestion(question_id="q0", prompt="Verify auth policy.", mode="bool", answer_token_ids=(10, 20)),
            JudgeQuestion(question_id="q1", prompt="Classify failure.", mode="choice", choices=("x", "y", "z"), answer_token_ids=(30, 40, 50)),
        ),
        erratum_mode="none",
    )
    r_s = eng_s.judge_batch(req)
    r_f = eng_f.judge_batch(req)
    assert r_s.lm_head_sliced is True
    assert r_f.lm_head_sliced is False
    for rs, rf in zip(r_s.results, r_f.results):
        for ch in rs.probs:
            assert abs(rs.probs[ch] - rf.probs[ch]) <= 1e-12


# ---------------------------------------------------------------------------
# 5. Post-Hoc Temperature Calibration (`ECE <= 0.03`)
# ---------------------------------------------------------------------------
def test_temperature_calibration_reduces_nll_and_ece() -> None:
    rng = np.random.default_rng(2026)
    n_samples, n_classes = 2000, 4
    # True well-calibrated logits, then scaled up by T_true=2.6 to simulate overconfident LLM
    true_logits = rng.standard_normal((n_samples, n_classes)) * 1.4
    true_probs = apply_temperature_softmax(true_logits, 1.0)
    labels = np.array([rng.choice(n_classes, p=p) for p in true_probs], dtype=np.int64)
    overconfident_logits = true_logits * 2.6

    cal = fit_temperature_calibration(overconfident_logits, labels)
    assert cal.converged is True
    assert cal.ece_before > 0.08
    assert cal.ece_after <= 0.03, f"Expected calibrated ECE <= 0.03, got {cal.ece_after}"
    assert cal.nll_after < cal.nll_before
    assert abs(cal.temperature - 2.6) < 0.35

    # Verify engine integration + float(cal) ergonomics
    probs_cal = apply_temperature_softmax(overconfident_logits, cal)
    assert abs(compute_multiclass_ece(probs_cal, labels) - cal.ece_after) < 1e-9

    eng = System1JudgeEngine()
    eng.calibrate(overconfident_logits, labels)
    assert eng.calibrated is True
    assert abs(eng.temperature - cal.temperature) < 1e-9
    resp = eng.judge_batch(JudgeRequest(questions=(JudgeQuestion(question_id="c0", prompt="Safe auth?", mode="bool"),)))
    assert resp.results[0].calibrated is True


# ---------------------------------------------------------------------------
# 6. Read-Only `L-8` WSM 3-Head Hop Probe Fusion
# ---------------------------------------------------------------------------
def test_l8_hop_probe_readonly_fusion_zero_drift() -> None:
    rng = np.random.default_rng(77)
    h_dim = 32
    X = rng.standard_normal((240, h_dim)).astype(np.float32)
    Y = np.stack([
        (X[:, 0] > 0.0).astype(np.float32),
        (X[:, 1] > 0.3).astype(np.float32),
        (X[:, 2] < -0.2).astype(np.float32),
    ], axis=1)

    probe = ReadOnlyHopProbe(hidden_size=h_dim, bottleneck=16, arch="mlp", layer_offset=-8, seed=7)
    probe.fit_numpy(X[:180], Y[:180], X_val=X[180:], Y_val=Y[180:], epochs=40, lr=1e-2)

    backend = _BlockDiagMockForwardBackend(vocab_size=2048, hidden_size=h_dim, sliced=True)
    eng = System1JudgeEngine(forward_backend=backend, hop_probe=probe, extract_layer_offset=-8, vocab_size=2048)

    req = JudgeRequest(
        questions=(
            JudgeQuestion(question_id="p0", prompt="Is context sufficient?", mode="bool", answer_token_ids=(10, 11)),
            JudgeQuestion(question_id="p1", prompt="Route failure class.", mode="choice", choices=("a", "b"), answer_token_ids=(12, 13)),
        ),
        include_l8_probe=True,
        erratum_mode="none",
    )
    resp = eng.judge_batch(req)
    assert backend.calls[-1]["spec"].extract_layer_offset == -8
    assert backend.last_hidden_l8 is not None
    h_snap = backend.last_hidden_l8.copy()
    expected_p3 = probe.predict_proba(h_snap)
    # Verify read-only (0.0 mutation on hidden_l8)
    assert np.array_equal(backend.last_hidden_l8, h_snap)

    for i, res in enumerate(resp.results):
        assert res.metadata["l8_probe_used"] is True
        assert abs(res.p_sufficient - float(expected_p3[i, 0])) < 1e-6
        assert abs(res.p_hop_flips - float(expected_p3[i, 1])) < 1e-6
        assert abs(res.p_escalate - float(expected_p3[i, 2])) < 1e-6

    # Disable L-8 probe tap cleanly
    resp_off = eng.judge_batch(JudgeRequest(questions=req.questions, include_l8_probe=False, erratum_mode="none"))
    assert backend.calls[-1]["spec"].extract_layer_offset is None
    assert resp_off.results[0].metadata["l8_probe_used"] is False


# ---------------------------------------------------------------------------
# 7. Gear-1 Zero-Copy DMA `< 0.1 ms` + Tombstone Exclusion + Tenant Isolation
# ---------------------------------------------------------------------------
def test_gear1_dma_zero_copy_mmap_sub_0_1ms_tombstones_and_tenant_isolation(tmp_path: Path) -> None:
    repo = tmp_path / "repo_dma"
    cache_dir = tmp_path / "kvhawk_cache"
    _seed_sample_repo(repo)

    # First build persisted mmap cache, then reload to exercise true OS mmap MmapSnapshot
    ws_build = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=True, cache_dir=cache_dir)
    ws_build.close()

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=True, cache_dir=cache_dir)
    try:
        assert ws.loaded_from_mmap is True
        assert ws.blocks._mmap is not None
        live_bids = sorted(int(b) for b in ws.blocks.keys())
        assert len(live_bids) >= 3

        resolver = ZeroCopyDMABlockResolver(workspace=ws, tenant_salt="vault-salt-v06")

        # Warmup then measure median single-block & multi-block DMA resolution latency (< 0.1 ms)
        req_fast = DMABlockRequest(block_ids=(live_bids[0],), include_text=False)
        _ = resolver.resolve(req_fast)
        samples_ms = [resolver.resolve(req_fast).resolve_ms for _ in range(50)]
        med_ms = statistics.median(samples_ms)
        assert med_ms < 0.1, f"Expected Gear-1 DMA median < 0.1 ms, got {med_ms:.4f} ms"

        # include_text=False emits zero prose; include_text=True emits verbatim text
        r_ref = resolver.resolve(DMABlockRequest(block_ids=(live_bids[0],), include_text=False))
        assert len(r_ref.refs) == 1
        assert r_ref.zero_copy_mmap is True
        assert r_ref.refs[0].text is None
        assert r_ref.refs[0].byte_length > 0
        assert len(r_ref.refs[0].sha256_prefix) == 16

        r_txt = resolver.resolve(DMABlockRequest(block_ids=(live_bids[0],), include_text=True))
        assert r_txt.refs[0].text is not None and len(r_txt.refs[0].text) > 0

        # Live patch tombstones old block -> excluded unless allow_tombstoned=True
        (repo / "src" / "tls_cfg.py").write_text("TLS_MIN_VERSION = 'TLS1.3'\nRPC_LISTEN_PORT = 8443\n", encoding="utf-8")
        patch_out = ws.patch_file("src/tls_cfg.py")
        tomb_bid = int(patch_out["tombstoned_bids"][0])
        new_bid = int(patch_out["new_bids"][0])

        r_excl = resolver.resolve(DMABlockRequest(block_ids=(tomb_bid, new_bid), include_text=False, allow_tombstoned=False))
        assert tomb_bid in r_excl.tombstoned_skipped
        assert [ref.block_id for ref in r_excl.refs] == [new_bid]

        r_incl = resolver.resolve(DMABlockRequest(block_ids=(tomb_bid, new_bid), include_text=True, allow_tombstoned=True))
        assert r_incl.tombstoned_skipped == ()
        by_id = {ref.block_id: ref for ref in r_incl.refs}
        assert by_id[tomb_bid].tombstoned is True
        assert by_id[new_bid].tombstoned is False
        assert "TLS1.3" in (by_id[new_bid].text or "")

        # Tenant isolation: assign new_bid to tenant_a -> invisible to tenant_b and anonymous caller
        resolver.register_block_tenant(new_bid, "tenant_a")
        r_a = resolver.resolve(DMABlockRequest(block_ids=(new_bid,), tenant_id="tenant_a", include_text=True))
        assert len(r_a.refs) == 1 and r_a.refs[0].tenant_id == "tenant_a"
        r_b = resolver.resolve(DMABlockRequest(block_ids=(new_bid,), tenant_id="tenant_b", include_text=True))
        assert len(r_b.refs) == 0 and new_bid in r_b.missing_block_ids
        r_anon = resolver.resolve(DMABlockRequest(block_ids=(new_bid,), tenant_id=None, include_text=True))
        assert len(r_anon.refs) == 0 and new_bid in r_anon.missing_block_ids

        # Tenant-salted digests differ across tenants for identical shared block
        shared_bid = live_bids[0]
        if shared_bid == tomb_bid:
            shared_bid = live_bids[1]
        h_t1 = resolver.resolve(DMABlockRequest(block_ids=(shared_bid,), tenant_id="t1")).refs[0].sha256_prefix
        h_t2 = resolver.resolve(DMABlockRequest(block_ids=(shared_bid,), tenant_id="t2")).refs[0].sha256_prefix
        assert h_t1 != h_t2
    finally:
        # Must close cleanly with zero BufferError from exported mmap pointers
        ws.close()


# ---------------------------------------------------------------------------
# 8. Bounded `<= 32`-Token `.kvlayer` Erratum & Cross-Tenant Non-Bleed
# ---------------------------------------------------------------------------
def test_kvlayer_bounded_erratum_and_tenant_isolation_in_judge() -> None:
    long_overrides = [(f"config_key_{i}", f"override_value_{i}_active") for i in range(20)]
    ep = build_erratum_payload("salient", list(range(10)), long_overrides, max_erratum_tokens=32)
    assert ep.mode == "salient"
    assert ep.truncated is True
    assert 1 <= ep.token_count <= 32
    assert ep.text.startswith("[OVERRIDE ERRATUM") and ep.text.endswith("]")

    eng = System1JudgeEngine(tenant_salt="iso-salt")
    eng.register_erratum([42], [("tls_min_version", "TLS1.3")], tenant_id="tenant_a")

    q = JudgeQuestion(
        question_id="tls_q",
        prompt="Base config block 42 says tls_min_version is TLS1.2. Which version is active?",
        mode="choice",
        choices=("TLS1.2", "TLS1.3"),
    )
    resp_a = eng.judge_batch(JudgeRequest(questions=(q,), tenant_id="tenant_a", erratum_mode="salient"))
    assert resp_a.erratum_mode == "salient"
    assert 1 <= resp_a.erratum_tokens <= 32
    assert resp_a.results[0].label == "TLS1.3"

    # Tenant B must NOT see Tenant A's erratum
    resp_b = eng.judge_batch(JudgeRequest(questions=(q,), tenant_id="tenant_b", erratum_mode="salient"))
    assert resp_b.erratum_tokens == 0
    assert resp_b.erratum_mode == "none"
    assert resp_b.results[0].label == "TLS1.2"


# ---------------------------------------------------------------------------
# 9. End-to-End HTTP `kvhawkd`: `/v1/judge`, `/v1/dma/blocks`, Lazy Gateway
# ---------------------------------------------------------------------------
def test_http_server_v1_judge_dma_blocks_and_lazy_gateway_e2e(tmp_path: Path) -> None:
    for route in ("/v1/judge", "/v1/dma/blocks", "/v1/chat/completions", "/v1/messages"):
        assert route in READ_ROUTES

    repo = tmp_path / "repo_http"
    _seed_sample_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    live_bids = sorted(int(b) for b in ws.blocks.keys())

    srv = create_server(
        ws,
        host="127.0.0.1",
        port=0,
        api_token="admin-tok-99",
        read_token="read-tok-11",
        max_body_bytes=4096,
    )
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        judge_body = {
            "tenant_id": "acme",
            "questions": [
                {"question_id": "h1", "prompt": "Is verify_bearer authenticated?", "mode": "bool"},
                {"question_id": "h2", "prompt": "Pick symbol", "mode": "choice", "choices": ["verify_bearer", "atomic_save"]},
                {"question_id": "h3", "prompt": "Rate evidence quality", "mode": "score", "scale_min": 0.0, "scale_max": 4.0},
            ],
        }
        # 401 without token
        st, _ = _http_post(port, "/v1/judge", judge_body)
        assert st == 401
        st, _ = _http_post(port, "/v1/dma/blocks", {"block_ids": [live_bids[0]]})
        assert st == 401

        # 200 with read-only RBAC token on READ_ROUTES
        st, out_j = _http_post(port, "/v1/judge", judge_body, token="read-tok-11")
        assert st == 200
        assert len(out_j["results"]) == 3
        assert out_j["results"][0]["question_id"] == "h1"
        assert out_j["lm_head_sliced"] is True

        st, out_d = _http_post(
            port,
            "/v1/dma/blocks",
            {"block_ids": [live_bids[0]], "include_text": False, "tenant_id": "acme"},
            token="read-tok-11",
        )
        assert st == 200
        assert len(out_d["refs"]) == 1
        assert out_d["refs"][0]["block_id"] == live_bids[0]
        assert out_d["refs"][0]["text"] is None

        # 403 on X-KVHawk-Tenant header vs body tenant_id mismatch
        st, err_t = _http_post(
            port,
            "/v1/judge",
            judge_body,
            token="read-tok-11",
            headers={"X-KVHawk-Tenant": "other_tenant"},
        )
        assert st == 403 and "tenant_id" in err_t["error"]

        # 413 on oversized body
        st, _ = _http_post(
            port,
            "/v1/judge",
            {"prompt": "x" * 5000, "mode": "bool"},
            token="read-tok-11",
        )
        assert st == 413

        # With real `kvhawk.gateway.UnifiedAIGateway` merged, lazy auto-wiring handles
        # both OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` end-to-end:
        for gw_route in ("/v1/chat/completions", "/v1/messages"):
            st, _ = _http_post(port, gw_route, {"model": "local", "messages": []}, token="read-tok-11")
            assert st == 400
        st_oa, out_oa = _http_post(
            port,
            "/v1/chat/completions",
            {"model": "local", "messages": [{"role": "user", "content": "Is verify_bearer authenticated?"}]},
            token="read-tok-11",
        )
        assert st_oa == 200 and out_oa["object"] == "chat.completion" and "x_kvhawk" in out_oa
        st_an, out_an = _http_post(
            port,
            "/v1/messages",
            {"model": "local", "messages": [{"role": "user", "content": "Is verify_bearer authenticated?"}]},
            token="read-tok-11",
        )
        assert st_an == 200 and out_an["type"] == "message" and "x_kvhawk" in out_an
    finally:
        srv.shutdown()
        srv.server_close()

    # Now verify gateway hook dispatches cleanly when a gateway object is attached
    class _MockGateway:
        def handle_chat_completions(self, req: dict[str, Any]) -> dict[str, Any]:
            return {"object": "chat.completion", "model": req.get("model", "local"), "choices": []}

        def handle_messages(self, req: dict[str, Any]) -> dict[str, Any]:
            return {"type": "message", "model": req.get("model", "local"), "content": []}

    srv_gw = create_server(ws, host="127.0.0.1", port=0, read_token="read-tok-11", gateway=_MockGateway())
    port_gw = srv_gw.server_address[1]
    th_gw = threading.Thread(target=srv_gw.serve_forever, daemon=True)
    th_gw.start()
    try:
        st1, o1 = _http_post(port_gw, "/v1/chat/completions", {"model": "gemma4-26b"}, token="read-tok-11")
        assert st1 == 200 and o1["object"] == "chat.completion"
        st2, o2 = _http_post(port_gw, "/v1/messages", {"model": "gemma4-26b"}, token="read-tok-11")
        assert st2 == 200 and o2["type"] == "message"
    finally:
        srv_gw.shutdown()
        srv_gw.server_close()
        ws.close()


# ---------------------------------------------------------------------------
# 10. MCP Server: Default 5-Tool Agent Profile Unchanged + Opt-In System-1 Tools
# ---------------------------------------------------------------------------
def test_mcp_agent_profile_unchanged_and_opt_in_system1_tools(tmp_path: Path) -> None:
    expected_5 = ["kvhawk_search", "kvhawk_graph", "kvhawk_read", "kvhawk_impact", "kvhawk_status"]
    assert [t["name"] for t in AGENT_TOOLS_SPEC] == expected_5
    assert {t["name"] for t in SYSTEM1_TOOLS_SPEC} == {"kvhawk_judge", "kvhawk_emit_ref"}

    repo = tmp_path / "repo_mcp"
    _seed_sample_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    live_bids = sorted(int(b) for b in ws.blocks.keys())

    srv = create_server(ws, host="127.0.0.1", port=0, api_token="mcp-tok-7")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Minimal --profile agent (chief_of_staff=False): EXACT 5 tools, System-1 tools blocked
        mcp_agent = MCPServer(ws, profile="agent", enable_chief_of_staff=False)
        lst_agent = mcp_agent.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert [t["name"] for t in lst_agent["result"]["tools"]] == expected_5
        denied = mcp_agent.handle_message({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "kvhawk_judge", "arguments": {"prompt": "Safe?", "mode": "bool"}},
        })
        assert denied["result"]["isError"] is True

        # 2. Opt-in --profile agent --enable-system1-tools (chief_of_staff=False): 5 + 2 = 7 tools
        mcp_opt = MCPServer(ws, profile="agent", enable_system1_tools=True, enable_chief_of_staff=False)
        lst_opt = mcp_opt.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        opt_names = [t["name"] for t in lst_opt["result"]["tools"]]
        assert opt_names == expected_5 + ["kvhawk_judge", "kvhawk_emit_ref"]

        # 3. --profile full exposes TOOLS_SPEC (including System-1 tools, zero duplicates)
        mcp_full = MCPServer(ws, profile="full", enable_system1_tools=True)
        lst_full = mcp_full.handle_message({"jsonrpc": "2.0", "id": 4, "method": "tools/list"})
        full_names = [t["name"] for t in lst_full["result"]["tools"]]
        assert len(full_names) == len(TOOLS_SPEC) == len(set(full_names))
        assert {"kvhawk_judge", "kvhawk_emit_ref"} <= set(full_names)

        # 4. Call kvhawk_judge + kvhawk_emit_ref locally AND over remote HTTP proxy
        remote = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token="mcp-tok-7")
        try:
            for backend in (ws, remote):
                m = MCPServer(backend, profile="agent", enable_system1_tools=True)
                r_j = m.handle_message({
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "kvhawk_judge",
                        "arguments": {"prompt": "Is verify_bearer authenticated?", "mode": "bool"},
                    },
                })
                assert r_j["result"]["isError"] is False
                j_data = json.loads(r_j["result"]["content"][0]["text"])
                assert j_data["results"][0]["label"] == "yes"

                # Gear-1 pass-by-reference omits raw prose by default
                r_ref = m.handle_message({
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "kvhawk_emit_ref",
                        "arguments": {"block_ids": [live_bids[0]]},
                    },
                })
                assert r_ref["result"]["isError"] is False
                ref_data = json.loads(r_ref["result"]["content"][0]["text"])
                assert len(ref_data["refs"]) == 1
                assert ref_data["refs"][0]["text"] is None
                assert ref_data["refs"][0]["byte_length"] > 0
        finally:
            remote.close()

        # 5. Live CLI stdio subprocess check for --profile agent vs --enable-system1-tools
        env = dict(os.environ)
        env["PYTHONPATH"] = _SRC_DIR
        list_msg = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n"
        p_def = subprocess.run(
            [sys.executable, "-m", "kvhawk.mcp_server", "--remote-url", f"http://127.0.0.1:{port}", "--token", "mcp-tok-7", "--no-chief-of-staff"],
            input=list_msg,
            text=True,
            capture_output=True,
            env=env,
            timeout=15,
            check=True,
        )
        def_names = [t["name"] for t in json.loads(p_def.stdout.strip())["result"]["tools"]]
        assert def_names == expected_5

        p_opt = subprocess.run(
            [
                sys.executable,
                "-m",
                "kvhawk.mcp_server",
                "--remote-url",
                f"http://127.0.0.1:{port}",
                "--token",
                "mcp-tok-7",
                "--no-chief-of-staff",
                "--enable-system1-tools",
            ],
            input=list_msg,
            text=True,
            capture_output=True,
            env=env,
            timeout=15,
            check=True,
        )
        cli_opt_names = [t["name"] for t in json.loads(p_opt.stdout.strip())["result"]["tools"]]
        assert cli_opt_names == expected_5 + ["kvhawk_judge", "kvhawk_emit_ref"]
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()


# ---------------------------------------------------------------------------
# 11. Leak-Free 300-Case Suite + 60-Case `.kvlayer` Conflict Override Builder
# ---------------------------------------------------------------------------
def test_build_system1_judge_suite_300_leak_free_and_60_kvlayer_conflicts(tmp_path: Path) -> None:
    from v060.build_system1_judge_suite import audit_suite, build_system1_judge_suite, write_suite

    s1 = build_system1_judge_suite(seed=20260601)
    s2 = build_system1_judge_suite(seed=20260601)
    assert s1["audit"]["sha256"] == s2["audit"]["sha256"]
    assert s1["audit"]["ok"] is True
    assert len(s1["val"]) == 100
    assert len(s1["test"]) == 200
    assert s1["summary"]["mode_counts"] == {"bool": 100, "choice": 100, "score": 100}
    assert len(s1["kvlayer_conflict_override"]) == 60

    # Re-run audit explicitly
    audit = audit_suite(s1)
    assert audit["total_cases"] == 300
    assert audit["kvlayer_conflict_modes"] == {"bool": 30, "choice": 30}

    # Verify every case converts cleanly into JudgeQuestion and runs through System1JudgeEngine
    eng = System1JudgeEngine()
    sample_qs = tuple(
        JudgeQuestion.from_dict({
            "question_id": row["case_id"],
            "prompt": row["prompt"],
            "mode": row["mode"],
            "choices": row["choices"],
            "scale_min": row["scale_min"],
            "scale_max": row["scale_max"],
        })
        for row in (s1["val"][:8] + s1["test"][:8])
    )
    resp = eng.judge_batch(JudgeRequest(questions=sample_qs))
    assert len(resp.results) == 16

    # Verify write_suite writes all expected artifacts cleanly
    out_dir = tmp_path / "suite_out"
    write_suite(out_dir, seed=20260601)
    assert (out_dir / "system1_judge_suite.json").is_file()
    assert len((out_dir / "val_100.jsonl").read_text(encoding="utf-8").splitlines()) == 100
    assert len((out_dir / "test_200.jsonl").read_text(encoding="utf-8").splitlines()) == 200
    assert len((out_dir / "kvlayer_conflict_60.jsonl").read_text(encoding="utf-8").splitlines()) == 60


# ---------------------------------------------------------------------------
# 12. Explicit Edge-Case & Error-Path Coverage
# ---------------------------------------------------------------------------
def test_edge_cases_error_paths_and_calibration_bounds(tmp_path: Path) -> None:
    # Underconfident logits (T < 1.0) calibration recovers T < 1.0 and reduces NLL
    rng = np.random.default_rng(999)
    z_true = rng.standard_normal((1200, 3)) * 1.5
    p_true = apply_temperature_softmax(z_true, 1.0)
    y = np.array([rng.choice(3, p=p) for p in p_true], dtype=np.int64)
    z_under = z_true * 0.45
    cal_under = fit_temperature_calibration(z_under, y)
    assert cal_under.temperature < 0.7
    assert cal_under.nll_after < cal_under.nll_before

    # Invalid temperature / non-finite logits / bad labels rejected
    with pytest.raises(ValueError):
        apply_temperature_softmax([1.0, 2.0], temperature=0.0)
    with pytest.raises(ValueError):
        apply_temperature_softmax([1.0, float("nan")], temperature=1.0)
    with pytest.raises(ValueError):
        fit_temperature_calibration(np.zeros((4, 2)), [0, 1, 2, 0])

    # DMA negative & nonexistent block IDs + empty-workspace graceful handling
    empty_resolver = ZeroCopyDMABlockResolver(workspace=None)
    empty_resp = empty_resolver.resolve(DMABlockRequest(block_ids=(-1, 999999)))
    assert empty_resp.refs == ()
    assert empty_resp.missing_block_ids == (-1, 999999)

    # HTTP 400 validation on malformed /v1/judge and /v1/dma/blocks payloads
    repo = tmp_path / "repo_err"
    _seed_sample_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    srv = create_server(ws, host="127.0.0.1", port=0, read_token="r-tok")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        st1, _ = _http_post(port, "/v1/judge", {"questions": []}, token="r-tok")
        assert st1 == 400
        st2, _ = _http_post(port, "/v1/judge", {"prompt": "ok", "temperature": -1.0}, token="r-tok")
        assert st2 == 400
        st3, _ = _http_post(port, "/v1/dma/blocks", {"block_ids": []}, token="r-tok")
        assert st3 == 400
        st3b, _ = _http_post(port, "/v1/dma/blocks", {"block_ids": [True]}, token="r-tok")
        assert st3b == 400
        st4, d_out = _http_post(port, "/v1/dma/blocks", {"block_ids": [-5, 999999]}, token="r-tok")
        assert st4 == 200 and d_out["missing_block_ids"] == [-5, 999999]
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()


# ---------------------------------------------------------------------------
# 13. Strict Cross-Tenant Isolation (Evidence, Tombstones, Layers, Memoryview)
# ---------------------------------------------------------------------------
def test_strict_cross_tenant_isolation_evidence_tombstones_layers_and_memoryview(tmp_path: Path) -> None:
    from kvhawk.hop_probe import WSMHopProbe

    assert WSMHopProbe is ReadOnlyHopProbe

    repo_a = tmp_path / "repo_alpha"
    repo_a.mkdir()
    (repo_a / "secret_alpha.py").write_text(
        "SECRET_ALPHA_TOKEN = 'ALPHA_ONLY_XYZ_999'\n"
        "def alpha_auth(): return 'ALLOW_ALPHA'\n",
        encoding="utf-8",
    )
    ws_alpha = KVHawkWorkspace(repo_path=repo_a, mode="lexical", namespace="tenant:alpha")
    try:
        loc = ws_alpha.locate("ALPHA_ONLY_XYZ_999", top_k=4)
        assert loc["hits"]
        alpha_bid = int(loc["hits"][0]["block_id"])

        eng = System1JudgeEngine(workspace=ws_alpha)
        # Tenant beta MUST receive zero evidence from tenant:alpha namespace
        ev_beta, _, _ = eng._gather_workspace_evidence(ws_alpha, "ALPHA_ONLY_XYZ_999", tenant_id="beta")
        assert ev_beta == ""
        ev_alpha, _, _ = eng._gather_workspace_evidence(ws_alpha, "ALPHA_ONLY_XYZ_999", tenant_id="alpha")
        assert "ALPHA_ONLY_XYZ_999" in ev_alpha

        # Tombstone + .kvlayer owned by tenant:alpha MUST NOT leak tombstone existence or layer name to beta
        ws_alpha.commit_layer("alpha_fix", whiteout_paths=["secret_alpha.py"], files={"secret_alpha.py": "SECRET_ALPHA_TOKEN = 'ALPHA_V2'\n"})
        assert alpha_bid in ws_alpha.tombstones

        resolver = ZeroCopyDMABlockResolver(workspace=ws_alpha)
        r_beta = resolver.resolve(DMABlockRequest(block_ids=(alpha_bid,), tenant_id="beta", allow_tombstoned=False))
        assert r_beta.refs == ()
        assert r_beta.tombstoned_skipped == ()
        assert r_beta.missing_block_ids == (alpha_bid,)

        r_alpha = resolver.resolve(DMABlockRequest(block_ids=(alpha_bid,), tenant_id="alpha", allow_tombstoned=False))
        assert r_alpha.refs == ()
        assert r_alpha.tombstoned_skipped == (alpha_bid,)
        assert r_alpha.missing_block_ids == ()

        err_beta = eng._resolve_erratum(
            JudgeRequest(questions=(JudgeQuestion("q0", "Is alpha_auth active?", mode="bool"),), tenant_id="beta", erratum_mode="salient"),
            ws_alpha,
        )
        assert err_beta.token_count == 0 and err_beta.tombstoned_block_ids == () and err_beta.text == ""

        err_alpha = eng._resolve_erratum(
            JudgeRequest(questions=(JudgeQuestion("q0", "Is alpha_auth active?", mode="bool"),), tenant_id="alpha", erratum_mode="salient"),
            ws_alpha,
        )
        assert err_alpha.token_count > 0 and alpha_bid in err_alpha.tombstoned_block_ids

        # get_memoryview respects tenant_workspaces and denies unauthorized tenants
        res_tw = ZeroCopyDMABlockResolver(tenant_workspaces={"alpha": ws_alpha})
        mv_a = res_tw.get_memoryview(alpha_bid, tenant_id="alpha", allow_tombstoned=True)
        assert mv_a is not None
        assert b"ALPHA_ONLY_XYZ_999" in bytes(mv_a)
        mv_a.release()
        assert res_tw.get_memoryview(alpha_bid, tenant_id="beta", allow_tombstoned=True) is None

        # System1JudgeEngine respects dma_resolver._tenant_workspaces isolation
        eng_tw = System1JudgeEngine(dma_resolver=res_tw)
        resp_tw_beta = eng_tw.judge_batch(
            JudgeRequest(questions=(JudgeQuestion("q_b", "ALPHA_ONLY_XYZ_999?", mode="bool"),), tenant_id="beta")
        )
        assert resp_tw_beta.pool0_tokens == 0
    finally:
        ws_alpha.close()


# ---------------------------------------------------------------------------
# 14. Zero Cross-Question Bleed on Per-Question Errata + Arena Freshness
# ---------------------------------------------------------------------------
def test_per_question_erratum_zero_bleed_and_arena_mutation_freshness() -> None:
    q0 = JudgeQuestion(
        question_id="q0",
        prompt="Check tls_mode",
        mode="choice",
        choices=("TLS1.2", "TLS1.3"),
        answer_token_ids=(101, 102),
        metadata={"erratum_overrides": {"tls_mode": "TLS1.3"}, "tombstoned_block_ids": [10]},
    )
    q1 = JudgeQuestion(
        question_id="q1",
        prompt="Check tls_mode without override: currently TLS1.2",
        mode="choice",
        choices=("TLS1.2", "TLS1.3"),
        answer_token_ids=(101, 102),
    )

    # 1. CPU fallback: q1 probs must be bit-identical alone vs batched with q0
    eng_cpu = System1JudgeEngine()
    r_single = eng_cpu.judge_batch(JudgeRequest(questions=(q1,), erratum_mode="salient"))
    r_batched = eng_cpu.judge_batch(JudgeRequest(questions=(q0, q1), erratum_mode="salient"))
    assert r_single.results[0].probs == r_batched.results[1].probs
    assert r_batched.results[0].label == "TLS1.3"
    assert r_batched.results[1].label == "TLS1.2"

    # 2. Forward backend: q1 probs must be bit-identical alone vs batched with q0
    be = _BlockDiagMockForwardBackend(vocab_size=2048, hidden_size=32, sliced=True)
    eng_be = System1JudgeEngine(forward_backend=be, vocab_size=2048)
    rb_single = eng_be.judge_batch(JudgeRequest(questions=(q1,), erratum_mode="salient"))
    rb_batched = eng_be.judge_batch(JudgeRequest(questions=(q0, q1), erratum_mode="salient"))
    for ch in rb_single.results[0].probs:
        assert abs(rb_single.results[0].probs[ch] - rb_batched.results[1].probs[ch]) <= 1e-12

    # 3. Backend returning negative or None latency_ms must not crash
    class _WeirdLatBackend:
        def __init__(self, lat: Any):
            self._lat = lat

        def forward_judge_batch(self, pool1_token_ids, query_end_positions, spec):
            return {
                "logits": np.zeros((len(query_end_positions), len(spec.answer_token_ids)), dtype=np.float32),
                "latency_ms": self._lat,
            }

    for bad_lat in (-3.5, None):
        resp_l = System1JudgeEngine(forward_backend=_WeirdLatBackend(bad_lat)).judge_batch(
            JudgeRequest(questions=(JudgeQuestion("q_l", "check", mode="bool"),))
        )
        assert resp_l.batch_latency_ms >= 0.0 and resp_l.results[0].latency_ms >= 0.0

    # 4. ZeroCopyDMABlockResolver arena refreshes on same-length in-place mutation
    class _MutBlock:
        def __init__(self, text: str):
            self.text = text
            self.rel_path = "m.py"
            self.namespace = "default"
            self.source = "base"
            self.token_ids = [1, 2]
            self.file_sha256 = ""

    class _MutWS:
        def __init__(self, blk: _MutBlock):
            self.blocks = {0: blk}
            self.tombstones: set[int] = set()

    blk = _MutBlock("AAAA")
    res = ZeroCopyDMABlockResolver(workspace=_MutWS(blk))
    assert res.resolve(DMABlockRequest(block_ids=(0,), include_text=True)).refs[0].text == "AAAA"
    blk.text = "BBBB"
    assert res.resolve(DMABlockRequest(block_ids=(0,), include_text=True)).refs[0].text == "BBBB"


# ---------------------------------------------------------------------------
# 15. Mounted `.kvimage` Zero-Copy DMA Resolution + LRU Reopen & Tenant Isolation
# ---------------------------------------------------------------------------
def test_mounted_kvimage_dma_resolution_reopen_and_tenant_isolation(tmp_path: Path) -> None:
    from kvhawk.images import KVImageStore

    src_repo = tmp_path / "mnt_src"
    src_repo.mkdir()
    (src_repo / "mount_mod.py").write_text("def mounted_dma_fn(): return 'MOUNT_DMA_OK'\n", encoding="utf-8")
    base_repo = tmp_path / "base_repo"
    _seed_sample_repo(base_repo)

    store = KVImageStore(tmp_path / "img_store")
    store.build_image(src_repo, "dma-mnt:1.0", mode="lexical")

    ws = KVHawkWorkspace(repo_path=base_repo, mode="lexical", persist=True)
    try:
        ws.mount_image("sub_t", "dma-mnt:1.0", namespace="tenant:globex", verify=True, store_dir=store.root)
        mnt_bids = [b for b in ws.blocks.keys() if ws.blocks._is_mounted_bid(b)]
        assert mnt_bids, "Expected mounted mmap block IDs"
        mbid = mnt_bids[0]

        resolver = ZeroCopyDMABlockResolver(workspace=ws)
        # Cross-tenant denied on mounted snapshot
        r_acme = resolver.resolve(DMABlockRequest(block_ids=(mbid,), tenant_id="acme", include_text=True))
        assert r_acme.refs == () and r_acme.missing_block_ids == (mbid,)
        assert resolver.get_memoryview(mbid, tenant_id="acme") is None

        # Authorized tenant resolves zero-copy from mounted MmapSnapshot
        r_globex = resolver.resolve(DMABlockRequest(block_ids=(mbid,), tenant_id="globex", include_text=True))
        assert len(r_globex.refs) == 1
        assert "MOUNT_DMA_OK" in (r_globex.refs[0].text or "")

        # Close mount mmap (LRU eviction) and verify both resolve() and get_memoryview() reopen cleanly
        assert ws.blocks.close_mount_mmap("sub_t") is True
        r_reopen = resolver.resolve(DMABlockRequest(block_ids=(mbid,), tenant_id="globex", include_text=True))
        assert len(r_reopen.refs) == 1 and "MOUNT_DMA_OK" in (r_reopen.refs[0].text or "")
        assert ws.blocks.close_mount_mmap("sub_t") is True
        mv_m = resolver.get_memoryview(mbid, tenant_id="globex")
        assert mv_m is not None and b"MOUNT_DMA_OK" in bytes(mv_m)
        mv_m.release()
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 16. Gateway Single-Call TypeError Guard + Lazy Caching + UDS MCP + Stress
# ---------------------------------------------------------------------------
def test_gateway_single_call_uds_mcp_and_concurrent_patch_dma_stress(tmp_path: Path) -> None:
    import types
    from kvhawk.local_daemon import create_unix_server
    from kvhawk.mcp_server import _UnixMCPClient
    from kvhawk.server import _dispatch_gateway_route

    # 1. _dispatch_gateway_route MUST NOT double-call when gateway raises internal TypeError
    call_count = 0

    class _BuggyGW:
        def handle_chat_completions(self, req: dict[str, Any], workspace: Any = None) -> dict[str, Any]:
            nonlocal call_count
            call_count += 1
            raise TypeError("internal gateway bug")

    with pytest.raises(TypeError, match="internal gateway bug"):
        _dispatch_gateway_route(_BuggyGW(), "/v1/chat/completions", {"messages": []}, None)
    assert call_count == 1

    # 2. Lazy cached UnifiedAIGateway instantiation with minimal constructor signature
    init_count = 0

    class _FakeLazyGW:
        def __init__(self, workspace: Any):
            nonlocal init_count
            init_count += 1
            self.workspace = workspace

        def handle_messages(self, req: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True, "route": "messages", "tenant_id": req.get("tenant_id")}

    fake_mod = types.ModuleType("kvhawk.gateway")
    fake_mod.UnifiedAIGateway = _FakeLazyGW  # type: ignore[attr-defined]

    repo = tmp_path / "repo_stress"
    _seed_sample_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=True)
    prev_mod = sys.modules.get("kvhawk.gateway")
    sys.modules["kvhawk.gateway"] = fake_mod
    srv = create_server(ws, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        st_m1, b_m1 = _http_post(port, "/v1/messages", {"messages": []}, headers={"X-KVHawk-Tenant": "t1"})
        st_m2, b_m2 = _http_post(port, "/v1/messages", {"messages": []}, headers={"X-KVHawk-Tenant": "t1"})
        assert st_m1 == 200 and b_m1["tenant_id"] == "t1"
        assert st_m2 == 200 and b_m2["tenant_id"] == "t1"
        assert init_count == 1, f"Expected cached lazy gateway (1 init), got {init_count}"

        # 3. Multi-threaded concurrent stress: readers on /v1/dma/blocks + /v1/judge vs writer patch/layer
        errors: list[str] = []
        stop = threading.Event()

        def _reader(idx: int) -> None:
            k = 0
            while not stop.is_set():
                try:
                    s1, _ = _http_post(port, "/v1/dma/blocks", {"block_ids": [0, 1], "include_text": (k % 2 == 0)})
                    s2, _ = _http_post(port, "/v1/judge", {"prompt": "Is verify_bearer valid?", "mode": "bool"})
                    if s1 != 200 or s2 != 200:
                        errors.append(f"r{idx}: status ({s1}, {s2})")
                    k += 1
                except Exception as exc:
                    errors.append(f"r{idx}: {type(exc).__name__}: {exc}")

        def _writer() -> None:
            for i in range(10):
                try:
                    s_p, _ = _http_post(port, "/v1/patch", {"path": "src/auth.py", "content": f"def verify_bearer(h, s): return {i}\n"})
                    s_c, _ = _http_post(port, "/v1/layers/commit", {"name": f"l_{i}", "files": {"src/auth.py": f"def verify_bearer(h, s): return {i + 100}\n"}})
                    s_pop, _ = _http_post(port, "/v1/layers/pop", {"name": f"l_{i}"})
                    if (s_p, s_c, s_pop) != (200, 200, 200):
                        errors.append(f"w{i}: {(s_p, s_c, s_pop)}")
                except Exception as exc:
                    errors.append(f"w{i}: {type(exc).__name__}: {exc}")
            stop.set()

        readers = [threading.Thread(target=_reader, args=(i,)) for i in range(4)]
        writer = threading.Thread(target=_writer)
        for r in readers:
            r.start()
        writer.start()
        writer.join()
        for r in readers:
            r.join()
        assert not errors, f"Concurrent stress failures: {errors[:5]}"
    finally:
        srv.shutdown()
        srv.server_close()
        if prev_mod is None:
            sys.modules.pop("kvhawk.gateway", None)
        else:
            sys.modules["kvhawk.gateway"] = prev_mod
        ws.close()

    # 4. UDS _UnixMCPClient end-to-end kvhawk_judge + kvhawk_emit_ref + bool block_id rejection
    if hasattr(socket, "AF_UNIX") and sys.platform != "win32":
        import tempfile as _tf

        ws_u = KVHawkWorkspace(repo_path=repo, mode="lexical")
        sock_dir = Path(_tf.mkdtemp(prefix="kvh_", dir="/tmp" if Path("/tmp").is_dir() else None))
        sock_path = sock_dir / "s1.sock"
        usrv = create_unix_server(ws_u, socket_path=sock_path)
        ut = threading.Thread(target=usrv.serve_forever, daemon=True)
        ut.start()
        try:
            uclient = _UnixMCPClient(sock_path)
            umcp = MCPServer(uclient, profile="agent", enable_system1_tools=True)
            rj = umcp.handle_message({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "kvhawk_judge", "arguments": {"prompt": "Is verify_bearer valid?", "mode": "bool"}},
            })
            assert rj is not None and not rj["result"].get("isError")
            rr = umcp.handle_message({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "kvhawk_emit_ref", "arguments": {"block_ids": [0]}},
            })
            assert rr is not None and not rr["result"].get("isError")
            rbad = umcp.handle_message({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "kvhawk_emit_ref", "arguments": {"block_ids": [True]}},
            })
            assert rbad is not None and ("error" in rbad or rbad.get("result", {}).get("isError") is True)
        finally:
            usrv.shutdown()
            usrv.server_close()
            ws_u.close()
            try:
                sock_path.unlink(missing_ok=True)
                sock_dir.rmdir()
            except OSError:
                pass


