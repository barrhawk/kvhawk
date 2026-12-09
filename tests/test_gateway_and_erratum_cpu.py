"""Zero-PyTorch CPU unit & integration tests for Unified 3-Mode Gateway, 3-Stream Scheduler,
Salient Zero-CoT `.kvlayer` Erratum (`arXiv:2606.17107`), and `eval_system1_judge_l4.py --dry-run-cpu`.
"""
from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kvhawk.gateway import (
    GATEWAY_SCHEMA,
    GatewayConfig,
    StdlibHttpEndpointClient,
    ThreeStreamScheduler,
    UnifiedAIGateway,
)
from kvhawk.kv_context_api import (
    KVContextSession,
    TenantIsolationError,
    TombstoneErratumEntry,
    build_kvlayer_erratum,
    count_erratum_tokens,
)
from kvhawk.system1_contracts import (
    DEFAULT_MAX_ERRATUM_TOKENS,
    DMABlockRef,
    JudgeBatchResponse,
    JudgeRequest,
    JudgeResult,
)
from kvhawk.workspace import KVHawkWorkspace

REPO_ROOT = Path(__file__).resolve().parent.parent


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    src_dir = str(REPO_ROOT / "src")
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{prev}" if prev else src_dir
    return env


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch Import Purity & Path Hygiene
# ---------------------------------------------------------------------------
def test_zero_pytorch_import_purity_all_wave1_modules() -> None:
    code = (
        "import sys; "
        "import kvhawk.gateway, kvhawk.workspace, kvhawk.kv_context_api; "
        "bad = [m for m in ('torch', 'triton', 'transformers') if m in sys.modules]; "
        "assert not bad, f'Forbidden GPU imports at module load: {bad}'; "
        "assert hasattr(kvhawk.gateway, 'UnifiedAIGateway'); "
        "assert hasattr(kvhawk.gateway, 'ThreeStreamScheduler'); "
        "assert hasattr(kvhawk.workspace, 'build_kvlayer_erratum'); "
        "assert hasattr(kvhawk.kv_context_api, 'build_kvlayer_erratum')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_subprocess_env(),
        check=False,
    )
    assert res.returncode == 0, f"stderr={res.stderr}"


def test_path_hygiene_no_hardcoded_home_paths() -> None:
    for rel in (
        "src/kvhawk/gateway.py",
        "benchmarks/v060/eval_system1_judge_l4.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "/home/" not in text, f"Found hardcoded /home/ path in {rel}"


# ---------------------------------------------------------------------------
# 2. Salient Zero-CoT `.kvlayer` Erratum (`arXiv:2606.17107`)
# ---------------------------------------------------------------------------
def test_build_kvlayer_erratum_modes_exact_formatting() -> None:
    entries = [{"block_id": 12, "replacement_value": "TLS1.3", "commit_seq": 1}]

    e_none = build_kvlayer_erratum(entries, mode="none", max_tokens=32)
    assert e_none.mode == "none"
    assert e_none.tombstoned_block_ids == (12,)
    assert e_none.text == ""
    assert e_none.token_count == 0
    assert e_none.truncated is False

    e_dry = build_kvlayer_erratum(entries, mode="dry", max_tokens=32)
    assert e_dry.mode == "dry"
    assert e_dry.tombstoned_block_ids == (12,)
    assert e_dry.text == "Note: block 12 updated to TLS1.3."
    assert 0 < e_dry.token_count <= 32
    assert e_dry.truncated is False

    e_sal = build_kvlayer_erratum(entries, mode="salient", max_tokens=32)
    assert e_sal.mode == "salient"
    assert e_sal.tombstoned_block_ids == (12,)
    assert (
        e_sal.text
        == "[OVERRIDE ERRATUM — SUPERSEDES PRIOR BLOCK 12: TRUE/ACTIVE VALUE IS TLS1.3. IGNORE SUPERSEDED TEXT.]"
    )
    assert 0 < e_sal.token_count <= DEFAULT_MAX_ERRATUM_TOKENS
    assert e_sal.truncated is False


def test_build_kvlayer_erratum_priority_ceiling_and_edge_cases() -> None:
    # Empty input
    empty = build_kvlayer_erratum([], mode="salient", max_tokens=32)
    assert empty.tombstoned_block_ids == ()
    assert empty.text == ""
    assert empty.token_count == 0
    assert empty.truncated is False

    # Deterministic priority: most recent commit_seq first + deduplicate repeated block_id
    commits = [
        {"block_id": 7, "replacement_value": "OLD_VAL_7", "commit_seq": 1},
        {"block_id": 19, "replacement_value": "MID_VAL_19", "commit_seq": 2},
        {"block_id": 7, "replacement_value": "NEWEST_VAL_7", "commit_seq": 5},
        {"block_id": 42, "replacement_value": "LATEST_42", "commit_seq": 9},
    ]
    e_capped = build_kvlayer_erratum(commits, mode="salient", max_tokens=32)
    assert e_capped.tombstoned_block_ids == (42, 7, 19)
    assert e_capped.token_count <= 32
    assert e_capped.truncated is True
    assert "PRIOR BLOCK 42" in e_capped.text
    assert "LATEST_42" in e_capped.text
    assert "OLD_VAL_7" not in e_capped.text

    # Single huge replacement value trimmed to <= 32 tokens while keeping salient wrapper
    huge_val = " ".join(f"token_{i}" for i in range(80))
    e_huge = build_kvlayer_erratum([(99, huge_val)], mode="salient", max_tokens=32)
    assert e_huge.token_count <= 32
    assert e_huge.truncated is True
    assert "OVERRIDE ERRATUM" in e_huge.text
    assert "BLOCK 99" in e_huge.text

    # Tight budget smaller than template overhead still strictly enforces <= max_tokens
    e_tiny = build_kvlayer_erratum([(99, "TLS1.3")], mode="salient", max_tokens=8)
    assert e_tiny.token_count <= 8
    assert e_tiny.truncated is True

    # Zero budget
    e_zero = build_kvlayer_erratum([(99, "TLS1.3")], mode="salient", max_tokens=0)
    assert e_zero.text == ""
    assert e_zero.token_count == 0
    assert e_zero.truncated is True

    # Custom tokenizer (.encode() interface) strictly enforced
    class _WhitespaceTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(len(text.split())))

    e_custom = build_kvlayer_erratum(commits, mode="dry", max_tokens=10, tokenizer=_WhitespaceTok())
    assert len(e_custom.text.split()) <= 10
    assert e_custom.token_count == len(e_custom.text.split())
    assert e_custom.truncated is True

    # Validation errors
    with pytest.raises(ValueError):
        build_kvlayer_erratum(commits, mode="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_kvlayer_erratum(commits, mode="salient", max_tokens=-1)


# ---------------------------------------------------------------------------
# 3. Zero Stale `.kvlayer` Reads in KVContextSession & KVHawkWorkspace
# ---------------------------------------------------------------------------
def test_kv_context_session_tombstone_apply_delta_and_zero_stale_leaks() -> None:
    sess = KVContextSession(session_id="erratum_sess", active_tail_tokens=["t0", "t1"])
    sess.register_kvimage(
        "base_img",
        [
            {"block_id": "10", "text": "auth_protocol = TLS1.0_LEGACY"},
            {"block_id": "11", "text": "max_retries = 3"},
            {"block_id": "12", "text": "cipher_suite = RC4_DEPRECATED"},
        ],
    )
    ckpt_before = sess.checkpoint_kvlayer("before_deltas")["checkpoint_id"]

    # 1. Tombstone block 12 directly
    t_res = sess.tombstone_block("12", replacement_value="AES256_GCM")
    assert t_res["ok"] is True
    assert t_res["recomputed_tokens"] == 0
    assert sess.is_tombstoned("12") is True
    assert "12" not in sess.active_block_ids()
    assert all(b.block_id != "12" for b in sess.active_blocks())
    # Paging for stale text MUST NOT return tombstoned block 12
    paged = sess.page_from_kvimage("base_img", "RC4_DEPRECATED", top_k=3)
    assert all(h["block_id"] != "12" for h in paged["hits"])

    # 2. Apply delta superseding block 10 with new block 1010
    d_res = sess.apply_delta(
        "delta_tls13",
        tombstones=[{"block_id": "10", "replacement_value": "TLS1.3_STRICT"}],
        replacement_blocks=[{"block_id": "1010", "text": "auth_protocol = TLS1.3_STRICT"}],
    )
    assert d_res["ok"] is True
    assert d_res["recomputed_tokens"] == 0
    assert "10" not in sess.active_block_ids()
    assert "1010" in sess.active_block_ids()
    assert all("TLS1.0_LEGACY" not in b.text for b in sess.active_blocks())
    assert any("TLS1.3_STRICT" in b.text for b in sess.active_blocks())

    # Active erratum puts most recent commit (block 10) first and obeys <= 32-token ceiling
    err_sal = sess.build_active_erratum(mode="salient", max_tokens=32)
    assert err_sal.token_count <= 32
    assert err_sal.tombstoned_block_ids[0] == 10
    assert "PRIOR BLOCK 10" in err_sal.text
    assert "TLS1.3_STRICT" in err_sal.text
    assert sess.verify_invariants().ok is True

    # 3. In-place block_id override (updating block 11) hides stale base text and serves new layer text
    sess.apply_delta(
        "delta_retries",
        replacement_blocks=[{"block_id": "11", "text": "max_retries = 9"}],
    )
    live_11 = [b for b in sess.active_blocks() if b.block_id == "11"]
    assert len(live_11) == 1
    assert live_11[0].text == "max_retries = 9"
    err_latest = sess.build_active_erratum(mode="salient", max_tokens=32)
    assert err_latest.tombstoned_block_ids[0] == 11
    assert "max_retries = 9" in err_latest.text
    assert err_latest.token_count <= 32

    # 4. O(1) rollback restores clean state with zero stale erratum leaks
    rb = sess.rollback_kvlayer(ckpt_before)
    assert rb["ok"] is True
    assert rb["recomputed_tokens"] == 0
    assert sess.build_active_erratum().text == ""
    assert sess.build_active_erratum().tombstoned_block_ids == ()
    assert set(sess.active_block_ids()) == {"10", "11", "12"}


def test_kv_context_session_tombstone_tenant_isolation() -> None:
    sess = KVContextSession(session_id="tenant_erratum", tenant_salt="salt_alpha")
    sess.register_kvimage("img_a", [{"block_id": "5", "text": "secret_alpha = 1"}])
    with pytest.raises(TenantIsolationError):
        sess.tombstone_block("5", replacement_value="hijack", tenant_salt="salt_beta")
    with pytest.raises(TenantIsolationError):
        sess.apply_delta("evil_delta", tombstones=["5"], tenant_salt="salt_beta")


def test_workspace_build_active_erratum_commit_patch_and_pop(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "config.py").write_text("AUTH_PROTOCOL = 'TLS1.0_OLD'\nTIMEOUT_S = 30\n", encoding="utf-8")
    (repo / "legacy.py").write_text("LEGACY_FLAG = True\n", encoding="utf-8")

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False, git_layers=False)
    try:
        assert ws.build_active_erratum().text == ""
        assert ws.build_active_erratum().token_count == 0

        # Commit a .kvlayer updating config.py and whiteouting legacy.py
        c_res = ws.commit_layer(
            "hotfix_v1",
            files={"config.py": "AUTH_PROTOCOL = 'TLS1.3_STRICT'\nTIMEOUT_S = 10\n"},
            whiteout_paths=["legacy.py"],
        )
        assert c_res["n_shadowed_blocks"] >= 2

        # Zero stale reads via workspace.locate
        loc_old = ws.locate("TLS1.0_OLD", top_k=5)
        assert all("TLS1.0_OLD" not in h["text"] for h in loc_old["hits"])
        loc_leg = ws.locate("LEGACY_FLAG", top_k=5)
        assert all("LEGACY_FLAG" not in h["text"] for h in loc_leg["hits"])

        # Salient, dry, none errata all respect <= 32-token ceiling and live tombstones
        err_sal = ws.build_active_erratum(mode="salient", max_tokens=32)
        err_dry = ws.build_active_erratum(mode="dry", max_tokens=32)
        err_none = ws.build_active_erratum(mode="none", max_tokens=32)
        assert len(err_sal.tombstoned_block_ids) >= 2
        assert err_sal.token_count <= 32
        assert "[OVERRIDE ERRATUM — SUPERSEDES PRIOR BLOCK" in err_sal.text
        assert err_dry.text.startswith("Note: block ")
        assert err_none.text == ""
        assert err_none.token_count == 0
        assert err_none.tombstoned_block_ids == err_sal.tombstoned_block_ids

        # Pop layer -> restores base blocks and prunes popped tombstones (0 stale erratum leaks!)
        ws.pop_layer("hotfix_v1")
        err_after_pop = ws.build_active_erratum(mode="salient", max_tokens=32)
        assert err_after_pop.tombstoned_block_ids == ()
        assert err_after_pop.text == ""
        assert err_after_pop.token_count == 0

        # patch_content also updates live erratum
        ws.patch_content("config.py", "AUTH_PROTOCOL = 'TLS1.3_PATCHED'\n")
        err_patch = ws.build_active_erratum(mode="salient", max_tokens=32)
        assert len(err_patch.tombstoned_block_ids) >= 1
        assert "TLS1.3_PATCHED" in err_patch.text
        assert err_patch.token_count <= 32
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 4. ThreeStreamScheduler Overlap & Error Handling
# ---------------------------------------------------------------------------
def test_three_stream_scheduler_real_pipeline_overlap_and_turn_overlap() -> None:
    with ThreeStreamScheduler(enable_cuda=False, queue_depth=4) as sched:
        assert sched.cuda_streams_active is False

        # Empty pipeline edge case
        empty_res, empty_m = sched.run_pipeline([], lambda x: x, lambda x: x, lambda x: x)
        assert empty_res == []
        assert empty_m.n_items == 0

        # 6-item 3-stage pipeline: 15ms CPU + 15ms H2D + 15ms Exec -> serial ~270ms, pipelined ~120ms
        def _cpu(x: int) -> int:
            time.sleep(0.015)
            return x * 10

        def _h2d(x: int) -> int:
            time.sleep(0.015)
            return x + 1

        def _exec(x: int) -> int:
            time.sleep(0.015)
            return x * 2

        outputs, metrics = sched.run_pipeline([1, 2, 3, 4, 5, 6], _cpu, _h2d, _exec)
        assert outputs == [(i * 10 + 1) * 2 for i in range(1, 7)]
        assert metrics.n_items == 6
        assert metrics.serial_equivalent_ms > metrics.wall_ms
        assert metrics.overlap_gain_ms > 20.0
        assert metrics.overlap_speedup > 1.3

        # Single-turn concurrent CPU + prefetch overlap.
        # Barrier(2) deterministically proves cpu_fn and prefetch_fn run simultaneously
        # (it would time out if executed serially). Long sleeps (>> Windows 15.6ms timer
        # granularity) keep the timing-based gain robust under `pytest -n auto` load.
        barrier = threading.Barrier(2, timeout=5.0)

        def _cpu_turn() -> str:
            barrier.wait()
            time.sleep(0.15)
            return "cpu_ok"

        def _pre_turn() -> str:
            barrier.wait()
            time.sleep(0.15)
            return "pre_ok"

        out, turn_m = sched.run_turn(
            cpu_fn=_cpu_turn,
            prefetch_fn=_pre_turn,
            h2d_fn=lambda pair: f"{pair[0]}+{pair[1]}",
            exec_fn=lambda s: f"exec({s})",
        )
        assert out == "exec(cpu_ok+pre_ok)"
        assert barrier.n_waiting == 0 and not barrier.broken
        assert turn_m.overlap_gain_ms > 5.0
        assert turn_m.overlap_speedup > 1.1

        # Exception propagation without deadlock in any stage
        with pytest.raises(RuntimeError, match="boom_h2d"):
            sched.run_pipeline(
                [1, 2, 3],
                lambda x: x,
                lambda x: (_ for _ in ()).throw(RuntimeError("boom_h2d")) if x == 2 else x,
                lambda x: x,
            )

    # Closed scheduler rejects new work
    with pytest.raises(RuntimeError, match="closed"):
        sched.run_pipeline([1], lambda x: x, lambda x: x, lambda x: x)


# ---------------------------------------------------------------------------
# 5. UnifiedAIGateway: All 3 Modes + OpenAI & Anthropic Schemas + HTTP Client
# ---------------------------------------------------------------------------
class _ScriptedJudgeEngine:
    """Deterministic `JudgeEngineProtocol` test double returning scripted L-8 scores."""

    def __init__(self, *, p_sufficient: float, p_escalate: float, p_hop_flips: float = 0.05) -> None:
        self.p_sufficient = p_sufficient
        self.p_escalate = p_escalate
        self.p_hop_flips = p_hop_flips
        self.calls: list[JudgeRequest] = []

    def judge_batch(self, request: JudgeRequest) -> JudgeBatchResponse:
        self.calls.append(request)
        q = request.questions[0]
        res = JudgeResult(
            question_id=q.question_id,
            mode=q.mode,
            label="yes" if self.p_sufficient >= 0.5 else "no",
            probs={"yes": self.p_sufficient, "no": round(1.0 - self.p_sufficient, 6)},
            expected_score=self.p_sufficient,
            entropy=0.22,
            p_sufficient=self.p_sufficient,
            p_hop_flips=self.p_hop_flips,
            p_escalate=self.p_escalate,
            latency_ms=3.1,
            backend="scripted_system1_judge",
            calibrated=True,
        )
        return JudgeBatchResponse(
            results=(res,),
            batch_latency_ms=3.1,
            per_question_ms=3.1,
            pool0_tokens=32768,
            pool1_tokens=20,
            lm_head_sliced=True,
            backend="scripted_system1_judge",
            erratum_mode=request.erratum_mode,
        )


def _make_session_with_delta() -> KVContextSession:
    sess = KVContextSession(session_id="gw_sess")
    sess.register_kvimage(
        "repo_img",
        [
            {"block_id": "100", "text": "auth_mode = TLS1.0_OLD"},
            {"block_id": "101", "text": "rate_limit_rps = 500"},
            {"block_id": "102", "text": "hop_target_symbol = verify_mtls_chain"},
        ],
    )
    sess.apply_delta(
        "delta_auth",
        tombstones=[{"block_id": "100", "replacement_value": "TLS1.3_ONLY"}],
        replacement_blocks=[{"block_id": "200", "text": "auth_mode = TLS1.3_ONLY"}],
    )
    return sess


def test_gateway_local_only_never_calls_external_and_triggers_kvimage_hop() -> None:
    sess = _make_session_with_delta()
    judge = _ScriptedJudgeEngine(p_sufficient=0.15, p_escalate=0.95, p_hop_flips=0.82)
    hop_calls: list[str] = []

    def _forbid_external(_req: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("local_only MUST NEVER call external endpoints!")

    def _hop_handler(query: str, existing_ids: tuple[int, ...], _meta: dict[str, Any]) -> tuple[DMABlockRef, ...]:
        hop_calls.append(query)
        return (
            DMABlockRef(
                block_id=909,
                source="hop_extra.py",
                byte_offset=0,
                byte_length=32,
                token_count=8,
                sha256_prefix="abcdef123456",
                text="hop_resolved = True",
            ),
        )

    with UnifiedAIGateway(
        config=GatewayConfig(mode="local_only", erratum_mode="salient"),
        judge_engine=judge,
        session=sess,
        managed_client=_forbid_external,
        self_hosted_client=_forbid_external,
        hop_handler=_hop_handler,
    ) as gw:
        resp = gw.handle_openai_chat(
            {
                "model": "kvhawk-local",
                "messages": [{"role": "user", "content": "Check auth_mode and verify_mtls_chain across files"}],
            }
        )
        assert resp["object"] == "chat.completion"
        assert resp["choices"][0]["message"]["role"] == "assistant"
        xk = resp["x_kvhawk"]
        assert xk["schema"] == GATEWAY_SCHEMA
        assert xk["route"] == "local"
        assert xk["kvimage_hop_triggered"] is True
        assert 909 in xk["dma_block_ids"]
        assert xk["erratum_mode"] == "salient"
        assert xk["p_sufficient"] == pytest.approx(0.15)
        assert xk["p_escalate"] == pytest.approx(0.95)
        assert xk["estimated_tokens_saved"] > 0
        assert xk["managed_tokens_used"] == 0
        assert xk["overlap_ms"] >= 0.0
        assert len(hop_calls) == 1


def test_gateway_self_hosted_and_managed_hybrid_openai_and_anthropic() -> None:
    sess = _make_session_with_delta()

    # 1. self_hosted hard turn -> routes to self_hosted with compact DMA + salient erratum
    sh_captured: list[dict[str, Any]] = []

    def _mock_self_hosted(req: dict[str, Any]) -> dict[str, Any]:
        sh_captured.append(req)
        return {
            "text": "Self-hosted verified TLS1.3_ONLY.",
            "model": "vllm-qwen-72b",
            "prompt_tokens": 110,
            "completion_tokens": 12,
        }

    with UnifiedAIGateway(
        config=GatewayConfig(mode="self_hosted", p_escalate_threshold=0.50, erratum_mode="salient"),
        judge_engine=_ScriptedJudgeEngine(p_sufficient=0.35, p_escalate=0.78),
        session=sess,
        self_hosted_client=_mock_self_hosted,
    ) as gw_sh:
        resp = gw_sh.handle_openai_chat(
            {
                "model": "vllm-qwen-72b",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Audit auth_mode policy"},
                ],
            }
        )
        assert resp["choices"][0]["message"]["content"] == "Self-hosted verified TLS1.3_ONLY."
        assert resp["x_kvhawk"]["route"] == "self_hosted"
        assert resp["x_kvhawk"]["erratum_mode"] == "salient"
        assert len(sh_captured) == 1
        assert "[KVHAWK DMA CONTEXT]" in str(sh_captured[0]["system"])
        assert "[OVERRIDE ERRATUM — SUPERSEDES PRIOR BLOCK 100" in str(sh_captured[0]["system"])

    # 2. managed_hybrid Anthropic /v1/messages: hard turn -> managed, routine turn -> local
    mg_captured: list[dict[str, Any]] = []

    def _mock_managed(req: dict[str, Any]) -> dict[str, Any]:
        mg_captured.append(req)
        return {
            "text": "Frontier escalation answer: TLS1.3_ONLY active.",
            "model": "frontier-claude-mock",
            "prompt_tokens": 96,
            "completion_tokens": 14,
        }

    with UnifiedAIGateway(
        config=GatewayConfig(mode="managed_hybrid", managed_provider="anthropic", erratum_mode="salient"),
        judge_engine=_ScriptedJudgeEngine(p_sufficient=0.28, p_escalate=0.81),
        session=sess,
        managed_client=_mock_managed,
    ) as gw_mg:
        ant_resp = gw_mg.handle_anthropic_messages(
            {
                "model": "frontier-claude-mock",
                "max_tokens": 256,
                "system": "Follow strict security policy.",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Verify auth_mode and rate_limit_rps"}],
                    }
                ],
            }
        )
        assert ant_resp["type"] == "message"
        assert ant_resp["role"] == "assistant"
        assert ant_resp["stop_reason"] == "end_turn"
        assert ant_resp["content"][0]["type"] == "text"
        assert "TLS1.3_ONLY" in ant_resp["content"][0]["text"]
        assert ant_resp["usage"]["input_tokens"] == 96
        assert ant_resp["usage"]["output_tokens"] == 14
        xk = ant_resp["x_kvhawk"]
        assert xk["route"] == "managed"
        assert xk["erratum_mode"] == "salient"
        assert xk["p_sufficient"] == pytest.approx(0.28)
        assert xk["p_escalate"] == pytest.approx(0.81)
        assert xk["estimated_tokens_saved"] > 7000
        assert xk["overlap_ms"] >= 0.0
        assert len(mg_captured) == 1
        assert "OVERRIDE ERRATUM" in str(mg_captured[0]["system"])

    # 3. Missing endpoint & missing client on escalated route raises RuntimeError (no hardcoded URLs!)
    with UnifiedAIGateway(
        config=GatewayConfig(mode="managed_hybrid"),
        judge_engine=_ScriptedJudgeEngine(p_sufficient=0.10, p_escalate=0.90),
        session=sess,
    ) as gw_unconf:
        with pytest.raises(RuntimeError, match="neither an injected client nor an endpoint URL"):
            gw_unconf.handle_openai_chat({"messages": [{"role": "user", "content": "Hard query"}]})

    # 4. Invalid payloads rejected cleanly
    with UnifiedAIGateway(config=GatewayConfig(mode="local_only")) as gw_val:
        with pytest.raises(ValueError):
            gw_val.handle_openai_chat({"messages": []})
        with pytest.raises(ValueError):
            gw_val.handle_anthropic_messages({"messages": []})


def test_stdlib_http_endpoint_client_openai_and_anthropic_local_server() -> None:
    received: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append((self.path, dict(self.headers.items()), body))
            if self.path == "/v1/messages":
                out = {
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": [{"type": "text", "text": "anthropic_ok"}],
                    "usage": {"input_tokens": 20, "output_tokens": 4},
                }
            else:
                out = {
                    "id": "chatcmpl_test",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "openai_ok"}}],
                    "usage": {"prompt_tokens": 18, "completion_tokens": 3},
                }
            raw = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        client = StdlibHttpEndpointClient()
        oai = client.complete(
            provider="openai",
            endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
            model="test-oai",
            messages=[{"role": "user", "content": "hello"}],
            system="sys",
            api_key="ephemeral-oai-key",
        )
        assert oai["text"] == "openai_ok"
        assert oai["prompt_tokens"] == 18

        ant = client.complete(
            provider="anthropic",
            endpoint=f"http://127.0.0.1:{port}/v1/messages",
            model="test-ant",
            messages=[{"role": "user", "content": "hello"}],
            system="sys",
            api_key="ephemeral-ant-key",
        )
        assert ant["text"] == "anthropic_ok"
        assert ant["prompt_tokens"] == 20
        h0 = {k.lower(): v for k, v in received[0][1].items()}
        h1 = {k.lower(): v for k, v in received[1][1].items()}
        assert h0.get("authorization") == "Bearer ephemeral-oai-key"
        assert h1.get("x-api-key") == "ephemeral-ant-key"
        assert h1.get("anthropic-version") == "2023-06-01"
    finally:
        srv.shutdown()
        srv.server_close()


def test_gateway_100_turn_managed_hybrid_replay_ge_75pct_token_cut() -> None:
    sess = _make_session_with_delta()
    turn_scores = {
        f"q_{i}": (0.30, 0.80) if (i % 5 == 0) else (0.92, 0.08)
        for i in range(100)
    }

    class _ReplayJudge:
        def judge_batch(self, request: JudgeRequest) -> JudgeBatchResponse:
            qid = request.questions[0].question_id
            p_suf, p_esc = turn_scores[qid]
            res = JudgeResult(
                question_id=qid,
                mode="bool",
                label="yes" if p_suf >= 0.5 else "no",
                probs={"yes": p_suf, "no": round(1.0 - p_suf, 6)},
                expected_score=p_suf,
                entropy=0.2,
                p_sufficient=p_suf,
                p_hop_flips=0.04,
                p_escalate=p_esc,
                latency_ms=2.0,
                backend="replay_judge",
                calibrated=True,
            )
            return JudgeBatchResponse(results=(res,), batch_latency_ms=2.0, per_question_ms=2.0)

    managed_calls = 0

    def _mock_frontier(req: dict[str, Any]) -> dict[str, Any]:
        nonlocal managed_calls
        managed_calls += 1
        assert "OVERRIDE ERRATUM" in str(req.get("system") or "")
        return {
            "text": "escalated_solved",
            "model": "frontier-mock",
            "prompt_tokens": 120,
            "completion_tokens": 24,
        }

    with UnifiedAIGateway(
        config=GatewayConfig(mode="managed_hybrid", baseline_context_tokens=8192),
        judge_engine=_ReplayJudge(),
        session=sess,
        managed_client=_mock_frontier,
    ) as gw:
        for i in range(100):
            resp = gw.handle_openai_chat(
                {
                    "model": "hybrid-auto",
                    "messages": [{"role": "user", "content": f"Turn {i}: check auth_mode"}],
                    "x_kvhawk": {"question_id": f"q_{i}", "full_context_tokens": 8192},
                }
            )
            expected_route = "managed" if (i % 5 == 0) else "local"
            assert resp["x_kvhawk"]["route"] == expected_route
        st = gw.stats()
        assert st["total_requests"] == 100
        assert st["route_counts"]["local"] == 80
        assert st["route_counts"]["managed"] == 20
        assert managed_calls == 20
        assert st["managed_token_cut_pct"] >= 75.0


# ---------------------------------------------------------------------------
# 6. Wave 2 Benchmark Script Dry-Run Validation (`0.00 CU`)
# ---------------------------------------------------------------------------
def test_eval_system1_judge_l4_dry_run_cpu(tmp_path: Path) -> None:
    out_json = tmp_path / "v060_eval_dry.json"
    script = REPO_ROOT / "benchmarks" / "v060" / "eval_system1_judge_l4.py"
    res = subprocess.run(
        [sys.executable, str(script), "--dry-run-cpu", "--output", str(out_json)],
        capture_output=True,
        text=True,
        env=_subprocess_env(),
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert out_json.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["mode"] == "dry_run_cpu"
    assert report["cu_used"] == 0.0
    assert report["all_gates_pass"] is True

    lat = report["latency_and_isolation"]
    assert lat["1q_gate_pass"] is True
    assert lat["16q_gate_pass"] is True
    assert lat["16q_max_cross_question_bleed"] == 0.0

    ag = report["agent_decision_300"]
    assert ag["n_val"] == 100 and ag["n_test"] == 200
    assert ag["test_ece_calibrated"] <= 0.03
    assert ag["test_accuracy"] >= 0.90

    err = report["salient_erratum_ab"]
    assert err["unseen64"]["accuracy_salient"] >= 0.80
    assert err["unseen64"]["accuracy_salient"] > err["unseen64"]["accuracy_dry"]
    assert err["unseen64"]["stale_leaks"] == 0
    assert err["unseen64"]["max_erratum_tokens"] <= 32

    hyb = report["managed_hybrid_100turn"]
    assert hyb["managed_token_cut_pct"] >= 75.0
    assert hyb["parity_ok"] is True


# ---------------------------------------------------------------------------
# 7. Adversarial Regression Tests (Multi-Layer, Concurrency, HTTP, Eval)
# ---------------------------------------------------------------------------
def test_erratum_preserves_falsy_values_zero_and_false() -> None:
    e_zero = build_kvlayer_erratum({12: {"value": 0}}, mode="salient")
    assert "TRUE/ACTIVE VALUE IS 0." in e_zero.text
    assert "REMOVED" not in e_zero.text

    e_false = build_kvlayer_erratum([{"block_id": 13, "replacement_value": False}], mode="salient")
    assert "TRUE/ACTIVE VALUE IS False." in e_false.text
    assert "REMOVED" not in e_false.text

    sess = KVContextSession("falsy_sess")
    sess.register_kvimage("base", [{"block_id": "12", "text": "retries = 5"}])
    sess.apply_delta("d0", tombstones=[{"block_id": "12", "value": 0}])
    err = sess.build_active_erratum(mode="salient")
    assert "TRUE/ACTIVE VALUE IS 0." in err.text
    assert "REMOVED" not in err.text


def test_session_multilayer_override_drop_resurfaces_prior_tombstone_no_stale_leak() -> None:
    sess = KVContextSession("multi_layer_sess")
    sess.register_kvimage("base", [{"block_id": "b1", "text": "TIMEOUT = 10"}])
    sess.apply_delta("L1", replacement_blocks=[{"block_id": "b1", "text": "TIMEOUT = 30"}])
    sess.apply_delta("L2", replacement_blocks=[{"block_id": "b1", "text": "TIMEOUT = 90"}])

    assert "TIMEOUT = 90" in sess.build_active_erratum().text

    # Dropping L2 must resurface L1's tombstone and erratum, never leaking stale base TIMEOUT=10
    sess.drop_kvlayer("L2")
    assert sess.is_tombstoned("b1") is True
    err_after_l2 = sess.build_active_erratum(mode="salient")
    assert "TIMEOUT = 30" in err_after_l2.text
    assert "TIMEOUT = 90" not in err_after_l2.text
    paged = sess.page_from_kvimage("base", "TIMEOUT", top_k=2)
    assert paged["hits"] == []
    live = sess.active_blocks()
    assert len(live) == 1 and live[0].text == "TIMEOUT = 30"

    # Dropping L1 restores clean base state
    sess.drop_kvlayer("L1")
    assert sess.is_tombstoned("b1") is False
    assert sess.build_active_erratum().text == ""


def test_session_cross_tenant_tombstone_blocked_on_mounted_layers_and_unpinned_images() -> None:
    sess = KVContextSession("tenant_ext")
    sess.mount_kvlayer("layer_a", [{"block_id": "secret_1", "text": "alpha"}], tenant_salt="salt_alpha")
    with pytest.raises(TenantIsolationError):
        sess.apply_delta("evil_delta", tombstones=["secret_1"], tenant_salt="salt_beta")

    sess2 = KVContextSession("tenant_unpinned")
    sess2.register_kvimage(
        "img_unpinned",
        [{"block_id": "secret_2", "text": "alpha"}],
        tenant_salt="salt_alpha",
        pin_blocks=False,
    )
    with pytest.raises(TenantIsolationError):
        sess2.apply_delta("evil_delta", tombstones=["secret_2"], tenant_salt="salt_beta")
    with pytest.raises(TenantIsolationError):
        sess2.tombstone_block("secret_2", replacement_value="hijack", tenant_salt="salt_beta")


def test_workspace_multilayer_override_consistent_erratum_and_pop_restore(tmp_path: Path) -> None:
    repo = tmp_path / "repo_ml"
    repo.mkdir()
    (repo / "cfg.py").write_text("TIMEOUT = 10\n", encoding="utf-8")

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False, git_layers=False)
    try:
        ws.commit_layer("L1", files={"cfg.py": "TIMEOUT = 30\n"})
        ws.commit_layer("L2", files={"cfg.py": "TIMEOUT = 90\n"})

        # Both tombstoned blocks of cfg.py must reflect current live value (90), zero contradictory 30!
        err_l2 = ws.build_active_erratum(mode="dry", max_tokens=64)
        assert "TIMEOUT = 90" in err_l2.text
        assert "TIMEOUT = 30" not in err_l2.text

        # Popping L2 accurately restores L1's summary (30) for the surviving base tombstone
        ws.pop_layer("L2")
        err_l1 = ws.build_active_erratum(mode="dry", max_tokens=64)
        assert "TIMEOUT = 30" in err_l1.text
        assert "TIMEOUT = 90" not in err_l1.text
    finally:
        ws.close()


def test_concurrent_session_mutations_and_gateway_reads_thread_safe() -> None:
    sess = KVContextSession("conc_gw_sess")
    sess.register_kvimage("base", [{"block_id": str(i), "text": f"k{i} = v{i}"} for i in range(30)])
    errs: list[tuple[str, str, str]] = []
    stop = threading.Event()

    def _mutator(tid: int) -> None:
        for k in range(120):
            if stop.is_set():
                break
            try:
                lid = f"L_{tid}_{k}"
                sess.apply_delta(
                    lid,
                    tombstones=[{"block_id": str(k % 30), "replacement_value": f"v{k}"}],
                    replacement_blocks=[{"block_id": f"r_{tid}_{k}", "text": f"k = v{k}"}],
                    create_checkpoint=False,
                )
                sess.drop_kvlayer(lid)
            except Exception as exc:  # noqa: BLE001
                errs.append((f"mut{tid}", type(exc).__name__, str(exc)))
                stop.set()
                break

    with UnifiedAIGateway(config=GatewayConfig(mode="local_only"), session=sess) as gw:
        def _reader(tid: int) -> None:
            for i in range(60):
                if stop.is_set():
                    break
                try:
                    gw.handle_openai_chat({"messages": [{"role": "user", "content": f"Check k{i % 30}"}]})
                except Exception as exc:  # noqa: BLE001
                    errs.append((f"rdr{tid}", type(exc).__name__, str(exc)))
                    stop.set()
                    break

        threads = [
            threading.Thread(target=_mutator, args=(0,)),
            threading.Thread(target=_mutator, args=(1,)),
            threading.Thread(target=_reader, args=(0,)),
            threading.Thread(target=_reader, args=(1,)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert errs == [], f"Unexpected concurrency errors: {errs}"


def test_gateway_model_fallback_erratum_accounting_symbolic_ids_and_http_errors() -> None:
    # 1. decide_escalation respects compact_includes_erratum (no double-counting)
    err = build_kvlayer_erratum([(1, "TLS1.3")], mode="salient")
    jr = JudgeResult(
        question_id="q0",
        mode="bool",
        label="no",
        probs={"yes": 0.2, "no": 0.8},
        expected_score=0.2,
        entropy=0.5,
        p_sufficient=0.2,
        p_hop_flips=0.0,
        p_escalate=0.8,
        latency_ms=1.0,
    )
    with UnifiedAIGateway(config=GatewayConfig(mode="managed_hybrid")) as gw:
        dec_inc = gw.decide_escalation(
            jr, erratum=err, full_context_tokens=1000, compact_context_tokens=100, compact_includes_erratum=True
        )
        dec_exc = gw.decide_escalation(
            jr, erratum=err, full_context_tokens=1000, compact_context_tokens=100, compact_includes_erratum=False
        )
        assert dec_inc.estimated_tokens_saved == 900
        assert dec_exc.estimated_tokens_saved == 1000 - (100 + err.token_count)

    # 2. self_hosted fallback model uses self_hosted_model (not managed_model) + symbolic block ID consistency
    sess = KVContextSession("sym_gw")
    sess.register_kvimage(
        "base",
        [
            {"block_id": "auth_cfg", "text": "auth = TLS1.0"},
            {"block_id": "rate_cfg", "text": "rps = 100"},
        ],
    )
    sess.tombstone_block("auth_cfg", replacement_value="TLS1.3")
    with UnifiedAIGateway(
        config=GatewayConfig(
            mode="self_hosted",
            self_hosted_model="vllm-local-70b",
            managed_model="frontier-cloud-opus",
        ),
        judge_engine=_ScriptedJudgeEngine(p_sufficient=0.1, p_escalate=0.9),
        session=sess,
        self_hosted_client=lambda _req: {"text": "ok"},
    ) as gw_sh:
        resp_sh = gw_sh.handle_openai_chat({"messages": [{"role": "user", "content": "Check rps"}]})
        assert resp_sh["model"] == "vllm-local-70b"
        # Symbolic ID must be deterministic hash surrogate, not positional 0
        assert resp_sh["x_kvhawk"]["dma_block_ids"][0] != 0
        with pytest.raises(ValueError, match="x_kvhawk"):
            gw_sh.handle_openai_chat({"messages": [{"role": "user", "content": "hi"}], "x_kvhawk": "invalid"})

    # 3. ThreeStreamScheduler.run_turn drains sibling future on exception
    sibling_finished = threading.Event()
    with ThreeStreamScheduler(enable_cuda=False) as sched:
        def _fail_cpu() -> Any:
            raise ValueError("cpu_boom")

        def _slow_pre() -> str:
            time.sleep(0.03)
            sibling_finished.set()
            return "pre_done"

        with pytest.raises(ValueError, match="cpu_boom"):
            sched.run_turn(_fail_cpu, lambda p: p, lambda x: x, prefetch_fn=_slow_pre)
        assert sibling_finished.is_set()

    # 4. StdlibHttpEndpointClient handles HTTP 500, malformed JSON, timeout, and preserves Anthropic system messages
    class _EdgeHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            if self.path == "/http500":
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"internal boom")
            elif self.path == "/bad_json":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"<html>not json</html>")
            elif self.path == "/list_json":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"[1, 2, 3]")
            elif self.path == "/timeout":
                time.sleep(0.25)
                try:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{}")
                except BrokenPipeError:
                    pass
            elif self.path == "/echo_ant":
                parsed = json.loads(raw_body.decode("utf-8"))
                out = {
                    "content": [{"type": "text", "text": json.dumps(parsed)}],
                    "usage": {"input_tokens": 5, "output_tokens": 2},
                }
                payload_b = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload_b)))
                self.end_headers()
                self.wfile.write(payload_b)

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), _EdgeHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    client = StdlibHttpEndpointClient()
    try:
        with pytest.raises(RuntimeError, match="HTTP 500"):
            client.complete(
                provider="openai",
                endpoint=f"http://127.0.0.1:{port}/http500",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
            )
        with pytest.raises(RuntimeError, match="invalid JSON"):
            client.complete(
                provider="openai",
                endpoint=f"http://127.0.0.1:{port}/bad_json",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
            )
        with pytest.raises(RuntimeError, match="non-object JSON"):
            client.complete(
                provider="openai",
                endpoint=f"http://127.0.0.1:{port}/list_json",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
            )
        with pytest.raises(RuntimeError, match="timeout|IO error|connection error"):
            client.complete(
                provider="openai",
                endpoint=f"http://127.0.0.1:{port}/timeout",
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                timeout_s=0.05,
            )
        echoed = client.complete(
            provider="anthropic",
            endpoint=f"http://127.0.0.1:{port}/echo_ant",
            model="m",
            messages=[
                {"role": "system", "content": "PRESERVE_ME"},
                {"role": "user", "content": "hi"},
            ],
            system="BASE_SYS",
        )
        sent_body = json.loads(echoed["text"])
        assert "BASE_SYS" in sent_body["system"]
        assert "PRESERVE_ME" in sent_body["system"]
        assert all(m["role"] != "system" for m in sent_body["messages"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_eval_script_queries_real_engine_on_val_and_supports_judge_protocol() -> None:
    import importlib.util
    from kvhawk.gateway import HeuristicCPUJudgeEngine

    script_path = REPO_ROOT / "benchmarks" / "v060" / "eval_system1_judge_l4.py"
    spec = importlib.util.spec_from_file_location("eval_v060_mod", str(script_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. run_latency_and_isolation_suite works with any pure JudgeEngineProtocol
    lat = mod.run_latency_and_isolation_suite(HeuristicCPUJudgeEngine(), n_iters=2)
    assert lat["16q_max_cross_question_bleed"] == 0.0

    # 2. run_agent_decision_300_suite queries the engine on val (100) + uncal test (200) + cal test (200)
    base_eng = mod.DryRunSystem1JudgeEngine(seed=60)
    queried_count = 0

    class _CountingWrapper:
        def set_temperature(self, t: float) -> None:
            base_eng.set_temperature(t)

        def judge_batch(self, request: JudgeRequest) -> JudgeBatchResponse:
            nonlocal queried_count
            queried_count += len(request.questions)
            return base_eng.judge_batch(request)

    ag = mod.run_agent_decision_300_suite(_CountingWrapper(), seed=60)
    assert queried_count == 500
    assert ag["test_ece_calibrated"] <= 0.03
    assert ag["test_accuracy"] >= 0.90
