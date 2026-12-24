"""CPU verification suite for v2.9.0: KVH-311 (Stratum git co-change), KVH-155 (CtrlB-Recall), KVH-148 (Contexture), and v2.8.1 CI hardening (ZERO_TORCH_OK)."""
from __future__ import annotations

import http.server
import json
import socketserver
import subprocess
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path

import pytest

from kvhawk.agent_kits import MCP_INSTRUCTIONS, render_local_system_prompt
from kvhawk.cochange_graph import CoChangeNeighbor, GitCoChangeGraph
from kvhawk.context_pruner import (
    _classify_shell_command,
    _is_error_tool_result,
    _norm_path,
    prune_superseded_tool_outputs,
)
from kvhawk.mcp_server import MCPServer
from kvhawk.onnx_embedder import OnnxInt8Embedder, has_local_onnx_model
from kvhawk.proxy_server import (
    KVHawkProxyServer,
    _set_message_text,
    compact_messages_to_budget,
    estimate_tokens,
)
from kvhawk.secret_scrubber import scrub_secrets
from kvhawk.symbol_graph import SymbolGraphIndex
from kvhawk.workspace import KVHawkWorkspace


def _assert_zero_torch() -> None:
    forbidden = [m for m in ("torch", "transformers", "triton", "modal") if m in sys.modules]
    assert not forbidden, f"Forbidden GPU modules imported: {forbidden}"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _git_commit(repo: Path, msg: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=hawk@example.com", "-c", "user.name=hawk", "commit", "-qm", msg],
        check=True,
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# Part 1 (KVH-311 Stratum): Git Co-Change Edges
# ---------------------------------------------------------------------------
def test_stratum_git_cochange_graph_and_locate_stubs(tmp_path: Path) -> None:
    # Graceful empty no-op outside git repos
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    (non_git / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
    empty_g = GitCoChangeGraph.from_repo(non_git)
    assert empty_g.n_edges == 0
    assert empty_g.neighbors("a.py") == []

    # Synthetic git repo with two files that share ZERO AST imports/calls
    repo = tmp_path / "cochange_repo"
    repo.mkdir()
    _git(repo, "init", "-q")

    billing = repo / "billing.py"
    audit = repo / "audit_log.py"
    solo = repo / "solo.py"
    importer = repo / "gateway.py"

    solo.write_text("def solo_ping():\n    return 'pong'\n", encoding="utf-8")
    _git(repo, "add", "solo.py")
    _git_commit(repo, "init solo")

    for i in range(1, 4):
        billing.write_text(
            f"def compute_invoice(subtotal, tax_rate=0.{i}):\n"
            f"    return round(subtotal * (1.0 + tax_rate), 2)\n",
            encoding="utf-8",
        )
        audit.write_text(
            f"def record_ledger_entry(tx_id, amount):\n"
            f"    return {{'tx': tx_id, 'amount': amount, 'rev': {i}}}\n",
            encoding="utf-8",
        )
        _git(repo, "add", "billing.py", "audit_log.py")
        _git_commit(repo, f"cochange rev {i}")

    # Giant bulk commit (> max_files_per_commit=12) must be ignored
    for idx in range(14):
        bf = repo / f"bulk_{idx:02d}.py"
        bf.write_text(f"VAL_{idx} = {idx}\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git_commit(repo, "bulk generated files")

    # Add an explicit AST-importing file committed once with billing.py to ensure no duplicate co_change stub
    importer.write_text(
        "from billing import compute_invoice\n\n"
        "def charge_gateway(total):\n"
        "    return compute_invoice(total)\n",
        encoding="utf-8",
    )
    billing.write_text(billing.read_text(encoding="utf-8") + "\n# rev4\n", encoding="utf-8")
    _git(repo, "add", "gateway.py", "billing.py")
    _git_commit(repo, "add gateway importing billing")

    g = GitCoChangeGraph.from_repo(repo, max_commits=50, max_files_per_commit=12)
    assert g.n_edges >= 1
    nbs = g.neighbors("billing.py", top_k=5)
    assert any(n.rel_path == "audit_log.py" and n.cochange_count == 3 and n.score > 0.0 for n in nbs)
    assert all(not n.rel_path.startswith("bulk_") for n in nbs)

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False)
    try:
        st = ws.stats()
        assert st["co_change_edges"] >= 1

        loc = ws.locate("compute_invoice", top_k=2, include_graph_stubs=True)
        stubs = loc.get("graph_stubs") or []
        co_stubs = [s for s in stubs if s.get("relation") == "co_change"]
        assert co_stubs, f"Expected co_change stubs in locate(), got: {stubs}"
        audit_stub = next((s for s in co_stubs if s["rel_path"] == "audit_log.py"), None)
        assert audit_stub is not None
        assert audit_stub["co_change_count"] == 3
        assert audit_stub["co_change_score"] > 0.0
        assert audit_stub["location"] == f"{audit_stub['rel_path']}:{audit_stub['line_start']}"
        assert "record_ledger_entry" in audit_stub["signature"]

        # AST-linked file (gateway.py <-> billing.py) must NOT be duplicated as co_change when locating charge_gateway
        loc_gw = ws.locate("charge_gateway", top_k=2, include_graph_stubs=True)
        gw_stubs = loc_gw.get("graph_stubs") or []
        assert any(s["rel_path"] == "billing.py" and s["relation"] != "co_change" for s in gw_stubs)
        assert not any(s["rel_path"] == "billing.py" and s["relation"] == "co_change" for s in gw_stubs)
    finally:
        ws.close()
    _assert_zero_torch()


# ---------------------------------------------------------------------------
# Part 2 (KVH-155 CtrlB-Recall): Standing Post-Compaction Recall Rule
# ---------------------------------------------------------------------------
def test_ctrlb_recall_standing_rule_in_mcp_instructions_and_initialize(tmp_path: Path) -> None:
    low = MCP_INSTRUCTIONS.lower()
    assert "compaction" in low
    assert "never" in low
    assert "kvhawk_locate" in MCP_INSTRUCTIONS
    assert "kvhawk_read_many" in MCP_INSTRUCTIONS

    local_prompt = render_local_system_prompt()
    assert "compaction" in local_prompt.lower()
    assert estimate_tokens(local_prompt) < 350

    repo = tmp_path / "mcp_ctrlb"
    repo.mkdir()
    (repo / "app.py").write_text("def run():\n    return 42\n", encoding="utf-8")
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False)
    try:
        for prof in ("agent", "daily", "full"):
            srv = MCPServer(ws, profile=prof)
            init = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})["result"]
            inst = init["instructions"]
            assert "compaction" in inst.lower()
            assert "kvhawk_locate" in inst and "kvhawk_read_many" in inst
    finally:
        ws.close()
    _assert_zero_torch()


# ---------------------------------------------------------------------------
# Part 3 (KVH-148 Contexture): Deterministic Tool-Supersession Pruning & Proxy
# ---------------------------------------------------------------------------
def test_contexture_prune_superseded_tool_outputs_cuts_over_75_pct() -> None:
    old_file_1 = "[FILE: src/engine.py]\n" + "\n".join(f"def old_fn_{i}(x): return x + {i}" for i in range(45))
    old_file_2 = "[FILE: src/engine.py]\n" + "\n".join(f"def mid_fn_{i}(x): return x * {i}" for i in range(45))
    latest_file = "[FILE: src/engine.py]\n" + "\n".join(f"def new_fn_{i}(x): return x - {i}" for i in range(18))

    old_diff = "diff --git a/src/engine.py b/src/engine.py\n" + "\n".join(f"-old line {i}\n+mid line {i}" for i in range(30))
    latest_diff = "diff --git a/src/engine.py b/src/engine.py\n-mid line 0\n+final line 0\n" + ("# ctx\n" * 60)

    old_pytest_1 = (
        "=== test session starts ===\n"
        + "\n".join(f"tests/test_engine.py::test_case_{i} FAILED" for i in range(30))
        + "\n===== 30 failed in 1.20s ====="
    )
    old_pytest_2 = (
        "=== test session starts ===\n"
        + "\n".join(f"tests/test_engine.py::test_case_{i} PASSED" for i in range(28))
        + "\n===== 2 failed, 28 passed in 1.10s ====="
    )
    latest_pytest = "=== test session starts ===\n" + ("tests/test_engine.py::test_all PASSED\n" * 8) + "===== 30 passed in 0.85s ====="

    messages = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Fix engine.py"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": '{"path": "src/engine.py"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": old_file_1},
        {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "run_command", "arguments": '{"command": "pytest -q"}'}}]},
        {"role": "tool", "tool_call_id": "c2", "content": old_pytest_1},
        {"role": "assistant", "tool_calls": [{"id": "c3", "function": {"name": "read_file", "arguments": '{"path": "./src/engine.py"}'}}]},
        {"role": "tool", "tool_call_id": "c3", "content": old_file_2},
        {"role": "assistant", "tool_calls": [{"id": "c4", "function": {"name": "run_command", "arguments": '{"command": "git diff"}'}}]},
        {"role": "tool", "tool_call_id": "c4", "content": old_diff},
        {"role": "assistant", "tool_calls": [{"id": "c5", "function": {"name": "run_command", "arguments": '{"command": "python -m pytest"}'}}]},
        {"role": "tool", "tool_call_id": "c5", "content": old_pytest_2},
        # Anthropic-style tool_use + tool_result for latest read, plus latest diff & pytest
        {"role": "assistant", "content": [{"type": "tool_use", "id": "u6", "name": "kvhawk_read_many", "input": {"spans": [{"rel_path": "src/engine.py"}]}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u6", "content": latest_file}]},
        {"role": "tool", "content": latest_diff},
        {"role": "tool", "content": latest_pytest},
    ]

    def _tool_toks(msgs: list[dict]) -> int:
        tot = 0
        for m in msgs:
            if m.get("role") == "tool":
                tot += estimate_tokens(str(m.get("content") or ""))
            elif m.get("role") == "user" and isinstance(m.get("content"), list):
                for blk in m["content"]:
                    if isinstance(blk, dict) and blk.get("type") == "tool_result":
                        tot += estimate_tokens(str(blk.get("content") or ""))
        return tot

    before_toks = _tool_toks(messages)
    res = prune_superseded_tool_outputs(messages, min_chars_to_prune=240)
    pruned = res["messages"]
    after_toks = _tool_toks(pruned)

    assert res["pruned_count"] == 5
    assert res["tokens_pruned"] > 0
    assert res["superseded_kinds"] == {"file_read": 2, "test_run": 2, "git_diff": 1}
    cut_ratio = 1.0 - (after_toks / float(before_toks))
    assert cut_ratio > 0.75, f"Expected >75% tool-output token cut, got {cut_ratio:.2%}"

    # Verify exact placeholder format on superseded turns and verbatim preservation of latest outputs
    for idx in (3, 5, 7, 9, 11):
        txt = pruned[idx]["content"]
        assert txt.startswith("[SUPERSEDED: ") and "tok pruned)]" in txt
        assert f"turn {idx} ->" in txt
    assert pruned[13]["content"][0]["content"] == latest_file
    assert pruned[14]["content"] == latest_diff
    assert pruned[15]["content"] == latest_pytest

    # Short outputs (< min_chars_to_prune) remain untouched
    short_msgs = [
        {"role": "tool", "content": "[FILE: tiny.py]\nx = 1\n"},
        {"role": "tool", "content": "[FILE: tiny.py]\nx = 2\n"},
    ]
    short_res = prune_superseded_tool_outputs(short_msgs, min_chars_to_prune=240)
    assert short_res["pruned_count"] == 0
    assert short_res["messages"] == short_msgs
    _assert_zero_torch()


def test_proxy_server_contexture_header_stats_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_payloads: list[dict] = []

    class _UpstreamHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            clen = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(clen).decode("utf-8"))
            captured_payloads.append(body)
            resp = json.dumps({"id": "mock", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    up = _Srv(("127.0.0.1", 0), _UpstreamHandler)
    up_port = up.server_address[1]
    th = threading.Thread(target=up.serve_forever, daemon=True)
    th.start()

    old_read = "[FILE: srv.py]\n" + ("def stale_impl(): return 1\n" * 20)
    new_read = "[FILE: srv.py]\n" + ("def fresh_impl(): return 2\n" * 12)
    req_body = {
        "model": "qwen2.5-coder",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "assistant", "tool_calls": [{"id": "t1", "function": {"name": "read_file", "arguments": '{"path": "srv.py"}'}}]},
            {"role": "tool", "tool_call_id": "t1", "content": old_read},
            {"role": "assistant", "tool_calls": [{"id": "t2", "function": {"name": "read_file", "arguments": '{"path": "srv.py"}'}}]},
            {"role": "tool", "tool_call_id": "t2", "content": new_read},
            {"role": "user", "content": "Summarize"},
        ],
    }

    proxy = KVHawkProxyServer(upstream_url=f"http://127.0.0.1:{up_port}", port=0, max_ctx=8192)
    proxy_off = KVHawkProxyServer(upstream_url=f"http://127.0.0.1:{up_port}", port=0, max_ctx=8192, prune_superseded=False)
    try:
        info = proxy.start()
        for route in ("/v1/chat/completions", "/api/chat"):
            req = urllib.request.Request(
                f"http://{info['host']}:{info['port']}{route}",
                data=json.dumps(req_body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                assert resp.status == 200
                assert resp.headers.get("X-KVHawk-Superseded-Pruned") == "1"
                assert int(resp.headers.get("X-KVHawk-Tokens-Saved") or 0) > 0
        st = proxy.stats()
        assert st["superseded_pruned_total"] == 2
        assert st["superseded_tokens_saved_total"] > 0
        assert st["compacted_requests"] == 0
        assert captured_payloads[0]["messages"][2]["content"].startswith("[SUPERSEDED: file_read srv.py")
        assert captured_payloads[0]["messages"][4]["content"] == new_read

        # Opt-out via prune_superseded=False and env KVHAWK_PRUNE_SUPERSEDED=0
        info_off = proxy_off.start()
        req_off = urllib.request.Request(
            f"http://{info_off['host']}:{info_off['port']}/v1/chat/completions",
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_off, timeout=5.0) as resp_off:
            assert resp_off.headers.get("X-KVHawk-Superseded-Pruned") == "0"
        assert captured_payloads[-1]["messages"][2]["content"] == old_read

        monkeypatch.setenv("KVHAWK_PRUNE_SUPERSEDED", "0")
        req_env = urllib.request.Request(
            f"http://{info['host']}:{info['port']}/v1/chat/completions",
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_env, timeout=5.0) as resp_env:
            assert resp_env.headers.get("X-KVHawk-Superseded-Pruned") == "0"
    finally:
        proxy.stop()
        proxy_off.stop()
        up.shutdown()
        up.server_close()
    _assert_zero_torch()


def test_offline_hf_local_entry_not_found_never_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    def _boom(*_a, **_kw):
        raise LocalEntryNotFoundError("not in local HF cache")

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    assert has_local_onnx_model("Xenova/bge-small-en-v1.5") is False
    emb = OnnxInt8Embedder(model_id="Xenova/bge-small-en-v1.5")
    assert emb.try_ensure_loaded(timeout_s=1.0) is False
    _assert_zero_torch()


# ---------------------------------------------------------------------------
# Part 4: Adversarial Regression Tests (Contexture 1A/1B/1C/1G, cat, Stratum NS)
# ---------------------------------------------------------------------------
def test_adversarial_1a_distinct_pytest_and_diff_targets_never_collide() -> None:
    out_a = "=== test session starts ===\n" + ("tests/test_a.py::test_1 PASSED\n" * 16) + "===== 16 passed in 0.2s ====="
    out_b = "=== test session starts ===\n" + ("tests/test_b.py::test_2 PASSED\n" * 16) + "===== 16 passed in 0.3s ====="
    diff_a = "diff --git a/src/a.py b/src/a.py\n" + ("\n".join(f"+line {i}" for i in range(40)))
    diff_b = "diff --git a/src/b.py b/src/b.py\n" + ("\n".join(f"+line {i}" for i in range(40)))

    assert _classify_shell_command("pytest tests/test_a.py") == ("test_run", "pytest::tests/test_a.py")
    assert _classify_shell_command("pytest ./tests/test_b.py") == ("test_run", "pytest::tests/test_b.py")
    assert _classify_shell_command("git diff src/a.py") == ("git_diff", "git_diff::src/a.py")
    assert _classify_shell_command("git diff src/b.py") == ("git_diff", "git_diff::src/b.py")
    assert _classify_shell_command("cargo test mod_a") != _classify_shell_command("cargo test mod_b")
    assert _classify_shell_command("go test ./pkg/a") != _classify_shell_command("go test ./pkg/b")
    assert _classify_shell_command("ruff check src/a.py") != _classify_shell_command("ruff check src/b.py")
    assert _classify_shell_command("mypy src/a.py") != _classify_shell_command("mypy src/b.py")
    assert _classify_shell_command("tsc src/a.ts") != _classify_shell_command("tsc src/b.ts")

    # Distinct targets must prune 0
    distinct_msgs = [
        {"role": "assistant", "tool_calls": [{"id": "p1", "function": {"name": "run_command", "arguments": '{"command": "pytest tests/test_a.py"}'}}]},
        {"role": "tool", "tool_call_id": "p1", "content": out_a},
        {"role": "assistant", "tool_calls": [{"id": "p2", "function": {"name": "run_command", "arguments": '{"command": "pytest tests/test_b.py"}'}}]},
        {"role": "tool", "tool_call_id": "p2", "content": out_b},
        {"role": "assistant", "tool_calls": [{"id": "d1", "function": {"name": "run_command", "arguments": '{"command": "git diff src/a.py"}'}}]},
        {"role": "tool", "tool_call_id": "d1", "content": diff_a},
        {"role": "assistant", "tool_calls": [{"id": "d2", "function": {"name": "run_command", "arguments": '{"command": "git diff src/b.py"}'}}]},
        {"role": "tool", "tool_call_id": "d2", "content": diff_b},
    ]
    res_distinct = prune_superseded_tool_outputs(distinct_msgs, min_chars_to_prune=100)
    assert res_distinct["pruned_count"] == 0
    assert res_distinct["messages"][1]["content"] == out_a
    assert res_distinct["messages"][5]["content"] == diff_a

    # Text-signature fallback with `$ cmd` also preserves distinct target scope
    fallback_distinct = [
        {"role": "tool", "content": f"$ pytest tests/test_a.py\n{out_a}"},
        {"role": "tool", "content": f"$ pytest tests/test_b.py\n{out_b}"},
    ]
    assert prune_superseded_tool_outputs(fallback_distinct, min_chars_to_prune=100)["pruned_count"] == 0

    # Repeated same target DOES prune 1
    repeated_msgs = [
        {"role": "assistant", "tool_calls": [{"id": "p1", "function": {"name": "run_command", "arguments": '{"command": "pytest -q tests/test_a.py"}'}}]},
        {"role": "tool", "tool_call_id": "p1", "content": out_a},
        {"role": "assistant", "tool_calls": [{"id": "p2", "function": {"name": "run_command", "arguments": '{"command": "python -m pytest ./tests/test_a.py"}'}}]},
        {"role": "tool", "tool_call_id": "p2", "content": out_a},
    ]
    res_rep = prune_superseded_tool_outputs(repeated_msgs, min_chars_to_prune=100)
    assert res_rep["pruned_count"] == 1
    assert res_rep["messages"][1]["content"].startswith("[SUPERSEDED: test_run pytest::tests/test_a.py")
    assert res_rep["messages"][3]["content"] == out_a
    _assert_zero_torch()


def test_adversarial_1b_disjoint_line_ranges_and_skeleton_never_prune_full_read() -> None:
    chunk_1 = "[FILE: src/big.py]\n" + "\n".join(f"line_{i} = {i}" for i in range(1, 51))
    chunk_2 = "[FILE: src/big.py]\n" + "\n".join(f"line_{i} = {i}" for i in range(200, 251))
    full_txt = "[FILE: src/big.py]\n" + "\n".join(f"line_{i} = {i}" for i in range(1, 120))
    skel_txt = "[FILE: src/big.py]\n" + "\n".join(f"def stub_{i}(): ..." for i in range(30))

    # Disjoint line ranges (1..50 vs 200..250) must prune 0
    disjoint_msgs = [
        {"role": "assistant", "tool_calls": [{"id": "r1", "function": {"name": "read_file", "arguments": '{"path": "src/big.py", "start_line": 1, "end_line": 50}'}}]},
        {"role": "tool", "tool_call_id": "r1", "content": chunk_1},
        {"role": "assistant", "tool_calls": [{"id": "r2", "function": {"name": "read_file", "arguments": '{"path": "src/big.py", "start_line": 200, "end_line": 250}'}}]},
        {"role": "tool", "tool_call_id": "r2", "content": chunk_2},
    ]
    assert prune_superseded_tool_outputs(disjoint_msgs, min_chars_to_prune=100)["pruned_count"] == 0

    # Full read followed by skeleton read must prune 0
    full_then_skel = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "u1", "name": "kvhawk_read_many", "input": {"spans": [{"rel_path": "src/big.py"}], "detail": "full"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1", "content": full_txt}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "u2", "name": "kvhawk_read_many", "input": {"spans": [{"rel_path": "src/big.py"}], "detail": "skeleton"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u2", "content": skel_txt}]},
    ]
    assert prune_superseded_tool_outputs(full_then_skel, min_chars_to_prune=100)["pruned_count"] == 0

    # Partial 1..50 followed by full-file read_file DOES prune 1
    partial_then_full = [
        {"role": "assistant", "tool_calls": [{"id": "r1", "function": {"name": "read_file", "arguments": '{"path": "src/big.py", "start_line": 1, "end_line": 50}'}}]},
        {"role": "tool", "tool_call_id": "r1", "content": chunk_1},
        {"role": "assistant", "tool_calls": [{"id": "r2", "function": {"name": "read_file", "arguments": '{"path": "src/big.py"}'}}]},
        {"role": "tool", "tool_call_id": "r2", "content": full_txt},
    ]
    res_pf = prune_superseded_tool_outputs(partial_then_full, min_chars_to_prune=100)
    assert res_pf["pruned_count"] == 1
    assert res_pf["messages"][1]["content"].startswith("[SUPERSEDED: file_read src/big.py")
    assert res_pf["messages"][3]["content"] == full_txt

    # Multi-file kvhawk_read_many only pruned when EVERY span is covered
    many_out = json.dumps({"spans": [
        {"rel_path": "src/a.py", "line_start": 1, "line_end": 50, "text": "x" * 180},
        {"rel_path": "src/b.py", "line_start": 1, "line_end": 50, "text": "y" * 180},
    ]})
    many_partial = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "m1", "name": "kvhawk_read_many", "input": {"spans": [{"rel_path": "src/a.py", "line_start": 1, "line_end": 50}, {"rel_path": "src/b.py", "line_start": 1, "line_end": 50}]}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "m1", "content": many_out}]},
        {"role": "assistant", "tool_calls": [{"id": "ra", "function": {"name": "read_file", "arguments": '{"path": "src/a.py"}'}}]},
        {"role": "tool", "tool_call_id": "ra", "content": "[FILE: src/a.py]\n" + ("a = 1\n" * 40)},
    ]
    assert prune_superseded_tool_outputs(many_partial, min_chars_to_prune=100)["pruned_count"] == 0

    many_covered = many_partial + [
        {"role": "assistant", "tool_calls": [{"id": "rb", "function": {"name": "read_file", "arguments": '{"path": "src/b.py", "start_line": 1, "end_line": 100}'}}]},
        {"role": "tool", "tool_call_id": "rb", "content": "[FILE: src/b.py]\n" + ("b = 2\n" * 40)},
    ]
    assert prune_superseded_tool_outputs(many_covered, min_chars_to_prune=100)["pruned_count"] == 1
    _assert_zero_torch()


def test_adversarial_1c_user_and_assistant_prose_never_pruned() -> None:
    user_pytest_prose = (
        "Here is the pytest output I saw earlier:\n"
        "=== test session starts ===\n"
        + ("tests/test_app.py::test_x FAILED\n" * 20)
        + "===== 20 failed in 0.5s ====="
    )
    user_diff_prose = "diff --git a/src/foo.py b/src/foo.py\n" + ("\n".join(f"+added {i}" for i in range(40)))
    asst_cat_prose = "$ cat src/foo.py\n" + ("\n".join(f"def f_{i}(): return {i}" for i in range(30)))
    asst_branch_prose = "On branch main\nChanges not staged for commit:\n" + ("\tmodified: src/foo.py\n" * 20)

    msgs = [
        {"role": "user", "content": user_pytest_prose},
        {"role": "assistant", "content": asst_cat_prose},
        {"role": "user", "content": [{"type": "text", "text": user_diff_prose}]},
        {"role": "assistant", "content": asst_branch_prose},
        {"role": "tool", "content": "=== test session starts ===\n" + ("tests/test_app.py::test_x PASSED\n" * 15) + "===== 15 passed in 0.2s ====="},
        {"role": "tool", "content": "diff --git a/src/foo.py b/src/foo.py\n" + ("\n".join(f"+final {i}" for i in range(40)))},
        {"role": "tool", "content": "[FILE: src/foo.py]\n" + ("\n".join(f"def new_{i}(): return {i}" for i in range(30)))},
        {"role": "tool", "content": "On branch main\nnothing to commit, working tree clean\n" + (" " * 240)},
    ]
    res = prune_superseded_tool_outputs(msgs, min_chars_to_prune=100)
    assert res["pruned_count"] == 0
    assert res["messages"][0]["content"] == user_pytest_prose
    assert res["messages"][1]["content"] == asst_cat_prose
    assert res["messages"][2]["content"][0]["text"] == user_diff_prose
    assert res["messages"][3]["content"] == asst_branch_prose
    _assert_zero_torch()


def test_adversarial_1g_edit_file_never_prunes_prior_read_file() -> None:
    read_txt = "[FILE: src/service.py]\n" + "\n".join(f"def svc_{i}(): return {i}" for i in range(35))
    edit_out = "[FILE: src/service.py]\n" + ("Updated lines 1-10 successfully\n" * 15)

    msgs = [
        {"role": "assistant", "tool_calls": [{"id": "r1", "function": {"name": "read_file", "arguments": '{"path": "src/service.py"}'}}]},
        {"role": "tool", "tool_call_id": "r1", "content": read_txt},
        {"role": "assistant", "tool_calls": [{"id": "e1", "function": {"name": "edit_file", "arguments": '{"path": "src/service.py", "target": "x", "replacement": "y"}'}}]},
        {"role": "tool", "tool_call_id": "e1", "content": edit_out},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "e2", "name": "kvhawk_edit_symbol", "input": {"rel_path": "src/service.py", "symbol": "svc_0"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "e2", "content": edit_out}]},
        {"role": "assistant", "tool_calls": [{"id": "e3", "function": {"name": "replace_file_content", "arguments": '{"TargetFile": "src/service.py"}'}}]},
        {"role": "tool", "tool_call_id": "e3", "content": edit_out},
    ]
    res = prune_superseded_tool_outputs(msgs, min_chars_to_prune=100)
    assert res["pruned_count"] == 0
    assert res["messages"][1]["content"] == read_txt
    _assert_zero_torch()


def test_adversarial_cat_flags_and_multi_file_args() -> None:
    assert _classify_shell_command("cat -n foo.py") == ("file_read", "foo.py")
    assert _classify_shell_command("cat -b -s ./src/foo.py") == ("file_read", "src/foo.py")

    foo_body = "\n".join(f"foo_line_{i} = {i}" for i in range(40))
    bar_body = "\n".join(f"bar_line_{i} = {i}" for i in range(40))
    ab_body = foo_body + "\n" + bar_body

    # `cat -n foo.py` must NOT collide with `cat -n bar.py` as `"-n"`
    distinct_cat = [
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "run_command", "arguments": '{"command": "cat -n foo.py"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": foo_body},
        {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "run_command", "arguments": '{"command": "cat -n bar.py"}'}}]},
        {"role": "tool", "tool_call_id": "c2", "content": bar_body},
    ]
    assert prune_superseded_tool_outputs(distinct_cat, min_chars_to_prune=100)["pruned_count"] == 0

    # Text-signature fallback for `cat -n foo.py` vs `cat -n bar.py`
    fallback_cat = [
        {"role": "tool", "content": f"$ cat -n foo.py\n{foo_body}"},
        {"role": "tool", "content": f"$ cat -n bar.py\n{bar_body}"},
    ]
    assert prune_superseded_tool_outputs(fallback_cat, min_chars_to_prune=100)["pruned_count"] == 0

    # `cat a.py b.py` extracts BOTH a.py and b.py; only pruned once BOTH are later read
    multi_cat_partial = [
        {"role": "assistant", "tool_calls": [{"id": "cm", "function": {"name": "run_command", "arguments": '{"command": "cat a.py b.py"}'}}]},
        {"role": "tool", "tool_call_id": "cm", "content": ab_body},
        {"role": "assistant", "tool_calls": [{"id": "ra", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]},
        {"role": "tool", "tool_call_id": "ra", "content": foo_body},
    ]
    assert prune_superseded_tool_outputs(multi_cat_partial, min_chars_to_prune=100)["pruned_count"] == 0

    multi_cat_full = multi_cat_partial + [
        {"role": "assistant", "tool_calls": [{"id": "rb", "function": {"name": "read_file", "arguments": '{"path": "b.py"}'}}]},
        {"role": "tool", "tool_call_id": "rb", "content": bar_body},
    ]
    res_mc = prune_superseded_tool_outputs(multi_cat_full, min_chars_to_prune=100)
    assert res_mc["pruned_count"] == 1
    assert res_mc["messages"][1]["content"].startswith("[SUPERSEDED: file_read a.py (+1 more)")
    _assert_zero_torch()


def test_cochange_stubs_respect_namespace_isolation() -> None:
    blocks = {
        1: types.SimpleNamespace(
            block_id=1, rel_path="billing.py", namespace="ns_alpha", symbol_name="compute_alpha",
            enclosing_scope="", ast_kind="function", text="def compute_alpha():\n    return 1\n",
            line_start=1, line_end=2, edge_ids=(),
        ),
        2: types.SimpleNamespace(
            block_id=2, rel_path="audit_log.py", namespace="ns_alpha", symbol_name="alpha_ledger",
            enclosing_scope="", ast_kind="function", text="def alpha_ledger():\n    return 'a'\n",
            line_start=1, line_end=2, edge_ids=(),
        ),
        3: types.SimpleNamespace(
            block_id=3, rel_path="billing.py", namespace="ns_beta", symbol_name="compute_beta",
            enclosing_scope="", ast_kind="function", text="def compute_beta():\n    return 2\n",
            line_start=1, line_end=2, edge_ids=(),
        ),
        4: types.SimpleNamespace(
            block_id=4, rel_path="audit_log.py", namespace="ns_beta", symbol_name="beta_ledger",
            enclosing_scope="", ast_kind="function", text="def beta_ledger():\n    return 'b'\n",
            line_start=1, line_end=2, edge_ids=(),
        ),
        5: types.SimpleNamespace(
            block_id=5, rel_path="only_alpha.py", namespace="ns_gamma", symbol_name="gamma_billing",
            enclosing_scope="", ast_kind="function", text="def gamma_billing():\n    return 3\n",
            line_start=1, line_end=2, edge_ids=(),
        ),
    }

    sg = SymbolGraphIndex()
    sg.build_base(list(blocks.values()), {})

    co_g = GitCoChangeGraph(
        adj={
            "billing.py": (CoChangeNeighbor(rel_path="audit_log.py", cochange_count=5, score=0.95),),
            "only_alpha.py": (CoChangeNeighbor(rel_path="audit_log.py", cochange_count=4, score=0.85),),
        },
        file_commit_counts={"billing.py": 5, "audit_log.py": 5, "only_alpha.py": 4},
        n_commits=5,
        n_edges=2,
    )

    stubs_alpha = sg.pack_1hop_stubs([1], tombstones=set(), blocks=blocks, max_stubs=6, cochange_graph=co_g)
    assert len(stubs_alpha) == 1
    assert stubs_alpha[0]["rel_path"] == "audit_log.py"
    assert stubs_alpha[0]["symbol"] == "alpha_ledger"

    stubs_beta = sg.pack_1hop_stubs([3], tombstones=set(), blocks=blocks, max_stubs=6, cochange_graph=co_g)
    assert len(stubs_beta) == 1
    assert stubs_beta[0]["rel_path"] == "audit_log.py"
    assert stubs_beta[0]["symbol"] == "beta_ledger"

    # Namespace ns_gamma has no `audit_log.py`; must NOT pull from ns_alpha or ns_beta
    stubs_gamma = sg.pack_1hop_stubs([5], tombstones=set(), blocks=blocks, max_stubs=6, cochange_graph=co_g)
    assert stubs_gamma == []
    _assert_zero_torch()


# ---------------------------------------------------------------------------
# Part 5: Round-2 Adversarial Regression Tests (2A, 2B, 2C, 2E, 2G, 2H, 3A, 3B)
# ---------------------------------------------------------------------------
def test_round2_2a_errored_empty_and_shortcircuited_never_supersede() -> None:
    assert _is_error_tool_result("", kind="file_read") is True
    assert _is_error_tool_result("   \n\t ", kind="git_diff") is True
    assert _is_error_tool_result("ok text", is_error_flag=True, kind="file_read") is True
    for err_sample in (
        "FileNotFoundError: [Errno 2] No such file or directory: 'src/missing.py'",
        "PermissionError: [Errno 13] Permission denied: 'src/secret.py'",
        "IsADirectoryError: [Errno 21] Is a directory: 'src/'",
        "OSError: [Errno 5] Input/output error",
        "Error: failed to read file",
        "Traceback (most recent call last):\n  File \"x.py\", line 1\nRuntimeError: boom",
        "fatal: not a git repository (or any of the parent directories): .git",
        "bash: pytest: command not found",
        '{"ok": false, "error": "missing"}',
        '{"error": "bad request"}',
    ):
        assert _is_error_tool_result(err_sample, kind="file_read") is True

    valid_read = "[FILE: src/app.py]\n" + "\n".join(f"def fn_{i}(): return {i}" for i in range(30))
    valid_diff = "diff --git a/src/app.py b/src/app.py\n" + "\n".join(f"+line {i}" for i in range(35))
    valid_status = "On branch main\nChanges not staged for commit:\n" + ("\tmodified: src/app.py\n" * 20)
    pass_b = "=== test session starts ===\n" + ("tests/test_b.py::test_ok PASSED\n" * 15) + "===== 15 passed in 0.2s ====="
    fail_a = "=== test session starts ===\n" + ("tests/test_a.py::test_bad FAILED\n" * 15) + "===== 15 failed in 0.2s ====="
    pass_a = "=== test session starts ===\n" + ("tests/test_a.py::test_bad PASSED\n" * 15) + "===== 15 passed in 0.2s ====="

    # Errored / empty / is_error=True later file_read, git_diff, git_status NEVER supersede valid priors
    err_msgs = [
        {"role": "assistant", "tool_calls": [{"id": "r1", "function": {"name": "read_file", "arguments": '{"path": "src/app.py"}'}}]},
        {"role": "tool", "tool_call_id": "r1", "content": valid_read},
        {"role": "assistant", "tool_calls": [{"id": "r2", "function": {"name": "read_file", "arguments": '{"path": "src/app.py"}'}}]},
        {"role": "tool", "tool_call_id": "r2", "content": "FileNotFoundError: src/app.py"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "r3", "name": "read_file", "input": {"path": "src/app.py"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r3", "is_error": True, "content": valid_read}]},
        {"role": "assistant", "tool_calls": [{"id": "r4", "function": {"name": "read_file", "arguments": '{"path": "src/app.py"}'}}]},
        {"role": "tool", "tool_call_id": "r4", "content": "   "},
        {"role": "assistant", "tool_calls": [{"id": "r5", "function": {"name": "read_file", "arguments": '{"path": "src/app.py"}'}}]},
        {"role": "tool", "tool_call_id": "r5", "content": '{"ok": false, "error": "read failed"}'},
        {"role": "assistant", "tool_calls": [{"id": "d1", "function": {"name": "run_command", "arguments": '{"command": "git diff"}'}}]},
        {"role": "tool", "tool_call_id": "d1", "content": valid_diff},
        {"role": "assistant", "tool_calls": [{"id": "d2", "function": {"name": "run_command", "arguments": '{"command": "git diff"}'}}]},
        {"role": "tool", "tool_call_id": "d2", "content": "fatal: not a git repository"},
        {"role": "assistant", "tool_calls": [{"id": "s1", "function": {"name": "run_command", "arguments": '{"command": "git status"}'}}]},
        {"role": "tool", "tool_call_id": "s1", "content": valid_status},
        {"role": "assistant", "tool_calls": [{"id": "s2", "function": {"name": "run_command", "arguments": '{"command": "git status"}'}}]},
        {"role": "tool", "tool_call_id": "s2", "content": ""},
    ]
    res_err = prune_superseded_tool_outputs(err_msgs, min_chars_to_prune=100)
    assert res_err["pruned_count"] == 0
    assert res_err["messages"][1]["content"] == valid_read
    assert res_err["messages"][11]["content"] == valid_diff
    assert res_err["messages"][15]["content"] == valid_status

    # Single test_run failing then passing DOES supersede; command not found does NOT supersede
    single_test_msgs = [
        {"role": "assistant", "tool_calls": [{"id": "t1", "function": {"name": "run_command", "arguments": '{"command": "pytest tests/test_a.py"}'}}]},
        {"role": "tool", "tool_call_id": "t1", "content": fail_a},
        {"role": "assistant", "tool_calls": [{"id": "t2", "function": {"name": "run_command", "arguments": '{"command": "pytest tests/test_a.py"}'}}]},
        {"role": "tool", "tool_call_id": "t2", "content": pass_a},
        {"role": "assistant", "tool_calls": [{"id": "t3", "function": {"name": "run_command", "arguments": '{"command": "pytest tests/test_a.py"}'}}]},
        {"role": "tool", "tool_call_id": "t3", "content": "bash: pytest: command not found"},
    ]
    res_single = prune_superseded_tool_outputs(single_test_msgs, min_chars_to_prune=100)
    assert res_single["pruned_count"] == 1
    assert res_single["messages"][1]["content"].startswith("[SUPERSEDED: test_run pytest::tests/test_a.py")
    assert res_single["messages"][3]["content"] == pass_a

    # Chained `cmd1 && cmd2` failing at cmd1 MUST NOT supersede earlier standalone cmd2!
    chained_msgs = [
        {"role": "assistant", "tool_calls": [{"id": "b1", "function": {"name": "run_command", "arguments": '{"command": "pytest tests/test_b.py"}'}}]},
        {"role": "tool", "tool_call_id": "b1", "content": pass_b},
        {"role": "assistant", "tool_calls": [{"id": "ab", "function": {"name": "run_command", "arguments": '{"command": "pytest tests/test_a.py && pytest tests/test_b.py"}'}}]},
        {"role": "tool", "tool_call_id": "ab", "content": fail_a},
    ]
    res_chained = prune_superseded_tool_outputs(chained_msgs, min_chars_to_prune=100)
    assert res_chained["pruned_count"] == 0
    assert res_chained["messages"][1]["content"] == pass_b
    _assert_zero_torch()


def test_round2_2b_quote_aware_splitter_cd_git_c_and_unified_flags() -> None:
    # Quote-aware splitter keeps `&&`/`||`/`;` inside quotes intact
    assert _classify_shell_command('pytest -k "foo && bar"') == ("test_run", "pytest::-k=foo && bar")
    assert _classify_shell_command("pytest -k 'alpha || beta; gamma'") == ("test_run", "pytest::-k=alpha || beta; gamma")
    assert _classify_shell_command('pytest -k "foo && bar"') != _classify_shell_command('pytest -k "foo"')

    # Directory context preserved across `cd` and `git -C` / `--git-dir` / `--work-tree`
    c_a = _classify_shell_command("cd /repo_a && pytest tests/test_a.py")
    c_b = _classify_shell_command("cd /repo_b && pytest tests/test_a.py")
    assert c_a is not None and c_b is not None
    assert "cwd=/repo_a" in c_a[1]
    assert "cwd=/repo_b" in c_b[1]
    assert c_a != c_b

    assert _classify_shell_command("cd /repo_a && cat foo.py") == ("file_read", "/repo_a/foo.py")
    assert _classify_shell_command("cd /repo_b && cat foo.py") == ("file_read", "/repo_b/foo.py")

    g_a = _classify_shell_command("git -C /repo_a diff")
    g_b = _classify_shell_command("git -C /repo_b diff")
    assert g_a != g_b
    assert _classify_shell_command("git --git-dir=/a/.git diff") != _classify_shell_command("git --git-dir=/b/.git diff")
    assert _classify_shell_command("git --work-tree=/a status") != _classify_shell_command("git --work-tree=/b status")

    # `--unified=5` matches `-U5` and `--unified 5` identically
    assert _classify_shell_command("git -C /repo_a diff --unified=5") == _classify_shell_command("git -C /repo_a diff -U5")
    assert _classify_shell_command("git -C /repo_a diff --unified=5") == _classify_shell_command("git -C /repo_a diff --unified 5")

    # `_norm_path` normalizes duplicate slashes & `/./` while preserving relative form
    assert _norm_path("./src//./engine.py") == "src/engine.py"
    assert _norm_path("/repo_a//sub/./") == "/repo_a/sub"

    # End-to-end pruner: distinct `cd` dirs do NOT prune; identical `cd` + `--unified=5` vs `-U5` DOES prune
    diff_out = "diff --git a/x.py b/x.py\n" + "\n".join(f"+x_{i}" for i in range(40))
    msgs = [
        {"role": "assistant", "tool_calls": [{"id": "d1", "function": {"name": "run_command", "arguments": '{"command": "git -C /repo_a diff --unified=5"}'}}]},
        {"role": "tool", "tool_call_id": "d1", "content": diff_out},
        {"role": "assistant", "tool_calls": [{"id": "d2", "function": {"name": "run_command", "arguments": '{"command": "git -C /repo_b diff -U5"}'}}]},
        {"role": "tool", "tool_call_id": "d2", "content": diff_out},
        {"role": "assistant", "tool_calls": [{"id": "d3", "function": {"name": "run_command", "arguments": '{"command": "git -C /repo_a diff -U5"}'}}]},
        {"role": "tool", "tool_call_id": "d3", "content": diff_out},
    ]
    res = prune_superseded_tool_outputs(msgs, min_chars_to_prune=100)
    assert res["pruned_count"] == 1
    assert res["messages"][1]["content"].startswith("[SUPERSEDED: git_diff")
    assert res["messages"][3]["content"] == diff_out
    assert res["messages"][5]["content"] == diff_out
    _assert_zero_torch()


def test_round2_2c_preserve_nontext_blocks_in_anthropic_tool_result_and_proxy() -> None:
    old_txt = "[FILE: ui.py]\n" + "\n".join(f"def widget_{i}(): return {i}" for i in range(30))
    new_txt = "[FILE: ui.py]\n" + "\n".join(f"def widget_v2_{i}(): return {i}" for i in range(15))
    img_blk = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
    doc_blk = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "spec"}}

    msgs = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "u1", "name": "read_file", "input": {"path": "ui.py"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1", "content": [img_blk, {"type": "text", "text": old_txt}, doc_blk]}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "u2", "name": "read_file", "input": {"path": "ui.py"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u2", "content": new_txt}]},
    ]
    res = prune_superseded_tool_outputs(msgs, min_chars_to_prune=100)
    assert res["pruned_count"] == 1
    tr_content = res["messages"][1]["content"][0]["content"]
    assert isinstance(tr_content, list)
    assert len(tr_content) == 3
    assert tr_content[0] == img_blk
    assert tr_content[1]["type"] == "text" and tr_content[1]["text"].startswith("[SUPERSEDED: file_read ui.py")
    assert tr_content[2] == doc_blk

    # proxy_server._set_message_text and compact_messages_to_budget preserve non-text blocks
    img_url_blk = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    updated = _set_message_text(
        {"role": "user", "content": [{"type": "text", "text": "old " * 100}, img_url_blk]},
        "compacted",
    )
    assert isinstance(updated["content"], list)
    assert updated["content"] == [{"type": "text", "text": "compacted"}, img_url_blk]

    comp_msgs, _ = compact_messages_to_budget(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "huge " * 200}, img_url_blk]},
            {"role": "user", "content": "latest question"},
        ],
        max_ctx=80,
    )
    assert isinstance(comp_msgs[1]["content"], list)
    assert any(isinstance(b, dict) and b.get("type") == "image_url" for b in comp_msgs[1]["content"])
    _assert_zero_torch()


def test_round2_2e_none_and_non_dict_messages_in_pruner_and_live_http_proxy() -> None:
    dirty_msgs = [None, "bad", {"role": "user", "content": "hi"}]
    res_p = prune_superseded_tool_outputs(dirty_msgs)  # type: ignore[arg-type]
    assert res_p["pruned_count"] == 0
    assert res_p["messages"] == dirty_msgs

    comp_m, _ = compact_messages_to_budget(dirty_msgs, max_ctx=64)  # type: ignore[arg-type]
    assert len(comp_m) == 3

    # Live HTTP POST /v1/chat/completions with [None, "bad", {"role": "user", "content": "hi"}]
    class _UpHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            clen = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(clen)
            body = json.dumps({"id": "ok", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    up = _Srv(("127.0.0.1", 0), _UpHandler)
    th = threading.Thread(target=up.serve_forever, daemon=True)
    th.start()
    proxy = KVHawkProxyServer(upstream_url=f"http://127.0.0.1:{up.server_address[1]}", port=0, max_ctx=512)
    try:
        info = proxy.start()
        req = urllib.request.Request(
            f"http://{info['host']}:{info['port']}/v1/chat/completions",
            data=json.dumps({"model": "test", "messages": dirty_msgs}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["id"] == "ok"
    finally:
        proxy.stop()
        up.shutdown()
        up.server_close()
    _assert_zero_torch()


def test_round2_2g_multi_namespace_pack_1hop_stubs_deterministic() -> None:
    blocks = {
        1: types.SimpleNamespace(
            block_id=1, rel_path="billing.py", namespace="ns_a", symbol_name="bill_a",
            enclosing_scope="", ast_kind="function", text="def bill_a():\n    return 1\n",
            line_start=1, line_end=2, edge_ids=(2,),
        ),
        2: types.SimpleNamespace(
            block_id=2, rel_path="utils.py", namespace="ns_a", symbol_name="util_a",
            enclosing_scope="", ast_kind="function", text="def util_a():\n    return 'ua'\n",
            line_start=1, line_end=2, edge_ids=(),
        ),
        3: types.SimpleNamespace(
            block_id=3, rel_path="common.py", namespace="ns_a", symbol_name="common_a",
            enclosing_scope="", ast_kind="function", text="def common_a():\n    return 'ca'\n",
            line_start=1, line_end=2, edge_ids=(),
        ),
        4: types.SimpleNamespace(
            block_id=4, rel_path="billing.py", namespace="ns_b", symbol_name="bill_b",
            enclosing_scope="", ast_kind="function", text="def bill_b():\n    return 2\n",
            line_start=1, line_end=2, edge_ids=(),
        ),
        5: types.SimpleNamespace(
            block_id=5, rel_path="utils.py", namespace="ns_b", symbol_name="util_b",
            enclosing_scope="", ast_kind="function", text="def util_b():\n    return 'ub'\n",
            line_start=1, line_end=2, edge_ids=(),
        ),
        6: types.SimpleNamespace(
            block_id=6, rel_path="common.py", namespace="ns_b", symbol_name="common_b",
            enclosing_scope="", ast_kind="function", text="def common_b():\n    return 'cb'\n",
            line_start=1, line_end=2, edge_ids=(),
        ),
    }

    sg = SymbolGraphIndex()
    sg.build_base(list(blocks.values()), {1: (("bill_a",), ("utils",), ("util_a",), ())})

    co_g = GitCoChangeGraph(
        adj={
            "billing.py": (
                CoChangeNeighbor(rel_path="utils.py", cochange_count=5, score=0.95),
                CoChangeNeighbor(rel_path="common.py", cochange_count=4, score=0.88),
            ),
        },
        file_commit_counts={"billing.py": 5, "utils.py": 5, "common.py": 4},
        n_commits=5,
        n_edges=2,
    )

    stubs = sg.pack_1hop_stubs([1, 4], tombstones=set(), blocks=blocks, max_stubs=8, max_cochange_stubs=4, cochange_graph=co_g)
    syms = [s["symbol"] for s in stubs]
    # AST import util_a is present; ns_a's AST link to utils.py must NOT suppress ns_b's co-change util_b!
    # Both ns_a common_a and ns_b common_b must be preserved deterministically!
    assert "util_a" in syms
    assert "util_b" in syms
    assert "common_a" in syms
    assert "common_b" in syms
    assert syms.index("common_a") < syms.index("common_b")
    _assert_zero_torch()


def test_round2_2h_cochange_filters_env_lockfiles_binaries_and_kvhawkignore(tmp_path: Path) -> None:
    repo = tmp_path / "filtered_cochange"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / ".kvhawkignore").write_text("ignored_dir/\n", encoding="utf-8")
    (repo / "ignored_dir").mkdir()
    (repo / "dist").mkdir()

    for i in range(1, 4):
        (repo / "app.py").write_text(f"def main(): return {i}\n", encoding="utf-8")
        (repo / "helper.py").write_text(f"def helper(): return {i}\n", encoding="utf-8")
        (repo / ".env").write_text(f"API_KEY=secret_{i}\n", encoding="utf-8")
        (repo / "package-lock.json").write_text(f'{{"rev": {i}}}\n', encoding="utf-8")
        (repo / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes([i]))
        (repo / "dist" / "bundle.min.js").write_text(f"var x={i};\n", encoding="utf-8")
        (repo / "ignored_dir" / "gen.py").write_text(f"GEN={i}\n", encoding="utf-8")
        _git(repo, "add", "-f", "app.py", "helper.py", ".env", "package-lock.json", "logo.png", "dist/bundle.min.js", "ignored_dir/gen.py")
        _git_commit(repo, f"rev {i}")

    g = GitCoChangeGraph.from_repo(repo, max_commits=50, max_files_per_commit=12)
    nbs = g.neighbors("app.py", top_k=10)
    rel_paths = {n.rel_path for n in nbs}
    assert "helper.py" in rel_paths
    for excluded in (".env", "package-lock.json", "logo.png", "dist/bundle.min.js", "ignored_dir/gen.py"):
        assert excluded not in rel_paths
        assert excluded not in g.file_commit_counts
    _assert_zero_torch()


def test_round2_3a_secret_scrubber_quotes_cjk_bare_idents_ts_types_and_redos() -> None:
    # Quoted `#` and `'` inside double quotes, and `#` / `"` inside single quotes
    s_hash, f_hash = scrub_secrets('PASSWORD = "p@ss#word123"\nPASSWORD = "my\'secret123"\nPASSWORD = \'a#b"c123\'\n')
    assert "p@ss#word123" not in s_hash
    assert "my'secret123" not in s_hash
    assert 'a#b"c123' not in s_hash
    assert len(f_hash) == 3

    # Unquoted still stops before `#` comment and preserves `\r`
    s_unq, f_unq = scrub_secrets("API_KEY = my_real_key_999  # trailing note\r\n")
    assert "my_real_key_999" not in s_unq
    assert s_unq == "API_KEY = [REDACTED:ENV_SECRET]  # trailing note\r\n"
    assert len(f_unq) == 1

    # CJK / Unicode boundaries around high-confidence token prefixes
    aws_tok = "AK" + "IAIOSFODNN7EXAMPLE"
    gh_tok = "gh" + "p_1234567890abcdef1234"
    sk_tok = "sk" + "-proj-1234567890abcdef1234"
    s_cjk, f_cjk = scrub_secrets(f"密钥{aws_tok}中文\n前缀{gh_tok}后缀\n密钥{sk_tok}中文\n")
    assert aws_tok not in s_cjk and "[REDACTED:AWS_KEY]" in s_cjk
    assert gh_tok not in s_cjk and "[REDACTED:GITHUB_TOKEN]" in s_cjk
    assert sk_tok not in s_cjk and "[REDACTED:API_KEY]" in s_cjk
    assert len(f_cjk) == 3

    # Bare code identifiers and TS/JS/Rust primitive types produce ZERO false positives
    safe_code = "\n".join([
        "token = access_token",
        "secret = user_secret",
        "password = newPassword",
        "api_key: string,",
        "token: number",
        "secret: boolean",
        "cap_token: ScopedCapToken",
    ])
    s_safe, f_safe = scrub_secrets(safe_code)
    assert s_safe == safe_code
    assert f_safe == []

    # Zero false positives across entire `src/kvhawk/`
    src_root = Path(__file__).resolve().parents[1] / "src" / "kvhawk"
    for pyf in sorted(src_root.rglob("*.py")):
        _, fp_list = scrub_secrets(pyf.read_text(encoding="utf-8", errors="replace"))
        assert fp_list == [], f"False positive in {pyf}: {fp_list}"

    # ReDoS < 50 ms on 50K-char pathological lines
    for bad_line in (
        "PASSWORD = " + " " * 50000 + '"',
        "PASSWORD = " + "a " * 25000 + '"',
        "PASSWORD = " + "a" * 50000,
        "a_PASSWORD_" * 4000 + "= x",
    ):
        t0 = time.perf_counter()
        scrub_secrets(bad_line)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0, f"ReDoS regression: {elapsed_ms:.1f}ms"
    _assert_zero_torch()


def test_round2_3b_local_fp16_onnx_sets_quant_dtype_fp16(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = tmp_path / "custom_local_fp16_dir"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "onnx" / "model_dense_fp16.onnx").write_bytes(b"fake-onnx-fp16")

    monkeypatch.setattr("kvhawk.onnx_embedder._load_hf_tokenizer", lambda _p, _m: object())

    class _FakeOut:
        shape = (1, 1, 384)

    class _FakeInp:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSess:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def get_inputs(self):
            return [_FakeInp("input_ids"), _FakeInp("attention_mask")]

        def get_outputs(self):
            return [_FakeOut()]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]  # type: ignore[attr-defined]
    fake_ort.SessionOptions = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
        graph_optimization_level=None,
        intra_op_num_threads=1,
        inter_op_num_threads=1,
        add_session_config_entry=lambda *_a: None,
    )
    fake_ort.GraphOptimizationLevel = types.SimpleNamespace(ORT_DISABLE_ALL=0, ORT_ENABLE_ALL=99)  # type: ignore[attr-defined]
    fake_ort.InferenceSession = _FakeSess  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    emb = OnnxInt8Embedder(model_id=str(model_dir), accelerator="cpu")
    emb.ensure_loaded()
    assert emb.quant_dtype == "fp16"
    assert "model_dense_fp16.onnx" in emb.onnx_variant
    _assert_zero_torch()
