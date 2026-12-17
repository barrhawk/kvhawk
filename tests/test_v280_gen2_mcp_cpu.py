"""Zero-PyTorch CPU verification suite for Gen-2 Context Engine upgrades."""
from __future__ import annotations

import http.server
import json
import os
import shutil
import socketserver
import stat
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from kvhawk.cli import main as kvhawk_cli_main
from kvhawk.git_hooks import HOOK_END_MARKER, HOOK_START_MARKER, install_git_hooks
from kvhawk.mcp_server import (
    _DOGFOOD_MCP_TOOLS,
    DAILY_TOOL_NAMES,
    MUTATING_MCP_TOOLS,
    TOOLS_SPEC,
    MCPServer,
    _RemoteKVHawkClient,
)
from kvhawk.pack_cmd import pack_repository
from kvhawk.proxy_server import KVHawkProxyServer
from kvhawk.secret_scrubber import scrub_secrets
from kvhawk.server import create_server
from kvhawk.symbol_edit import edit_symbol_in_file, find_symbol_references
from kvhawk.workspace import KVHawkWorkspace


def _assert_zero_torch() -> None:
    assert "torch" not in sys.modules


def _build_sample_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "service.py").write_text(
        '"""Sample service module."""\n'
        "\n"
        "def compute_tax(amount: float, rate: float = 0.1) -> float:\n"
        '    """Return tax amount."""\n'
        "    return round(amount * rate, 2)\n"
        "\n"
        "\n"
        "class OrderProcessor:\n"
        '    """Processes orders."""\n'
        "\n"
        "    def run(self, total: float) -> float:\n"
        "        tax = compute_tax(total)\n"
        "        return total + tax\n"
        "\n"
        "    def cancel(self, order_id: str) -> str:\n"
        '        return f"cancelled:{order_id}"\n',
        encoding="utf-8",
    )
    (repo / "worker.py").write_text(
        '"""Secondary worker module."""\n'
        "from service import OrderProcessor, compute_tax\n"
        "\n"
        "# compute_tax should not match inside a comment\n"
        'DOC_NOTE = "compute_tax inside string literal"\n'
        "\n"
        "\n"
        "class BatchWorker:\n"
        "    def run(self) -> float:\n"
        "        proc = OrderProcessor()\n"
        "        return proc.run(100.0) + compute_tax(50.0)\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 1. Surgical Edit-by-Symbol & Find-References (Direct + MCP + HTTP)
# ---------------------------------------------------------------------------


def test_edit_symbol_replace_insert_delete_guards_and_references(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _build_sample_repo(repo)
    srv_path = repo / "service.py"
    orig_text = srv_path.read_text(encoding="utf-8")

    # 1a. dry_run does not mutate file
    dry = edit_symbol_in_file(
        repo,
        "service.py",
        "OrderProcessor.run",
        "def run(self, total: float) -> float:\n    return total + compute_tax(total, 0.2)",
        mode="replace",
        dry_run=True,
    )
    assert dry["ok"] is True
    assert dry["dry_run"] is True
    assert dry["symbol"] == "OrderProcessor.run"
    assert "0.2" in dry["diff"]
    assert srv_path.read_text(encoding="utf-8") == orig_text

    # 1b. expected_sha256 mismatch rejects cleanly
    bad_sha = edit_symbol_in_file(
        repo,
        "service.py",
        "compute_tax",
        "def compute_tax(amount: float) -> float:\n    return 0.0",
        expected_sha256="deadbeef" * 8,
    )
    assert bad_sha["ok"] is False
    assert "sha256_mismatch" in bad_sha["error"]
    assert srv_path.read_text(encoding="utf-8") == orig_text

    # 1c. Syntax rollback guard: invalid Python never writes to disk
    bad_syn = edit_symbol_in_file(
        repo,
        "service.py",
        "OrderProcessor.cancel",
        "def cancel(self, order_id: str) -> str:\n    return (unclosed",
        mode="replace",
    )
    assert bad_syn["ok"] is False
    assert "SyntaxError" in bad_syn["error"]
    assert srv_path.read_text(encoding="utf-8") == orig_text

    # 1d. Live replace of indented Class.method preserves indentation & updates hash
    rep = edit_symbol_in_file(
        repo,
        "service.py",
        "OrderProcessor.run",
        "def run(self, total: float) -> float:\n    tax = compute_tax(total, 0.2)\n    return total + tax",
        mode="replace",
        expected_sha256=dry["sha256_before"],
    )
    assert rep["ok"] is True
    assert rep["dry_run"] is False
    assert rep["sha256_before"] != rep["sha256_after"]
    assert "    def run(self, total: float) -> float:\n        tax = compute_tax(total, 0.2)" in srv_path.read_text(
        encoding="utf-8"
    )

    # 1e. insert_before and insert_after
    ins_b = edit_symbol_in_file(
        repo,
        "service.py",
        "OrderProcessor.cancel",
        "def validate(self, order_id: str) -> bool:\n    return bool(order_id)",
        mode="insert_before",
    )
    assert ins_b["ok"] is True
    ins_a = edit_symbol_in_file(
        repo,
        "service.py",
        "compute_tax",
        "def compute_fee(amount: float) -> float:\n    return 1.5",
        mode="insert_after",
    )
    assert ins_a["ok"] is True
    cur_src = srv_path.read_text(encoding="utf-8")
    assert "def validate(self, order_id: str)" in cur_src
    assert "def compute_fee(amount: float)" in cur_src

    # 1f. Ambiguous symbol across classes in same file rejects cleanly with candidates
    (repo / "ambig.py").write_text(
        "class Alpha:\n    def execute(self) -> int:\n        return 1\n\n"
        "class Beta:\n    def execute(self) -> int:\n        return 2\n",
        encoding="utf-8",
    )
    amb = edit_symbol_in_file(repo, "ambig.py", "execute", "def execute(self) -> int:\n    return 3")
    assert amb["ok"] is False
    assert amb["error"] == "ambiguous_symbol"
    assert set(amb["candidates"]) == {"Alpha.execute", "Beta.execute"}

    # 1g. delete mode
    dele = edit_symbol_in_file(repo, "service.py", "compute_fee", mode="delete")
    assert dele["ok"] is True
    assert "compute_fee" not in srv_path.read_text(encoding="utf-8")

    # 1h. find_symbol_references: definitions + call sites, skips comments & strings
    refs = find_symbol_references(repo, "compute_tax", max_results=20)
    assert refs["ok"] is True
    items = refs["references"]
    defs = [r for r in items if r["is_definition"]]
    uses = [r for r in items if not r["is_definition"]]
    assert len(defs) == 1
    assert defs[0]["path"] == "service.py"
    assert any(u["path"] == "worker.py" and u["enclosing_symbol"] == "BatchWorker.run" for u in uses)
    assert not any("inside a comment" in u["snippet"] or "inside string literal" in u["snippet"] for u in uses)

    # Qualified Class.method references
    mrefs = find_symbol_references(repo, "OrderProcessor.run", max_results=10)
    assert mrefs["ok"] is True
    assert any(r["is_definition"] and r["path"] == "service.py" for r in mrefs["references"])
    assert any((not r["is_definition"]) and r["path"] == "worker.py" for r in mrefs["references"])
    _assert_zero_torch()


def test_mcp_and_http_edit_symbol_and_find_references(tmp_path: Path) -> None:
    repo = tmp_path / "mcp_repo"
    _build_sample_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    srv = create_server(ws, host="127.0.0.1", port=0, api_token="v280-tok")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        # Schema & dogfood membership checks
        tool_names = {t["name"] for t in TOOLS_SPEC}
        assert {"kvhawk_edit_symbol", "kvhawk_find_references"} <= tool_names
        assert {"kvhawk_edit_symbol", "kvhawk_find_references"} <= _DOGFOOD_MCP_TOOLS
        assert {"kvhawk_edit_symbol", "kvhawk_find_references"} <= set(DAILY_TOOL_NAMES)
        assert "kvhawk_edit_symbol" in MUTATING_MCP_TOOLS

        remote = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token="v280-tok")
        for backend in (ws, remote):
            mcp = MCPServer(backend, log_dogfood=False)
            # read_only blocks mutating kvhawk_edit_symbol
            ro_resp = mcp.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "kvhawk_edit_symbol",
                        "arguments": {"rel_path": "service.py", "symbol_name": "compute_tax", "mode": "delete"},
                    },
                },
                read_only=True,
            )
            assert ro_resp["error"]["code"] == -32003

            ref_resp = mcp.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "kvhawk_find_references", "arguments": {"symbol_name": "compute_tax"}},
                }
            )
            ref_data = json.loads(ref_resp["result"]["content"][0]["text"])
            assert ref_data["ok"] is True
            assert ref_data["total_matches"] >= 3

        # Live edit through remote MCP client -> HTTP /v1/edit_symbol -> auto-patches workspace index
        mcp_rem = MCPServer(remote, log_dogfood=False)
        edit_resp = mcp_rem.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_edit_symbol",
                    "arguments": {
                        "rel_path": "service.py",
                        "symbol_name": "OrderProcessor.cancel",
                        "new_source": 'def cancel(self, order_id: str) -> str:\n    return f"voided:{order_id}"',
                        "mode": "replace",
                    },
                },
            }
        )
        edit_data = json.loads(edit_resp["result"]["content"][0]["text"])
        assert edit_data["ok"] is True
        assert "voided:" in (repo / "service.py").read_text(encoding="utf-8")

        # Workspace index reflects patched text immediately
        rm = ws.read_many([{"rel_path": "service.py"}], detail="full")
        assert "voided:" in rm["spans"][0]["text"]
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()
    _assert_zero_torch()


# ---------------------------------------------------------------------------
# 2. Outbound Secret Scrubbing (read_many & Proxy) + `kvhawk pack`
# ---------------------------------------------------------------------------


def test_secret_scrubber_patterns_and_read_many_and_proxy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gh_tok = "gh" + "p_1234567890abcdefGHIJ"
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    api_key = "sk" + "-proj-AbCdEf1234567890XyZ"
    priv_key = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END " + "RSA PRIVATE KEY-----"
    jwt_tok = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    env_sec = "super_prod_secret_987"

    raw_doc = (
        f"GH={gh_tok}\n"
        f"AWS={aws_key}\n"
        f"OPENAI={api_key}\n"
        f"{priv_key}\n"
        f"JWT={jwt_tok}\n"
        f"DB_PASSWORD={env_sec}\n"
        "SAFE_PLACEHOLDER=changeme\n"
        "tokens_per_step: int = 57_344,\n"
    )
    scrubbed, findings = scrub_secrets(raw_doc)
    for raw_secret in (gh_tok, aws_key, api_key, "MIIEowIBAAKCAQEA", jwt_tok, env_sec):
        assert raw_secret not in scrubbed
    assert "[REDACTED:GITHUB_TOKEN]" in scrubbed
    assert "[REDACTED:AWS_KEY]" in scrubbed
    assert "[REDACTED:API_KEY]" in scrubbed
    assert "[REDACTED:PRIVATE_KEY]" in scrubbed
    assert "[REDACTED:JWT]" in scrubbed
    assert "DB_PASSWORD=[REDACTED:ENV_SECRET]" in scrubbed
    assert "SAFE_PLACEHOLDER=changeme" in scrubbed
    assert "tokens_per_step: int = 57_344," in scrubbed
    # Findings never expose raw secret values
    findings_json = json.dumps(findings)
    for raw_secret in (gh_tok, aws_key, api_key, jwt_tok, env_sec):
        assert raw_secret not in findings_json
    assert {f["kind"] for f in findings} == {"GITHUB_TOKEN", "AWS_KEY", "API_KEY", "PRIVATE_KEY", "JWT", "ENV_SECRET"}

    # Workspace read_many default scrubbing + opt-out
    ws = KVHawkWorkspace(repo_path=None, mode="lexical", secret_firewall=False)
    ws.index_files({"cfg.py": f'TOKEN = "{gh_tok}"\nPASSWORD = "{env_sec}"\n'})
    res_scrub = ws.read_many([{"rel_path": "cfg.py"}], detail="full")
    assert res_scrub["secrets_redacted"] >= 2
    assert gh_tok not in res_scrub["spans"][0]["text"]
    assert "[REDACTED:GITHUB_TOKEN]" in res_scrub["spans"][0]["text"]

    res_optout = ws.read_many([{"rel_path": "cfg.py"}], detail="full", scrub_secrets=False)
    assert res_optout["secrets_redacted"] == 0
    assert gh_tok in res_optout["spans"][0]["text"]

    monkeypatch.setenv("KVHAWK_SCRUB_SECRETS", "0")
    res_env_off = ws.read_many([{"rel_path": "cfg.py"}], detail="full")
    assert res_env_off["secrets_redacted"] == 0
    assert gh_tok in res_env_off["spans"][0]["text"]
    monkeypatch.delenv("KVHAWK_SCRUB_SECRETS")
    ws.close()

    # KVHawkProxyServer outbound scrubbing + X-KVHawk-Secrets-Redacted header
    captured_bodies: list[dict[str, Any]] = []

    class _MockUpstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            captured_bodies.append(body)
            out = json.dumps({"id": "cmpl-1", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    class _ReusableTCP(socketserver.TCPServer):
        allow_reuse_address = True

    up_srv = _ReusableTCP(("127.0.0.1", 0), _MockUpstream)
    up_port = up_srv.server_address[1]
    up_th = threading.Thread(target=up_srv.serve_forever, daemon=True)
    up_th.start()

    proxy = KVHawkProxyServer(upstream_url=f"http://127.0.0.1:{up_port}", port=0, max_ctx=4096)
    proxy.start()
    try:
        req_body = json.dumps(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": f"Here is {gh_tok} and {aws_key}"}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{proxy.base_url}/v1/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("X-KVHawk-Secrets-Redacted") == "2"

        sent_txt = captured_bodies[0]["messages"][0]["content"]
        assert gh_tok not in sent_txt and aws_key not in sent_txt
        assert "[REDACTED:GITHUB_TOKEN]" in sent_txt and "[REDACTED:AWS_KEY]" in sent_txt
        assert proxy.stats()["secrets_redacted_total"] == 2
    finally:
        proxy.stop()
        up_srv.shutdown()
        up_srv.server_close()
    _assert_zero_torch()


def test_kvhawk_pack_ignore_budget_scrub_and_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "pack_repo"
    _build_sample_repo(repo)
    gh_tok = "gh" + "p_PackTestSecret9876543210"
    (repo / "README.md").write_text(f"# Demo\nToken: {gh_tok}\n", encoding="utf-8")
    (repo / ".kvhawkignore").write_text("ignored_dir/\n*.log\n", encoding="utf-8")
    (repo / "ignored_dir").mkdir()
    (repo / "ignored_dir" / "secret.py").write_text("SECRET = 1\n", encoding="utf-8")
    (repo / "debug.log").write_text("noise\n", encoding="utf-8")

    # 2a. pack_repository respects .kvhawkignore, scrubs secrets, and honors --max-tokens
    packed = pack_repository(repo, max_tokens=600, detail="skeleton", scrub=True)
    assert packed["ok"] is True
    assert "ignored_dir/secret.py" not in packed["text"]
    assert "debug.log" not in packed["text"]
    assert gh_tok not in packed["text"]
    assert "[REDACTED:GITHUB_TOKEN]" in packed["text"]
    assert packed["secrets_redacted"] >= 1
    assert packed["tokens_packed"] <= 600

    # 2b. CLI `kvhawk pack --out ... --copy --json` graceful fallback when no clipboard tool exists
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    out_file = tmp_path / "bundle.txt"
    monkeypatch.setattr(
        sys,
        "argv",
        ["kvhawk", "pack", str(repo), "--max-tokens", "2000", "--detail", "focused", "--out", str(out_file), "--copy", "--json"],
    )
    kvhawk_cli_main()
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["ok"] is True
    assert out_file.is_file()
    assert cli_res["copied"] is False
    assert "unavailable" in cli_res["clipboard_message"].lower()
    assert gh_tok not in out_file.read_text(encoding="utf-8")

    # 2c. CLI `kvhawk pack --no-scrub` preserves raw token when opted out
    monkeypatch.setattr(
        sys,
        "argv",
        ["kvhawk", "pack", str(repo), "--max-tokens", "4000", "--detail", "full", "--no-scrub"],
    )
    kvhawk_cli_main()
    raw_stdout = capsys.readouterr().out
    assert gh_tok in raw_stdout
    _assert_zero_torch()


# ---------------------------------------------------------------------------
# 3. Silent Git Hooks + `kvhawk init` / `kvhawk up --auto` / `kvhawk mcp` / `kvhawk warm`
# ---------------------------------------------------------------------------


def test_git_hooks_idempotent_preserve_existing_and_remove(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 3a. Non-git dir fails gracefully
    non_git = tmp_path / "plain"
    non_git.mkdir()
    ng_res = install_git_hooks(non_git)
    assert ng_res["ok"] is False
    assert ng_res["reason"] == "not_a_git_repo"

    # 3b. Fresh git repo + pre-existing custom post-commit hook
    repo = tmp_path / "hook_repo"
    repo.mkdir()
    (repo / ".git" / "hooks").mkdir(parents=True)
    (repo / "app.py").write_text("def hello() -> str:\n    return 'hi'\n", encoding="utf-8")
    pc = repo / ".git" / "hooks" / "post-commit"
    pc.write_text("#!/bin/sh\necho 'user custom hook'\n", encoding="utf-8")

    inst1 = install_git_hooks(repo)
    assert inst1["ok"] is True
    assert inst1["installed"] is True
    assert inst1["details"]["post-commit"] == "appended"
    assert inst1["details"]["post-checkout"] == "created"

    pc_txt = pc.read_text(encoding="utf-8")
    assert "echo 'user custom hook'" in pc_txt
    assert HOOK_START_MARKER in pc_txt and HOOK_END_MARKER in pc_txt
    assert "kvhawk warm ." in pc_txt
    if os.name != "nt":
        assert (repo / ".git" / "hooks" / "post-checkout").stat().st_mode & stat.S_IXUSR

    # Second call is idempotent
    inst2 = install_git_hooks(repo)
    assert inst2["details"]["post-commit"] == "unchanged"
    assert inst2["details"]["post-checkout"] == "unchanged"
    assert pc.read_text(encoding="utf-8").count(HOOK_START_MARKER) == 1

    # remove=True preserves user custom logic & deletes kvhawk-only hook
    rem = install_git_hooks(repo, remove=True)
    assert rem["ok"] is True
    assert rem["removed"] is True
    assert pc.is_file()
    pc_after = pc.read_text(encoding="utf-8")
    assert "echo 'user custom hook'" in pc_after
    assert HOOK_START_MARKER not in pc_after
    assert not (repo / ".git" / "hooks" / "post-checkout").exists()

    # 3c. `kvhawk init --git-hooks` and `--remove-git-hooks`
    monkeypatch.setattr(
        sys,
        "argv",
        ["kvhawk", "init", str(repo), "--client", "claude", "--project-dir", str(repo), "--git-hooks"],
    )
    kvhawk_cli_main()
    init_res = json.loads(capsys.readouterr().out)
    assert init_res["git_hooks"]["installed"] is True
    assert (repo / ".git" / "hooks" / "post-checkout").is_file()

    monkeypatch.setattr(
        sys,
        "argv",
        ["kvhawk", "init", str(repo), "--client", "claude", "--project-dir", str(repo), "--remove-git-hooks"],
    )
    kvhawk_cli_main()
    rem_res = json.loads(capsys.readouterr().out)
    assert rem_res["git_hooks"]["removed"] is True
    assert not (repo / ".git" / "hooks" / "post-checkout").exists()

    # 3d. `kvhawk up --auto --once --git-hooks`
    fake_home = tmp_path / "fake_home"
    (fake_home / ".claude").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("KVHAWK_HOME", str(tmp_path / "kvh_home"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["kvhawk", "up", str(repo), "--auto", "--once", "--port", "0", "--no-watch", "--git-hooks", "--mcp-root", str(fake_home)],
    )
    with pytest.raises(SystemExit) as ex_up:
        kvhawk_cli_main()
    assert ex_up.value.code == 0
    capsys.readouterr()
    assert (repo / ".git" / "hooks" / "post-checkout").is_file()

    # 3e. `kvhawk warm` and `kvhawk mcp --help`
    monkeypatch.setattr(sys, "argv", ["kvhawk", "warm", str(repo), "--mode", "lexical", "--json"])
    kvhawk_cli_main()
    warm_res = json.loads(capsys.readouterr().out)
    assert warm_res["ok"] is True
    assert warm_res["stats"]["n_files"] >= 1

    monkeypatch.setattr(sys, "argv", ["kvhawk", "mcp", "--help"])
    with pytest.raises(SystemExit) as ex_mcp:
        kvhawk_cli_main()
    assert ex_mcp.value.code == 0
    mcp_help = capsys.readouterr().out
    assert "KVHawk System-1 MCP stdio server" in mcp_help
    _assert_zero_torch()


# ---------------------------------------------------------------------------
# 4. Dogfood Agent-DX Upgrades: Fast TLB / Blob Skip / Auto Fallback / Graph Stubs / MD+YAML+TOML / Symbol Read-Many
# ---------------------------------------------------------------------------


def test_vectorized_tlb_oversized_blob_skip_and_auto_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    import numpy as np
    from kvhawk.tlb import NumpyTokenTLB

    # 4a. Vectorized NumpyTokenTLB correctness + speed on 4,000 blocks
    rng = np.random.default_rng(42)
    n_blk, b_sz = 4000, 128
    arr = rng.integers(10, 8000, size=(n_blk, b_sz), dtype=np.uint32)
    arr[0, :3] = np.array([99991, 99992, 99993], dtype=np.uint32)
    t0 = time.perf_counter()
    tlb = NumpyTokenTLB(arr, vocab_size=100000, top_rare_per_block=64)
    dt = time.perf_counter() - t0
    assert dt < 3.0
    assert tlb.n_blocks == n_blk
    assert tlb.total_postings > 0
    hits = tlb.score_query_bids([99991, 99992, 99993], top_k=3)
    assert hits and hits[0][0] == 0

    # 4b. Repo walker skips oversized (>256 KB) data/trace blobs while keeping code & small JSON
    repo = tmp_path / "dx_repo"
    _build_sample_repo(repo)
    (repo / "small.json").write_text('{"ok": true}\n', encoding="utf-8")
    (repo / "trace.jsonl").write_text('{"event": "log"}\n' * 20000, encoding="utf-8")  # > 340 KB
    (repo / "dump.json").write_text('{"x": "' + ("a" * 300000) + '"}\n', encoding="utf-8")

    ws_lex = KVHawkWorkspace(repo_path=repo, mode="lexical")
    try:
        assert "service.py" in ws_lex.file_to_bids
        assert "small.json" in ws_lex.file_to_bids
        assert "trace.jsonl" not in ws_lex.file_to_bids
        assert "dump.json" not in ws_lex.file_to_bids
    finally:
        ws_lex.close()

    # 4c. mode="auto" falls back gracefully to lexical when offline & uncached (never hangs)
    import kvhawk.onnx_embedder as oe

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(oe, "has_local_onnx_model", lambda _m: False)
    ws_auto = KVHawkWorkspace(repo_path=repo, mode="auto")
    try:
        assert ws_auto.mode == "lexical"
        assert "service.py" in ws_auto.file_to_bids
    finally:
        ws_auto.close()
    _assert_zero_torch()


def test_graph_stubs_for_index_repo_and_index_files_with_split_continuations(tmp_path: Path) -> None:
    repo = tmp_path / "graph_repo"
    repo.mkdir()
    big_padding = "\n".join(f"    acc += {i}" for i in range(420))
    files = {
        "core.py": (
            "def compute_tax(amount: float) -> float:\n"
            "    return round(amount * 0.1, 2)\n\n"
            "class OrderProcessor:\n"
            "    def run(self, total: float) -> float:\n"
            "        acc = 0.0\n"
            f"{big_padding}\n"
            "        return total + compute_tax(total + acc)\n"
        ),
        "caller.py": (
            "from core import OrderProcessor, compute_tax\n\n"
            "def run_batch(n: int) -> float:\n"
            "    acc = 0.0\n"
            f"{big_padding}\n"
            "    proc = OrderProcessor()\n"
            "    return proc.run(float(n)) + compute_tax(acc)\n"
        ),
    }
    for rp, txt in files.items():
        (repo / rp).write_text(txt, encoding="utf-8")

    # Test both index_repo and index_files workspaces
    ws_repo = KVHawkWorkspace(repo_path=repo, mode="lexical")
    ws_mem = KVHawkWorkspace(repo_path=None, mode="lexical")
    ws_mem.index_files(files)
    try:
        for ws in (ws_repo, ws_mem):
            assert ws.stats()["n_symbols"] >= 3
            assert ws.stats()["n_graph_edges"] >= 2

            loc = ws.locate("compute_tax", top_k=3, include_graph_stubs=True)
            assert loc.get("graph_stubs"), f"Expected non-empty locate graph_stubs, got {loc.get('graph_stubs')}"
            for stub in loc["graph_stubs"]:
                assert stub.get("rel_path") and int(stub.get("line_start") or 0) >= 1
                assert stub.get("location") == f"{stub['rel_path']}:{stub['line_start']}"

            rm = ws.read_many(
                [{"rel_path": "core.py", "line_start": 1, "line_end": 6}],
                include_graph_stubs=True,
            )
            assert rm.get("graph_stubs"), f"Expected non-empty read_many graph_stubs, got {rm.get('graph_stubs')}"
            stub_syms = {s["symbol"] for s in rm["graph_stubs"]}
            assert "run_batch" in stub_syms or "OrderProcessor" in stub_syms or "run" in stub_syms
            for stub in rm["graph_stubs"]:
                assert stub.get("rel_path") and int(stub.get("line_start") or 0) >= 1
                assert stub.get("location") == f"{stub['rel_path']}:{stub['line_start']}"
    finally:
        ws_repo.close()
        ws_mem.close()
    _assert_zero_torch()


def test_markdown_yaml_toml_outlines_line_numbers_and_collapsed_symbols(tmp_path: Path) -> None:
    from kvhawk.ast_skeleton import skeletonize_source

    md_text = (
        "# KVHawk\n"
        "Zero-PyTorch local code memory.\n\n"
        "## Quickstart\n"
        "Run `pip install kvhawk`.\n"
        "```bash\n"
        "# comment inside fence should not be a heading\n"
        "kvhawk up .\n"
        "```\n\n"
        "### MCP Setup\n"
        "Configure stdio transport.\n"
        "Line two of MCP setup.\n"
    )
    yaml_text = (
        "name: ci\n"
        "on:\n"
        "  push:\n"
        "    branches: [main]\n"
        "jobs:\n"
        "  lint:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - run: ruff check\n"
        "  test:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - run: pytest -q\n"
    )
    toml_text = (
        "[project]\n"
        'name = "kvhawk"\n'
        'version = "2.8.0"\n\n'
        "[tool.pytest.ini_options]\n"
        'testpaths = ["tests"]\n'
        'addopts = "-q"\n'
    )

    # Markdown skeleton preserves every real ATX heading (ignores fenced # comment) + L<n>: + collapsed_symbols
    md_skel = skeletonize_source("README.md", md_text, detail="skeleton")
    assert "L1: # KVHawk" in md_skel["text"]
    assert "L4: ## Quickstart" in md_skel["text"]
    assert "L11: ### MCP Setup" in md_skel["text"]
    assert "comment inside fence" not in md_skel["text"]
    assert md_skel["collapsed_lines"] > 0
    assert [c["name"] for c in md_skel["collapsed_symbols"]] == ["KVHawk", "Quickstart", "MCP Setup"]

    # Markdown focused expands matched section & collapses unmatched sections
    md_foc = skeletonize_source("README.md", md_text, detail="focused", match_symbols=["MCP Setup"])
    assert "L12: Configure stdio transport." in md_foc["text"]
    assert "pip install kvhawk" not in md_foc["text"]
    assert {c["name"] for c in md_foc["collapsed_symbols"]} == {"KVHawk", "Quickstart"}

    # YAML & TOML outlines
    yml_skel = skeletonize_source(".github/workflows/ci.yml", yaml_text, detail="skeleton")
    assert "L1: name: ci" in yml_skel["text"]
    assert "L2: on:" in yml_skel["text"]
    assert "L5: jobs:" in yml_skel["text"]
    assert any(c["name"] == "jobs" for c in yml_skel["collapsed_symbols"])

    yml_foc = skeletonize_source(".github/workflows/ci.yml", yaml_text, detail="focused", match_symbols=["test"])
    assert "L13:       - run: pytest -q" in yml_foc["text"]
    assert "ruff check" not in yml_foc["text"]

    toml_skel = skeletonize_source("pyproject.toml", toml_text, detail="skeleton")
    assert "L1: [project]" in toml_skel["text"]
    assert "L5: [tool.pytest.ini_options]" in toml_skel["text"]
    assert [c["name"] for c in toml_skel["collapsed_symbols"]] == ["project", "tool.pytest.ini_options"]

    # Code file focused mode exposes L<n>: + collapsed_symbols with ClassName.method names
    repo = tmp_path / "sk_repo"
    _build_sample_repo(repo)
    (repo / "README.md").write_text(md_text, encoding="utf-8")
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    try:
        rm = ws.read_many(
            [{"rel_path": "service.py", "line_start": 1, "line_end": 20, "match_symbols": ["OrderProcessor.run"]}],
            detail="focused",
        )
        sp = rm["spans"][0]
        assert "L11:     def run(" in sp["text"]
        assert "L15:     def cancel(" in sp["text"]
        cs_names = {c["name"] for c in sp.get("collapsed_symbols", [])}
        assert {"compute_tax", "OrderProcessor.cancel"} <= cs_names

        # detail="full" remains verbatim by default (no L<n>: prefix)
        rm_full = ws.read_many([{"rel_path": "service.py", "line_start": 3, "line_end": 5}], detail="full")
        assert not rm_full["spans"][0]["text"].startswith("L3: ")
    finally:
        ws.close()
    _assert_zero_torch()


def test_read_many_direct_symbol_lookup_and_roundtrip(tmp_path: Path) -> None:
    repo = tmp_path / "sym_rm_repo"
    _build_sample_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    srv = create_server(ws, host="127.0.0.1", port=0, api_token="sym-tok")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Direct top-level symbol="..." and symbols=[...]
        rm1 = ws.read_many(symbol="OrderProcessor.run", detail="focused")
        assert rm1["n_spans"] == 1
        sp1 = rm1["spans"][0]
        assert sp1["rel_path"] == "service.py"
        assert sp1["symbol"] == "OrderProcessor.run"
        assert sp1["line_start"] == 11 and sp1["line_end"] == 13
        assert "L11:     def run(" in sp1["text"]

        rm2 = ws.read_many(symbols=["OrderProcessor.cancel", "compute_tax"], detail="full")
        assert rm2["n_spans"] == 2
        assert rm2["spans"][0]["symbol"] == "OrderProcessor.cancel"
        assert rm2["spans"][1]["symbol"] == "compute_tax"

        # Item-level {"rel_path": ..., "symbol": ...} + MCP + HTTP POST /v1/read_many
        remote = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token="sym-tok")
        for backend in (ws, remote):
            mcp = MCPServer(backend, log_dogfood=False)
            resp = mcp.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "kvhawk_read_many",
                        "arguments": {
                            "spans": [{"rel_path": "service.py", "symbol": "OrderProcessor.cancel"}],
                            "detail": "focused",
                            "include_graph_stubs": True,
                        },
                    },
                }
            )
            assert resp["result"]["isError"] is False
            data = json.loads(resp["result"]["content"][0]["text"])
            assert data["spans"][0]["symbol"] == "OrderProcessor.cancel"
            assert "L15:     def cancel(" in data["spans"][0]["text"]

            # Direct top-level symbol via MCP + HTTP POST /v1/read_many
            resp2 = mcp.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "kvhawk_read_many",
                        "arguments": {"symbol": "OrderProcessor.run", "detail": "full"},
                    },
                }
            )
            assert resp2["result"]["isError"] is False
            data2 = json.loads(resp2["result"]["content"][0]["text"])
            assert "tax = compute_tax(total)" in data2["spans"][0]["text"]
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()
    _assert_zero_torch()
