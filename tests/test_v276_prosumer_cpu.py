"""Focused CPU-only, ZERO_TORCH_OK tests for KVHawk v2.7.6 upgrades."""

from __future__ import annotations

import datetime
import http.server
import io
import json
import socketserver
import sys
import threading
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from kvhawk.bench_cli import render_vs_raw_bench_card, run_vs_raw_bench
from kvhawk.cli import main as kvhawk_cli_main
from kvhawk.dogfood import format_statusline, summarize_statusline
from kvhawk.proxy_server import (
    KVHawkProxyServer,
    compact_messages_to_budget,
    compact_prompt_to_budget,
)
from kvhawk.scopes import add_repo_scope, list_repo_scopes, load_repo_scopes, remove_repo_scope
from kvhawk.top.protocol import assert_zero_torch
from kvhawk.top.snapshot_card import (
    SPARKLINE_ASCII,
    SPARKLINE_BLOCKS,
    render_unicode_sparkline,
    sparkline_to_ascii,
)
from kvhawk.up import detect_and_wire_agents, format_up_auto_banner
from kvhawk.workspace import KVHawkWorkspace


# ---------------------------------------------------------------------------
# 1. Windows cp1252 / ASCII Sparkline Safety
# ---------------------------------------------------------------------------
def test_cp1252_and_ascii_sparkline_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uni = render_unicode_sparkline([0, 10, 50, 100])
    assert all(ch in SPARKLINE_BLOCKS for ch in uni)

    asc = render_unicode_sparkline([0, 10, 50, 100], encoding="cp1252")
    assert all(ch in SPARKLINE_ASCII for ch in asc)
    asc.encode("cp1252")
    asc.encode("ascii")

    mapped = sparkline_to_ascii(uni)
    assert len(mapped) == len(uni)
    assert all(ch in SPARKLINE_ASCII for ch in mapped)
    mapped.encode("cp1252")

    # Simulate a cp1252 stdout stream running `kvhawk stats --since 7d`
    home_dir = tmp_path / "kvh_cp1252"
    home_dir.mkdir()
    monkeypatch.setenv("KVHAWK_HOME", str(home_dir))
    today = datetime.date.today().isoformat()
    (home_dir / "dogfood.jsonl").write_text(
        json.dumps({
            "ts": f"{today}T12:00:00Z",
            "cmd": "brief",
            "source": "claude",
            "elapsed_ms": 5.0,
            "brief_toks": 100,
            "full_toks": 2100,
            "hits": 2,
        }) + "\n",
        encoding="utf-8",
    )

    class _Cp1252Stream(io.StringIO):
        encoding = "cp1252"

    buf = _Cp1252Stream()
    monkeypatch.setattr(sys, "stdout", buf)
    non_repo = tmp_path / "outside"
    non_repo.mkdir()
    monkeypatch.chdir(non_repo)
    monkeypatch.setattr(sys, "argv", ["kvhawk", "stats", "--since", "7d"])
    kvhawk_cli_main()
    rendered = buf.getvalue()
    rendered.encode("cp1252")
    assert "7d trend:" in rendered
    assert_zero_torch()


# ---------------------------------------------------------------------------
# 2. `kvhawk up --auto` True 1-Command Onboarding
# ---------------------------------------------------------------------------
def test_up_auto_detects_wires_idempotently_and_prints_banner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("KVHAWK_HOME", str(tmp_path / "kvh_home"))

    # Create pre-existing client markers & configs with existing servers to verify idempotent merge
    (fake_home / ".claude").mkdir()
    opencode_cfg = fake_home / ".config" / "opencode" / "opencode.json"
    opencode_cfg.parent.mkdir(parents=True)
    opencode_cfg.write_text(
        json.dumps({"mcp": {"other_srv": {"type": "local", "command": ["echo"]}}}, indent=2),
        encoding="utf-8",
    )
    codex_cfg = fake_home / ".codex" / "config.toml"
    codex_cfg.parent.mkdir(parents=True)
    codex_cfg.write_text('[mcp_servers.other_codex]\ncommand = "echo"\n', encoding="utf-8")
    cursor_cfg = fake_home / ".cursor" / "mcp.json"
    cursor_cfg.parent.mkdir(parents=True)
    cursor_cfg.write_text(
        json.dumps({"mcpServers": {"other_cursor": {"command": "echo", "args": []}}}, indent=2),
        encoding="utf-8",
    )

    repo = tmp_path / "my_app"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "app.py").write_text("def handle_request(user_id: str) -> str:\n    return user_id\n", encoding="utf-8")

    # 2a. --dry-run detects without writing configs or .kvhawk index
    monkeypatch.setattr(
        sys, "argv",
        ["kvhawk", "up", str(repo), "--auto", "--dry-run", "--port", "0", "--mcp-root", str(fake_home)],
    )
    with pytest.raises(SystemExit) as ex_dry:
        kvhawk_cli_main()
    assert ex_dry.value.code == 0
    dry_out = capsys.readouterr().out
    assert "You're live" in dry_out
    assert "kvhawk top" in dry_out
    assert not (repo / ".kvhawk").exists()
    assert "kvhawk" not in json.loads(cursor_cfg.read_text(encoding="utf-8"))["mcpServers"]

    # 2b. Live --auto --once wires configs idempotently, warms index, starts gateway + self-checks, prints 3-line banner
    monkeypatch.setattr(
        sys, "argv",
        ["kvhawk", "up", str(repo), "--auto", "--once", "--port", "0", "--no-watch", "--mcp-root", str(fake_home)],
    )
    with pytest.raises(SystemExit) as ex_live:
        kvhawk_cli_main()
    assert ex_live.value.code == 0
    live_out = capsys.readouterr().out.strip()
    lines = [ln for ln in live_out.splitlines() if ln.strip()]
    assert len(lines) == 3
    assert "You're live" in lines[2] and "kvhawk top" in lines[2]
    assert (repo / ".kvhawk").is_dir()

    # Verify all 4 coding agent configs were wired while preserving existing entries
    claude_data = json.loads((fake_home / ".mcp.json").read_text(encoding="utf-8"))
    assert "kvhawk" in claude_data["mcpServers"]
    opencode_data = json.loads(opencode_cfg.read_text(encoding="utf-8"))
    assert "other_srv" in opencode_data["mcp"] and "kvhawk" in opencode_data["mcp"]
    codex_data = tomllib.loads(codex_cfg.read_text(encoding="utf-8"))
    assert "other_codex" in codex_data["mcp_servers"] and "kvhawk" in codex_data["mcp_servers"]
    cursor_data = json.loads(cursor_cfg.read_text(encoding="utf-8"))
    assert "other_cursor" in cursor_data["mcpServers"] and "kvhawk" in cursor_data["mcpServers"]

    # Running detect_and_wire_agents a second time is idempotent
    second = detect_and_wire_agents(repo, home_dir=fake_home, mcp_roots=[fake_home], write=True)
    assert {"claude", "opencode", "codex", "cursor"}.issubset(set(second["detected"]))
    banner = format_up_auto_banner({"repo_path": repo, "n_files": 1, "n_blocks": 1, "wired_clients": second["wired"], "port": 8742})
    assert len(banner.splitlines()) == 3
    assert_zero_torch()


# ---------------------------------------------------------------------------
# 3. `kvhawk statusline` Live Token-Receipt Widget
# ---------------------------------------------------------------------------
def test_statusline_formats_and_empty_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_file = tmp_path / "dogfood.jsonl"

    # Graceful empty state when dogfood.jsonl does not exist
    empty = summarize_statusline(since="24h", log_path=log_file)
    assert empty["calls"] == 0
    assert empty["calibrated_tokens_saved"] == 0
    empty_txt = format_statusline(empty, fmt="claude")
    assert "KVHawk ready" in empty_txt
    empty_txt.encode("ascii")

    now = datetime.datetime.now(datetime.timezone.utc)
    rows = [
        # Inside 24h window
        {"ts": (now - datetime.timedelta(hours=1)).isoformat(), "cmd": "brief", "elapsed_ms": 12.0, "brief_toks": 500, "full_toks": 100500, "hits": 3},
        {"ts": (now - datetime.timedelta(hours=2)).isoformat(), "cmd": "brief", "elapsed_ms": 16.0, "brief_toks": 500, "full_toks": 75500, "hits": 2},
        # Older than 24h, inside 7d
        {"ts": (now - datetime.timedelta(days=3)).isoformat(), "cmd": "search", "elapsed_ms": 20.0, "brief_toks": 200, "full_toks": 50200, "hits": 0},
    ]
    log_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    s24 = summarize_statusline(since="24h", log_path=log_file, now=now)
    assert s24["calls"] == 2
    assert s24["hit_rate_pct"] == 100
    assert s24["p50_ms"] == 14
    assert s24["calibrated_tokens_saved"] == int(round(175000 * 0.48))

    s7d = summarize_statusline(since="7d", log_path=log_file, now=now)
    assert s7d["calls"] == 3
    assert s7d["hit_rate_pct"] == 67

    for fmt in ("plain", "claude", "tmux", "starship"):
        monkeypatch.setattr(
            sys, "argv",
            ["kvhawk", "statusline", "--format", fmt, "--since", "24h", "--log", str(log_file)],
        )
        kvhawk_cli_main()
        out = capsys.readouterr().out.strip()
        assert "\n" not in out
        assert "KVHawk" in out and "tok" in out and "hit" in out and "p50" in out
        out.encode("cp1252")
        out.encode("ascii")

    monkeypatch.setattr(
        sys, "argv",
        ["kvhawk", "statusline", "--format", "json", "--since", "24h", "--log", str(log_file)],
    )
    kvhawk_cli_main()
    j = json.loads(capsys.readouterr().out)
    assert j["calls"] == 2 and "KVHawk saved" in j["ticker"]
    assert_zero_torch()


# ---------------------------------------------------------------------------
# 4. Smart `.kvhawkignore` + Monorepo Scopes (`kvhawk scope add|rm|list`)
# ---------------------------------------------------------------------------
def test_kvhawkignore_defaults_and_monorepo_scopes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "monorepo"
    (repo / "packages" / "auth").mkdir(parents=True)
    (repo / "packages" / "legacy").mkdir(parents=True)
    (repo / "dist").mkdir(parents=True)
    (repo / "generated").mkdir(parents=True)

    # Custom .kvhawkignore + default lockfiles/generated artifacts
    (repo / ".kvhawkignore").write_text("packages/legacy/dump.py\n*.snapshot.json\n", encoding="utf-8")
    (repo / "package-lock.json").write_text('{"name": "lock_noise_token_xyz"}\n', encoding="utf-8")
    (repo / "Cargo.lock").write_text('name = "cargo_lock_noise_xyz"\n', encoding="utf-8")
    (repo / "dist" / "bundle.min.js").write_text("var min_noise_xyz = 1;\n", encoding="utf-8")
    (repo / "generated" / "schema_pb2.py").write_text("PROTO_NOISE_XYZ = 1\n", encoding="utf-8")
    (repo / "packages" / "legacy" / "dump.py").write_text("LEGACY_IGNORED_XYZ = 1\n", encoding="utf-8")
    (repo / "packages" / "legacy" / "data.snapshot.json").write_text('{"ignored": true}\n', encoding="utf-8")

    # Identical symbol name in two monorepo packages to test scope boost
    (repo / "packages" / "auth" / "session.py").write_text(
        "def verify_token_budget(token: str) -> bool:\n    return token.startswith('kvh_')\n",
        encoding="utf-8",
    )
    (repo / "packages" / "legacy" / "session.py").write_text(
        "def verify_token_budget(token: str) -> bool:\n    return False\n",
        encoding="utf-8",
    )

    # CLI: scope add / list / rm
    monkeypatch.setattr(sys, "argv", ["kvhawk", "scope", "add", "packages/auth", "--repo", str(repo), "--json"])
    kvhawk_cli_main()
    add_res = json.loads(capsys.readouterr().out)
    assert add_res["scopes"] == ["packages/auth"]
    assert (repo / ".kvhawk" / "scopes.json").is_file()

    monkeypatch.setattr(sys, "argv", ["kvhawk", "scope", "list", "--repo", str(repo), "--json"])
    kvhawk_cli_main()
    list_res = json.loads(capsys.readouterr().out)
    assert list_res["scopes"] == ["packages/auth"]

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False, git_layers=False)
    try:
        indexed = set(ws.file_to_bids.keys())
        assert "packages/auth/session.py" in indexed
        assert "packages/legacy/session.py" in indexed
        assert "package-lock.json" not in indexed
        assert "Cargo.lock" not in indexed
        assert "dist/bundle.min.js" not in indexed
        assert "generated/schema_pb2.py" not in indexed
        assert "packages/legacy/dump.py" not in indexed
        assert "packages/legacy/data.snapshot.json" not in indexed

        hits = ws.locate("verify_token_budget", top_k=2)["hits"]
        assert hits[0]["rel_path"] == "packages/auth/session.py"
    finally:
        ws.close()

    monkeypatch.setattr(sys, "argv", ["kvhawk", "scope", "rm", "packages/auth", "--repo", str(repo), "--json"])
    kvhawk_cli_main()
    rm_res = json.loads(capsys.readouterr().out)
    assert rm_res["removed"] is True
    assert load_repo_scopes(repo) == []
    assert_zero_torch()


# ---------------------------------------------------------------------------
# 5. `kvhawk proxy` Transparent Local LLM Proxy + `--max-ctx` + Live Telemetry
# ---------------------------------------------------------------------------
def test_proxy_max_ctx_guardrail_headers_and_live_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Unit test compaction directly
    long_dump = "\n".join(f"line_{i}: def fn_{i}(x): return x + {i}" for i in range(400))
    msgs = [
        {"role": "system", "content": "You are a precise code assistant."},
        {"role": "user", "content": f"Old dump:\n{long_dump}"},
        {"role": "assistant", "content": "I read the old dump.\n" + ("notes " * 400)},
        {"role": "user", "content": "What is the exact return value of fn_399?"},
    ]
    comp_msgs, cstats = compact_messages_to_budget(msgs, max_ctx=256)
    assert cstats["compacted_tokens"] <= 256
    assert cstats["tokens_saved"] > 0
    assert comp_msgs[0]["role"] == "system"
    assert "precise code assistant" in comp_msgs[0]["content"]
    assert comp_msgs[-1]["role"] == "user"
    assert "fn_399" in comp_msgs[-1]["content"]

    comp_p, pstats = compact_prompt_to_budget("HEADER\n" + ("x" * 6000) + "\nFINAL_QUESTION", max_ctx=128)
    assert pstats["tokens_saved"] > 0
    assert "HEADER" in comp_p and "FINAL_QUESTION" in comp_p

    # Spin up local mock OpenAI / Ollama upstream HTTP server
    received_bodies: list[tuple[str, dict[str, Any]]] = []

    class _MockUpstreamHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps({"object": "list", "data": [{"id": "qwen2.5-coder:7b"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            clen = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(clen).decode("utf-8"))
            received_bodies.append((self.path, data))
            if self.path == "/api/chat":
                resp = {"model": data.get("model", "ollama"), "message": {"role": "assistant", "content": "ok"}, "done": True}
            elif self.path == "/api/generate":
                resp = {"model": data.get("model", "ollama"), "response": "ok", "done": True}
            else:
                resp = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class _MockServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    upstream = _MockServer(("127.0.0.1", 0), _MockUpstreamHandler)
    up_port = upstream.server_address[1]
    threading.Thread(target=upstream.serve_forever, daemon=True).start()

    proxy = KVHawkProxyServer(upstream_url=f"http://127.0.0.1:{up_port}", host="127.0.0.1", port=0, max_ctx=256)
    proxy.start()
    try:
        # Health + /v1/models
        with urllib.request.urlopen(f"{proxy.base_url}/health", timeout=3.0) as r:
            h = json.loads(r.read().decode("utf-8"))
            assert h["ok"] is True and h["max_ctx"] == 256
        with urllib.request.urlopen(f"{proxy.base_url}/v1/models", timeout=3.0) as r:
            m = json.loads(r.read().decode("utf-8"))
            assert m["data"][0]["id"] == "qwen2.5-coder:7b"

        # Oversized /v1/chat/completions
        req = urllib.request.Request(
            f"{proxy.base_url}/v1/chat/completions",
            data=json.dumps({"model": "qwen2.5-coder:7b", "messages": msgs}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as r:
            saved_hdr = int(r.headers.get("X-KVHawk-Tokens-Saved") or 0)
            budget_hdr = int(r.headers.get("X-KVHawk-Ctx-Budget") or 0)
            assert saved_hdr > 0
            assert budget_hdr == 256

        # /api/chat and /api/generate
        for route, payload in (
            ("/api/chat", {"model": "llama3.2", "messages": msgs}),
            ("/api/generate", {"model": "llama3.2", "prompt": "SYS\n" + ("abc " * 600) + "\nEND"}),
            ("/v1/completions", {"model": "llama-server", "prompt": "PRE\n" + ("xyz " * 600) + "\nPOST"}),
        ):
            r2 = urllib.request.Request(
                f"{proxy.base_url}{route}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r2, timeout=3.0) as resp2:
                assert resp2.status == 200
                assert int(resp2.headers.get("X-KVHawk-Tokens-Saved") or 0) > 0

        # Verify live KVFrameRingEmitter snapshot & SSE stream
        import time as _t

        _t.sleep(0.08)
        with urllib.request.urlopen(f"{proxy.base_url}/v1/kv/snapshot", timeout=3.0) as snap_r:
            snap = json.loads(snap_r.read().decode("utf-8"))
            assert snap.get("tok_saved", snap.get("tokens_saved", 0)) > 0
            assert snap.get("step", 0) >= 1

        with urllib.request.urlopen(f"{proxy.base_url}/v1/kv/stream", timeout=3.0) as sse_r:
            chunk_lines: list[str] = []
            for _ in range(4):
                ln = sse_r.readline().decode("utf-8", errors="replace")
                chunk_lines.append(ln)
                if ln.startswith("data:"):
                    break
            assert any(ln.startswith("data:") for ln in chunk_lines)

        assert len(received_bodies) == 4
        assert received_bodies[0][1]["messages"][0]["role"] == "system"
        assert "fn_399" in received_bodies[0][1]["messages"][-1]["content"]
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()

    # CLI `kvhawk proxy --once --json`
    monkeypatch.setattr(
        sys, "argv",
        ["kvhawk", "proxy", "--upstream", "http://127.0.0.1:11434", "--port", "0", "--max-ctx", "4096", "--once", "--json"],
    )
    with pytest.raises(SystemExit) as ex_proxy:
        kvhawk_cli_main()
    assert ex_proxy.value.code == 0
    cli_proxy_out = json.loads(capsys.readouterr().out)
    assert cli_proxy_out["ok"] is True and cli_proxy_out["max_ctx"] == 4096
    assert_zero_torch()


# ---------------------------------------------------------------------------
# 6. `kvhawk bench --vs-raw` One-Command Local Proof Benchmark
# ---------------------------------------------------------------------------
def test_bench_vs_raw_cli_and_cards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "bench_repo"
    repo.mkdir()
    pad = "\n".join(f"# padding comment line {i} for realistic file token size" for i in range(60))
    (repo / "billing.py").write_text(
        f"def compute_invoice_total(items: list[int]) -> int:\n    return sum(items)\n\n{pad}\n",
        encoding="utf-8",
    )
    (repo / "auth.py").write_text(
        f"def validate_jwt_signature(tok: str) -> bool:\n    return tok.startswith('eyJ')\n\n{pad}\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text("# Sample Project\n\nDocumentation for billing and auth.\n", encoding="utf-8")

    res = run_vs_raw_bench(repo, n_queries=3, max_tokens=150)
    assert res["ok"] is True
    assert res["benchmark"] == "vs_raw"
    assert res["n_queries"] >= 2
    assert res["raw_tokens"] > res["paged_tokens"]
    assert res["tokens_cut_pct"] > 0.0
    assert res["est_ttft_speedup"] > 1.0
    assert 0.0 <= res["paged_recall_at_5"] <= 1.0

    ascii_card = render_vs_raw_bench_card(res, color=False)
    ascii_card.encode("cp1252")
    ascii_card.encode("ascii")
    assert "TTFT" in ascii_card and "Recall@5" in ascii_card

    md_card = render_vs_raw_bench_card(res, markdown=True)
    assert "| Strategy | Tokens | % Cut | Est. TTFT Speedup | Recall@5 |" in md_card

    monkeypatch.setenv("KVHAWK_HOME", str(tmp_path / "kvh_home"))
    monkeypatch.setattr(sys, "argv", ["kvhawk", "bench", str(repo), "--vs-raw", "-n", "3", "--json"])
    kvhawk_cli_main()
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["benchmark"] == "vs_raw"
    assert cli_json["raw_tokens"] > cli_json["paged_tokens"]
    assert_zero_torch()
