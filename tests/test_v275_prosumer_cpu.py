"""Focused CPU-only, ZERO_TORCH_OK tests for KVHawk v2.7.5 upgrades."""

from __future__ import annotations

import datetime
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import tomllib
from pathlib import Path

import pytest

from kvhawk.bench_cli import render_retrieval_bench_card, run_retrieval_bench
from kvhawk.cli import main as kvhawk_cli_main
from kvhawk.ops import format_doctor_fix_table, run_doctor_fix
from kvhawk.retrieval_rrf import classify_retrieval_domain, route_retrieval_experts
from kvhawk.top.attach import LiveAttachSession
from kvhawk.top.controller import KVTopController
from kvhawk.top.protocol import assert_zero_torch
from kvhawk.top.snapshot_card import (
    SPARKLINE_BLOCKS,
    export_weekly_savings_card,
    render_unicode_sparkline,
    summarize_weekly_dogfood,
)
from kvhawk.top.tui import handle_key, render_once
from kvhawk.workspace import KVHawkWorkspace


def _make_moe_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "auth_service.py").write_text(
        "class TokenGate:\n"
        "    def verify_session_hmac(self, token: str) -> bool:\n"
        "        return token.startswith('kvh_')\n\n"
        "def authenticate_bearer(hdr: str) -> bool:\n"
        "    return TokenGate().verify_session_hmac(hdr)\n",
        encoding="utf-8",
    )
    (root / "storage_engine.py").write_text(
        "class SlabAllocator:\n"
        "    def allocate_kv_pages(self, count: int) -> list[int]:\n"
        "        return list(range(count))\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "# KVHawk Installation Guide\n\n"
        "Follow this installation guide and quickstart documentation to configure KVHawk.\n",
        encoding="utf-8",
    )
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / "tutorial.md").write_text(
        "# Getting Started Tutorial\n\n"
        "Overview of CLI commands, authentication setup, and markdown documentation.\n",
        encoding="utf-8",
    )
    return root


# ---------------------------------------------------------------------------
# 1. CI Fixes: git_layers lock re-check & workflow hygiene
# ---------------------------------------------------------------------------
def test_git_layer_sync_respects_index_lock_and_ci_workflow(tmp_path: Path) -> None:
    repo = tmp_path / "git_lock_repo"
    repo.mkdir()
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, env=git_env, check=True)
    (repo / "base.py").write_text("BASE_VAL = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, env=git_env, check=True)

    subprocess.run(["git", "checkout", "-qb", "feat"], cwd=repo, env=git_env, check=True)
    (repo / "locked_secret.py").write_text("LOCKED_SECRET_991 = 991\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "commit", "-qm", "feat"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "checkout", "-q", "main"], cwd=repo, env=git_env, check=True)

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False, git_layers=True)
    try:
        lock_file = repo / ".git" / "index.lock"
        lock_file.write_text("locked", encoding="utf-8")
        try:
            subprocess.run(["git", "symbolic-ref", "HEAD", "refs/heads/feat"], cwd=repo, env=git_env, check=True)
            (repo / "locked_secret.py").write_text("LOCKED_SECRET_991 = 991\n", encoding="utf-8")
            sync_res = ws.sync_git_state(allow_background_compact=False)
            assert sync_res["locked"] is True
            assert sync_res["swapped"] is False
            hits = ws.locate("LOCKED_SECRET_991", top_k=3)["hits"]
            assert not any("LOCKED_SECRET_991" in h["text"] for h in hits)
        finally:
            lock_file.unlink(missing_ok=True)
    finally:
        ws.close()

    ci_yml = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
    ci_txt = ci_yml.read_text(encoding="utf-8")
    triton_sec = ci_txt.split("triton-interpret:", 1)[1].split("frozen-integrity:", 1)[0]
    assert "test_mcp_and_server_cpu.py" not in triton_sec
    assert_zero_torch()


# ---------------------------------------------------------------------------
# 2. MoE-Lite Retrieval Routing (Code vs Docs) + `kvhawk bench --retrieval`
# ---------------------------------------------------------------------------
def test_moe_lite_retrieval_routing_and_bench_retrieval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert classify_retrieval_domain("verify_session_hmac") == "code"
    assert classify_retrieval_domain("how does SlabAllocator work") == "code"
    assert classify_retrieval_domain("installation guide markdown overview") == "docs"
    assert classify_retrieval_domain(rel_path="docs/tutorial.md") == "docs"
    assert classify_retrieval_domain(rel_path="src/auth_service.py", ast_symbol="TokenGate") == "code"

    code_route = route_retrieval_experts("verify_session_hmac", has_dense=True, has_ast=True, dense_domain="code")
    assert code_route["domain"] == "code"
    assert code_route["dense_expert"] == "code"
    assert code_route["domain_multipliers"]["code"] > code_route["domain_multipliers"]["docs"]
    assert code_route["ast_boost"] > 1.0

    docs_route = route_retrieval_experts("installation guide documentation", has_dense=False, has_ast=True)
    assert docs_route["domain"] == "docs"
    assert docs_route["dense_expert"] == "none"
    assert docs_route["fallback_mode"] == "lexical+ast"
    assert docs_route["domain_multipliers"]["docs"] > docs_route["domain_multipliers"]["code"]

    repo = _make_moe_repo(tmp_path / "moe_repo")
    ws_lex = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False, git_layers=False)
    try:
        res_code = ws_lex.locate("verify_session_hmac", top_k=3)
        assert res_code["retrieval_route"]["domain"] == "code"
        assert res_code["retrieval_route"]["fallback_mode"] == "lexical+ast"
        assert res_code["hits"][0]["rel_path"] == "auth_service.py"

        res_docs = ws_lex.locate("installation guide quickstart documentation", top_k=3)
        assert res_docs["retrieval_route"]["domain"] == "docs"
        assert res_docs["hits"][0]["rel_path"].endswith(".md")
    finally:
        ws_lex.close()

    # Retrieval micro-benchmark API + CLI (`kvhawk bench --retrieval --json` and card)
    bench_res = run_retrieval_bench(repo, n_queries=4)
    assert bench_res["ok"] is True
    assert bench_res["benchmark"] == "retrieval"
    assert bench_res["n_queries"] >= 3
    for arm_key in ("baseline_lexical", "routed_ast_rrf"):
        arm = bench_res[arm_key]
        assert 0.0 <= arm["recall_at_5"] <= 1.0
        assert 0.0 <= arm["mrr"] <= 1.0
        assert arm["p50_ms"] >= 0.0
    assert bench_res["routed_ast_rrf"]["recall_at_5"] >= 0.5

    card_txt = render_retrieval_bench_card(bench_res, color=False)
    assert "Recall@5" in card_txt and "MRR" in card_txt and "p50=" in card_txt

    monkeypatch.setenv("KVHAWK_HOME", str(tmp_path / "kvh_home"))
    monkeypatch.setattr(sys, "argv", ["kvhawk", "bench", str(repo), "--retrieval", "-n", "4", "--json"])
    kvhawk_cli_main()
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["benchmark"] == "retrieval"
    assert "baseline_lexical" in cli_out and "routed_ast_rrf" in cli_out
    assert_zero_torch()


# ---------------------------------------------------------------------------
# 3. `kvhawk top` Multi-Agent Tab Switcher + 7-Day Savings Sparkline
# ---------------------------------------------------------------------------
def test_top_multi_agent_tab_switcher_and_7d_sparkline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home_dir = tmp_path / "kvh_home"
    home_dir.mkdir(parents=True)
    monkeypatch.setenv("KVHAWK_HOME", str(home_dir))

    today = datetime.date(2026, 12, 14)
    df_path = home_dir / "dogfood.jsonl"
    rows = []
    # Previous 7-day window (2 calls) + current 7-day window across claude, opencode, codex
    for d_off, src, brief_t, full_t in (
        (10, "claude", 200, 1200),
        (8, "opencode", 300, 1300),
        (5, "claude", 180, 1680),
        (3, "opencode", 150, 2150),
        (1, "codex", 120, 2620),
        (0, "claude", 100, 3100),
    ):
        dt = (today - datetime.timedelta(days=d_off)).isoformat()
        rows.append({
            "ts": f"{dt}T12:00:00Z",
            "cmd": "brief",
            "source": src,
            "backend": "lexical",
            "elapsed_ms": 4.2,
            "brief_toks": brief_t,
            "full_toks": full_t,
            "hits": 2,
            "files": [f"{src}_mod.py"],
            "symbols": [f"{src}_fn"],
        })
    df_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # 3a. Multi-agent Tab switcher in `kvhawk top`
    monkeypatch.setattr(
        "kvhawk.top.attach.probe_attach_sources",
        lambda host="127.0.0.1", dogfood_path=None, timeout=0.25: type(
            "_Inv",
            (),
            {"dogfood_exists": True, "alive_services": staticmethod(lambda: [])},
        )(),
    )
    sess = LiveAttachSession(dogfood_path=df_path)
    frames = sess.initial_frames()
    ctrl = KVTopController(frames, source_mode="LIVE", attach_session=sess)

    detected = ctrl.detected_clients()
    assert detected[0] == "all"
    assert {"claude", "opencode", "codex"}.issubset(set(detected))
    assert ctrl.client_filter == "all"
    assert "[all]" in render_once(ctrl, width=120, height=28)

    # Press Tab (`\t`) to cycle detected clients and verify filtering + header badge
    seen_cycle: list[str] = []
    for _ in range(len(detected)):
        assert handle_key(ctrl, "\t") is True
        seen_cycle.append(ctrl.client_filter)
        rendered = render_once(ctrl, width=120, height=28)
        assert f"[{ctrl.client_filter}]" in rendered
        if ctrl.client_filter != "all":
            assert all(ctrl._page_matches_client(p, ctrl.client_filter) for p in ctrl.sorted_pages())
    assert seen_cycle[-1] == "all"

    # 3b. 7-day Unicode sparkline + `kvhawk stats --since 7d` + `stats --card`
    spark = render_unicode_sparkline([0, 10, 50, 100])
    assert len(spark) == 4
    assert spark[0] == SPARKLINE_BLOCKS[0] and spark[-1] == SPARKLINE_BLOCKS[-1]
    assert all(ch in SPARKLINE_BLOCKS for ch in spark)

    weekly = summarize_weekly_dogfood(dogfood_path=df_path, days=7)
    assert len(weekly["sparkline"]) == 7
    assert weekly["weekly_calls"] == 4
    assert weekly["prev_weekly_calls"] == 2
    assert weekly["weekly_delta_tokens"] > 0
    assert "vs prev 7d" in weekly["weekly_delta_label"]

    card_path = tmp_path / "weekly_card.html"
    card_res = export_weekly_savings_card(out_path=card_path, dogfood_path=df_path)
    assert card_res["sparkline"] == weekly["sparkline"]
    card_html = card_path.read_text(encoding="utf-8")
    assert weekly["sparkline"] in card_html
    assert weekly["weekly_delta_label"] in card_html

    # `kvhawk stats --since 7d` outside repo (terminal + JSON)
    non_repo = tmp_path / "empty_dir"
    non_repo.mkdir()
    monkeypatch.chdir(non_repo)
    monkeypatch.setattr(sys, "argv", ["kvhawk", "stats", "--since", "7d"])
    kvhawk_cli_main()
    stats_out = capsys.readouterr().out
    assert "7d trend:" in stats_out
    assert weekly["sparkline"] in stats_out

    monkeypatch.setattr(sys, "argv", ["kvhawk", "stats", "--since", "7d", "--json"])
    kvhawk_cli_main()
    stats_json = json.loads(capsys.readouterr().out)
    assert stats_json["weekly_trend"]["sparkline"] == weekly["sparkline"]
    assert stats_json["weekly_trend"]["days"] == 7
    assert_zero_torch()


# ---------------------------------------------------------------------------
# 4. `kvhawk doctor --fix` One-Command Self-Heal
# ---------------------------------------------------------------------------
def test_doctor_fix_self_heal_and_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home_dir = tmp_path / "kvh_home"
    monkeypatch.setenv("KVHAWK_HOME", str(home_dir))
    onnx_cache = tmp_path / "missing_onnx_cache"
    store_dir = tmp_path / "missing_store"
    mcp_root = tmp_path / "proj_root"
    mcp_root.mkdir()

    # Create UDS sockets in a short temp dir so macOS stays well below the 104-byte AF_UNIX path limit
    home_dir.mkdir(parents=True)
    sock_dir = Path(tempfile.mkdtemp(prefix="kvh_"))
    stale_sock = sock_dir / "stale.sock"
    if hasattr(socket, "AF_UNIX"):
        s_dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s_dead.bind(str(stale_sock))
        s_dead.close()
        assert stale_sock.exists()

    # Create a live UDS socket in another path to prove live sockets are NEVER removed
    live_sock = sock_dir / "live.sock"
    s_live = None
    live_stop = threading.Event()
    if hasattr(socket, "AF_UNIX"):
        s_live = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s_live.bind(str(live_sock))
        s_live.listen(4)
        s_live.settimeout(0.1)

        def _serve_live_uds() -> None:
            while not live_stop.is_set():
                try:
                    conn, _ = s_live.accept()
                except OSError:
                    continue
                try:
                    conn.recv(1024)
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\r\n{\"ok\":true}")
                except OSError:
                    pass
                finally:
                    conn.close()

        threading.Thread(target=_serve_live_uds, daemon=True).start()

    # Occupy an ephemeral TCP port to test port collision detection + config fallback
    s_port = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s_port.bind(("127.0.0.1", 0))
    s_port.listen(1)
    busy_port = s_port.getsockname()[1]

    # Create stale MCP client configs (Claude JSON, OpenCode JSON, Codex TOML)
    claude_cfg = mcp_root / ".mcp.json"
    claude_orig = json.dumps({
        "mcpServers": {
            "other_tool": {"command": "echo", "args": ["ok"]},
            "kvhawk": {"command": "/nonexistent/bin/kvhawk", "args": ["run", "/nonexistent/repo"]},
        }
    }, indent=2) + "\n"
    claude_cfg.write_text(claude_orig, encoding="utf-8")

    opencode_cfg = mcp_root / ".config" / "opencode" / "opencode.json"
    opencode_cfg.parent.mkdir(parents=True)
    opencode_cfg.write_text(
        json.dumps({
            "mcp": {
                "other": {"type": "local", "command": ["echo"]},
                "kvhawk": {"type": "local", "command": ["/missing/kvhawk", "run", "."], "enabled": True},
            }
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    codex_cfg = mcp_root / ".codex" / "config.toml"
    codex_cfg.parent.mkdir(parents=True)
    codex_cfg.write_text(
        '[mcp_servers.other]\ncommand = "echo"\n\n'
        '[mcp_servers.kvhawk]\ncommand = "/missing/kvhawk"\nargs = ["run", "/missing/dir"]\n',
        encoding="utf-8",
    )

    try:
        # 4a. Dry-run reports all issues without modifying filesystem
        dry = run_doctor_fix(
            store_dir=store_dir,
            socket_path=stale_sock if hasattr(socket, "AF_UNIX") else None,
            cache_dir=onnx_cache,
            kvhawk_home=home_dir,
            mcp_roots=[mcp_root],
            port=busy_port,
            fix=True,
            dry_run=True,
        )
        assert dry["dry_run"] is True
        assert dry["ok"] is False
        assert not onnx_cache.exists()
        assert not store_dir.exists()
        assert claude_cfg.read_text(encoding="utf-8") == claude_orig
        assert not (mcp_root / ".mcp.json.bak").exists()
        if hasattr(socket, "AF_UNIX"):
            assert stale_sock.exists()

        # 4b. Live UDS socket is untouched even with --fix
        if s_live is not None:
            live_res = run_doctor_fix(
                store_dir=tmp_path / "live_store",
                socket_path=live_sock,
                cache_dir=tmp_path / "live_cache",
                kvhawk_home=tmp_path / "live_home",
                mcp_roots=[],
                port=busy_port,
                fix=True,
                dry_run=False,
            )
            uds_chk = next(c for c in live_res["checks"] if c["name"] == "uds_socket")
            assert uds_chk["before"] == "healthy"
            assert uds_chk["action"] == "none"
            assert live_sock.exists()

        # 4c. Real `--fix` via CLI repairs stale socket, creates dirs, sets fallback port, backs up & fixes MCP configs
        cli_args = [
            "kvhawk", "doctor", "--fix",
            "--store", str(store_dir),
            "--cache-dir", str(onnx_cache),
            "--port", str(busy_port),
            "--mcp-root", str(mcp_root),
            "--json",
        ]
        if hasattr(socket, "AF_UNIX"):
            cli_args.extend(["--unix-socket", str(stale_sock)])
        monkeypatch.setattr(sys, "argv", cli_args)
        kvhawk_cli_main()
        fix_res = json.loads(capsys.readouterr().out)

        assert fix_res["ok"] is True
        assert fix_res["repaired_count"] >= 3
        assert onnx_cache.is_dir()
        assert store_dir.is_dir()
        if hasattr(socket, "AF_UNIX"):
            assert not stale_sock.exists()

        # Port collision fallback written cleanly
        cfg_data = json.loads((home_dir / "config.json").read_text(encoding="utf-8"))
        assert isinstance(cfg_data.get("daemon_port"), int)
        assert cfg_data["daemon_port"] != busy_port

        # MCP configs backed up and repaired while preserving existing servers
        bak = mcp_root / ".mcp.json.bak"
        assert bak.is_file()
        assert bak.read_text(encoding="utf-8") == claude_orig

        repaired_claude = json.loads(claude_cfg.read_text(encoding="utf-8"))
        assert repaired_claude["mcpServers"]["other_tool"] == {"command": "echo", "args": ["ok"]}
        assert Path(repaired_claude["mcpServers"]["kvhawk"]["command"]).exists()

        repaired_oc = json.loads(opencode_cfg.read_text(encoding="utf-8"))
        assert "other" in repaired_oc["mcp"]
        assert Path(repaired_oc["mcp"]["kvhawk"]["command"][0]).exists()

        repaired_codex = tomllib.loads(codex_cfg.read_text(encoding="utf-8"))
        assert "other" in repaired_codex["mcp_servers"]
        assert Path(repaired_codex["mcp_servers"]["kvhawk"]["command"]).exists()

        table_txt = format_doctor_fix_table(fix_res)
        assert "CHECK" in table_txt and "BEFORE" in table_txt and "AFTER" in table_txt
    finally:
        live_stop.set()
        s_port.close()
        if s_live is not None:
            s_live.close()
            live_sock.unlink(missing_ok=True)
        shutil.rmtree(sock_dir, ignore_errors=True)
    assert_zero_torch()
