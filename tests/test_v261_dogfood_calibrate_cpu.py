"""v2.6.1 Local Dogfood Ledger + Simulated Savings + Live Calibration CPU suite (Zero-PyTorch)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import kvhawk  # noqa: E402
from kvhawk import cli, dogfood  # noqa: E402


def _main(capsys, *argv: str) -> tuple[int, str]:
    try:
        cli.main(list(argv))
        rc = 0
    except SystemExit as exc:
        rc = int(exc.code or 0)
    return rc, capsys.readouterr().out


def _make_synthetic_repo(root: Path, n_files: int, lines_per_file: int = 80) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    padding = "\n".join(f"    acc += (seed * {i + 1}) % 97" for i in range(lines_per_file))
    for idx in range(n_files):
        nxt = (idx + 1) % n_files
        code = (
            f'"""Module {idx} service handler."""\n\n'
            f"def process_record_{idx:03d}(seed: int) -> int:\n"
            f'    """Compute deterministic score for record {idx:03d}."""\n'
            f"    acc = seed\n"
            f"{padding}\n"
            f"    return acc\n\n\n"
            f"def dispatch_chain_{idx:03d}(seed: int) -> int:\n"
            f"    return process_record_{idx:03d}(seed) + process_record_{nxt:03d}(seed + 1)\n"
        )
        (root / f"mod_{idx:03d}.py").write_text(code, encoding="utf-8")
    return root


def test_dogfood_zero_torch_purity():
    code = (
        "import sys, kvhawk.dogfood, kvhawk.facade, kvhawk.cli_daily\n"
        "bad = [m for m in ('torch', 'transformers', 'triton') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0, r.stderr


def test_log_dogfood_event_opt_out_rotation_and_io_safety(tmp_path, monkeypatch):
    home = tmp_path / ".kvhawk_home"
    monkeypatch.setenv("KVHAWK_HOME", str(home))
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)

    # 1. Opt-out via KVHAWK_NO_LOG=1
    monkeypatch.setenv("KVHAWK_NO_LOG", "1")
    dogfood.log_dogfood_event("brief", tmp_path, "lexical", 12.5, brief_toks=100, full_toks=1000, hits=3, exts=[".py"])
    assert not (home / "dogfood.jsonl").exists()

    # 2. Normal logging + secret redaction in err + rotation at MAX_LOG_BYTES
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)
    monkeypatch.setattr(dogfood, "MAX_LOG_BYTES", 180)
    dogfood.log_dogfood_event(
        "brief", tmp_path, "lexical", 15.2, brief_toks=200, full_toks=2200, hits=4, exts=[".py", "MD"]
    )
    dogfood.log_dogfood_event(
        "brief", tmp_path, "lexical", 25.0, brief_toks=150, full_toks=1150, hits=2, exts=[".py"],
        err="auth failed Bearer sk-secret-token-1234567890",
    )
    log_p = home / "dogfood.jsonl"
    rot_p = home / "dogfood.jsonl.1"
    assert log_p.is_file() and rot_p.is_file()
    last = json.loads(log_p.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert last["cmd"] == "brief"
    assert "sk-secret" not in last.get("err", "")
    assert "[REDACTED]" in last.get("err", "")

    # 3. Never raises on I/O error (e.g. KVHAWK_HOME is a regular file)
    bad_home = tmp_path / "not_a_dir"
    bad_home.write_text("block", encoding="utf-8")
    monkeypatch.setenv("KVHAWK_HOME", str(bad_home))
    dogfood.log_dogfood_event("brief", tmp_path, "lexical", 5.0)


def test_summarize_dogfood_metrics_and_simulated_usd(tmp_path, monkeypatch):
    home = tmp_path / ".kvhawk_home"
    monkeypatch.setenv("KVHAWK_HOME", str(home))
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    # 4 events in repo_a, 1 in repo_b
    dogfood.log_dogfood_event("brief", repo_a, "lexical", 10.0, brief_toks=200, full_toks=2200, hits=3, exts=[".py"])
    dogfood.log_dogfood_event("brief", repo_a, "lexical", 20.0, brief_toks=300, full_toks=3300, hits=5, exts=[".py", ".ts"])
    dogfood.log_dogfood_event("brief", repo_a, "lexical", 30.0, brief_toks=50, full_toks=50, hits=0, exts=[])
    dogfood.log_dogfood_event("remember", repo_a, "lexical", 40.0, brief_toks=0, full_toks=0, hits=1, exts=[])
    dogfood.log_dogfood_event("brief", repo_b, "lexical", 99.0, brief_toks=500, full_toks=9500, hits=2, exts=[".go"])

    summary_all = dogfood.summarize_dogfood()
    assert summary_all["total_calls"] == 5
    assert summary_all["by_cmd"] == {"brief": 4, "remember": 1}
    assert summary_all["total_brief_toks"] == 1050
    assert summary_all["total_full_toks"] == 15050
    assert summary_all["raw_tokens_saved"] == 14000
    assert summary_all["calibration_factor"] == pytest.approx(0.48)
    assert summary_all["calibrated_tokens_saved"] == round(14000 * 0.48)
    assert summary_all["zero_hit_calls"] == 1
    assert summary_all["by_ext"] == {".py": 2, ".ts": 1, ".go": 1}
    assert summary_all["p50_ms"] == pytest.approx(30.0)
    assert summary_all["p95_ms"] == pytest.approx(87.2)

    cal_toks = summary_all["calibrated_tokens_saved"]
    usd = summary_all["simulated_usd_saved"]
    assert usd["claude_sonnet_3usd_per_1m"] == pytest.approx(cal_toks / 1e6 * 3.0, abs=1e-6)
    assert usd["claude_opus_15usd_per_1m"] == pytest.approx(cal_toks / 1e6 * 15.0, abs=1e-6)
    assert usd["gemini_pro_2.5usd_per_1m"] == pytest.approx(cal_toks / 1e6 * 2.5, abs=1e-6)
    assert usd["gpt5_codex_2.5usd_per_1m"] == pytest.approx(cal_toks / 1e6 * 2.5, abs=1e-6)

    summary_a = dogfood.summarize_dogfood(repo_filter=repo_a, calibration_factor=0.5)
    assert summary_a["total_calls"] == 4
    assert summary_a["raw_tokens_saved"] == 5000
    assert summary_a["calibrated_tokens_saved"] == 2500


def test_calibrate_repo_verdicts_and_atomic_config_preservation(tmp_path, monkeypatch):
    home = tmp_path / ".kvhawk_home"
    home.mkdir(parents=True)
    monkeypatch.setenv("KVHAWK_HOME", str(home))
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)

    # Pre-populate persona + existing custom key in config.json
    cfg_path = home / "config.json"
    cfg_path.write_text(json.dumps({"persona": "coding_agents", "custom_flag": True}) + "\n", encoding="utf-8")

    # 1. Tiny 3-file repo -> NO-GO
    tiny = _make_synthetic_repo(tmp_path / "tiny", n_files=3, lines_per_file=8)
    res_tiny = dogfood.calibrate_repo(tiny, mode="lexical", max_queries=2)
    assert res_tiny["verdict"] == "NO-GO"
    assert res_tiny["code_files"] == 3
    assert "skip KVHawk brief" in res_tiny["advice"]

    # 2. Medium 40-file repo (>= 50k est tokens) -> CONDITIONAL
    medium = _make_synthetic_repo(tmp_path / "medium", n_files=40, lines_per_file=180)
    res_med = dogfood.calibrate_repo(medium, mode="lexical", max_queries=2)
    assert res_med["code_files"] == 40
    assert res_med["repo_est_tokens"] >= 50_000
    assert res_med["measured_pct_saved"] >= 20.0
    assert res_med["verdict"] == "CONDITIONAL"

    # 3. Large 105-file repo (>= 50k est tokens, >= 50% saved) -> GO
    large = _make_synthetic_repo(tmp_path / "large", n_files=105, lines_per_file=100)
    res_large = dogfood.calibrate_repo(large, mode="lexical", max_queries=3)
    assert res_large["code_files"] == 105
    assert res_large["repo_est_tokens"] >= 50_000
    assert res_large["measured_pct_saved"] >= 50.0
    assert res_large["verdict"] == "GO"

    # 4. Config preserved existing persona + stored all 3 repo calibrations
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["persona"] == "coding_agents"
    assert saved["custom_flag"] is True
    cals = saved["calibrations"]
    assert cals[str(tiny.resolve())]["verdict"] == "NO-GO"
    assert cals[str(medium.resolve())]["verdict"] == "CONDITIONAL"
    assert cals[str(large.resolve())]["verdict"] == "GO"

    # 5. summarize_dogfood(repo_filter=large) picks up repo's saved calibration_factor
    dogfood.log_dogfood_event("brief", large, "lexical", 12.0, brief_toks=100, full_toks=1100, hits=2, exts=[".py"])
    s_large = dogfood.summarize_dogfood(repo_filter=large)
    assert s_large["calibration_factor"] == pytest.approx(res_large["calibration_factor"])


def test_facade_logging_and_cli_calibrate_and_stats_savings(tmp_path, monkeypatch, capsys):
    home = tmp_path / ".kvhawk_home"
    monkeypatch.setenv("KVHAWK_HOME", str(home))
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)

    repo = _make_synthetic_repo(tmp_path / "cli_repo", n_files=5, lines_per_file=20)
    p = str(repo)

    # Stats before calibration prints tip and exits 0
    rc, out = _main(capsys, "stats", p, "--savings", "--mode", "lexical")
    assert rc == 0
    assert "Run 'kvhawk calibrate'" in out

    # Real facade/CLI calls log to dogfood.jsonl
    with kvhawk.open(repo, mode="lexical") as ws:
        ws.brief("process_record_000")
        ws.remember("process_record_000 computes deterministic score", key="k1")
        ws.recall("process_record_000")
        ws.handoff("wip", from_agent="a", to_agent="b", task="continue")
        ws.pickup(agent_id="b")
        ws.select_tests(changed_files=["mod_000.py"])
        ws.impact(changed_files=["mod_000.py"])

    ledger = dogfood.summarize_dogfood()
    assert ledger["total_calls"] == 7
    assert set(ledger["by_cmd"].keys()) >= {"brief", "remember", "recall", "handoff", "pickup", "test", "impact"}

    # CLI calibrate --json
    rc, out = _main(capsys, "calibrate", p, "--mode", "lexical", "--json")
    assert rc == 0
    cal_data = json.loads(out)
    assert cal_data["ok"] is True
    assert cal_data["verdict"] == "NO-GO"

    # CLI stats --savings text + --json after calibration
    rc, out_txt = _main(capsys, "stats", p, "--savings", "--mode", "lexical")
    assert rc == 0
    assert "dogfood ledger:" in out_txt
    assert "simulated $ saved:" in out_txt
    assert "calibration: NO-GO" in out_txt

    rc, out_json = _main(capsys, "stats", p, "--savings", "--mode", "lexical", "--json")
    assert rc == 0
    st_data = json.loads(out_json)
    assert st_data["dogfood_ledger"]["total_calls"] == 7
    assert st_data["calibration"]["verdict"] == "NO-GO"


# ---------------------------------------------------------------- OpenCode P0 fixes (C1, C2, C3, C8)
def test_opencode_c1_proxy_hydrates_repo_identity(tmp_path):
    from kvhawk.mcp_server import MCPServer, _RemoteKVHawkClient, _hydrate_proxy_repo_identity

    repo = _make_synthetic_repo(tmp_path / "proxy_repo", n_files=2, lines_per_file=5)
    client = _RemoteKVHawkClient("http://127.0.0.1:9999")
    client.stats = lambda: {"ok": True, "repo_path": str(repo)}  # type: ignore[method-assign]
    _hydrate_proxy_repo_identity(client)
    assert client.repo_path == str(repo)
    assert client._persist_dir == repo / ".kvhawk"

    # Also verifies lazy hydration inside MCPServer._get_chief_of_staff()
    client2 = _RemoteKVHawkClient("http://127.0.0.1:9999")
    client2.stats = lambda: {"ok": True, "repo_path": str(repo)}  # type: ignore[method-assign]
    srv = MCPServer(client2, profile="daily")
    cos = srv._get_chief_of_staff()
    assert str(cos.repo_root) == str(repo)


def test_opencode_c2_preflight_fails_closed_when_diff_empty(tmp_path):
    from kvhawk.chief_of_staff import ChiefOfStaffEngine

    with kvhawk.open(tmp_path, mode="lexical") as ws:
        cos = ChiefOfStaffEngine(workspace=ws.engine, repo_root=None, store_dir=tmp_path / ".kvhawk")
        cos.repo_root = None
        pf = cos.preflight()
        assert pf["ok"] is False
        assert pf["verdict"] == "incomplete"
        assert pf["risk_level"] == "unknown"
        assert pf["diff_source"] == "empty"
        assert "could not read git diff" in pf["reason"]


def test_opencode_c3_brief_unmeasured_baseline_returns_none(tmp_path):
    from kvhawk.chief_of_staff import ChiefOfStaffEngine

    repo = _make_synthetic_repo(tmp_path / "c3_repo", n_files=2, lines_per_file=5)
    with kvhawk.open(repo, mode="lexical") as ws:
        # Simulate proxy/unverified citations where disk baseline cannot be read
        cos = ChiefOfStaffEngine(workspace=ws.engine, repo_root=None, store_dir=tmp_path / ".kvhawk")
        cos.repo_root = None
        br = cos.brief(task="process_record_000", max_tokens=200)
        assert br["tokens_full_files"] == 0
        assert br["token_savings_pct"] is None


def test_opencode_c8_server_health_includes_version_and_started_at(tmp_path):
    import threading
    import urllib.request
    from kvhawk.server import create_server
    from kvhawk.workspace import KVHawkWorkspace

    repo = _make_synthetic_repo(tmp_path / "srv_repo", n_files=2, lines_per_file=5)
    ws = KVHawkWorkspace(repo_path=str(repo), mode="lexical", persist=False, watch=False, git_layers=False)
    srv = create_server(ws, host="127.0.0.1", port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert data["ok"] is True
        assert data["version"] == kvhawk.__version__
        assert isinstance(data["started_at"], str) and "T" in data["started_at"]
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()


# ---------------------------------------------------------------- watch + updater + feedback + 1-time star
def test_watch_once_and_silent(tmp_path, monkeypatch, capsys):
    home = tmp_path / ".kvhawk_home"
    monkeypatch.setenv("KVHAWK_HOME", str(home))
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)

    dogfood.log_dogfood_event(
        "brief", tmp_path, "lexical", 142.0, brief_toks=221, full_toks=41400, hits=5, exts=[".dart", ".kt"]
    )
    dogfood.log_dogfood_event(
        "brief", tmp_path, "lexical", 620.0, brief_toks=80, full_toks=0, hits=0, exts=[".py"]
    )

    rc, out = _main(capsys, "watch", "--once")
    assert rc == 0
    assert "brief | 142ms | 221 vs 41.4K tok" in out
    assert "5 hits [dart,kt]" in out
    assert "[SLOW >500ms]" in out
    assert "[ZERO-HIT]" in out

    rc_s, out_s = _main(capsys, "watch", "--once", "--silent")
    assert rc_s == 0 and out_s == ""


def test_updater_mocked_http_cache_offline_and_cli_alias(tmp_path, monkeypatch, capsys):
    from kvhawk import updater

    home = tmp_path / ".kvhawk_home"
    monkeypatch.setenv("KVHAWK_HOME", str(home))

    calls: list[str] = []

    def fake_fetch(url: str, timeout_s: float = 3.0):
        calls.append(url)
        if "pypi.org" in url:
            return {"info": {"version": "9.9.9"}}
        if "api.github.com" in url:
            return {"tag_name": "v9.9.9", "body": "- Added dogfood ledger\n- Added live calibration\n"}
        return None

    monkeypatch.setattr(updater, "_fetch_json", fake_fetch)
    res1 = updater.check_for_updates(now_ts=1000.0)
    assert res1["update_available"] is True
    assert res1["latest_version"] == "9.9.9"
    assert res1["notes_source"] == "github"
    assert "Added dogfood ledger" in res1["release_notes"]
    assert len(calls) == 2

    # Within 24h TTL -> cached, zero extra HTTP calls
    res2 = updater.check_for_updates(now_ts=1000.0 + 3600.0)
    assert res2["cached"] is True
    assert len(calls) == 2

    # Inline notice reads cached state cleanly
    notice = updater.format_inline_update_notice()
    assert notice is not None and "v9.9.9" in notice

    # CLI /update --check --json uses force refresh via mocked _fetch_json
    rc, out = _main(capsys, "/update", "--check", "--json")
    assert rc == 0
    data = json.loads(out)
    assert data["check_only"] is True and data["ran_upgrade"] is False and data["latest_version"] == "9.9.9"

    # Offline fallback uses CHANGELOG.md and never raises
    monkeypatch.setattr(updater, "_fetch_json", lambda url, timeout_s=3.0: None)
    res_off = updater.check_for_updates(force=True, use_cache=False, now_ts=200000.0)
    assert res_off["offline"] is True
    assert res_off["ok"] is True
    assert res_off["notes_source"] in ("changelog", "none")


def test_feedback_sanitized_zero_path_leak_and_star_prompt_once(tmp_path, monkeypatch, capsys):
    home = tmp_path / ".kvhawk_home"
    monkeypatch.setenv("KVHAWK_HOME", str(home))
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)

    secret_repo = tmp_path / "super_secret_project_dir"
    secret_repo.mkdir()
    _make_synthetic_repo(secret_repo, n_files=2, lines_per_file=5)

    # Log enough savings to pass 100k calibrated threshold (e.g. 300k raw * 0.48 = 144k)
    dogfood.log_dogfood_event(
        "brief", secret_repo, "lexical", 22.0, brief_toks=1000, full_toks=301_000, hits=4, exts=[".py"],
        err="Bearer sk-very-secret-key-9999999",
    )

    # 1. feedback --dry-run must NOT leak file paths or secrets
    rc, out = _main(
        capsys,
        "feedback",
        f"crash in {secret_repo}/mod_000.py using sk-very-secret-key-9999999",
        "--bug",
        "--dry-run",
        "--path",
        str(secret_repo),
        "--json",
    )
    assert rc == 0
    fb = json.loads(out)
    serialized = json.dumps(fb)
    assert str(secret_repo) not in serialized
    assert "super_secret_project_dir" not in serialized
    assert "sk-very-secret-key" not in serialized
    assert fb["issue_url"].startswith("https://github.com/barrhawk/kvhawk/issues/new?")
    assert fb["payload"]["total_calls"] == 1
    assert fb["payload"]["recent_events"][0]["has_err"] is True

    # 2. stats --savings shows star prompt ONCE when calibrated >= 100k, then sets star_prompted=True
    rc1, out1 = _main(capsys, "stats", str(secret_repo), "--savings", "--mode", "lexical")
    assert rc1 == 0
    assert "github.com/barrhawk/kvhawk" in out1
    cfg = dogfood.load_kvhawk_config()
    assert cfg.get("star_prompted") is True

    rc2, out2 = _main(capsys, "stats", str(secret_repo), "--savings", "--mode", "lexical")
    assert rc2 == 0
    assert "github.com/barrhawk/kvhawk" not in out2


# ---- v2.7.0 MCP dogfood wiring ------------------------------------------------

def _rows(home: Path) -> list[dict]:
    p = home / "dogfood.jsonl"
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _mcp_call(srv, name: str, args: dict) -> dict:
    return srv.handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": args},
    })


def _mcp_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    for i in range(3):
        (repo / f"mod{i}.py").write_text(
            f"def handler_{i}(x):\n    return x * {i + 2}\n" + "# pad\n" * 60, encoding="utf-8")
    return repo


def test_mcp_tools_call_logs_and_status_does_not(tmp_path, monkeypatch):
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    home = tmp_path / "home"
    monkeypatch.setenv("KVHAWK_HOME", str(home))
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)
    repo = _mcp_repo(tmp_path)
    ws = KVHawkWorkspace(repo_path=str(repo), mode="lexical", persist=False, watch=False, git_layers=False)
    try:
        srv = MCPServer(ws)
        _mcp_call(srv, "kvhawk_status", {})
        assert _rows(home) == []
        _mcp_call(srv, "kvhawk_search", {"query": "handler"})
        _mcp_call(srv, "kvhawk_brief", {"task": "handler multiply"})
        _mcp_call(srv, "kvhawk_read", {"rel_path": "mod0.py"})
        rows = _rows(home)
        assert [r["cmd"] for r in rows] == ["search", "brief", "read"]
        for r in rows:
            assert r["source"] == "mcp"
            assert r["backend"] == "local"
            assert r["session_id"] == srv._session_id
            assert "query" not in r and "handler" not in json.dumps(r)
        assert rows[0]["n_files"] >= 1
        assert any(r["brief_toks"] > 0 and r["full_toks"] > 0 for r in rows)
    finally:
        ws.close()


def test_facade_does_not_double_log(tmp_path, monkeypatch):
    from kvhawk.facade import DailyWorkspace

    home = tmp_path / "home"
    monkeypatch.setenv("KVHAWK_HOME", str(home))
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)
    repo = _mcp_repo(tmp_path)
    dw = DailyWorkspace(str(repo), mode="lexical")
    try:
        assert dw.server._log_dogfood is False
        dw.brief("handler multiply")
        rows = _rows(home)
        assert len([r for r in rows if r["cmd"] == "brief"]) == 1
        assert rows[0].get("source") == "facade"
    finally:
        dw.close()


def test_pytest_guard_no_pollution_without_kvhawk_home(tmp_path, monkeypatch):
    monkeypatch.delenv("KVHAWK_HOME", raising=False)
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "x")
    monkeypatch.setattr(dogfood, "_dogfood_log_path", lambda: tmp_path / "dogfood.jsonl")
    dogfood.log_dogfood_event("search", tmp_path, "lexical", 1.0)
    assert not (tmp_path / "dogfood.jsonl").exists()
    monkeypatch.setenv("KVHAWK_HOME", str(tmp_path))
    dogfood.log_dogfood_event("search", tmp_path, "lexical", 1.0)
    assert (tmp_path / "dogfood.jsonl").exists()


def test_format_and_summarize_legacy_and_mcp_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("KVHAWK_HOME", str(tmp_path))
    legacy = {"ts": "2026-01-01T00:00:00+00:00", "cmd": "brief", "repo": "r", "mode": "lexical",
              "elapsed_ms": 12, "brief_toks": 10, "full_toks": 100, "hits": 2, "exts": [".py"]}
    new = dict(legacy, cmd="search", source="mcp", backend="uds", session_id="ab12", n_files=2)
    (tmp_path / "dogfood.jsonl").write_text(
        json.dumps(legacy) + "\n" + json.dumps(new) + "\n", encoding="utf-8")
    l1, l2 = dogfood.format_dogfood_line(legacy), dogfood.format_dogfood_line(new)
    for line in (l1, l2):
        line.encode("cp1252")
        line.encode("ascii")
    assert not l1.startswith("[uds]") and l2.startswith("[uds] ")
    s = dogfood.summarize_dogfood()
    assert s["total_calls"] == 2
    assert s["by_source"] == {"mcp": 1} and s["by_backend"] == {"uds": 1}
