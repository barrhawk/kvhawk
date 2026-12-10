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
    client.stats = lambda: {  # type: ignore[method-assign]
        "ok": True,
        "repo_path": str(repo),
        "version": "2.7.0",
        "commit_sha": "deadbeef12345678",
        "started_at": "2026-01-01T00:00:00+00:00",
    }
    _hydrate_proxy_repo_identity(client)
    assert client.repo_path == str(repo)
    assert client._persist_dir == repo / ".kvhawk"
    assert client.server_version == "2.7.0"
    assert client.server_commit_sha == "deadbeef12345678"
    assert client.server_started_at == "2026-01-01T00:00:00+00:00"

    # Also verifies lazy hydration inside MCPServer._get_chief_of_staff()
    client2 = _RemoteKVHawkClient("http://127.0.0.1:9999")
    client2.stats = lambda: {  # type: ignore[method-assign]
        "ok": True,
        "repo_path": str(repo),
        "version": "2.7.0",
        "commit_sha": "cafebabe87654321",
        "started_at": "2026-01-02T00:00:00+00:00",
    }
    srv = MCPServer(client2, profile="daily")
    cos = srv._get_chief_of_staff()
    assert str(cos.repo_root) == str(repo)
    assert client2.server_version == "2.7.0"
    assert client2.server_commit_sha == "cafebabe87654321"
    assert client2.server_started_at == "2026-01-02T00:00:00+00:00"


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


def test_opencode_c8_server_health_includes_version_and_started_at(tmp_path, monkeypatch):
    import subprocess
    import threading
    import urllib.request
    from kvhawk.mcp_server import _RemoteKVHawkClient, _hydrate_proxy_repo_identity
    from kvhawk.server import create_server
    from kvhawk.workspace import KVHawkWorkspace

    repo = _make_synthetic_repo(tmp_path / "srv_repo", n_files=2, lines_per_file=5)
    ws = KVHawkWorkspace(repo_path=str(repo), mode="lexical", persist=False, watch=False, git_layers=False)
    monkeypatch.delenv("KVHAWK_COMMIT_SHA", raising=False)
    srv = create_server(ws, host="127.0.0.1", port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]

        # Prove /health, /healthz, /v1/health never spawn git per request
        def _forbid_git_spawn(*args, **kwargs):
            raise AssertionError(f"Unexpected subprocess spawned during /health: {args}")

        monkeypatch.setattr(subprocess, "run", _forbid_git_spawn)
        for route in ("/health", "/healthz", "/v1/health"):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{route}", timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            assert data["ok"] is True
            assert data["version"] == kvhawk.__version__
            assert isinstance(data["commit_sha"], str) and len(data["commit_sha"]) >= 7
            assert isinstance(data["started_at"], str) and "T" in data["started_at"]

        client = _RemoteKVHawkClient(f"http://127.0.0.1:{port}")
        try:
            _hydrate_proxy_repo_identity(client)
            assert client.server_version == kvhawk.__version__
            assert client.server_commit_sha == data["commit_sha"]
            assert client.server_started_at == data["started_at"]
        finally:
            client.close()
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()

    # Also verify KVHAWK_COMMIT_SHA env override at server startup
    monkeypatch.setenv("KVHAWK_COMMIT_SHA", "envoverride998877")
    ws2 = KVHawkWorkspace(repo_path=str(repo), mode="lexical", persist=False, watch=False, git_layers=False)
    srv2 = create_server(ws2, host="127.0.0.1", port=0)
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t2.start()
    try:
        port2 = srv2.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port2}/health", timeout=5) as resp2:
            data2 = json.loads(resp2.read().decode("utf-8"))
        assert data2["commit_sha"] == "envoverride998877"
    finally:
        srv2.shutdown()
        srv2.server_close()
        ws2.close()


def test_remote_proxy_reports_positive_savings_without_local_checkout(tmp_path):
    import threading
    from kvhawk.mcp_server import MCPServer, _RemoteKVHawkClient
    from kvhawk.server import create_server
    from kvhawk.workspace import KVHawkWorkspace

    # Index synthetic files in-memory with repo_path=None so zero local checkout exists
    ws = KVHawkWorkspace(repo_path=None, mode="lexical", persist=False, watch=False, git_layers=False)
    ws.index_files(
        {
            "engine/router.py": "\n".join(
                [f"def route_slot_{i:03d}(k: int) -> int:\n    return (k * {i + 5}) ^ {i}\n" for i in range(110)]
            )
        },
        repo_label="<diskless>",
    )
    srv = create_server(ws, host="127.0.0.1", port=0, api_token="proxy-tok")
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        client = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token="proxy-tok")
        mcp = MCPServer(client, profile="daily", store_dir=tmp_path / "cos_store", log_dogfood=False)
        try:
            r_br = mcp.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "kvhawk_brief", "arguments": {"task": "route_slot_007", "max_tokens": 250}},
                }
            )
            br_obj = json.loads(r_br["result"]["content"][0]["text"])
            assert br_obj["tokens_full_files"] > br_obj["tokens_brief"]
            assert br_obj["token_savings_pct"] is not None and br_obj["token_savings_pct"] > 0.0
            assert br_obj["_kvhawk_savings"]["saved_tokens_est"] > 0
            assert br_obj["_kvhawk_savings"]["baseline_tokens_est"] > br_obj["_kvhawk_savings"]["returned_tokens_est"]
        finally:
            client.close()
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


def test_stats_savings_outside_repo_in_home_does_not_open_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running `kvhawk stats --savings` in $HOME (even with ~/.git dotfiles) must NOT index $HOME."""
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    (fake_home / ".git").mkdir()  # dotfiles repo trap
    (fake_home / "decoy.py").write_text("x = 1\n", encoding="utf-8")
    kvhawk_home = fake_home / ".kvhawk"
    kvhawk_home.mkdir()

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("KVHAWK_HOME", str(kvhawk_home))
    monkeypatch.chdir(fake_home)

    dogfood.log_dogfood_event(
        "read", fake_home / "some_repo", "mcp", 7.5,
        brief_toks=1000, full_toks=21000, hits=1, exts=[".py"],
        source="mcp", backend="remote_http", session_id="s1",
    )

    def _forbid_workspace(*args, **kwargs):
        raise AssertionError("KVHawkWorkspace / open_workspace must NOT be called outside a repo")

    monkeypatch.setattr("kvhawk.facade.open_workspace", _forbid_workspace)

    assert dogfood.is_indexable_repo_dir(fake_home, explicit=False) is False
    assert dogfood.is_indexable_repo_dir(fake_home, explicit=True) is False
    assert dogfood.is_indexable_repo_dir(kvhawk_home, explicit=True) is False

    rc_json, out_json = _main(capsys, "stats", "--savings", "--json")
    assert rc_json == 0
    payload = json.loads(out_json)
    assert payload["in_repo"] is False
    assert payload["scope"] == "global_ledger"
    assert payload["dogfood_ledger"]["total_calls"] == 1
    assert payload["dogfood_ledger"]["raw_tokens_saved"] == 20000
    assert not (kvhawk_home / "manifest.json").exists()

    rc_txt, out_txt = _main(capsys, "stats", "--savings")
    assert rc_txt == 0
    out_txt.encode("cp1252")
    assert "global ledger" in out_txt
    assert "20,000" in out_txt


def test_mcp_read_many_logs_single_aggregated_dogfood_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    home = tmp_path / "home_rm"
    monkeypatch.setenv("KVHAWK_HOME", str(home))
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)
    repo = _mcp_repo(tmp_path)
    ws = KVHawkWorkspace(repo_path=str(repo), mode="lexical", persist=False, watch=False, git_layers=False)
    try:
        srv = MCPServer(ws, profile="daily")
        resp = _mcp_call(
            srv,
            "kvhawk_read_many",
            {
                "spans": [
                    {"rel_path": "mod0.py", "line_start": 1, "line_end": 5},
                    {"rel_path": "mod0.py", "line_start": 10, "line_end": 16},
                    {"rel_path": "mod1.py", "line_start": 1, "line_end": 6},
                    {"rel_path": "mod1.py", "line_start": 12, "line_end": 18},
                ]
            },
        )
        assert resp["result"]["isError"] is False
        rows = _rows(home)
        assert len(rows) == 1
        row = rows[0]
        assert row["cmd"] == "read_many"
        assert row["hits"] == 4
        assert row["n_files"] == 2
        assert row["exts"] == [".py"]
        assert row["brief_toks"] > 0 and row["full_toks"] > row["brief_toks"]
        assert "mod0.py" not in json.dumps(row) and "handler_0" not in json.dumps(row)
        dogfood.format_dogfood_line(row).encode("cp1252")
    finally:
        ws.close()


def test_stats_savings_cold_repo_instant_no_index_and_probe_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Inside a cold git repo without .kvhawk/manifest.json, `kvhawk stats --savings` skips cold indexing (<200ms)."""
    import time

    home = tmp_path / ".kvhawk_home"
    monkeypatch.setenv("KVHAWK_HOME", str(home))
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)

    cold_repo = _make_synthetic_repo(tmp_path / "cold_git_repo", n_files=8, lines_per_file=35)
    (cold_repo / ".git").mkdir()
    assert dogfood.is_indexable_repo_dir(cold_repo, explicit=False) is True
    assert not (cold_repo / ".kvhawk").exists()

    # Seed dogfood.jsonl + saved repo calibration directly
    dogfood.log_dogfood_event(
        "search",
        cold_repo,
        "mcp",
        11.2,
        brief_toks=400,
        full_toks=10_400,
        hits=5,
        exts=[".py"],
        source="mcp",
        backend="remote_http",
    )
    dogfood.save_repo_calibration(
        str(cold_repo.resolve()),
        {
            "verdict": "GO",
            "advice": "Strong fit - KVHawk materially cuts context burn on this codebase.",
            "code_files": 8,
            "measured_pct_saved": 84.5,
            "calibration_factor": 0.62,
        },
    )

    # 1. Cold repo without --probe MUST NOT call open_workspace (even with default --mode hybrid_cpu)
    def _forbid_open(*args, **kwargs):
        raise AssertionError("open_workspace must NOT be called for cold-repo `kvhawk stats --savings` without --probe")

    monkeypatch.setattr("kvhawk.facade.open_workspace", _forbid_open)
    monkeypatch.chdir(cold_repo)

    t0 = time.perf_counter()
    rc_j, out_j = _main(capsys, "stats", "--savings", "--json")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert rc_j == 0
    assert elapsed_ms < 200.0, f"Cold stats --savings took {elapsed_ms:.1f}ms (expected <200ms)"
    assert not (cold_repo / ".kvhawk").exists()

    data = json.loads(out_j)
    assert data["in_repo"] is True
    assert data["warm_cache"] is False
    assert data["probed"] is False
    assert data["savings_probe"] is None
    assert data["dogfood_ledger"]["total_calls"] == 1
    assert data["dogfood_ledger"]["raw_tokens_saved"] == 10_000
    assert data["calibration"]["verdict"] == "GO"
    assert data["n_files"] == 8

    rc_t, out_t = _main(capsys, "stats", "--savings")
    assert rc_t == 0
    out_t.encode("cp1252")
    out_t.encode("ascii")
    assert "--probe" in out_t
    assert "10,000" in out_t
    assert "calibration: GO" in out_t

    # 2. Passing --probe explicitly forces opening the workspace and running the live brief probe
    monkeypatch.undo()
    monkeypatch.setenv("KVHAWK_HOME", str(home))
    monkeypatch.delenv("KVHAWK_NO_LOG", raising=False)

    rc_p, out_p = _main(capsys, "stats", str(cold_repo), "--savings", "--probe", "--mode", "lexical", "--json")
    assert rc_p == 0
    pdata = json.loads(out_p)
    assert pdata["probed"] is True
    assert isinstance(pdata["savings_probe"], dict)
    assert pdata["savings_probe"]["tokens_brief"] > 0
    assert pdata["n_files"] == 8

    # 3. Warm repo with .kvhawk/manifest.json runs live probe automatically without --probe
    warm_repo = _make_synthetic_repo(tmp_path / "warm_manifest_repo", n_files=4, lines_per_file=25)
    (warm_repo / ".kvhawk").mkdir()
    (warm_repo / ".kvhawk" / "manifest.json").write_text(json.dumps({"mode": "lexical"}), encoding="utf-8")
    rc_w, out_w = _main(capsys, "stats", str(warm_repo), "--savings", "--json")
    assert rc_w == 0
    wdata = json.loads(out_w)
    assert wdata["warm_cache"] is True
    assert wdata["probed"] is True
    assert isinstance(wdata["savings_probe"], dict) and wdata["savings_probe"]["tokens_brief"] > 0


