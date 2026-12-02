"""CPU tests for Phase-1 Daemon hardening, UDS local IPC, JsonSelectorGrammar cache, and IgnoreFirewall."""
from __future__ import annotations

import gc
import http.client
import io
import json
import os
import signal
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
import pytest

from kvhawk import json_grammar as jg_mod
from kvhawk.firewall import (
    DEFAULT_SKIP_GENERATED_GLOBS,
    DEFAULT_SKIP_LOCKFILES,
    HARD_SECRET_FILE_GLOBS,
    IgnoreFirewall,
)
from kvhawk.json_grammar import JsonSelectorGrammar
from kvhawk.local_daemon import (
    DEFAULT_SOCKET_PATH,
    UnixDaemonHTTPError,
    UnixSocketKVHawkClient,
    create_unix_server,
    ensure_local_daemon,
)
from kvhawk.server import create_server
from kvhawk.workspace import KVHawkWorkspace


def _seed_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "engine.py").write_text(
        "def compute_route_score(weight: int) -> int:\n"
        "    return weight * 17 + 3\n",
        encoding="utf-8",
    )
    (root / "src" / "caller.py").write_text(
        "from engine import compute_route_score\n"
        "def run_pipeline(v: int) -> int:\n"
        "    return compute_route_score(v)\n",
        encoding="utf-8",
    )


def _http_req(
    port: int,
    method: str,
    path: str,
    *,
    token: str | None = None,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, str, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        hdrs = dict(headers or {})
        if token is not None:
            hdrs["Authorization"] = f"Bearer {token}"
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, (resp.getheader("Content-Type") or ""), raw
    finally:
        conn.close()


def _http_chunked_post(
    port: int,
    path: str,
    chunks: list[bytes],
    *,
    token: str | None = None,
) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.putrequest("POST", path)
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Transfer-Encoding", "chunked")
        if token is not None:
            conn.putheader("Authorization", f"Bearer {token}")
        conn.endheaders()
        for ch in chunks:
            conn.send(f"{len(ch):x}\r\n".encode("ascii") + ch + b"\r\n")
        conn.send(b"0\r\n\r\n")
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def test_http_413_content_length_and_chunked(tmp_path: Path):
    repo = tmp_path / "repo_413"
    _seed_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    srv = create_server(ws, host="127.0.0.1", port=0, api_token="admin-tok", max_body_bytes=128)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1) Normal Content-Length body succeeds
        small = json.dumps({"query": "compute_route_score", "top_k": 2}).encode("utf-8")
        assert len(small) < 128
        st, _, raw = _http_req(port, "POST", "/v1/locate", token="admin-tok", body=small)
        assert st == 200
        assert json.loads(raw.decode("utf-8"))["hits"]

        # 2) Oversized Content-Length rejected with 413 Payload Too Large
        big = json.dumps({"query": "x" * 512}).encode("utf-8")
        st_cl, _, raw_cl = _http_req(port, "POST", "/v1/locate", token="admin-tok", body=big)
        assert st_cl == 413
        assert "max_body_bytes" in json.loads(raw_cl.decode("utf-8"))["error"]

        # 3) Normal chunked body succeeds
        st_ok_ch, raw_ok_ch = _http_chunked_post(
            port, "/v1/locate", [small[:10], small[10:]], token="admin-tok"
        )
        assert st_ok_ch == 200
        assert json.loads(raw_ok_ch.decode("utf-8"))["hits"]

        # 4) Streaming chunked body exceeding limit rejected with 413 Payload Too Large
        st_ch, raw_ch = _http_chunked_post(
            port,
            "/v1/locate",
            [b'{"query":"' + b"a" * 70, b"b" * 70 + b'"}'],
            token="admin-tok",
        )
        assert st_ch == 413
        assert "max_body_bytes" in json.loads(raw_ch.decode("utf-8"))["error"]
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()


def test_http_dual_tier_rbac_metrics_json_logs_and_tls_validation(tmp_path: Path):
    repo = tmp_path / "repo_rbac"
    _seed_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")

    # Partial TLS config must fail fast with ValueError
    try:
        create_server(ws, host="127.0.0.1", port=0, tls_cert="/tmp/nonexistent.pem")
        raise AssertionError("Expected ValueError when only tls_cert is supplied")
    except ValueError:
        pass

    err_buf = io.StringIO()
    srv = create_server(
        ws,
        host="127.0.0.1",
        port=0,
        api_token="admin-secret-99",
        read_token="reader-secret-11",
        request_timeout_s=10.0,
        json_logs=True,
    )
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with redirect_stderr(err_buf):
            # Missing / invalid tokens -> 401
            st, _, _ = _http_req(port, "GET", "/health")
            assert st == 401
            st, _, _ = _http_req(port, "GET", "/health", token="wrong-token")
            assert st == 401

            # read_token allowed on read GET & POST routes
            for r_path in ("/health", "/metrics", "/metrics?format=json", "/v1/layers"):
                st, _, _ = _http_req(port, "GET", r_path, token="reader-secret-11")
                assert st == 200, f"read_token should allow GET {r_path}, got {st}"

            read_posts = [
                ("/v1/search", {"query": "compute_route_score", "top_k": 3}),
                ("/v1/locate", {"query": "compute_route_score", "top_k": 3}),
                ("/v1/brief", {"query": "compute_route_score", "page_blocks": 2}),
                ("/v1/symbol", {"name": "compute_route_score"}),
                ("/v1/graph", {"symbol": "run_pipeline"}),
                ("/v1/impact", {"changed_files": ["src/engine.py"]}),
                ("/v1/verify", {"symbols": ["compute_route_score"], "files": ["src/engine.py"]}),
            ]
            for r_path, body_obj in read_posts:
                st, _, _ = _http_req(
                    port,
                    "POST",
                    r_path,
                    token="reader-secret-11",
                    body=json.dumps(body_obj).encode("utf-8"),
                )
                assert st == 200, f"read_token should allow POST {r_path}, got {st}"

            # read_token MUST receive 403 Forbidden on all 8 write routes
            write_routes = [
                ("/v1/index", {"files": [{"rel_path": "x.py", "text": "x=1"}]}),
                ("/v1/patch", {"path": "src/engine.py", "content": "def compute_route_score(w): return w\n"}),
                ("/v1/mount", {"name": "m1", "path": str(repo)}),
                ("/v1/mount_image", {"name": "img1", "image": "none:1"}),
                ("/v1/unmount", {"name": "m1"}),
                ("/v1/layers/commit", {"name": "l1", "files": [{"rel_path": "a.py", "text": "a=1"}]}),
                ("/v1/layers/load", {"layer_dir": str(tmp_path)}),
                ("/v1/layers/pop", {}),
            ]
            for w_path, body_obj in write_routes:
                st, _, raw = _http_req(
                    port,
                    "POST",
                    w_path,
                    token="reader-secret-11",
                    body=json.dumps(body_obj).encode("utf-8"),
                )
                assert st == 403, f"Expected 403 for read_token on {w_path}, got {st}"
                assert "Forbidden" in json.loads(raw.decode("utf-8"))["error"]

            # api_token allowed on write routes (patch creates tombstones -> reflected in /metrics!)
            st_p, _, raw_p = _http_req(
                port,
                "POST",
                "/v1/patch",
                token="admin-secret-99",
                body=json.dumps(
                    {"path": "src/engine.py", "content": "def compute_route_score(w: int) -> int:\n    return w * 99\n"}
                ).encode("utf-8"),
            )
            assert st_p == 200
            assert json.loads(raw_p.decode("utf-8"))["tombstoned_bids"]

            # GET /metrics Prometheus text exposition
            st_m, ct_m, raw_m = _http_req(port, "GET", "/metrics", token="reader-secret-11")
            assert st_m == 200
            assert "text/plain" in ct_m
            prom = raw_m.decode("utf-8")
            for metric_name in (
                "kvhawk_requests_total",
                "kvhawk_requests_4xx_total",
                "kvhawk_requests_5xx_total",
                "kvhawk_request_duration_ms_sum",
                "kvhawk_request_duration_ms_count",
                "kvhawk_active_blocks",
                "kvhawk_tombstoned_blocks",
            ):
                assert f"# TYPE {metric_name}" in prom
                assert f"{metric_name} " in prom

            # GET /metrics?format=json structured summary
            st_mj, ct_mj, raw_mj = _http_req(port, "GET", "/metrics?format=json", token="reader-secret-11")
            assert st_mj == 200
            assert "application/json" in ct_mj
            mj = json.loads(raw_mj.decode("utf-8"))
            assert mj["requests_total"] >= 20
            assert mj["errors_4xx"] >= 10
            assert mj["errors_5xx"] == 0
            assert mj["latency_ms"]["count"] >= 20
            assert mj["latency_ms"]["max"] >= 0.0
            assert mj["active_blocks"] >= 2
            assert mj["tombstoned_blocks"] >= 1

        # Verify structured JSON log records emitted to stderr
        log_lines = [ln for ln in err_buf.getvalue().splitlines() if ln.strip()]
        assert log_lines
        parsed_logs = [json.loads(ln) for ln in log_lines]
        assert any(rec.get("event") == "access" and rec.get("status") == 403 for rec in parsed_logs)
        assert any(rec.get("event") == "access" and rec.get("path") == "/metrics" for rec in parsed_logs)
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()


@pytest.mark.skipif(
    not hasattr(socketserver, "ThreadingUnixStreamServer"),
    reason="AF_UNIX ThreadingUnixStreamServer unavailable on Windows",
)
def test_unix_socket_server_client_rbac_and_ensure_local_daemon():
    assert DEFAULT_SOCKET_PATH.name == "kvhawkd.sock"
    # Use short path under /tmp to stay well within AF_UNIX 104-byte sun_path limit.
    with tempfile.TemporaryDirectory(prefix="kvhawk_uds_") as td:
        tdir = Path(td)
        repo = tdir / "repo"
        _seed_repo(repo)
        sock_path = tdir / "d.sock"

        # Create a stale regular file at socket_path to verify clean stale-socket unlinking
        sock_path.write_text("stale", encoding="utf-8")

        ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
        srv = create_unix_server(
            ws,
            socket_path=sock_path,
            api_token="uds-admin",
            read_token="uds-read",
            max_body_bytes=64 * 1024,
        )
        # Socket permissions must be strictly 0600
        mode_bits = stat.S_IMODE(os.stat(sock_path).st_mode)
        assert mode_bits == 0o600, f"Expected 0600 socket perms, got {oct(mode_bits)}"

        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            admin_cli = UnixSocketKVHawkClient(socket_path=sock_path, token="uds-admin", timeout_s=5.0)
            read_cli = UnixSocketKVHawkClient(socket_path=sock_path, token="uds-read", timeout_s=5.0)

            h = admin_cli.health()
            assert h["ok"] is True and h["active_blocks"] >= 2

            res = read_cli.request("POST", "/v1/search", {"query": "compute_route_score", "top_k": 3})
            assert res["hits"] and any("engine.py" in hit["rel_path"] for hit in res["hits"])

            # read_token rejected on write over UDS
            try:
                read_cli.request("POST", "/v1/patch", {"path": "src/engine.py", "content": "x = 1\n"})
                raise AssertionError("Expected 403 over UDS for read_token")
            except UnixDaemonHTTPError as exc:
                assert exc.status == 403

            # admin_token succeeds on write over UDS
            p = admin_cli.request(
                "POST",
                "/v1/patch",
                {"path": "src/engine.py", "content": "def compute_route_score(w): return w + 777\n"},
            )
            assert p["new_bids"]

            prom = admin_cli.metrics()
            assert isinstance(prom, str) and "kvhawk_requests_total" in prom
            mjson = admin_cli.metrics(fmt="json")
            assert isinstance(mjson, dict) and mjson["requests_total"] >= 4
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()
        assert not sock_path.exists()

        # End-to-end ensure_local_daemon() spawn, idempotent reuse, and graceful SIGTERM shutdown
        spawn_sock = tdir / "spawn.sock"
        pid: int | None = None
        try:
            res1 = ensure_local_daemon(
                spawn_sock,
                repo_path=repo,
                mode="lexical",
                persist=False,
                prewarm=True,
                api_token="spawn-tok",
                startup_timeout_s=15.0,
                daemon_cmd=[sys.executable, "-m", "kvhawk.server"],
            )
            assert res1["started"] is True and res1["already_running"] is False
            assert res1["health"]["ok"] is True
            pid = int(res1["pid"])

            # Second call detects live healthy daemon without respawning
            res2 = ensure_local_daemon(
                spawn_sock,
                repo_path=repo,
                mode="lexical",
                persist=False,
                api_token="spawn-tok",
                startup_timeout_s=5.0,
            )
            assert res2["started"] is False and res2["already_running"] is True

            cli = UnixSocketKVHawkClient(spawn_sock, token="spawn-tok", timeout_s=5.0)
            s_out = cli.request("POST", "/v1/locate", {"query": "compute_route_score", "top_k": 2})
            assert s_out["hits"]
        finally:
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.05)


def test_json_grammar_process_wide_vocab_cache_and_eviction():
    jg_mod.clear_vocab_cache()

    class _CountingTok:
        eos_token_id = 0
        pad_token_id = 1
        bos_token_id = 2

        def __init__(self):
            self.chars = ["<eos>", "<pad>", "<bos>"] + list("0123456789,]}\"abc \n")
            self.get_vocab_calls = 0

        def get_vocab(self):
            self.get_vocab_calls += 1
            return {c: i for i, c in enumerate(self.chars)}

        def decode(self, ids, skip_special_tokens=True):
            return "".join(
                self.chars[i]
                for i in ids
                if 0 <= i < len(self.chars) and (not skip_special_tokens or i not in (0, 1, 2))
            )

    tok = _CountingTok()
    v_sz = len(tok.chars)

    # Concurrent + sequential construction across many JsonSelectorGrammar instances must scan vocab ONLY once
    errors: list[Exception] = []

    def _worker():
        try:
            for _ in range(5):
                g = JsonSelectorGrammar(tok, n_candidates=10, max_selected=3)
                logits = np.zeros((v_sz,), dtype=np.float32)
                masked = g.mask_logits([], logits)
                assert masked.shape == (v_sz,)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert tok.get_vocab_calls == 1, f"Expected get_vocab() called once, got {tok.get_vocab_calls}"

    # Verify weakref.finalize cleans up cache entry when tokenizer is garbage-collected
    tok_key = (id(tok), v_sz)
    assert tok_key in jg_mod._VOCAB_PIECES_CACHE
    del tok
    gc.collect()
    assert tok_key not in jg_mod._VOCAB_PIECES_CACHE

    # Non-weakrefable tokenizer (__slots__ without __weakref__) uses bounded 16-entry fallback eviction
    class _SlottedTok:
        __slots__ = ("chars", "get_vocab_calls")
        eos_token_id = 0
        pad_token_id = 1
        bos_token_id = 2

        def __init__(self):
            self.chars = ["<eos>", "<pad>", "<bos>"] + list("0123456789,]}")
            self.get_vocab_calls = 0

        def get_vocab(self):
            self.get_vocab_calls += 1
            return {c: i for i, c in enumerate(self.chars)}

        def decode(self, ids, skip_special_tokens=True):
            return "".join(self.chars[i] for i in ids if not skip_special_tokens or i not in (0, 1, 2))

    # Keep all 24 instances alive so ids are distinct
    slotted_toks = [_SlottedTok() for _ in range(24)]
    for st_tok in slotted_toks:
        g1 = JsonSelectorGrammar(st_tok, n_candidates=5, max_selected=2)
        g2 = JsonSelectorGrammar(st_tok, n_candidates=5, max_selected=2)
        assert g1.allowed_token_ids([], len(st_tok.chars))
        assert g2.allowed_token_ids([], len(st_tok.chars))
        assert st_tok.get_vocab_calls == 1
    assert len(jg_mod._VOCAB_FALLBACK_KEYS) <= 16
    jg_mod.clear_vocab_cache()


def test_firewall_default_lockfiles_generated_globs_negation_and_secret_immutability(tmp_path: Path):
    expected_lockfiles = {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "Cargo.lock",
        "poetry.lock",
        "uv.lock",
        "composer.lock",
        "Gemfile.lock",
    }
    assert expected_lockfiles <= set(DEFAULT_SKIP_LOCKFILES)
    assert set(("*.min.js", "*.min.css", "*.map", "*.bundle.js", "*.po", "*.pot", "*.mo")) <= set(DEFAULT_SKIP_GENERATED_GLOBS)
    assert ".env" in HARD_SECRET_FILE_GLOBS

    repo = tmp_path / "fw_gen_repo"
    (repo / "web" / "static").mkdir(parents=True)
    (repo / "src").mkdir(parents=True)

    # 1) Default skip_generated=True skips all lockfiles & minified/source-map/bundle files (root + nested)
    fw_default = IgnoreFirewall(repo_root=repo)
    assert fw_default.skip_generated is True
    for lf in expected_lockfiles:
        assert fw_default.should_skip(lf) == (True, "ignored"), f"Expected default skip for {lf}"
        assert fw_default.should_skip(f"web/{lf}") == (True, "ignored"), f"Expected default skip for web/{lf}"
    for gen_p in (
        "app.min.js",
        "web/static/vendor.min.js",
        "web/static/theme.min.css",
        "web/static/app.js.map",
        "web/static/client.bundle.js",
        "postgres/src/backend/po/ja.po",
        "locale/messages.pot",
        "locale/ja.mo",
    ):
        assert fw_default.should_skip(gen_p) == (True, "ignored"), f"Expected default skip for {gen_p}"
    assert fw_default.should_skip("src/app.py") == (False, "ok")
    assert fw_default.should_skip("web/static/app.js") == (False, "ok")
    for ide_p in (
        ".gemini/antigravity/mcp_config.json",
        ".cursor/mcp.json",
        ".claude/settings.json",
        ".vscode/settings.json",
        ".idea/workspace.xml",
    ):
        assert fw_default.should_skip(ide_p, is_dir=False) == (True, "ignored") or fw_default.should_skip(
            ide_p.split("/")[0], is_dir=True
        ) == (True, "ignored")

    # skip_generated=False disables default lockfile/generated filtering
    fw_no_gen = IgnoreFirewall(repo_root=repo, skip_generated=False)
    assert fw_no_gen.should_skip("package-lock.json") == (False, "ok")
    assert fw_no_gen.should_skip("web/static/vendor.min.js") == (False, "ok")
    assert fw_no_gen.should_skip(".env") == (True, "secret_filename")

    # 2) '!' negation in .kvhawkignore overrides default lockfile/generated skips,
    #    but CANNOT override HARD_SECRET_FILE_GLOBS
    (repo / ".kvhawkignore").write_text(
        "!package-lock.json\n"
        "!*.min.js\n"
        "!.env\n"
        "!*.pem\n"
        "!id_rsa\n",
        encoding="utf-8",
    )
    fw_neg = IgnoreFirewall(repo_root=repo)
    assert fw_neg.should_skip("package-lock.json") == (False, "ok")
    assert fw_neg.should_skip("web/package-lock.json") == (False, "ok")
    assert fw_neg.should_skip("web/static/vendor.min.js") == (False, "ok")
    # Non-negated lockfiles & generated files stay skipped
    assert fw_neg.should_skip("Cargo.lock") == (True, "ignored")
    assert fw_neg.should_skip("web/static/theme.min.css") == (True, "ignored")
    assert fw_neg.should_skip("web/static/app.js.map") == (True, "ignored")
    assert fw_neg.should_skip("web/static/client.bundle.js") == (True, "ignored")
    # Secret filenames remain strictly un-negatable
    assert fw_neg.should_skip(".env") == (True, "secret_filename")
    assert fw_neg.should_skip("certs/server.pem") == (True, "secret_filename")
    assert fw_neg.should_skip("id_rsa") == (True, "secret_filename")

    # 3) End-to-end KVHawkWorkspace indexing honors default skip + '!' override + un-negatable secrets
    (repo / "src" / "main.py").write_text("MAIN_CODE_SENTINEL = 101\n", encoding="utf-8")
    (repo / "package-lock.json").write_text('{"name": "NEGATED_LOCK_SENTINEL_202"}\n', encoding="utf-8")
    (repo / "Cargo.lock").write_text('name = "SKIPPED_CARGO_SENTINEL_303"\n', encoding="utf-8")
    (repo / "web" / "static" / "vendor.min.js").write_text("var NEGATED_MINJS_404=1;\n", encoding="utf-8")
    (repo / "web" / "static" / "app.bundle.js").write_text("var SKIPPED_BUNDLE_505=1;\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET_ENV_SENTINEL_606=nope\n", encoding="utf-8")

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", secret_firewall=True)
    try:
        indexed_paths = {bm.rel_path for bid, bm in ws.blocks.items() if bid not in ws.tombstones}
        assert "src/main.py" in indexed_paths
        assert "package-lock.json" in indexed_paths
        assert "web/static/vendor.min.js" in indexed_paths
        assert "Cargo.lock" not in indexed_paths
        assert "web/static/app.bundle.js" not in indexed_paths
        assert ".env" not in indexed_paths
    finally:
        ws.close()


def test_zero_gpu_imports_on_daemon_and_security_paths():
    for mod in ("torch", "transformers", "triton"):
        assert mod not in sys.modules, f"Forbidden module imported in-process: {mod}"

    script = (
        "import sys\n"
        "from kvhawk.server import create_server, _build_handler_class, DaemonMetrics\n"
        "from kvhawk.local_daemon import create_unix_server, UnixSocketKVHawkClient, ensure_local_daemon\n"
        "from kvhawk.json_grammar import JsonSelectorGrammar\n"
        "from kvhawk.firewall import IgnoreFirewall, DEFAULT_SKIP_LOCKFILES, DEFAULT_SKIP_GENERATED_GLOBS\n"
        "for m in ('torch', 'transformers', 'triton'):\n"
        "    assert m not in sys.modules, f'Forbidden import: {m}'\n"
        "print('DAEMON_ZERO_TORCH_OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "DAEMON_ZERO_TORCH_OK" in proc.stdout
