#!/usr/bin/env python3
"""CPU verification tests (`TRITON_INTERPRET=1`) for `KVHawkWorkspace`, `kvhawkd`, and `kvhawk-mcp`."""
from __future__ import annotations

import http.client
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from kvhawk.mcp_server import MCPServer, _RemoteKVHawkClient
from kvhawk.server import create_server
from kvhawk.workspace import KVHawkWorkspace


def _seed_sample_repo(root: Path):
    shutil.rmtree(root, ignore_errors=True)
    (root / "drivers").mkdir(parents=True, exist_ok=True)
    (root / "drivers" / "net_ring.h").write_text(
        "/* Net ring registers */\n"
        "#define HAWK_RING_MAGIC_CTRL 0x10203040\n"
        "struct net_ring_desc {\n"
        "    unsigned int dma_addr_lo;\n"
        "    unsigned int dma_addr_hi;\n"
        "};\n"
    )
    (root / "kernel").mkdir(parents=True, exist_ok=True)
    (root / "kernel" / "sched_core.c").write_text(
        "/* Task wakeup fastpath */\n"
        "int try_wakeup_fastpath(int pid)\n"
        "{\n"
        "    return pid > 0 ? 1 : 0;\n"
        "}\n"
    )


def test_lexical_workspace_index_locate_patch_mount():
    repo = Path("/tmp/test_kvhawk_lex_repo")
    cart = Path("/tmp/test_kvhawk_lex_cart")
    _seed_sample_repo(repo)
    shutil.rmtree(cart, ignore_errors=True)
    cart.mkdir(parents=True, exist_ok=True)
    (cart / "sec_vault.h").write_text("#define VAULT_UNIQUE_SENTINEL_ZX9 0x55aa66bb\n")

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    try:
        st = ws.stats()
        assert st["mode"] == "lexical" and st["active_blocks"] >= 2

        loc1 = ws.locate("HAWK_RING_MAGIC_CTRL", top_k=2)
        assert loc1["hits"] and loc1["hits"][0]["rel_path"] == "drivers/net_ring.h"
        assert "0x10203040" in loc1["hits"][0]["text"]
        old_bid = loc1["hits"][0]["block_id"]

        # Modify file in-place and live-patch
        (repo / "drivers" / "net_ring.h").write_text(
            "/* Net ring registers patched */\n"
            "#define HAWK_RING_MAGIC_CTRL 0x9f4a7c21d83b\n"
            "struct net_ring_desc { unsigned int dma_addr_lo; };\n"
        )
        p_res = ws.patch_file("drivers/net_ring.h")
        assert old_bid in p_res["tombstoned_bids"] and p_res["new_bids"]

        loc2 = ws.locate("HAWK_RING_MAGIC_CTRL", top_k=2)
        assert all(h["block_id"] != old_bid for h in loc2["hits"])
        assert loc2["hits"][0]["block_id"] == p_res["new_bids"][0]
        assert "0x9f4a7c21d83b" in loc2["hits"][0]["text"] and "0x10203040" not in loc2["hits"][0]["text"]

        # Hot mount / unmount directory cartridge
        m_res = ws.mount_cartridge("ext_sec", cart)
        assert m_res["mounted_blocks"] >= 1
        loc3 = ws.locate("VAULT_UNIQUE_SENTINEL_ZX9", top_k=2)
        assert loc3["hits"][0]["rel_path"].startswith("ext_sec/")

        u_res = ws.unmount_cartridge("ext_sec")
        assert u_res["unmounted_blocks"] == m_res["mounted_blocks"]
        loc4 = ws.locate("VAULT_UNIQUE_SENTINEL_ZX9", top_k=2)
        assert all(not h["rel_path"].startswith("ext_sec/") for h in loc4["hits"])
    finally:
        ws.close()
        shutil.rmtree(repo, ignore_errors=True)
        shutil.rmtree(cart, ignore_errors=True)


def test_mock_triton_workspace_brief_and_patch(tmp_path):
    for mod in ("torch", "transformers", "triton"):
        if importlib.util.find_spec(mod) is None:
            pytest.skip(f"{mod} is not installed")
    repo = tmp_path / "mock_triton_repo"
    _seed_sample_repo(repo)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "from pathlib import Path\n"
        "from kvhawk.workspace import KVHawkWorkspace\n"
        f"repo = Path({str(repo)!r})\n"
        "ws = KVHawkWorkspace(repo_path=repo, mode='mock_triton')\n"
        "try:\n"
        "    st = ws.stats()\n"
        "    assert st['mode'] == 'mock_triton' and st['store_stats'] is not None\n"
        "    br = ws.brief('HAWK_RING_MAGIC_CTRL', page_blocks=2, max_new_tokens=4)\n"
        "    assert br['synthesis_mode'] == '3bit_pre_rope_triton_kv'\n"
        "    assert br['paged_tokens'] > 0 and len(br['hits']) >= 1\n"
        "    assert '<kvhawk_context' in br['context_packet']\n"
        "    (repo / 'drivers' / 'net_ring.h').write_text('#define HAWK_RING_MAGIC_CTRL 0x77778888\\n', encoding='utf-8')\n"
        "    p_res = ws.patch_file('drivers/net_ring.h')\n"
        "    assert p_res['new_bids']\n"
        "    loc = ws.locate('HAWK_RING_MAGIC_CTRL', top_k=2)\n"
        "    assert '0x77778888' in loc['hits'][0]['text']\n"
        "finally:\n"
        "    ws.close()\n"
    )
    subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60, check=True)


def test_kvhawkd_auth_and_mcp_local_plus_remote():
    repo = Path("/tmp/test_kvhawk_mcp_srv_repo")
    _seed_sample_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical")
    token = "unit-test-token-42"
    srv = create_server(ws, host="127.0.0.1", port=0, api_token=token)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        # Verify unauthenticated request rejected with 401
        try:
            urllib.request.urlopen(f"{base_url}/health", timeout=5)
            raise AssertionError("Expected 401 without Bearer token")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401

        remote_client = _RemoteKVHawkClient(base_url, api_token=token)
        for backend in (ws, remote_client):
            mcp = MCPServer(backend)
            init = mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            from kvhawk import __version__ as kvhawk_version
            assert init["result"]["serverInfo"]["name"] == "kvhawk-mcp"
            assert init["result"]["serverInfo"]["version"] == kvhawk_version
            assert kvhawk_version and len(kvhawk_version.split(".")) >= 3
            assert mcp.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
            lst = mcp.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            names = {t["name"] for t in lst["result"]["tools"]}
            assert {"kvhawk_stats", "kvhawk_index", "kvhawk_locate", "kvhawk_brief", "kvhawk_patch", "kvhawk_mount", "kvhawk_unmount"} <= names

            res_loc = mcp.handle_message({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "kvhawk_locate", "arguments": {"query": "HAWK_RING_MAGIC_CTRL", "top_k": 2}},
            })
            assert not res_loc["result"]["isError"]
            payload = json.loads(res_loc["result"]["content"][0]["text"])
            assert payload["hits"][0]["rel_path"] == "drivers/net_ring.h"

            res_br = mcp.handle_message({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "kvhawk_brief", "arguments": {"query": "try_wakeup_fastpath", "page_blocks": 2}},
            })
            assert not res_br["result"]["isError"]
            br_payload = json.loads(res_br["result"]["content"][0]["text"])
            assert "try_wakeup_fastpath" in br_payload["context_packet"]

        # End-to-end live subprocess stdio JSON-RPC test against the authenticated remote daemon
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
        msgs = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "kvhawk_stats", "arguments": {}}}),
        ]) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "kvhawk.mcp_server", "--remote-url", base_url, "--token", token],
            input=msgs,
            text=True,
            capture_output=True,
            env=env,
            timeout=15,
            check=True,
        )
        lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        assert len(lines) == 2 and lines[0]["id"] == 10
        stats_p = json.loads(lines[1]["result"]["content"][0]["text"])
        assert stats_p["ok"] and stats_p["mode"] == "lexical"
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()
        shutil.rmtree(repo, ignore_errors=True)


def test_cli_entrypoints_version_flag_zero_torch():
    """Verify kvhawk, kvhawk-mcp, and kvhawkd --version dynamically report __version__ with zero GPU imports."""
    import kvhawk

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    for mod_name in ("kvhawk.cli", "kvhawk.mcp_server", "kvhawk.server"):
        code = (
            "import contextlib, io, sys, kvhawk\n"
            f"mod = __import__({mod_name!r}, fromlist=['main'])\n"
            "buf = io.StringIO()\n"
            f"sys.argv = [{mod_name!r}, '--version']\n"
            "try:\n"
            "    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):\n"
            "        mod.main()\n"
            "except SystemExit as exc:\n"
            "    assert exc.code in (0, None), exc.code\n"
            "out = buf.getvalue().strip()\n"
            "assert kvhawk.__version__ in out, out\n"
            "leaked = [m for m in ('torch', 'transformers', 'triton', 'modal') if m in sys.modules]\n"
            "assert not leaked, leaked\n"
            "print(out)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        assert kvhawk.__version__ in proc.stdout, proc.stdout


def _raw_http_request(
    port: int,
    method: str,
    path: str,
    body: dict | list | str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        req_headers = dict(headers or {})
        payload: bytes | None = None
        if body is not None:
            if isinstance(body, str):
                payload = body.encode("utf-8")
            else:
                payload = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
            req_headers["Content-Length"] = str(len(payload))
        conn.request(method, path, body=payload, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return int(resp.status), hdrs, raw
    finally:
        conn.close()


def test_streamable_http_mcp_lifecycle_sse_batch_rbac_and_lru(tmp_path):
    repo = tmp_path / "mcp_http_repo"
    (repo / "src").mkdir(parents=True, exist_ok=True)
    lines = [f"def helper_fn_{idx:03d}(x: int) -> int:\n    return x + {idx}\n" for idx in range(90)]
    lines.append("def target_streamable_endpoint(v: int) -> int:\n    return helper_fn_001(v) * 2\n")
    (repo / "src" / "service.py").write_text("\n".join(lines), encoding="utf-8")

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False, git_layers=False)
    admin_tok = "admin-secret-tok"
    read_tok = "read-only-tok"
    srv = create_server(
        ws,
        host="127.0.0.1",
        port=0,
        api_token=admin_tok,
        read_token=read_tok,
        max_concurrent_requests=1,
        max_mcp_sessions=2,
    )
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        admin_h = {"Authorization": f"Bearer {admin_tok}"}
        read_h = {"Authorization": f"Bearer {read_tok}"}

        # 1. Unauthenticated /mcp rejected with 401
        st_unauth, _, _ = _raw_http_request(port, "GET", "/mcp")
        assert st_unauth == 401
        st_unauth_post, _, _ = _raw_http_request(
            port, "POST", "/mcp", body={"jsonrpc": "2.0", "id": 1, "method": "ping"}
        )
        assert st_unauth_post == 401

        # 2. GET /mcp returns 405 with Allow: POST, DELETE and does NOT starve BoundedSemaphore(1)
        for _ in range(5):
            st_get, hdr_get, _ = _raw_http_request(port, "GET", "/mcp", headers=read_h)
            assert st_get == 405
            assert hdr_get.get("allow") == "POST, DELETE"

        # 3. Protocol version negotiation (2025-06-18, 2025-03-26, 2024-11-05) + Mcp-Session-Id minting & LRU bound
        minted_sids: list[str] = []
        for idx, pv in enumerate(("2024-11-05", "2025-03-26", "2025-06-18"), start=1):
            st_i, hdr_i, raw_i = _raw_http_request(
                port,
                "POST",
                "/mcp",
                body={"jsonrpc": "2.0", "id": idx, "method": "initialize", "params": {"protocolVersion": pv}},
                headers=read_h,
            )
            assert st_i == 200
            assert "application/json" in hdr_i.get("content-type", "")
            sid = hdr_i.get("mcp-session-id", "")
            assert sid and len(sid) >= 16
            body_i = json.loads(raw_i.decode("utf-8"))
            assert body_i["result"]["protocolVersion"] == pv
            minted_sids.append(sid)

        # max_mcp_sessions=2 -> first session was LRU-evicted -> 404 on unknown/evicted Mcp-Session-Id
        st_evicted, _, _ = _raw_http_request(
            port,
            "POST",
            "/mcp",
            body={"jsonrpc": "2.0", "id": 99, "method": "ping"},
            headers={**read_h, "Mcp-Session-Id": minted_sids[0]},
        )
        assert st_evicted == 404

        active_sid = minted_sids[2]

        # 4. Notifications return 202 Accepted with empty body
        st_notif, _, raw_notif = _raw_http_request(
            port,
            "POST",
            "/mcp",
            body={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers={**read_h, "Mcp-Session-Id": active_sid},
        )
        assert st_notif == 202
        assert raw_notif == b""

        # 5. SSE response when Accept requests text/event-stream without application/json
        st_sse, hdr_sse, raw_sse = _raw_http_request(
            port,
            "POST",
            "/mcp",
            body={
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "kvhawk_search", "arguments": {"query": "target_streamable_endpoint", "top_k": 2}},
            },
            headers={**read_h, "Mcp-Session-Id": active_sid, "Accept": "text/event-stream"},
        )
        assert st_sse == 200
        assert "text/event-stream" in hdr_sse.get("content-type", "")
        assert hdr_sse.get("mcp-session-id") == active_sid
        sse_txt = raw_sse.decode("utf-8")
        assert sse_txt.startswith("event: message\ndata: ") and sse_txt.endswith("\n\n")
        sse_msg = json.loads(sse_txt.splitlines()[1][len("data: ") :])
        assert sse_msg["id"] == 10 and sse_msg["result"]["isError"] is False

        # When Accept lists both application/json and text/event-stream, JSON is returned by default
        st_both, hdr_both, raw_both = _raw_http_request(
            port,
            "POST",
            "/mcp",
            body={"jsonrpc": "2.0", "id": 11, "method": "ping"},
            headers={**read_h, "Mcp-Session-Id": active_sid, "Accept": "application/json, text/event-stream"},
        )
        assert st_both == 200
        assert "application/json" in hdr_both.get("content-type", "")
        assert json.loads(raw_both.decode("utf-8"))["result"] == {}

        # 6. Stateless fallback when Mcp-Session-Id is omitted
        st_sl, hdr_sl, raw_sl = _raw_http_request(
            port,
            "POST",
            "/mcp",
            body={"jsonrpc": "2.0", "id": 12, "method": "tools/list"},
            headers=read_h,
        )
        assert st_sl == 200
        assert "mcp-session-id" not in hdr_sl
        assert any(t["name"] == "kvhawk_search" for t in json.loads(raw_sl.decode("utf-8"))["result"]["tools"])

        # 7. Batch JSON-RPC list[dict] (mixed requests + notification) & notification-only batch
        st_batch, _, raw_batch = _raw_http_request(
            port,
            "POST",
            "/mcp",
            body=[
                {"jsonrpc": "2.0", "id": 21, "method": "ping"},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {
                    "jsonrpc": "2.0",
                    "id": 22,
                    "method": "tools/call",
                    "params": {"name": "kvhawk_read", "arguments": {"rel_path": "src/service.py", "line_start": 1, "line_end": 5}},
                },
            ],
            headers={**read_h, "Mcp-Session-Id": active_sid},
        )
        assert st_batch == 200
        batch_out = json.loads(raw_batch.decode("utf-8"))
        assert isinstance(batch_out, list) and len(batch_out) == 2
        assert {r["id"] for r in batch_out} == {21, 22}

        st_notif_batch, _, raw_notif_batch = _raw_http_request(
            port,
            "POST",
            "/mcp",
            body=[{"jsonrpc": "2.0", "method": "notifications/initialized"}],
            headers={**read_h, "Mcp-Session-Id": active_sid},
        )
        assert st_notif_batch == 202 and raw_notif_batch == b""

        # 8. Per-tool RBAC: read_token blocked on mutating tools (403 + JSON-RPC error), admin_token allowed
        for bad_tool, bad_args in (
            ("kvhawk_patch", {"path": "src/service.py", "content": "x = 1\n"}),
            ("kvhawk_index", {"repo_path": str(repo)}),
            ("kvhawk_remember", {"fact": "no writes with read token"}),
            ("kvhawk_pickup", {"agent_id": "worker", "consume": True}),
        ):
            st_rb, _, raw_rb = _raw_http_request(
                port,
                "POST",
                "/mcp",
                body={
                    "jsonrpc": "2.0",
                    "id": 30,
                    "method": "tools/call",
                    "params": {"name": bad_tool, "arguments": bad_args},
                },
                headers={**read_h, "Mcp-Session-Id": active_sid},
            )
            assert st_rb == 403, (bad_tool, st_rb, raw_rb)
            rb_err = json.loads(raw_rb.decode("utf-8"))
            assert rb_err["jsonrpc"] == "2.0" and rb_err["id"] == 30
            assert "Forbidden" in rb_err["error"]["message"]

        # Admin token succeeds on mutating tool over /mcp
        st_adm, _, raw_adm = _raw_http_request(
            port,
            "POST",
            "/mcp",
            body={
                "jsonrpc": "2.0",
                "id": 31,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_patch",
                    "arguments": {
                        "path": "src/service.py",
                        "content": "\n".join(lines) + "\ndef admin_patched_fn() -> int:\n    return 42\n",
                    },
                },
            },
            headers=admin_h,
        )
        assert st_adm == 200
        adm_res = json.loads(raw_adm.decode("utf-8"))
        assert adm_res["result"]["isError"] is False

        # 9. DELETE /mcp session termination (400 missing header, 404 unknown, 204 active, 404 after delete)
        st_del_missing, _, _ = _raw_http_request(port, "DELETE", "/mcp", headers=read_h)
        assert st_del_missing == 400

        st_del_unknown, _, _ = _raw_http_request(
            port, "DELETE", "/mcp", headers={**read_h, "Mcp-Session-Id": "nonexistent-session"}
        )
        assert st_del_unknown == 404

        st_del_ok, _, raw_del_ok = _raw_http_request(
            port, "DELETE", "/mcp", headers={**read_h, "Mcp-Session-Id": active_sid}
        )
        assert st_del_ok == 204 and raw_del_ok == b""

        st_after_del, _, _ = _raw_http_request(
            port,
            "POST",
            "/mcp",
            body={"jsonrpc": "2.0", "id": 40, "method": "ping"},
            headers={**read_h, "Mcp-Session-Id": active_sid},
        )
        assert st_after_del == 404
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()


def test_remote_proxy_baseline_savings_live_kvlayer_and_diskless_kvimage(tmp_path):
    from kvhawk.images import KVImageStore

    forbidden_mods = ("torch", "transformers", "triton")
    already_loaded = {m for m in forbidden_mods if m in sys.modules}

    src_repo = tmp_path / "src_origin"
    (src_repo / "pkg").mkdir(parents=True, exist_ok=True)
    big_module = "\n".join(
        [f"def compute_metric_{i:03d}(val: int) -> int:\n    \"\"\"Compute metric {i}.\"\"\"\n    return (val * {i + 3}) + {i}\n" for i in range(120)]
    )
    (src_repo / "pkg" / "metrics.py").write_text(big_module, encoding="utf-8")

    # Build portable .kvimage and remove src_repo so ZERO local checkout exists anywhere on disk
    store_dir = tmp_path / "img_store"
    img_store = KVImageStore(store_dir)
    img_store.build_image(src_repo, "metrics:v1", mode="lexical")
    shutil.rmtree(src_repo)
    assert not src_repo.exists()

    # Mount diskless .kvimage onto a repo_path=None workspace; verify pure diskless .kvimage baseline BEFORE .kvlayer
    ws = KVHawkWorkspace(repo_path=None, mode="lexical", persist=False, watch=False, git_layers=False)
    ws.mount_image("metrics_mount", "metrics:v1", namespace="default", store_dir=store_dir)
    assert ws.estimate_file_baseline_tokens("pkg/metrics.py") > 1000

    # Now stack a .kvlayer overlay on top of the diskless .kvimage
    overlay_text = big_module + "\ndef overlay_bonus_metric(x: int) -> int:\n    return compute_metric_001(x) + 999\n"
    ws.commit_layer("errata-v1", files={"pkg/metrics.py": overlay_text})

    srv = create_server(ws, host="127.0.0.1", port=0, api_token="tok-proxy")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        client = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token="tok-proxy")
        assert client.repo_path is None

        # Verify server-side baseline_tokens_est & per-file baseline tokens on /v1/search, /v1/locate, /v1/brief, /v1/select, /v1/read
        for route, body in (
            ("/v1/search", {"query": "overlay_bonus_metric", "top_k": 1, "expand_graph": False}),
            ("/v1/locate", {"query": "overlay_bonus_metric", "top_k": 1}),
            ("/v1/brief", {"query": "overlay_bonus_metric", "page_blocks": 1}),
            ("/v1/select", {"query": "overlay_bonus_metric", "max_selected": 1, "expand_graph": False}),
            ("/v1/read", {"rel_path": "pkg/metrics.py", "line_start": 1, "line_end": 10}),
        ):
            r_http = client._req("POST", route, body)
            assert int(r_http.get("baseline_tokens_est") or 0) > 1000, (route, r_http.get("baseline_tokens_est"))
            fb = r_http.get("file_baseline_tokens_est")
            assert isinstance(fb, dict) and fb.get("pkg/metrics.py", 0) > 1000, (route, fb)

        # Verify MCPServer over _RemoteKVHawkClient reports real saved_tokens_est > 0 without any local checkout
        mcp = MCPServer(client, profile="daily", store_dir=tmp_path / "client_cos_store", log_dogfood=False)

        for req_id, tool_name, tool_args in (
            (1, "kvhawk_search", {"query": "overlay_bonus_metric", "top_k": 1, "expand_graph": False}),
            (2, "kvhawk_read", {"rel_path": "pkg/metrics.py", "line_start": 1, "line_end": 12}),
            (3, "kvhawk_brief", {"task": "overlay_bonus_metric", "max_tokens": 300, "top_k": 2}),
        ):
            msg_out = mcp.handle_message(
                {"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": tool_name, "arguments": tool_args}}
            )
            assert msg_out is not None and msg_out["result"]["isError"] is False
            data = json.loads(msg_out["result"]["content"][0]["text"])
            sv = data["_kvhawk_savings"]
            assert sv["baseline_tokens_est"] > sv["returned_tokens_est"], (tool_name, sv)
            assert sv["saved_tokens_est"] > 0, (tool_name, sv)
            assert sv["saved_pct"] is not None and sv["saved_pct"] > 0.0, (tool_name, sv)

        st_msg = mcp.handle_message(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "kvhawk_status", "arguments": {}}}
        )
        st_data = json.loads(st_msg["result"]["content"][0]["text"])
        assert st_data["session_savings"]["calls"] == 3
        assert st_data["session_savings"]["saved_tokens_est"] > 0

        newly_loaded = [m for m in forbidden_mods if m in sys.modules and m not in already_loaded]
        assert not newly_loaded, f"Newly imported forbidden modules: {newly_loaded}"
    finally:
        client.close()
        srv.shutdown()
        srv.server_close()
        ws.close()


def _init_git_repo_with_commits(root: Path) -> tuple[str, Path, str]:
    """Create a real git repo at `root` (commit sha1) + a linked worktree advanced to commit sha2."""
    (root / "src").mkdir(parents=True, exist_ok=True)
    body_a = "\n".join(
        [
            f"def alpha_fn_{i:02d}(x: int) -> int:\n    \"\"\"Alpha function {i}.\"\"\"\n    return (x + {i}) * 3\n"
            for i in range(45)
        ]
    )
    body_b = "\n".join(
        [
            "from src.alpha import alpha_fn_01\n",
            *[
                f"def beta_caller_{i:02d}(v: int) -> int:\n    return alpha_fn_01(v) + {i}\n"
                for i in range(45)
            ],
        ]
    )
    (root / "src" / "alpha.py").write_text(body_a, encoding="utf-8")
    (root / "src" / "beta.py").write_text(body_b, encoding="utf-8")

    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=root, env=git_env, check=True)
    subprocess.run(["git", "add", "."], cwd=root, env=git_env, check=True)
    subprocess.run(["git", "commit", "-qm", "initial"], cwd=root, env=git_env, check=True)
    sha1 = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, env=git_env, capture_output=True, text=True, check=True
    ).stdout.strip()

    wt_dir = root.parent / "ahead_worktree"
    subprocess.run(["git", "worktree", "add", "-q", "-b", "feat-skew", str(wt_dir)], cwd=root, env=git_env, check=True)
    (wt_dir / "src" / "alpha.py").write_text(
        "# extra local header shifting lines\n" + body_a,
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=wt_dir, env=git_env, check=True)
    subprocess.run(["git", "commit", "-qm", "advance worktree"], cwd=wt_dir, env=git_env, check=True)
    sha2 = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=wt_dir, env=git_env, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert sha1 != sha2 and len(sha1) == 40 and len(sha2) == 40
    return sha1, wt_dir, sha2


def test_git_head_sha_and_commit_skew_warning_zero_git_subprocesses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon_repo = tmp_path / "daemon_repo"
    sha1, wt_ahead, sha2 = _init_git_repo_with_commits(daemon_repo)

    ws = KVHawkWorkspace(repo_path=daemon_repo, mode="lexical", persist=False, watch=False, git_layers=False)
    srv = create_server(ws, host="127.0.0.1", port=0, api_token="skew-tok")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    client = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token="skew-tok")
    try:
        # Forbid any subprocess spawn during HTTP & MCP search/read/read_many requests
        def _forbid_subprocess(*args, **kwargs):
            raise AssertionError(f"Unexpected subprocess spawn during request: {args}")

        monkeypatch.setattr(subprocess, "run", _forbid_subprocess)
        monkeypatch.setattr(subprocess, "Popen", _forbid_subprocess)

        # 1. Direct HTTP /v1/search and /v1/read carry git_head_sha
        http_s = client._req("POST", "/v1/search", {"query": "alpha_fn_01", "top_k": 2})
        http_r = client._req("POST", "/v1/read", {"rel_path": "src/alpha.py", "line_start": 1, "line_end": 6})
        assert http_s["git_head_sha"] == sha1
        assert http_r["git_head_sha"] == sha1

        # 2. When client CWD matches daemon git_head_sha, zero skew_warning is emitted
        monkeypatch.chdir(daemon_repo)
        mcp_sync = MCPServer(client, profile="daily", log_dogfood=False)
        for idx, (tname, targs) in enumerate(
            (
                ("kvhawk_search", {"query": "alpha_fn_01", "top_k": 2}),
                ("kvhawk_read", {"rel_path": "src/alpha.py", "line_start": 1, "line_end": 6}),
                ("kvhawk_read_many", {"spans": [{"rel_path": "src/alpha.py", "line_start": 1, "line_end": 5}]}),
            ),
            start=1,
        ):
            resp = mcp_sync.handle_message(
                {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": tname, "arguments": targs}}
            )
            data = json.loads(resp["result"]["content"][0]["text"])
            assert data["git_head_sha"] == sha1
            assert "skew_warning" not in data, (tname, data.get("skew_warning"))

        # 3. When client CWD is in a git worktree ahead of daemon HEAD, skew_warning is attached (ASCII/cp1252-safe)
        monkeypatch.chdir(wt_ahead)
        mcp_skew = MCPServer(client, profile="daily", log_dogfood=False)
        for idx, (tname, targs) in enumerate(
            (
                ("kvhawk_search", {"query": "alpha_fn_01", "top_k": 2}),
                ("kvhawk_search", {"query": "alpha_fn_01", "top_k": 2, "compact": True}),
                ("kvhawk_read", {"rel_path": "src/alpha.py", "line_start": 1, "line_end": 6}),
                (
                    "kvhawk_read_many",
                    {
                        "spans": [
                            {"rel_path": "src/alpha.py", "line_start": 1, "line_end": 5},
                            {"rel_path": "src/beta.py", "line_start": 1, "line_end": 5},
                        ]
                    },
                ),
            ),
            start=10,
        ):
            resp = mcp_skew.handle_message(
                {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": tname, "arguments": targs}}
            )
            raw_txt = resp["result"]["content"][0]["text"]
            raw_txt.encode("cp1252")
            raw_txt.encode("ascii")
            data = json.loads(raw_txt)
            assert data["git_head_sha"] == sha1
            warn = data.get("skew_warning")
            assert isinstance(warn, str) and sha2[:12] in warn and sha1[:12] in warn
            assert "recon-only" in warn

        # 4. Fallback to server_commit_sha when remote response lacks workspace git_head_sha
        fake_remote = _RemoteKVHawkClient("http://127.0.0.1:9")
        fake_remote.server_commit_sha = sha1
        fake_remote._hydrated_identity = True
        fake_remote.read_file_span = lambda rel_path, **kw: {  # type: ignore[method-assign]
            "rel_path": rel_path,
            "namespace": "default",
            "line_start": 1,
            "line_end": 2,
            "total_indexed_lines": 10,
            "n_lines": 2,
            "blocks_read": [1],
            "text": "x = 1\ny = 2\n",
            "read_ms": 0.1,
        }
        mcp_fallback = MCPServer(fake_remote, profile="agent", log_dogfood=False, client_cwd=wt_ahead)
        fb_resp = mcp_fallback.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "kvhawk_read", "arguments": {"rel_path": "src/alpha.py", "line_start": 1, "line_end": 2}},
            }
        )
        fb_data = json.loads(fb_resp["result"]["content"][0]["text"])
        assert fb_data["git_head_sha"] == sha1
        assert sha2[:12] in fb_data["skew_warning"] and sha1[:12] in fb_data["skew_warning"]
    finally:
        client.close()
        srv.shutdown()
        srv.server_close()
        ws.close()


def test_kvhawk_search_outline_only_include_text_false_and_compact_alias(tmp_path: Path) -> None:
    daemon_repo = tmp_path / "outline_repo"
    sha1, _wt, _sha2 = _init_git_repo_with_commits(daemon_repo)

    ws = KVHawkWorkspace(repo_path=daemon_repo, mode="lexical", persist=False, watch=False, git_layers=False)
    srv = create_server(ws, host="127.0.0.1", port=0, api_token="outline-tok")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    client = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token="outline-tok")

    expected_hit_keys = {
        "rank",
        "block_id",
        "rel_path",
        "line_start",
        "line_end",
        "symbol_name",
        "enclosing_scope",
        "ast_kind",
        "score",
        "namespace",
    }
    try:
        for backend in (ws, client):
            mcp = MCPServer(backend, profile="agent", log_dogfood=False, client_cwd=daemon_repo)
            tools = mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
            search_spec = next(t for t in tools if t["name"] == "kvhawk_search")
            props = search_spec["inputSchema"]["properties"]
            assert props["include_text"]["default"] is True
            assert props["compact"]["default"] is False

            full_msg = mcp.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "kvhawk_search", "arguments": {"query": "alpha_fn_01", "top_k": 5}},
                }
            )
            full_data = json.loads(full_msg["result"]["content"][0]["text"])
            assert "context_packet" in full_data and "<kvhawk_context" in full_data["context_packet"]
            full_toks = full_data["_kvhawk_savings"]["returned_tokens_est"]

            for req_id, compact_args in (
                (3, {"query": "alpha_fn_01", "top_k": 5, "include_text": False}),
                (4, {"query": "alpha_fn_01", "top_k": 5, "compact": True}),
                (5, {"query": "alpha_fn_01", "top_k": 5, "compact": True, "include_text": True}),
            ):
                c_msg = mcp.handle_message(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "tools/call",
                        "params": {"name": "kvhawk_search", "arguments": compact_args},
                    }
                )
                c_raw = c_msg["result"]["content"][0]["text"]
                c_raw.encode("cp1252")
                c_data = json.loads(c_raw)
                assert "context_packet" not in c_data
                assert c_data["git_head_sha"] == sha1
                assert isinstance(c_data["graph_dependencies"], list)
                assert len(c_data["hits"]) >= 1
                for h in c_data["hits"]:
                    assert set(h.keys()) == expected_hit_keys
                    assert "text" not in h and "edge_ids" not in h
                sv = c_data["_kvhawk_savings"]
                assert sv["returned_tokens_est"] < 260
                assert sv["returned_tokens_est"] * 2 < full_toks
                assert sv["baseline_tokens_est"] > sv["returned_tokens_est"]
                assert sv["saved_tokens_est"] > 0 and sv["saved_pct"] > 70.0
    finally:
        client.close()
        srv.shutdown()
        srv.server_close()
        ws.close()


def test_kvhawk_read_many_profiles_dedup_savings_cap_and_rbac(tmp_path: Path) -> None:
    from kvhawk.mcp_server import MAX_READ_MANY_SPANS

    forbidden_mods = ("torch", "transformers", "triton")
    already_loaded = {m for m in forbidden_mods if m in sys.modules}

    daemon_repo = tmp_path / "read_many_repo"
    sha1, _wt, _sha2 = _init_git_repo_with_commits(daemon_repo)

    ws = KVHawkWorkspace(repo_path=daemon_repo, mode="lexical", persist=False, watch=False, git_layers=False)
    srv = create_server(ws, host="127.0.0.1", port=0, api_token="adm-tok", read_token="ro-tok")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    client = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token="ro-tok")

    try:
        # 1. Exposed in agent, daily, and full profiles
        for prof in ("agent", "daily", "full"):
            m_prof = MCPServer(ws, profile=prof, log_dogfood=False)
            names = {t["name"] for t in m_prof.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
            assert "kvhawk_read_many" in names, prof

        # 2. Local & remote proxy multi-span read + per-file deduplicated baseline tokens
        alpha_baseline = ws.estimate_file_baseline_tokens("src/alpha.py")
        beta_baseline = ws.estimate_file_baseline_tokens("src/beta.py")
        assert alpha_baseline > 200 and beta_baseline > 200

        for backend in (ws, client):
            mcp = MCPServer(backend, profile="daily", log_dogfood=False, client_cwd=daemon_repo)
            resp = mcp.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "kvhawk_read_many",
                        "arguments": {
                            "spans": [
                                {"rel_path": "src/alpha.py", "line_start": 1, "line_end": 4},
                                {"rel_path": "src/alpha.py", "line_start": 10, "line_end": 14},
                                {"rel_path": "src/alpha.py", "line_start": 20, "line_end": 24},
                                {"rel_path": "src/beta.py", "line_start": 1, "line_end": 5},
                            ]
                        },
                    },
                }
            )
            assert resp["result"]["isError"] is False
            data = json.loads(resp["result"]["content"][0]["text"])
            assert data["n_spans"] == 4 and len(data["spans"]) == 4
            assert data["git_head_sha"] == sha1
            assert "alpha_fn_00" in data["spans"][0]["text"]
            assert "beta_caller_00" in data["spans"][3]["text"]
            sv = data["_kvhawk_savings"]
            # Baseline is deduplicated per file (alpha + beta once, NOT 3x alpha + beta)
            assert sv["baseline_tokens_est"] == alpha_baseline + beta_baseline
            assert sv["saved_tokens_est"] > 0

        # 3. Clean capping at MAX_READ_MANY_SPANS (20) when >20 spans are passed + error on empty spans
        mcp_cap = MCPServer(ws, profile="agent", log_dogfood=False, client_cwd=daemon_repo)
        over_spans = [{"rel_path": "src/alpha.py", "line_start": i + 1, "line_end": i + 2} for i in range(25)]
        cap_resp = mcp_cap.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {"name": "kvhawk_read_many", "arguments": {"spans": over_spans}},
            }
        )
        assert cap_resp["result"]["isError"] is False
        cap_data = json.loads(cap_resp["result"]["content"][0]["text"])
        assert cap_data["n_spans"] == MAX_READ_MANY_SPANS == 20
        assert len(cap_data["spans"]) == 20
        assert cap_data["truncated"] is True and cap_data["requested_spans"] == 25

        empty_resp = mcp_cap.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {"name": "kvhawk_read_many", "arguments": {"spans": []}},
            }
        )
        assert empty_resp["result"]["isError"] is True

        # 4. Read-only token allowed over Streamable HTTP POST /mcp
        st_ro, _, raw_ro = _raw_http_request(
            port,
            "POST",
            "/mcp",
            body={
                "jsonrpc": "2.0",
                "id": 30,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_read_many",
                    "arguments": {"spans": [{"rel_path": "src/alpha.py", "line_start": 1, "line_end": 3}]},
                },
            },
            headers={"Authorization": "Bearer ro-tok"},
        )
        assert st_ro == 200
        ro_msg = json.loads(raw_ro.decode("utf-8"))
        assert ro_msg["result"]["isError"] is False
        assert json.loads(ro_msg["result"]["content"][0]["text"])["n_spans"] == 1

        newly_loaded = [m for m in forbidden_mods if m in sys.modules and m not in already_loaded]
        assert not newly_loaded, f"Newly imported forbidden modules: {newly_loaded}"
    finally:
        client.close()
        srv.shutdown()
        srv.server_close()
        ws.close()

