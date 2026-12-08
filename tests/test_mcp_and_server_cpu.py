#!/usr/bin/env python3
"""CPU verification tests (`TRITON_INTERPRET=1`) for `KVHawkWorkspace`, `kvhawkd`, and `kvhawk-mcp`."""
from __future__ import annotations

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


def test_mock_triton_workspace_brief_and_patch():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("triton")
    repo = Path("/tmp/test_kvhawk_mock_triton_repo")
    _seed_sample_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="mock_triton")
    try:
        st = ws.stats()
        assert st["mode"] == "mock_triton" and st["store_stats"] is not None
        br = ws.brief("HAWK_RING_MAGIC_CTRL", page_blocks=2, max_new_tokens=4)
        assert br["synthesis_mode"] == "3bit_pre_rope_triton_kv"
        assert br["paged_tokens"] > 0 and len(br["hits"]) >= 1
        assert "<kvhawk_context" in br["context_packet"]

        (repo / "drivers" / "net_ring.h").write_text("#define HAWK_RING_MAGIC_CTRL 0x77778888\n")
        p_res = ws.patch_file("drivers/net_ring.h")
        assert p_res["new_bids"]
        loc = ws.locate("HAWK_RING_MAGIC_CTRL", top_k=2)
        assert "0x77778888" in loc["hits"][0]["text"]
    finally:
        ws.close()
        shutil.rmtree(repo, ignore_errors=True)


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
