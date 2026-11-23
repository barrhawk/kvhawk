#!/usr/bin/env python3
"""CPU verification tests (`TRITON_INTERPRET=1`) for remote inline sync, chunked HTTP, Modal launcher, and 3-arm A/B harness."""
from __future__ import annotations

import ast
import hashlib
import http.client
import json
import threading
from pathlib import Path

from eval_frontier_ab import run_ab_benchmark
from kvhawk.mcp_server import MCPServer, _RemoteKVHawkClient
from kvhawk.server import create_server
from kvhawk.workspace import KVHawkWorkspace


def test_remote_inline_sync_and_chunked_post(tmp_path: Path):
    local_repo = tmp_path / "local_repo"
    local_layer = tmp_path / "local_layer"
    (local_repo / "kernel").mkdir(parents=True)
    (local_repo / "init").mkdir(parents=True)
    (local_repo / "kernel" / "sched.c").write_text("#define REMOTE_SYNC_BASE 0x1111aaaa\n", encoding="utf-8")
    (local_repo / "init" / "legacy.conf").write_text("OLD_FLAG=legacy_stale_tok\n", encoding="utf-8")
    (local_layer / "kernel").mkdir(parents=True)
    (local_layer / "kernel" / "sched.c").write_text("#define REMOTE_SYNC_BASE 0x2222bbbb\n", encoding="utf-8")

    # Isolated server workspace (does not need filesystem access to local_repo)
    ws_srv = KVHawkWorkspace(mode="lexical")
    token = "inline-sync-token-99"
    srv = create_server(ws_srv, host="127.0.0.1", port=0, api_token=token)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        # 1) Path traversal rejection on inline sync and patch_content
        for bad_path in ("../escape.c", "/abs/path.c", "dir/../../up.c"):
            try:
                ws_srv.index_files({bad_path: "x"})
                raise AssertionError(f"Expected ValueError for {bad_path!r}")
            except ValueError:
                pass

        # 2) Raw Transfer-Encoding: chunked POST /v1/index (Modal reverse-proxy compatibility)
        payload = json.dumps({"files": {"kernel/chunk.c": "#define CHUNKED_SENTINEL_Z1 0x55aa\n"}}).encode("utf-8")
        split = len(payload) // 2
        chunked_body = (
            f"{split:x}\r\n".encode("ascii") + payload[:split] + b"\r\n"
            + f"{len(payload) - split:x}\r\n".encode("ascii") + payload[split:] + b"\r\n0\r\n\r\n"
        )
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request(
            "POST",
            "/v1/index",
            body=chunked_body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Transfer-Encoding": "chunked",
            },
        )
        resp = conn.getresponse()
        assert resp.status == 200
        resp_data = json.loads(resp.read().decode("utf-8"))
        assert resp_data["active_blocks"] >= 1
        conn.close()

        # 3) Automatic local-dir upload via MCPServer(_RemoteKVHawkClient)
        remote = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token=token)
        mcp = MCPServer(remote)
        r_idx = mcp.handle_message({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "kvhawk_index", "arguments": {"repo_path": str(local_repo)}},
        })
        assert not r_idx["result"]["isError"]

        r_lay = mcp.handle_message({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {
                "name": "kvhawk_layer_commit",
                "arguments": {
                    "name": "omarchy",
                    "source_dir": str(local_layer),
                    "whiteout_paths": ["init/legacy.conf"],
                },
            },
        })
        assert not r_lay["result"]["isError"]

        loc = remote.locate("REMOTE_SYNC_BASE", top_k=4)
        txt = "\n".join(h["text"] for h in loc["hits"])
        assert "0x2222bbbb" in txt and "0x1111aaaa" not in txt
        loc_stale = remote.locate("legacy_stale_tok", top_k=4)
        assert "legacy_stale_tok" not in "\n".join(h["text"] for h in loc_stale["hits"])

        # 4) Inline patch_content update without touching client filesystem
        p_res = remote.patch_content("kernel/live_note.h", "#define LIVE_PATCH_CONTENT_9 0x99887766\n")
        assert p_res["new_bids"]
        loc_p = remote.locate("LIVE_PATCH_CONTENT_9", top_k=2)
        assert "0x99887766" in loc_p["hits"][0]["text"]
    finally:
        srv.shutdown()
        srv.server_close()
        ws_srv.close()


def test_frontier_ab_harness_three_arms_mock_cpu(tmp_path: Path):
    out_dir = tmp_path / "ab_out"
    summary = run_ab_benchmark(
        out_dir=out_dir,
        frontier="mock",
        arms=("arm0_vanilla", "arm1_lexical", "arm2_3bit_kv"),
        n_tasks=9,
        arm2_local_mode="mock_triton",
    )
    assert summary["n_tasks"] == 9
    assert set(summary["arms"].keys()) == {"arm0_vanilla", "arm1_lexical", "arm2_3bit_kv"}
    assert summary["arms"]["arm1_lexical"]["stale_citation_rate_pct"] == 0.0
    assert summary["arms"]["arm2_3bit_kv"]["stale_citation_rate_pct"] == 0.0
    assert "arm0_vanilla_vs_arm1_lexical" in summary["paired_stats"]
    assert "mcnemar_pass" in summary["paired_stats"]["arm0_vanilla_vs_arm2_3bit_kv"]
    assert "input_tokens_delta_ci95" in summary["paired_stats"]["arm0_vanilla_vs_arm2_3bit_kv"]

    assert (out_dir / "ab_results.json").is_file()
    lines = (out_dir / "ab_traces.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 27

    sha_lines = (out_dir / "SHA256SUMS_ab.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(sha_lines) == 2
    for ln in sha_lines:
        expected_hex, fname = ln.split()
        actual_hex = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        assert actual_hex == expected_hex


def test_serve_kvhawkd_modal_module_syntax():
    modal_file = Path(__file__).resolve().parents[1] / "benchmarks" / "serve_kvhawkd_modal.py"
    src = modal_file.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(modal_file))
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "kvhawkd_gpu"
        for node in tree.body
    )
    assert ("/home/" + "osprey") not in src
