"""CPU tests for Phase 1 (512-tok ONNX, cross-encoder reranker, filters, CSR typed graph) & Phase 3 (MCP hardening)."""
from __future__ import annotations

import json
import socketserver
import sys
import tempfile
import threading
import time
from pathlib import Path

from kvhawk.images import KVImageStore
from kvhawk.local_daemon import (
    UnixSocketKVHawkClient,
    WorkspaceMultiplexer,
    create_unix_server,
)
from kvhawk.mcp_server import AGENT_TOOLS_SPEC, MCPServer, _RemoteKVHawkClient, _UnixMCPClient
from kvhawk.onnx_embedder import (
    DEFAULT_ONNX_MAX_TOKENS,
    DEFAULT_ONNX_MODEL,
    OnnxCrossEncoderReranker,
    resolve_onnx_model_spec,
    resolve_reranker_model_spec,
)
from kvhawk.server import create_server
from kvhawk.workspace import KVHawkWorkspace, _approx_token_count


def _build_rich_repo(root: Path) -> None:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "docs").mkdir(parents=True, exist_ok=True)

    (root / "src" / "base.py").write_text(
        "class BaseTransport:\n"
        "    def send_frame(self, payload: bytes) -> int:\n"
        "        return len(payload)\n",
        encoding="utf-8",
    )
    (root / "src" / "handler.py").write_text(
        "from src.base import BaseTransport\n\n"
        "class TokenExpiredError(Exception):\n"
        "    code = 4019\n\n"
        "def verify_signature_helper(sig: str) -> bool:\n"
        "    return sig.startswith('ok_')\n\n"
        "class HttpTransport(BaseTransport):\n"
        "    def handle_request(self, sig: str) -> int:\n"
        "        if not verify_signature_helper(sig):\n"
        "            raise TokenExpiredError('bad sig')\n"
        "        return self.send_frame(sig.encode())\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_handler.py").write_text(
        "from src.handler import HttpTransport, verify_signature_helper\n\n"
        "def test_http_transport_verify():\n"
        "    t = HttpTransport()\n"
        "    assert verify_signature_helper('ok_1')\n"
        "    assert t.handle_request('ok_1') == 4\n",
        encoding="utf-8",
    )
    (root / "docs" / "guide.md").write_text(
        "# Transport Guide\n\n"
        "HttpTransport calls verify_signature_helper and raises TokenExpiredError.\n",
        encoding="utf-8",
    )


def test_default_512_onnx_spec_and_minilm_backward_compat_reload(tmp_path: Path):
    # 1) Default embedder spec is 512-token code-strong BGE-small
    mid, mt = resolve_onnx_model_spec(None, None)
    assert mid == DEFAULT_ONNX_MODEL
    assert mt == DEFAULT_ONNX_MAX_TOKENS == 512
    assert resolve_onnx_model_spec("minilm", None) == ("sentence-transformers/all-MiniLM-L6-v2", 128)
    assert resolve_onnx_model_spec("Xenova/bge-small-en-v1.5", None) == ("Xenova/bge-small-en-v1.5", 512)
    assert resolve_onnx_model_spec("sentence-transformers/all-MiniLM-L6-v2", None) == (
        "sentence-transformers/all-MiniLM-L6-v2",
        128,
    )

    # 2) Auto-detect existing manifest model_id/max_tokens when caller does not explicitly override
    repo = tmp_path / "compat_repo"
    _build_rich_repo(repo)
    cache_dir = tmp_path / "compat_cache"
    ws1 = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        dense_max_tokens=128,
        persist=True,
        cache_dir=cache_dir,
    )
    ws1.close()

    ws2 = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        persist=True,
        cache_dir=cache_dir,
    )
    try:
        assert ws2.loaded_from_mmap is True
        assert ws2.dense_model == "hash_int8_test"
        assert ws2.dense_max_tokens == 128
    finally:
        ws2.close()

    # 3) Heterogeneous .kvimage mount with different max_tokens attaches dense cleanly
    store = KVImageStore(tmp_path / "img_store")
    store.build_image(repo, "legacy-cart:v1", dense_model="hash_int8_test", dense_max_tokens=128)
    ws3 = KVHawkWorkspace(repo_path=None, mode="hybrid_cpu", dense_model="hash_int8_test", dense_max_tokens=256)
    try:
        m = ws3.mount_image("legacy", "legacy-cart:v1", namespace="legacy", store_dir=store.root)
        assert m["mounted_blocks"] > 0
        assert "legacy" in ws3._cpu_dense._mounts
        assert ws3._cpu_dense._mounts["legacy"]["max_tokens"] == 128
        res = ws3.search("TokenExpiredError", namespace="legacy", top_k=4)
        assert res["hits"] and any("handler.py" in h["rel_path"] for h in res["hits"])
    finally:
        ws3.close()


def test_reranker_graceful_disable_and_stage2_blending(tmp_path: Path):
    # 1) Offline / missing path disables gracefully without raising
    rr_missing = OnnxCrossEncoderReranker(model_id=str(tmp_path / "does_not_exist_model"))
    assert rr_missing.score_pairs("hello", ["world"]) is None
    assert rr_missing.disabled_reason is not None
    assert resolve_reranker_model_spec("off") is None

    # 2) Auto-disabled under hash_int8_test unless explicitly hash_reranker_test
    repo = tmp_path / "rr_repo"
    _build_rich_repo(repo)
    ws_auto = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test", reranker="auto")
    try:
        assert ws_auto._reranker is None
        assert ws_auto.stats()["reranker_active"] is False
    finally:
        ws_auto.close()

    # 3) Deterministic hash_reranker_test executes Stage-2 reranking cleanly
    ws_rr = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        reranker="hash_reranker_test",
        reranker_top_n=12,
    )
    try:
        assert ws_rr.stats()["reranker_active"] is True
        res = ws_rr.locate("verify_signature_helper bad sig", top_k=4)
        assert res["reranked"] is True
        assert res["hits"] and "handler.py" in res["hits"][0]["rel_path"]
        # Per-query opt-out works
        res_no = ws_rr.locate("verify_signature_helper", top_k=4, rerank=False)
        assert res_no["reranked"] is False
    finally:
        ws_rr.close()


def test_query_filters_test_demotion_and_max_tokens_budget(tmp_path: Path):
    repo = tmp_path / "filter_repo"
    _build_rich_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test")
    try:
        # path_glob restricts strictly to matching paths
        r_src = ws.search("verify_signature_helper", path_glob="src/**/*.py", top_k=8)
        assert r_src["hits"] and all(h["rel_path"].startswith("src/") for h in r_src["hits"])

        # exclude_glob drops docs and tests
        r_ex = ws.search("HttpTransport", exclude_glob="docs/**", include_tests=False, top_k=8)
        assert r_ex["hits"]
        assert all(not h["rel_path"].startswith("docs/") for h in r_ex["hits"])
        assert all(not h["rel_path"].startswith("tests/") for h in r_ex["hits"])

        # ast_kind category filter
        r_cls = ws.search("HttpTransport BaseTransport", ast_kind="class", top_k=8)
        assert r_cls["hits"]
        assert all("class" in (h["ast_kind"] or "") for h in r_cls["hits"])

        # Default mild demotion keeps production code ahead of tests on non-test queries
        r_prod = ws.search("verify_signature_helper", top_k=4)
        assert r_prod["hits"] and r_prod["hits"][0]["rel_path"].startswith("src/")

        # Hard max_tokens budget caps context_packet strictly
        r_bud = ws.search("HttpTransport", top_k=8, max_tokens=60)
        pkt_toks = _approx_token_count(r_bud["context_packet"])
        assert pkt_toks <= 68, f"context_packet exceeded max_tokens budget: {pkt_toks}"
    finally:
        ws.close()


def test_typed_edges_same_file_defs_and_compact_csr_shard(tmp_path: Path):
    repo = tmp_path / "graph_repo"
    _build_rich_repo(repo)
    ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test")
    try:
        # Slim kvhawk_graph default: include_text=False, typed edges present!
        gn = ws.graph_neighbors(symbol="HttpTransport", direction="out", depth=1)
        assert gn["include_text"] is False
        assert gn["seeds"] and "text" not in gn["seeds"][0]
        edge_types = {e["type"] for e in gn["edges"]}
        assert "inherits" in edge_types, f"Expected inherits edge, got {gn['edges']}"

        # Same-file definition edge: HttpTransport -> verify_signature_helper / TokenExpiredError in src/handler.py
        sf_targets = {(e["to_file"], e["to_symbol"], e["type"]) for e in gn["edges"]}
        assert any(f == "src/handler.py" and s in ("verify_signature_helper", "TokenExpiredError") for f, s, _t in sf_targets), (
            f"Expected same-file definition edge in src/handler.py, got {sf_targets}"
        )

        # Test file -> production code carries `tests` edge type
        gn_t = ws.graph_neighbors(symbol="test_http_transport_verify", direction="out", depth=1)
        assert any(e["type"] == "tests" for e in gn_t["edges"]), f"Expected tests edge, got {gn_t['edges']}"

        # Opt-in include_text=True returns verbatim text
        gn_txt = ws.graph_neighbors(symbol="HttpTransport", direction="out", depth=1, include_text=True)
        assert gn_txt["seeds"] and "text" in gn_txt["seeds"][0]

        # Compact CSR mounted .kvimage shard preserves typed edges + O(1) detach
        store = KVImageStore(tmp_path / "csr_store")
        store.build_image(repo, "typed-img:v1", dense_model="hash_int8_test")
        ws_m = KVHawkWorkspace(repo_path=None, mode="hybrid_cpu", dense_model="hash_int8_test")
        try:
            ws_m.mount_image("typed", "typed-img:v1", namespace="typed", store_dir=store.root)
            gn_m = ws_m.graph_neighbors(symbol="HttpTransport", namespace="typed", direction="out", depth=1)
            assert "typed" in ws_m._sym_graph._csr_shards
            assert any(e["type"] == "inherits" for e in gn_m["edges"])
            ws_m.unmount_cartridge("typed")
            assert "typed" not in ws_m._sym_graph._csr_shards
        finally:
            ws_m.close()
    finally:
        ws.close()


def test_kvhawk_read_http_keepalive_gzip_v1_health_and_uds_multiplexer(tmp_path: Path):
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_c = tmp_path / "repo_c"
    _build_rich_repo(repo_a)
    (repo_b / "pkg").mkdir(parents=True)
    (repo_b / "pkg" / "beta.py").write_text("BETA_UNIQUE_CONST = 778899\n", encoding="utf-8")
    (repo_c / "pkg").mkdir(parents=True)
    (repo_c / "pkg" / "gamma.py").write_text("GAMMA_UNIQUE_CONST = 334455\n", encoding="utf-8")

    # 1) HTTP server: /health == /v1/health, gzip, persistent keep-alive, /v1/read
    store = KVImageStore(tmp_path / "read_store")
    store.build_image(repo_a, "remote-a:v1", dense_model="hash_int8_test")
    ws = KVHawkWorkspace(repo_path=None, mode="hybrid_cpu", dense_model="hash_int8_test")
    ws.mount_image("ra", "remote-a:v1", namespace="alpha", store_dir=store.root)
    srv = create_server(ws, host="127.0.0.1", port=0, api_token="adm", read_token="rd")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        client = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token="rd")
        h1 = client._req("GET", "/health")
        h2 = client._req("GET", "/v1/health")
        assert h1["ok"] is True and h2["ok"] is True
        assert h1["n_blocks"] == h2["n_blocks"]

        # Connection pool reused the live socket!
        assert not client._pool.empty()

        # kvhawk_read over mounted remote cartridge with zero local checkout
        rd = client.read_file_span("src/handler.py", line_start=3, line_end=8, namespace="alpha")
        assert rd["n_lines"] == 6
        assert "TokenExpiredError" in rd["text"]
        assert "verify_signature_helper" in rd["text"]

        # MCP agent profile has 5 tools & slim kvhawk_graph (<10 KB)
        assert len(AGENT_TOOLS_SPEC) == 5
        mcp = MCPServer(client, profile="agent")
        g_raw = mcp.handle_message({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "kvhawk_graph", "arguments": {"symbol": "HttpTransport", "namespace": "alpha"}},
        })["result"]["content"][0]["text"]
        assert len(g_raw.encode("utf-8")) < 10_240
        g_obj = json.loads(g_raw)
        assert g_obj["include_text"] is False and g_obj["edges"]

        r_raw = mcp.handle_message({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "kvhawk_read", "arguments": {"rel_path": "src/base.py", "line_start": 1, "line_end": 3, "namespace": "alpha"}},
        })["result"]["content"][0]["text"]
        assert "BaseTransport" in json.loads(r_raw)["text"]
        client.close()
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()

    # 2) Roots-aware multi-workspace multiplexer with LRU cap=2 (all OSes in-process)
    ws_def = KVHawkWorkspace(repo_path=repo_a, mode="hybrid_cpu", dense_model="hash_int8_test")
    mux = WorkspaceMultiplexer(
        default_workspace=ws_def,
        cache_root=tmp_path / "ws_cache",
        max_workspaces=2,
        ws_kwargs={"mode": "hybrid_cpu", "dense_model": "hash_int8_test"},
    )
    try:
        # In-process verification runs on Linux, macOS, AND Windows
        ws_b = mux.resolve(str(repo_b))
        s_b_inproc = ws_b.locate("BETA_UNIQUE_CONST", top_k=4)
        assert any("beta.py" in h["rel_path"] for h in s_b_inproc["hits"])
        ws_c = mux.resolve(str(repo_c))
        s_c_inproc = ws_c.locate("GAMMA_UNIQUE_CONST", top_k=4)
        assert any("gamma.py" in h["rel_path"] for h in s_c_inproc["hits"])
        assert len(mux.list_workspaces()) <= 2

        # UDS transport + MCP roots/list_changed verification on POSIX (short path avoids macOS 104-byte AF_UNIX limit)
        if hasattr(socketserver, "ThreadingUnixStreamServer"):
            with tempfile.TemporaryDirectory(prefix="kh_mux_") as sock_dir:
                sock_p = Path(sock_dir) / "mux.sock"
                usrv = create_unix_server(ws_def, socket_path=sock_p, multiplexer=mux)
                uth = threading.Thread(target=usrv.serve_forever, daemon=True)
                uth.start()
                try:
                    uclient = _UnixMCPClient(sock_p)
                    mcp_u = MCPServer(uclient, profile="agent")
                    # Initialize with roots pointing to repo_b -> automatically routes to repo_b!
                    init_res = mcp_u.handle_message({
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "initialize",
                        "params": {"roots": [{"uri": repo_b.as_uri(), "name": "repo_b"}]},
                    })
                    assert init_res and "result" in init_res
                    s_b = json.loads(mcp_u.handle_message({
                        "jsonrpc": "2.0", "id": 11, "method": "tools/call",
                        "params": {"name": "kvhawk_search", "arguments": {"query": "BETA_UNIQUE_CONST", "top_k": 4}},
                    })["result"]["content"][0]["text"])
                    assert any("beta.py" in h["rel_path"] for h in s_b["hits"])

                    # Switch root via roots/list_changed to repo_c -> LRU cap=2 evicts oldest!
                    mcp_u.handle_message({
                        "jsonrpc": "2.0",
                        "method": "notifications/roots/list_changed",
                        "params": {"roots": [{"uri": repo_c.as_uri(), "name": "repo_c"}]},
                    })
                    s_c = json.loads(mcp_u.handle_message({
                        "jsonrpc": "2.0", "id": 12, "method": "tools/call",
                        "params": {"name": "kvhawk_search", "arguments": {"query": "GAMMA_UNIQUE_CONST", "top_k": 4}},
                    })["result"]["content"][0]["text"])
                    assert any("gamma.py" in h["rel_path"] for h in s_c["hits"])

                    raw_uds = UnixSocketKVHawkClient(sock_p)
                    assert raw_uds.request("GET", "/v1/health")["ok"] is True
                    ws_list = raw_uds.request("GET", "/v1/workspaces")
                    assert ws_list["multi_workspace"] is True
                    assert len(ws_list["workspaces"]) <= 2
                finally:
                    usrv.shutdown()
                    usrv.server_close()
    finally:
        mux.close_all()


def test_multiplexer_concurrent_borrow_eviction_custom_ns_dense_and_read_isolation(tmp_path: Path):
    # 1) Custom root namespace & mount_cartridge directory dense scoring (never hardcoded to "default")
    r_custom = tmp_path / "custom_repo"
    r_custom.mkdir()
    (r_custom / "alpha.py").write_text("def alpha_custom_symbol():\n    return 42\n", encoding="utf-8")
    r_mount = tmp_path / "mount_repo"
    r_mount.mkdir()
    (r_mount / "beta.py").write_text("def beta_mounted_symbol():\n    return 99\n", encoding="utf-8")

    ws_ns = KVHawkWorkspace(
        repo_path=r_custom,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        namespace="custom_root",
    )
    try:
        ws_ns.mount_cartridge("sec", r_mount, namespace="secondary")
        assert ws_ns._cpu_dense is not None
        d_root = ws_ns._cpu_dense.score("alpha_custom_symbol", set(), top_k=5, namespaces={"custom_root"})
        d_sec = ws_ns._cpu_dense.score("beta_mounted_symbol", set(), top_k=5, namespaces={"secondary"})
        assert d_root, "Expected dense hits for custom non-default root namespace"
        assert d_sec, "Expected dense hits for mount_cartridge directory namespace"

        # find_symbol must honor namespace scoping cleanly
        sym_sec = ws_ns.find_symbol("beta_mounted_symbol", namespace="secondary")
        assert sym_sec["n_matches"] >= 1
        assert all(h["namespace"] == "secondary" for h in sym_sec["hits"])
        assert ws_ns.find_symbol("beta_mounted_symbol", namespace="custom_root")["n_matches"] == 0
    finally:
        ws_ns.close()

    # 2) read_file_span must never frankenstein-merge lines across namespaces or glue chunk boundaries
    r1 = tmp_path / "iso1"
    r1.mkdir()
    (r1 / "README.md").write_text("NS1_L1\nNS1_L2\nNS1_L3\nNS1_L4\n", encoding="utf-8")
    r2 = tmp_path / "iso2"
    r2.mkdir()
    (r2 / "README.md").write_text("NS2_L1\nNS2_L2\n", encoding="utf-8")
    store = KVImageStore(tmp_path / "iso_store")
    store.build_image(r1, "iso1:v1", mode="lexical")
    store.build_image(r2, "iso2:v1", mode="lexical")
    ws_iso = KVHawkWorkspace(repo_path=None, mode="lexical")
    try:
        ws_iso.mount_image("m1", "iso1:v1", namespace="ns1", store_dir=store.root)
        ws_iso.mount_image("m2", "iso2:v1", namespace="ns2", store_dir=store.root)
        rd = ws_iso.read_file_span("README.md", line_start=1, line_end=10)
        assert rd["namespace"] in ("ns1", "ns2")
        assert set(rd.get("matching_namespaces", [])) == {"ns1", "ns2"}
        # Every returned line must come strictly from the single chosen namespace!
        prefix = "NS1_" if rd["namespace"] == "ns1" else "NS2_"
        assert all(ln.startswith(prefix) for ln in rd["text"].splitlines())
    finally:
        ws_iso.close()

    # 3) Concurrent WorkspaceMultiplexer borrow() vs LRU eviction never closes an in-flight workspace
    repos = []
    for i in range(4):
        rp = tmp_path / f"mux_r{i}"
        rp.mkdir()
        (rp / "mod.py").write_text(f"def mux_fn_{i}():\n    return {i}\n", encoding="utf-8")
        repos.append(rp)

    mux = WorkspaceMultiplexer(
        cache_root=tmp_path / "mux_concurrent_cache",
        max_workspaces=2,
        ws_kwargs={"mode": "lexical", "ast_chunking": True},
    )
    entered = threading.Event()
    release = threading.Event()
    errors: list[Exception] = []

    def _holder():
        try:
            with mux.borrow(repos[0]) as ws0:
                entered.set()
                release.wait(timeout=5.0)
                # Must still be live and searchable even after repos[1..3] triggered LRU eviction!
                res = ws0.locate("mux_fn_0", top_k=3)
                assert any("mod.py" in h["rel_path"] for h in res["hits"])
        except Exception as exc:
            errors.append(exc)

    try:
        t = threading.Thread(target=_holder)
        t.start()
        assert entered.wait(timeout=5.0)
        # Force LRU evictions while repos[0] is actively borrowed
        with mux.borrow(repos[1]) as ws1:
            assert ws1.locate("mux_fn_1", top_k=2)["hits"]
        with mux.borrow(repos[2]) as ws2:
            assert ws2.locate("mux_fn_2", top_k=2)["hits"]
        with mux.borrow(repos[3]) as ws3:
            assert ws3.locate("mux_fn_3", top_k=2)["hits"]
        release.set()
        t.join(timeout=5.0)
        assert not errors, f"Concurrent borrow/eviction failed: {errors}"
        assert len(mux.list_workspaces()) <= 2
        assert len(mux._evicted_pending) == 0
    finally:
        mux.close_all()

    # 4) kvhawk_graph hard <10 KB wire cap holds even when seeds itself is huge
    big_graph = {
        "direction": "both",
        "depth": 1,
        "include_text": False,
        "seeds": [
            {"rank": i + 1, "block_id": i, "rel_path": f"deep/nested/module/path_{i:03d}/very_long_filename.py", "line_start": i * 10, "line_end": i * 10 + 9, "namespace": "alpha", "score": 10.0}
            for i in range(60)
        ],
        "neighbors": [
            {"rank": i + 1, "block_id": 100 + i, "rel_path": f"deep/nested/neighbor/path_{i:03d}/handler.py", "line_start": 1, "line_end": 10, "namespace": "alpha", "score": 1.0}
            for i in range(40)
        ],
        "edges": [
            {"from_bid": i, "to_bid": 100 + i, "type": "calls", "from_file": f"deep/nested/module/path_{i:03d}/very_long_filename.py", "from_symbol": f"sym_{i}", "to_file": f"deep/nested/neighbor/path_{i:03d}/handler.py", "to_symbol": f"nbr_{i}"}
            for i in range(40)
        ],
    }

    class _FakeGraphBackend:
        def graph_neighbors(self, **kwargs):
            return big_graph

    mcp_cap = MCPServer(_FakeGraphBackend(), profile="agent")
    cap_txt = mcp_cap.handle_message({
        "jsonrpc": "2.0", "id": 99, "method": "tools/call",
        "params": {"name": "kvhawk_graph", "arguments": {"rel_path": "x.py"}},
    })["result"]["content"][0]["text"]
    assert len(cap_txt.encode("utf-8")) <= 9600, f"Slim kvhawk_graph exceeded cap: {len(cap_txt.encode('utf-8'))} B"


def test_zero_gpu_imports_phase1_phase3():
    for mod in ("torch", "transformers", "triton"):
        assert mod not in sys.modules, f"GPU dependency leaked: {mod}"
