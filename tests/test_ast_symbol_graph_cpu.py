"""CPU verification tests for Item 5: Tree-sitter AST chunking & SymbolGraphIndex."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from kvhawk.ast_chunker import HAS_TREE_SITTER, chunk_file_ast
from kvhawk.mcp_server import MCPServer, _RemoteKVHawkClient
from kvhawk.server import create_server
from kvhawk.workspace import KVHawkWorkspace, _RegexVocabTokenizer, _chunk_file_lines_with_bodies


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _init_git(repo: Path, branch: str = "master") -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", branch, str(repo)], check=True, capture_output=True, text=True)
    _git(repo, "config", "user.name", "KVHawk AST Test")
    _git(repo, "config", "user.email", "ast@kvhawk.local")


def test_multilang_ast_chunking_no_torn_symbols_and_fallback():
    assert HAS_TREE_SITTER is True
    tok = _RegexVocabTokenizer()

    c_src = """#ifndef TEST_RING_H
#define TEST_RING_H
#include "spin.h"

struct lock_ring {
    int head;
    int tail;
    int capacity;
};

static inline int acquire_lock(struct lock_ring *r, int mask) {
    int cur = r->head;
    if ((cur & mask) == 0) {
        r->head = cur + 1;
        return 1;
    }
    return 0;
}

static inline void release_lock(struct lock_ring *r) {
    int tail = r->tail;
    r->tail = tail + 1;
}
#endif
"""
    c_chunks, c_ok = chunk_file_ast("include/test_ring.h", c_src, tok, 84, _chunk_file_lines_with_bodies)
    assert c_ok is True and len(c_chunks) >= 3
    by_sym = {c.symbol_name: c for c in c_chunks if c.symbol_name}
    assert "acquire_lock" in by_sym
    assert "release_lock" in by_sym
    # Complete function bodies must remain untorn inside their AST chunks
    assert "return 1;" in by_sym["acquire_lock"].text and "static inline int acquire_lock" in by_sym["acquire_lock"].text
    assert "static inline void release_lock" in by_sym["release_lock"].text
    assert by_sym["acquire_lock"].ast_kind == "function_definition"
    assert "spin.h" in by_sym["acquire_lock"].imports

    py_src = """from core.ledger import post_entry

class PaymentEngine:
    def authorize_card(self, amount: int, currency: str) -> bool:
        if amount <= 0:
            return False
        limit = 100000
        fee = (amount * 29) // 1000
        total = amount + fee
        return total <= limit

    def settle_batch(self, batch_id: int) -> int:
        settled = post_entry(batch_id)
        checksum = settled ^ 0x55aa
        return checksum
"""
    py_chunks, py_ok = chunk_file_ast("billing/engine.py", py_src, tok, 96, _chunk_file_lines_with_bodies)
    assert py_ok is True and len(py_chunks) >= 2
    py_syms = {c.symbol_name: c for c in py_chunks}
    assert "authorize_card" in py_syms and "settle_batch" in py_syms
    assert py_syms["authorize_card"].enclosing_scope == "PaymentEngine"
    assert py_syms["settle_batch"].enclosing_scope == "PaymentEngine"
    assert "post_entry" in py_syms["settle_batch"].references

    ts_src = """import { Session } from "./session";
export class OrderRouter {
    routeOrder(s: Session): string { return s.token; }
}
export function helperRoute(id: string): string { return id; }
"""
    ts_chunks, ts_ok = chunk_file_ast("web/router.ts", ts_src, tok, 256, _chunk_file_lines_with_bodies)
    assert ts_ok is True
    assert any("OrderRouter" in c.defined_symbols or "routeOrder" in c.defined_symbols for c in ts_chunks)

    rs_src = """use crate::net::Socket;
pub struct Frame { len: u32 }
impl Frame {
    pub fn parse_header(&self) -> Socket { Socket::new() }
}
"""
    rs_chunks, rs_ok = chunk_file_ast("src/frame.rs", rs_src, tok, 256, _chunk_file_lines_with_bodies)
    assert rs_ok is True
    assert any("Frame" in c.defined_symbols or "parse_header" in c.defined_symbols for c in rs_chunks)

    go_src = """package net
import "sync"
type RingBuf struct { mu sync.Mutex }
func (r *RingBuf) Push(v int) int { return v + 1 }
"""
    go_chunks, go_ok = chunk_file_ast("pkg/ring.go", go_src, tok, 256, _chunk_file_lines_with_bodies)
    assert go_ok is True
    assert any("Push" in c.defined_symbols or "RingBuf" in c.defined_symbols for c in go_chunks)

    txt_chunks, txt_ok = chunk_file_ast("NOTES.txt", "plain documentation line\nsecond line\n", tok, 128, _chunk_file_lines_with_bodies)
    assert txt_ok is False and len(txt_chunks) == 1


def test_cross_file_symbol_graph_include_import_and_multihop(tmp_path: Path):
    repo = tmp_path / "graph_repo"
    (repo / "include").mkdir(parents=True)
    (repo / "src").mkdir()
    (repo / "drivers").mkdir()
    (repo / "core").mkdir()
    (repo / "api").mkdir()

    (repo / "include" / "spin.h").write_text(
        "#pragma once\nstatic inline int spin_try_acquire(int *slot) {\n    return *slot == 0;\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "lock_ops.c").write_text(
        "#include \"spin.h\"\nint dispatch_queue_lock(int *q) {\n    return spin_try_acquire(q);\n}\n",
        encoding="utf-8",
    )
    (repo / "drivers" / "queue_mgr.c").write_text(
        "#include \"lock_ops.h\"\nint nvme_submit_work(int *q) {\n    return dispatch_queue_lock(q);\n}\n",
        encoding="utf-8",
    )
    (repo / "core" / "signer.py").write_text(
        "def verify_ed25519(sig_bytes: bytes) -> bool:\n    return len(sig_bytes) == 64\n",
        encoding="utf-8",
    )
    (repo / "api" / "auth.py").write_text(
        "from core.signer import verify_ed25519\n\ndef handle_login(tok: bytes) -> bool:\n    return verify_ed25519(tok)\n",
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test", ast_chunking=True)
    try:
        st = ws.stats()
        assert st["ast_chunking"] is True
        assert st["ast_parsed_files"] == 5
        assert st["n_symbols"] >= 5
        assert st["n_graph_edges"] >= 3

        sym_res = ws.find_symbol("dispatch_queue_lock")
        assert sym_res["n_matches"] >= 1
        assert sym_res["hits"][0]["rel_path"] == "src/lock_ops.c"
        assert sym_res["hits"][0]["symbol_name"] == "dispatch_queue_lock"
        assert sym_res["hits"][0]["edge_ids"]

        gn_out = ws.graph_neighbors(symbol="dispatch_queue_lock", direction="out", depth=1)
        assert any(h["rel_path"] == "include/spin.h" for h in gn_out["neighbors"])

        gn_in = ws.graph_neighbors(symbol="dispatch_queue_lock", direction="in", depth=1)
        assert any(h["rel_path"] == "drivers/queue_mgr.c" for h in gn_in["neighbors"])

        gn_2hop = ws.graph_neighbors(symbol="nvme_submit_work", direction="out", depth=2)
        paths_2hop = {h["rel_path"] for h in gn_2hop["neighbors"]}
        assert "src/lock_ops.c" in paths_2hop
        assert "include/spin.h" in paths_2hop

        # Zero-keyword multi-hop retrieval: locate with expand_graph pulls callee core/signer.py cleanly
        loc_exp = ws.locate("handle_login", top_k=4, expand_graph=True)
        hit_paths = [h["rel_path"] for h in loc_exp["hits"]]
        assert "api/auth.py" in hit_paths
        assert "core/signer.py" in hit_paths

        sel = ws.select_blocks("handle_login", candidate_blocks=6, max_selected=3, expand_graph=True)
        assert any("api/auth.py -> core/signer.py" in d for d in sel["dependencies"])
    finally:
        ws.close()


def test_ast_symbol_graph_mmap_cold_reload_and_chunker_invalidation(tmp_path: Path):
    repo = tmp_path / "ast_mmap_1220"
    (repo / "include").mkdir(parents=True)
    (repo / "include" / "common_ops.h").write_text(
        "#pragma once\nstatic inline int shared_crc_step(int x) { return x ^ 0x5a; }\n",
        encoding="utf-8",
    )
    for i in range(1220):
        sub = repo / f"mod_{i // 100:02d}"
        sub.mkdir(exist_ok=True)
        if i == 777:
            body = "#include \"common_ops.h\"\nstatic inline int fn_0777(int v) {\n    return shared_crc_step(v + 777);\n}\n"
        else:
            body = f"static inline int fn_{i:04d}(int v) {{ return v + {i}; }}\n"
        (sub / f"unit_{i:04d}.h").write_text(body, encoding="utf-8")

    cache = tmp_path / "ast_cache"
    ws1 = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        cache_dir=cache,
        ast_chunking=True,
    )
    try:
        st1 = ws1.stats()
        assert st1["ast_parsed_files"] >= 1220
        assert st1["n_symbols"] >= 1220
        assert st1["n_graph_edges"] >= 1
    finally:
        ws1.close()

    ws2 = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        cache_dir=cache,
        ast_chunking=True,
    )
    try:
        st2 = ws2.stats()
        assert st2["loaded_from_mmap"] is True
        assert st2["reencoded_files"] == 0
        cold_limit_ms = 500.0 if os.environ.get("CI") else 50.0
        assert st2["cold_reload_ms"] < cold_limit_ms, f"AST cold mmap reload too slow: {st2['cold_reload_ms']}ms"
        assert st2["n_symbols"] >= 1220

        fs = ws2.find_symbol("fn_0777")
        assert fs["n_matches"] == 1
        assert fs["hits"][0]["symbol_name"] == "fn_0777"
        assert fs["hits"][0]["edge_ids"]

        gn = ws2.graph_neighbors(symbol="fn_0777", direction="both", depth=1)
        assert any(n["rel_path"] == "include/common_ops.h" for n in gn["neighbors"])
        gn_rev = ws2.graph_neighbors(symbol="shared_crc_step", direction="in", depth=1)
        assert any(n["symbol_name"] == "fn_0777" for n in gn_rev["neighbors"])
    finally:
        ws2.close()

    # Toggling ast_chunking=False must invalidate manifest cleanly via chunker_version mismatch
    ws3 = KVHawkWorkspace(
        repo_path=repo,
        mode="lexical",
        persist=True,
        cache_dir=cache,
        ast_chunking=False,
    )
    try:
        assert ws3.loaded_from_mmap is False
        man = json.loads((cache / "cache_manifest.json").read_text(encoding="utf-8"))
        assert man["chunker_version"] == "line_v1"
    finally:
        ws3.close()


def test_git_branch_pop_layer_and_patch_symbol_graph_consistency(tmp_path: Path):
    repo = tmp_path / "git_graph"
    _init_git(repo, branch="master")
    (repo / "common.py").write_text("def base_helper(v: int) -> int:\n    return v + 1\n", encoding="utf-8")
    (repo / "v1.py").write_text("from common import base_helper\ndef LEGACY_GRAPH_FN(v: int) -> int:\n    return base_helper(v)\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "master base")

    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        git_layers=True,
        ast_chunking=True,
    )
    try:
        assert ws.find_symbol("LEGACY_GRAPH_FN")["n_matches"] == 1

        _git(repo, "checkout", "-b", "feat-graph")
        (repo / "v1.py").unlink()
        (repo / "v2.py").write_text("from common import base_helper\ndef MODERN_GRAPH_FN(v: int) -> int:\n    return base_helper(v) * 2\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "replace v1 with v2")

        ws.sync_git_state(allow_background_compact=False)
        assert ws.find_symbol("LEGACY_GRAPH_FN")["n_matches"] == 0
        assert ws.find_symbol("MODERN_GRAPH_FN")["n_matches"] == 1
        gn_feat = ws.graph_neighbors(symbol="MODERN_GRAPH_FN", direction="out", depth=1)
        assert any(n["rel_path"] == "common.py" for n in gn_feat["neighbors"])

        # Switch back to master -> O(1) pop_layer must purge MODERN_GRAPH_FN and restore LEGACY_GRAPH_FN
        _git(repo, "checkout", "master")
        ws.sync_git_state(allow_background_compact=False)
        assert ws.find_symbol("MODERN_GRAPH_FN")["n_matches"] == 0
        assert ws.find_symbol("LEGACY_GRAPH_FN")["n_matches"] == 1

        # Live patch_file swaps old_helper -> new_helper in symbol graph cleanly
        (repo / "common.py").write_text("def new_helper_sym(v: int) -> int:\n    return v + 9\n", encoding="utf-8")
        ws.patch_file("common.py")
        assert ws.find_symbol("base_helper")["n_matches"] == 0
        assert ws.find_symbol("new_helper_sym")["n_matches"] == 1
    finally:
        ws.close()


def test_namespace_graph_isolation_mcp_http_and_zero_torch(tmp_path: Path):
    repo_core = tmp_path / "core_repo"
    repo_bill = tmp_path / "bill_repo"
    repo_core.mkdir()
    repo_bill.mkdir()
    (repo_core / "core_util.py").write_text("def core_leaf():\n    return 1\n", encoding="utf-8")
    (repo_core / "entry.py").write_text("from core_util import core_leaf\ndef init_context():\n    return core_leaf()\n", encoding="utf-8")
    (repo_bill / "bill_util.py").write_text("def bill_leaf():\n    return 2\n", encoding="utf-8")
    (repo_bill / "entry.py").write_text("from bill_util import bill_leaf\ndef init_context():\n    return bill_leaf()\n", encoding="utf-8")

    ws = KVHawkWorkspace(repo_path=repo_core, mode="hybrid_cpu", dense_model="hash_int8_test", namespace="core", ast_chunking=True)
    srv = create_server(ws, host="127.0.0.1", port=0, api_token="ast-token-123")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        ws.mount_repo("billing", repo_bill)

        core_syms = ws.find_symbol("init_context", namespace="core")["hits"]
        assert len(core_syms) == 1 and core_syms[0]["namespace"] == "core"
        bill_gn = ws.graph_neighbors(symbol="init_context", namespace="billing", direction="out", depth=1)
        assert bill_gn["neighbors"] and all(n["namespace"] == "billing" for n in bill_gn["neighbors"])
        assert any("bill_util.py" in n["rel_path"] for n in bill_gn["neighbors"])
        assert not any("core_util.py" in n["rel_path"] for n in bill_gn["neighbors"])

        remote = _RemoteKVHawkClient(f"http://127.0.0.1:{port}", api_token="ast-token-123")
        mcp = MCPServer(remote)
        tools = {t["name"] for t in mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
        assert {"kvhawk_symbol", "kvhawk_graph", "kvhawk_search", "kvhawk_status"} <= tools

        r_sym = mcp.handle_message({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "kvhawk_symbol", "arguments": {"name": "init_context", "namespace": "core"}},
        })
        assert not r_sym["result"]["isError"]
        sym_pay = json.loads(r_sym["result"]["content"][0]["text"])
        assert sym_pay["n_matches"] == 1 and sym_pay["hits"][0]["namespace"] == "core"

        r_gr = mcp.handle_message({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "kvhawk_graph", "arguments": {"symbol": "init_context", "direction": "out", "depth": 1, "namespace": "billing"}},
        })
        assert not r_gr["result"]["isError"]
        gr_pay = json.loads(r_gr["result"]["content"][0]["text"])
        assert any("bill_util.py" in n["rel_path"] for n in gr_pay["neighbors"])

        loc_rem = remote.locate("init_context", top_k=4, namespace="core", expand_graph=True)
        assert any("core_util.py" in h["rel_path"] for h in loc_rem["hits"])
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()

    # Subprocess verification: Tree-sitter AST + SymbolGraphIndex + mmap + MCP executes with ZERO PyTorch
    script = """
import json, sys, tempfile
from pathlib import Path
from kvhawk import KVHawkWorkspace, HAS_TREE_SITTER, AstChunk, chunk_file_ast, SymbolGraphIndex
from kvhawk.mcp_server import MCPServer

assert HAS_TREE_SITTER is True
with tempfile.TemporaryDirectory() as td:
    rp = Path(td) / "repo"
    rp.mkdir()
    (rp / "lib.py").write_text("def leaf_calc(n):\\n    return n * 3\\n", encoding="utf-8")
    (rp / "main.py").write_text("from lib import leaf_calc\\ndef top_entry(n):\\n    return leaf_calc(n)\\n", encoding="utf-8")
    cd = Path(td) / "cache"
    ws1 = KVHawkWorkspace(repo_path=rp, mode="hybrid_cpu", dense_model="hash_int8_test", persist=True, cache_dir=cd, ast_chunking=True)
    ws1.close()
    ws2 = KVHawkWorkspace(repo_path=rp, mode="hybrid_cpu", dense_model="hash_int8_test", persist=True, cache_dir=cd, ast_chunking=True)
    assert ws2.loaded_from_mmap is True
    srv = MCPServer(ws2)
    res = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "kvhawk_graph", "arguments": {"symbol": "top_entry", "direction": "out"}}})
    pay = json.loads(res["result"]["content"][0]["text"])
    assert any(n["rel_path"] == "lib.py" for n in pay["neighbors"])
    ws2.close()

for mod in ("torch", "transformers", "triton"):
    assert mod not in sys.modules, f"Forbidden module imported: {mod}"
print("AST_ZERO_TORCH_OK")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True)
    assert "AST_ZERO_TORCH_OK" in proc.stdout


def test_minified_js_bundle_guard_skips_fast_without_oom():
    import time

    tok = _RegexVocabTokenizer()
    # Mimic webpack / swagger-ui-bundle.js: hundreds of KB on a single line
    minified = "function a(x){return x+1;}" * 8000  # ~208 KB, 1 line
    t0 = time.perf_counter()
    chunks, ast_ok = chunk_file_ast(
        "static/swagger-ui-bundle.js",
        minified,
        tok,
        128,
        _chunk_file_lines_with_bodies,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert ast_ok is False
    assert chunks == []
    assert dt_ms < 250.0, f"Minified JS guard too slow: {dt_ms:.1f}ms"

    # Normal multiline JS still parses via Tree-sitter cleanly
    normal_js = (
        "export function computeScore(a, b) {\n"
        "  return a * 2 + b;\n"
        "}\n"
    )
    ok_chunks, ok_flag = chunk_file_ast(
        "web/score.js",
        normal_js,
        tok,
        128,
        _chunk_file_lines_with_bodies,
    )
    assert ok_flag is True
    assert any("computeScore" in c.defined_symbols for c in ok_chunks)


def test_large_python_class_header_indexed_and_subtree_graph_priority(tmp_path: Path):
    # Verify large classes (>pay_budget) emit a class_definition header block (with docstring)
    # so find_symbol/graph_neighbors resolve class names directly and inbound callers trace cleanly.
    repo = tmp_path / "class_graph_repo"
    (repo / "alpha").mkdir(parents=True)
    (repo / "beta").mkdir(parents=True)

    methods = "\n".join(
        f"    def step_{i}(self, x: int) -> int:\n"
        f"        val = x + {i}\n"
        f"        return val * 2\n"
        for i in range(18)
    )
    (repo / "alpha" / "storage.py").write_text(
        "# License banner\n"
        "class MegaStorageEngine:\n"
        '    """Advisory file lock and mmap storage coordinator."""\n\n'
        + methods,
        encoding="utf-8",
    )
    (repo / "alpha" / "caller.py").write_text(
        "from alpha.storage import MegaStorageEngine\n\n"
        "def run_storage_job() -> int:\n"
        "    eng = MegaStorageEngine()\n"
        "    return eng.step_1(5)\n",
        encoding="utf-8",
    )
    (repo / "beta" / "unrelated.py").write_text(
        "class MegaStorageEngine:\n"
        '    """Shadow symbol in separate top-level subtree."""\n'
        "    def step_1(self, x: int) -> int:\n"
        "        return x\n",
        encoding="utf-8",
    )
    (repo / "alpha" / "helper.py").write_text(
        "from alpha.caller import run_storage_job\n\n"
        "def entry_dispatch() -> int:\n"
        "    return run_storage_job()\n",
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test", ast_chunking=True)
    try:
        hits = ws.find_symbol("MegaStorageEngine")["hits"]
        assert hits, "Expected large class header MegaStorageEngine to be indexed in SymbolGraphIndex"
        assert any(
            h["rel_path"] == "alpha/storage.py" and h.get("ast_kind") == "class_definition"
            for h in hits
        )
        gn_in = ws.graph_neighbors(symbol="MegaStorageEngine", direction="in", depth=2)
        in_paths = [n["rel_path"] for n in gn_in["neighbors"]]
        assert "alpha/caller.py" in in_paths
        # Outbound callers from alpha/helper.py prioritize same-subtree alpha/caller.py over beta/
        gn_out = ws.graph_neighbors(symbol="entry_dispatch", direction="out", depth=2)
        out_paths = [n["rel_path"] for n in gn_out["neighbors"]]
        assert "alpha/caller.py" in out_paths and "alpha/storage.py" in out_paths
    finally:
        ws.close()


def test_future_annotations_container_boundary_bleed_filter_and_graph_expansion(tmp_path: Path):
    assert HAS_TREE_SITTER is True
    repo = tmp_path / "graph_hygiene_repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "transformers" / "src" / "transformers").mkdir(parents=True)
    (repo / "llama.cpp" / "src").mkdir(parents=True)
    (repo / "vllm" / "src" / "vllm").mkdir(parents=True)

    (repo / "README.md").write_text(
        "# KVStore Architecture\n\n"
        "See `src/pkg/lock_store.py` and `annotations` helper for mmap lock synchronization.\n",
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "boot_helper.py").write_text(
        "from __future__ import annotations\n\n"
        "def helper_only() -> str:\n"
        "    return 'helper'\n",
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "caller_replace.py").write_text(
        "from pkg.lock_store import tiny_replace\n\n"
        "def run_unrelated_replace(p: str) -> str:\n"
        "    return tiny_replace(p)\n",
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "lock_store.py").write_text(
        "from __future__ import annotations\n\n"
        "def tiny_hash(b: bytes) -> int:\n"
        "    return len(b)\n\n"
        "def tiny_replace(p: str) -> str:\n"
        "    return p.strip()\n\n"
        "class MiniFileLock:\n"
        '    """Cross-process advisory file lock for mmap stores."""\n\n'
        "    def __init__(self, path: str):\n"
        "        self.path = path\n\n"
        "    def acquire_lock(self) -> bool:\n"
        "        return True\n",
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "lock_user.py").write_text(
        "from pkg.lock_store import MiniFileLock\n\n"
        "def use_mmap_lock() -> bool:\n"
        "    lk = MiniFileLock('x')\n"
        "    return lk.acquire_lock()\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_lock_store.py").write_text(
        "from pkg.lock_store import MiniFileLock\n\n"
        "def test_lock_roundtrip():\n"
        "    assert MiniFileLock('y').acquire_lock() is True\n",
        encoding="utf-8",
    )
    # Multi-repo umbrella files under distinct non-std top dirs (depth >= 2)
    (repo / "transformers" / "src" / "transformers" / "utils.py").write_text(
        "def helper_u() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    (repo / "transformers" / "src" / "transformers" / "kv_cache.py").write_text(
        "from .utils import helper_u\n\n"
        "def evict_cached_blocks(blocks: list[int]) -> list[int]:\n"
        "    return blocks[helper_u():]\n",
        encoding="utf-8",
    )
    (repo / "transformers" / "src" / "transformers" / "runner.py").write_text(
        "from transformers.kv_cache import evict_cached_blocks\n\n"
        "def step_decode(b: list[int]) -> list[int]:\n"
        "    return evict_cached_blocks(b)\n",
        encoding="utf-8",
    )
    (repo / "llama.cpp" / "src" / "utils.h").write_text(
        "static inline int llama_util_noop(int x) { return x; }\n",
        encoding="utf-8",
    )
    (repo / "llama.cpp" / "src" / "llama_kv.cpp").write_text(
        "static int evict_cached_blocks(int n) { return n > 0 ? n - 1 : 0; }\n"
        "int llama_step(int n) { return evict_cached_blocks(n); }\n",
        encoding="utf-8",
    )
    (repo / "vllm" / "src" / "vllm" / "utils.py").write_text(
        "def vllm_util_noop(x: int) -> int:\n    return x\n",
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test", ast_chunking=True)
    try:
        # 1) `from __future__ import annotations` must NOT pollute symbol_to_bids or symbol_name
        assert "annotations" not in ws._sym_graph.symbol_to_bids
        for bm in ws.blocks.values():
            assert bm.symbol_name != "annotations"
            assert bm.ast_kind != "future_import_statement" or bm.symbol_name == ""

        # 2) Class header after small functions stays a separate class_definition chunk and graph seed
        gn_lock = ws.graph_neighbors(symbol="MiniFileLock", direction="in", depth=1)
        assert gn_lock["seeds"], "Expected MiniFileLock seed"
        seed0 = gn_lock["seeds"][0]
        assert seed0["symbol_name"] == "MiniFileLock"
        assert seed0["ast_kind"] == "class_definition"
        in_paths = {n["rel_path"] for n in gn_lock["neighbors"]}
        assert "src/pkg/lock_user.py" in in_paths
        assert "tests/test_lock_store.py" in in_paths
        assert "src/pkg/caller_replace.py" not in in_paths

        # 3) Multi-repo umbrella bleed filter keeps pre-existing cross-subproject edges & generic basename imports out
        tf_bids = ws._sym_graph.symbol_to_bids["evict_cached_blocks"]
        tf_seed = next(b for b in tf_bids if ws.blocks[b].rel_path.startswith("transformers/"))
        llama_bid = next(b for b in tf_bids if ws.blocks[b].rel_path.startswith("llama.cpp/"))
        llama_util_bid = next(iter(ws._sym_graph.symbol_to_bids["llama_util_noop"]))
        vllm_util_bid = next(iter(ws._sym_graph.symbol_to_bids["vllm_util_noop"]))
        resolved_imps = ws._sym_graph._resolve_import_targets(
            "default", "transformers/src/transformers/kv_cache.py", ("utils",),
        )
        assert resolved_imps and all(p.startswith("transformers/") for p in resolved_imps)
        ws._sym_graph._set_out_edges(
            tf_seed,
            (*ws._sym_graph.get_out_edges(tf_seed), llama_bid, llama_util_bid, vllm_util_bid),
        )
        # Explicitly verify transformers seed does not pull llama.cpp or vllm despite injected edges
        disc_tf, _ = ws._sym_graph.neighbors([tf_seed], tombstones=set(), direction="both", depth=1, max_nodes=12)
        disc_paths = {ws.blocks[b].rel_path for b in disc_tf}
        assert "transformers/src/transformers/runner.py" in disc_paths
        assert all(not p.startswith(("llama.cpp/", "vllm/")) for p in disc_paths)
        gn_step = ws.graph_neighbors(symbol="step_decode", direction="both", depth=2)
        assert all(not n["rel_path"].startswith(("llama.cpp/", "vllm/")) for n in gn_step["neighbors"])

        # 4) expand_graph=True skips markdown / future_import seeds & boilerplate neighbors
        loc_doc = ws.locate("KVStore Architecture mmap lock synchronization annotations", top_k=4, expand_graph=True)
        hit_kinds = [h.get("ast_kind") for h in loc_doc["hits"]]
        hit_syms = [h.get("symbol_name") for h in loc_doc["hits"]]
        assert "future_import_statement" not in hit_kinds
        assert "annotations" not in hit_syms
    finally:
        ws.close()


def test_nl_query_classification_skip_idents_and_neural_nl_fusion(tmp_path: Path):
    from kvhawk.workspace import _classify_search_query

    # 1) Query classification cleanly separates conceptual NL prose from code/symbol queries
    is_nl, wants_docs, lex_q, strong_syms = _classify_search_query(
        "how does the HTTP server reject oversized request bodies",
        [(42, 7.0, "request")],
    )
    assert is_nl is True and wants_docs is False and strong_syms == []
    assert "how" not in lex_q.split() and "does" not in lex_q.split() and "the" not in lex_q.split()

    is_nl2, _, _, syms2 = _classify_search_query("B-tree page split locking _bt_split", [])
    assert is_nl2 is False and syms2 == []

    is_nl3, _, _, syms3 = _classify_search_query("OCIRegistryClient pull push digest", [(7, 7.0, "OCIRegistryClient")])
    assert is_nl3 is False and syms3 == [(7, 7.0)]

    is_nl4, wants_docs4, _, _ = _classify_search_query("how does the README documentation explain architecture setup", [])
    assert is_nl4 is True and wants_docs4 is True

    # 2) Generic method names like .get() do NOT link unrelated modules across the symbol graph
    repo = tmp_path / "nl_fusion_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "README.md").write_text(
        "# Release Notes\n\n"
        "HTTP server concurrent process mmap files request bodies lock documentation.\n",
        encoding="utf-8",
    )
    (repo / "src" / "blob_store.py").write_text(
        "def get(key: str) -> str:\n"
        "    return key\n\n"
        "class ContentBlobCache:\n"
        "    def load_blob(self, key: str) -> str:\n"
        "        return key\n",
        encoding="utf-8",
    )
    (repo / "src" / "http_srv.py").write_text(
        "def read_payload(headers: dict, max_bytes: int) -> str:\n"
        "    val = headers.get('Content-Length')\n"
        "    if max_bytes > 0 and val and int(val) > max_bytes:\n"
        "        raise RuntimeError('PayloadTooLargeError')\n"
        "    return str(val or '')\n",
        encoding="utf-8",
    )
    (repo / "src" / "lock_mgr.py").write_text(
        "class CacheFileLock:\n"
        '    """Cross-process advisory file lock preventing mmap corruption."""\n'
        "    def acquire(self) -> bool:\n"
        "        return True\n",
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test", ast_chunking=True)
    try:
        read_bid = ws._sym_graph.symbol_to_bids["read_payload"]
        get_bids = ws._sym_graph.symbol_to_bids["get"]
        for rb in read_bid:
            for gb in get_bids:
                assert gb not in ws._sym_graph.get_out_edges(rb)

        # 3) Simulated neural regime ranks dense conceptual winner above doc/markdown hit
        ws._embedder.is_hash_test = False
        lock_bid = next(iter(ws._sym_graph.symbol_to_bids["CacheFileLock"]))
        http_bid = next(iter(ws._sym_graph.symbol_to_bids["read_payload"]))
        readme_bid = next(b for b, bm in ws.blocks.items() if bm.rel_path == "README.md")
        other_bids = [b for b in ws.blocks if b not in (lock_bid, http_bid, readme_bid)]

        def _fake_dense_score(q_str: str, tombstones: set[int], top_k: int = 64, **_kw):
            q_low = q_str.lower()
            if "mmap" in q_low:
                order = [lock_bid, readme_bid, http_bid, *other_bids]
                scs = [0.48, 0.41, 0.22] + [0.10] * len(other_bids)
            else:
                order = [http_bid, readme_bid, lock_bid, *other_bids]
                scs = [0.45, 0.30, 0.15] + [0.10] * len(other_bids)
            return [(sc, b) for sc, b in zip(scs, order) if b not in tombstones][:top_k]

        ws._cpu_dense.score = _fake_dense_score  # type: ignore[method-assign]
        res_lock = ws.locate("prevent concurrent processes from corrupting mmap files", top_k=3, expand_graph=True)
        assert res_lock["hits"][0]["rel_path"] == "src/lock_mgr.py"
        assert res_lock["hits"][0]["symbol_name"] == "CacheFileLock"

        res_http = ws.locate("how does the HTTP server reject oversized request bodies", top_k=3, expand_graph=True)
        assert res_http["hits"][0]["rel_path"] == "src/http_srv.py"
        assert res_http["hits"][0]["symbol_name"] == "read_payload"
    finally:
        ws.close()



