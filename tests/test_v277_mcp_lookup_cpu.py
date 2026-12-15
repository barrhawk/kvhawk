"""Deterministic Zero-PyTorch CPU tests for v2.7.7 MCP lookup upgrades (1 + 2 + 3 + 4)."""
from __future__ import annotations

import importlib.abc
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class _BlockTorchImports(importlib.abc.MetaPathFinder):
    BLOCKED = ("torch", "triton", "transformers")

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        root = fullname.split(".", 1)[0]
        if root in self.BLOCKED:
            raise ImportError(f"Blocked forbidden heavy ML import: {fullname}")
        return None


@pytest.fixture(autouse=True)
def _enforce_zero_pytorch(monkeypatch: pytest.MonkeyPatch):
    blocker = _BlockTorchImports()
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])
    for mod in ("torch", "triton", "transformers"):
        assert mod not in sys.modules
    yield
    for mod in ("torch", "triton", "transformers"):
        assert mod not in sys.modules


def _build_sample_repo(root: Path) -> Path:
    repo = root / "sample_repo"
    (repo / "src").mkdir(parents=True, exist_ok=True)
    (repo / "docs").mkdir(parents=True, exist_ok=True)

    (repo / "src" / "types_mod.py").write_text(
        '"""Core request and token types."""\n\n'
        "class TokenBudgetConfig:\n"
        '    """Holds per-request token limits."""\n\n'
        "    def __init__(self, max_tokens: int = 512) -> None:\n"
        "        self.max_tokens = max_tokens\n"
        "        self.reserved = 32\n\n"
        "def compute_checksum_v2(payload: bytes) -> int:\n"
        '    """Compute deterministic Adler-style checksum."""\n'
        "    total = 1\n"
        "    for b in payload:\n"
        "        total = (total + int(b)) % 65521\n"
        "    return total\n",
        encoding="utf-8",
    )

    (repo / "src" / "engine.py").write_text(
        '"""Execution engine calling types_mod helpers."""\n'
        "from types_mod import TokenBudgetConfig, compute_checksum_v2\n\n"
        "def unused_helper_alpha(x: int) -> int:\n"
        '    """Unmatched alpha helper."""\n'
        "    a = x + 1\n"
        "    b = a * 2\n"
        "    c = b - 3\n"
        "    d = c ^ 0x5A\n"
        "    return d\n\n"
        "def execute_budgeted_step(raw: bytes, cfg: TokenBudgetConfig) -> int:\n"
        '    """Main matched entrypoint."""\n'
        "    if len(raw) > cfg.max_tokens:\n"
        "        raise ValueError('ERR_BUDGET_OVERFLOW: payload exceeds limit')\n"
        "    return compute_checksum_v2(raw)\n\n"
        "def unused_helper_beta(y: int) -> int:\n"
        '    """Unmatched beta helper."""\n'
        "    p = y * 3\n"
        "    q = p + 7\n"
        "    r = q % 97\n"
        "    return r\n",
        encoding="utf-8",
    )

    (repo / "src" / "caller_cli.py").write_text(
        '"""CLI caller referencing execute_budgeted_step."""\n'
        "from types_mod import TokenBudgetConfig\n"
        "from engine import execute_budgeted_step\n\n"
        "def run_cli_batch(items: list[bytes]) -> list[int]:\n"
        '    """Invoke engine across items."""\n'
        "    cfg = TokenBudgetConfig(max_tokens=256)\n"
        "    return [execute_budgeted_step(it, cfg) for it in items]\n",
        encoding="utf-8",
    )

    (repo / "src" / "widget.ts").write_text(
        "export interface WidgetOptions {\n"
        "  maxWidth: number;\n"
        "}\n"
        "export function renderWidget(opts: WidgetOptions): string {\n"
        "  const width = opts.maxWidth;\n"
        "  const label = `w=${width}`;\n"
        "  return label;\n"
        "}\n",
        encoding="utf-8",
    )

    (repo / "docs" / "GUIDE.md").write_text(
        "# Token Budget Guide\n\nUse `TokenBudgetConfig` to bound context window size.\n",
        encoding="utf-8",
    )
    return repo


# ---------------------------------------------------------------------------
# 1. 1-Hop AST Symbol & Call-Graph Packing
# ---------------------------------------------------------------------------
def test_lightweight_symbol_graph_and_workspace_1hop_stubs(tmp_path: Path) -> None:
    from kvhawk.mcp_server import MCPServer
    from kvhawk.symbol_graph import LightweightSymbolGraph, extract_file_symbol_defs, extract_signature_stub
    from kvhawk.workspace import KVHawkWorkspace

    repo = _build_sample_repo(tmp_path)
    py_src = (repo / "src" / "engine.py").read_text(encoding="utf-8")
    ts_src = (repo / "src" / "widget.ts").read_text(encoding="utf-8")

    py_info = extract_file_symbol_defs("src/engine.py", py_src)
    py_names = [s.name for s in py_info["symbols"]]
    assert {"unused_helper_alpha", "execute_budgeted_step", "unused_helper_beta"}.issubset(py_names)
    assert "compute_checksum_v2" in py_info["calls"]

    ts_info = extract_file_symbol_defs("src/widget.ts", ts_src)
    assert any(s.name == "renderWidget" for s in ts_info["symbols"])

    sig = extract_signature_stub(
        "def execute_budgeted_step(raw: bytes, cfg: TokenBudgetConfig) -> int:\n    return 42\n",
        rel_path="src/engine.py",
    )
    assert "def execute_budgeted_step" in sig and "return 42" not in sig

    lg = LightweightSymbolGraph(
        {
            "src/types_mod.py": (repo / "src" / "types_mod.py").read_text(encoding="utf-8"),
            "src/engine.py": py_src,
            "src/caller_cli.py": (repo / "src" / "caller_cli.py").read_text(encoding="utf-8"),
        }
    )
    stubs = lg.get_1hop_stubs("src/engine.py", max_stubs=8)
    stub_syms = {s["symbol"] for s in stubs}
    stub_rels = {s["relation"] for s in stubs}
    assert "compute_checksum_v2" in stub_syms
    assert "run_cli_batch" in stub_syms
    assert "callee" in stub_rels and "caller" in stub_rels
    for st in stubs:
        assert "total = (total + int(b))" not in st["signature"]

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False)
    try:
        loc = ws.locate("execute_budgeted_step", top_k=3, include_graph_stubs=True)
        assert loc["hits"]
        assert "graph_stubs" in loc and len(loc["graph_stubs"]) >= 1
        ws_stub_syms = {s["symbol"] for s in loc["graph_stubs"]}
        assert ws_stub_syms & {"compute_checksum_v2", "run_cli_batch", "TokenBudgetConfig"}

        mcp = MCPServer(ws, profile="full", log_dogfood=False)
        resp = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_read_many",
                    "arguments": {
                        "spans": [{"rel_path": "src/engine.py", "line_start": 1, "line_end": 25}],
                        "include_graph_stubs": True,
                    },
                },
            }
        )
        assert resp["result"]["isError"] is False
        data = json.loads(resp["result"]["content"][0]["text"])
        assert data.get("graph_stubs")
        for s in data["graph_stubs"]:
            assert s["signature"] and "return 42" not in s["signature"]
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 2. Token-Budgeted 3-Tier AST Skeletonization
# ---------------------------------------------------------------------------
def test_ast_skeleton_3tier_packing_and_read_many_budget(tmp_path: Path) -> None:
    from kvhawk.ast_skeleton import pack_spans_skeleton, skeletonize_source
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    repo = _build_sample_repo(tmp_path)
    eng_src = (repo / "src" / "engine.py").read_text(encoding="utf-8")
    typ_src = (repo / "src" / "types_mod.py").read_text(encoding="utf-8")

    # Tier 0 matched symbol keeps full body; unmatched symbols collapse to signature + docstring + marker
    focused = skeletonize_source(
        "src/engine.py",
        eng_src,
        detail="focused",
        match_symbols=["execute_budgeted_step"],
    )
    assert "ERR_BUDGET_OVERFLOW" in focused["text"]
    assert "Unmatched alpha helper." in focused["text"]
    assert "a = x + 1" not in focused["text"]
    assert "# ... (" in focused["text"] and "lines collapsed)" in focused["text"]
    assert focused["tokens_packed"] < focused["tokens_raw"]
    assert focused["tokens_saved"] == focused["tokens_raw"] - focused["tokens_packed"]

    # Skeleton collapses all symbol bodies
    skel = skeletonize_source("src/engine.py", eng_src, detail="skeleton")
    assert "ERR_BUDGET_OVERFLOW" not in skel["text"]
    assert "def execute_budgeted_step" in skel["text"]
    assert "# ... (" in skel["text"]

    # Budget overflow degrades tail spans to Tier 2 1-line outline (`path: sym1, sym2, ...`)
    tight_budget = max(30, focused["tokens_packed"] + 12)
    packed = pack_spans_skeleton(
        [
            {"rel_path": "src/engine.py", "text": eng_src, "match_symbols": ["execute_budgeted_step"]},
            {"rel_path": "src/types_mod.py", "text": typ_src},
        ],
        detail="focused",
        max_tokens=tight_budget,
    )
    assert packed["tokens_packed"] <= tight_budget
    assert packed["spans"][1]["tier"] == 2
    assert "src/types_mod.py:" in packed["spans"][1]["text"]

    # Wire through KVHawkWorkspace + MCPServer
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False)
    try:
        mcp = MCPServer(ws, profile="full", log_dogfood=False)
        resp = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_read_many",
                    "arguments": {
                        "spans": [
                            {"rel_path": "src/engine.py", "line_start": 1, "line_end": 25, "match_symbols": ["execute_budgeted_step"]},
                            {"rel_path": "src/types_mod.py", "line_start": 1, "line_end": 20},
                        ],
                        "detail": "focused",
                        "max_tokens": 130,
                    },
                },
            }
        )
        assert resp["result"]["isError"] is False
        out = json.loads(resp["result"]["content"][0]["text"])
        assert out["detail"] == "focused"
        assert out["tokens_packed"] <= 130
        assert out["tokens_raw"] > out["tokens_packed"]
        assert out["tokens_saved"] == out["tokens_raw"] - out["tokens_packed"]
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 3. 3-Lane Query Router + Git-Diff Recency Prior
# ---------------------------------------------------------------------------
def test_3lane_router_stacktrace_fastpath_and_git_recency(tmp_path: Path) -> None:
    from kvhawk.retrieval_rrf import parse_query_fastpath_signals, route_retrieval_experts
    from kvhawk.workspace import KVHawkWorkspace

    sig_stack = parse_query_fastpath_signals('Traceback: File "src/engine.py", line 14 ERR_BUDGET_OVERFLOW')
    assert sig_stack["stacktrace_refs"] == [{"path": "src/engine.py", "line": 14}]
    assert "ERR_BUDGET_OVERFLOW" in sig_stack["error_codes"]
    assert sig_stack["has_exact_signal"] is True

    sig_ident = parse_query_fastpath_signals("TokenBudgetConfig compute_checksum_v2")
    assert "TokenBudgetConfig" in sig_ident["exact_identifiers"]
    assert "compute_checksum_v2" in sig_ident["exact_identifiers"]

    r1 = route_retrieval_experts("src/engine.py:14 ERR_BUDGET_OVERFLOW")
    assert r1["primary_lane"] == "lane1_exact"
    assert r1["exact_lane_active"] is True
    assert r1["lanes"]["lane1_exact"] > 0.0

    r3 = route_retrieval_experts("documentation guide markdown readme")
    assert r3["primary_lane"] == "lane3_docs"
    assert r3["domain"] == "docs"

    # Build a real git repo and verify stacktrace fastpath + git recency boost
    repo = _build_sample_repo(tmp_path)
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

    # Modify `src/caller_cli.py` in working tree so git status --porcelain marks it dirty
    (repo / "src" / "caller_cli.py").write_text(
        (repo / "src" / "caller_cli.py").read_text(encoding="utf-8") + "\n# recent edit\n",
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False)
    try:
        st_res = ws.locate("src/engine.py:14", top_k=3)
        assert st_res["hits"]
        assert st_res["hits"][0]["rel_path"] == "src/engine.py"
        assert st_res["retrieval_route"]["primary_lane"] == "lane1_exact"
        assert st_res["retrieval_route"]["git_recency_active"] is True

        rec_map = ws._get_git_recency_map()
        assert rec_map.get("src/caller_cli.py", 1.0) >= 1.15
    finally:
        ws.close()

    # Graceful no-op outside git repos
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    (non_git / "a.py").write_text("def alpha_fn():\n    return 1\n", encoding="utf-8")
    ws_ng = KVHawkWorkspace(repo_path=non_git, mode="lexical", persist=False, watch=False)
    try:
        assert ws_ng._get_git_recency_map() == {}
        res_ng = ws_ng.locate("alpha_fn", top_k=2, git_recency_boost=True)
        assert res_ng["hits"][0]["rel_path"] == "a.py"
        assert res_ng["retrieval_route"]["git_recency_active"] is False
    finally:
        ws_ng.close()


# ---------------------------------------------------------------------------
# 4. Session-Aware Delta / Dedup Cursor + Local Miss-Logging + HTTP Proxy
# ---------------------------------------------------------------------------
def test_session_delta_dedup_diff_force_full_and_miss_logging(tmp_path: Path) -> None:
    from kvhawk.mcp_server import MCPServer, _RemoteKVHawkClient
    from kvhawk.server import create_server
    from kvhawk.session_delta import load_miss_calibrated_weights, record_retrieval_miss
    from kvhawk.workspace import KVHawkWorkspace

    repo = _build_sample_repo(tmp_path)
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False)
    srv = create_server(ws, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    client = _RemoteKVHawkClient(f"http://127.0.0.1:{port}")

    try:
        for backend in (ws, client):
            sid = f"sess-{id(backend)}"
            mcp = MCPServer(backend, profile="full", log_dogfood=False, client_cwd=repo)

            # Turn 1: full content
            r1 = mcp.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "kvhawk_read_many",
                        "arguments": {
                            "spans": [{"rel_path": "src/types_mod.py", "line_start": 1, "line_end": 20}],
                            "session_id": sid,
                        },
                    },
                }
            )
            d1 = json.loads(r1["result"]["content"][0]["text"])
            assert d1["spans"][0]["delta_status"] == "full"
            assert "TokenBudgetConfig" in d1["spans"][0]["text"]

            # Turn 2: unchanged -> compact stub + avoided tokens credited
            r2 = mcp.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "kvhawk_read_many",
                        "arguments": {
                            "spans": [{"rel_path": "src/types_mod.py", "line_start": 1, "line_end": 20}],
                            "session_id": sid,
                        },
                    },
                }
            )
            d2 = json.loads(r2["result"]["content"][0]["text"])
            assert d2["spans"][0]["delta_status"] == "unchanged"
            assert "[UNCHANGED: src/types_mod.py@" in d2["spans"][0]["text"]
            assert "already in context (turn 1)" in d2["spans"][0]["text"]
            assert d2["tokens_saved"] > 0
            assert d2["_kvhawk_savings"]["saved_tokens_est"] > 0

        # Mutate file & patch workspace -> Turn 3 returns compact unified diff delta
        new_types = (
            (repo / "src" / "types_mod.py").read_text(encoding="utf-8")
            + "def extra_delta_fn() -> int:\n    return 99\n"
        )
        ws.patch_content("src/types_mod.py", new_types)

        mcp_local = MCPServer(ws, profile="full", log_dogfood=False, client_cwd=repo)
        sid_loc = f"sess-{id(ws)}"
        r3 = mcp_local.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_read_many",
                    "arguments": {
                        "spans": [{"rel_path": "src/types_mod.py", "line_start": 1, "line_end": 30}],
                        "session_id": sid_loc,
                    },
                },
            }
        )
        d3 = json.loads(r3["result"]["content"][0]["text"])
        assert d3["spans"][0]["delta_status"] == "diff"
        assert "+2 / -0 lines since turn 1" in d3["spans"][0]["text"]
        assert "+def extra_delta_fn()" in d3["spans"][0]["text"]

        # force_full=True bypasses delta/unchanged and returns full text
        r4 = mcp_local.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "kvhawk_read_many",
                    "arguments": {
                        "spans": [{"rel_path": "src/types_mod.py", "line_start": 1, "line_end": 30}],
                        "session_id": sid_loc,
                        "force_full": True,
                    },
                },
            }
        )
        d4 = json.loads(r4["result"]["content"][0]["text"])
        assert d4["spans"][0]["delta_status"] == "full"
        assert "class TokenBudgetConfig:" in d4["spans"][0]["text"]

        # Local miss logging + calibrated weights
        miss_path = record_retrieval_miss(
            repo,
            "checksum payload helper",
            returned_paths=["src/engine.py", "src/caller_cli.py"],
            actual_path="src/types_mod.py",
        )
        assert miss_path.is_file()
        assert miss_path.name == "retrieval_misses.jsonl"
        weights = load_miss_calibrated_weights(repo)
        assert weights["total_misses"] == 1
        assert weights["path_boosts"]["src/types_mod.py"] > 1.0
        loc_after = ws.locate("TokenBudgetConfig", top_k=3)
        assert loc_after["hits"][0]["rel_path"] == "src/types_mod.py"
    finally:
        client.close()
        srv.shutdown()
        srv.server_close()
        ws.close()
