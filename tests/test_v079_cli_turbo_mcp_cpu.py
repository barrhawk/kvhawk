#!/usr/bin/env python3
"""v0.7.9 Frontier-CLI Turbo MCP Test Suite (0.00 CU, strict Zero-PyTorch).

Covers:
1. `kvhawk_status()` compact layer summaries (< 80 lines even on 13,000-block layers; no raw bid lists; verbose=True opt-in).
2. Default-on slim Chief-of-Staff tools in `profile="agent"` + `--no-chief-of-staff` opt-out + <= 35-word descriptions.
3. `kvhawk_brief(include_snippets=True, session_id=...)`: verbatim line-numbered snippets, unchanged skip on turn 2, fresh delta after edit + `.kvlayer` commit on turn 3.
4. One-call compound `kvhawk_preflight()`: zero-arg `git diff HEAD`, breaking signature detection, test selection, < 300-token payload, and `verdict="block_secret"` on added `+` secret lines.
5. Auto-discovery of running `kvhawk up` daemon via `.kvhawk/up_state.json` with zero env vars.
"""
from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Strict sys.meta_path Zero-PyTorch blocker (active for the entire test module)
# ---------------------------------------------------------------------------
_FORBIDDEN_PREFIXES = (
    "torch",
    "transformers",
    "triton",
    "modal",
    "bitsandbytes",
    "accelerate",
    "deepspeed",
    "vllm",
)


class _ZeroTorchBlocker:
    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        root = fullname.split(".", 1)[0]
        if root in _FORBIDDEN_PREFIXES:
            raise ImportError(f"Zero-PyTorch blocker forbids importing {fullname!r}")
        return None


_BLOCKER = _ZeroTorchBlocker()


@pytest.fixture(autouse=True, scope="module")
def _enforce_zero_torch_meta_path():
    sys.meta_path.insert(0, _BLOCKER)
    try:
        for mod in _FORBIDDEN_PREFIXES:
            assert mod not in sys.modules, f"Forbidden module already loaded: {mod}"
        yield
        for mod in _FORBIDDEN_PREFIXES:
            assert mod not in sys.modules, f"Forbidden module leaked during test run: {mod}"
    finally:
        if _BLOCKER in sys.meta_path:
            sys.meta_path.remove(_BLOCKER)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _rpc_call_raw(mcp: Any, req_id: int, tool_name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], str]:
    resp = mcp.handle_message({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    })
    assert resp is not None
    assert "result" in resp, f"JSON-RPC error for {tool_name}: {resp}"
    assert not resp["result"]["isError"], f"Tool {tool_name} error: {resp['result']['content']}"
    raw_text = resp["result"]["content"][0]["text"]
    return json.loads(raw_text), raw_text


def _seed_repo(root: Path) -> Path:
    (root / "src" / "turbo").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)

    (root / "src" / "turbo" / "__init__.py").write_text('"""Turbo package."""\n', encoding="utf-8")
    (root / "src" / "turbo" / "engine.py").write_text(
        '"""Turbo pricing engine."""\n\n'
        "def compute_quote(units: int, unit_price: float = 10.0) -> float:\n"
        '    """Compute deterministic quote total."""\n'
        "    if units < 0:\n"
        '        raise ValueError("units must be non-negative")\n'
        "    return round(units * unit_price, 2)\n\n"
        "def format_quote(label: str, total: float) -> str:\n"
        '    return f"{label}: ${total:.2f}"\n',
        encoding="utf-8",
    )
    (root / "src" / "turbo" / "api.py").write_text(
        '"""HTTP API calling compute_quote."""\n'
        "from turbo.engine import compute_quote, format_quote\n\n"
        "def quote_endpoint(units: int) -> dict:\n"
        "    total = compute_quote(units, unit_price=12.5)\n"
        '    return {"total": total, "text": format_quote("order", total)}\n',
        encoding="utf-8",
    )
    (root / "tests" / "test_engine.py").write_text(
        "from turbo.engine import compute_quote\n\n"
        "def test_quote():\n"
        "    assert compute_quote(4, 10.0) == 40.0\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_unrelated.py").write_text(
        "def test_noop():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    return root


# ---------------------------------------------------------------------------
# 1. kvhawk_status() Compactness (<80 lines even on 13,000-block layers)
# ---------------------------------------------------------------------------
def test_kvhawk_status_compact_no_raw_bid_lists(tmp_path: Path):
    from kvhawk.layers import LayerRecord
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    repo = _seed_repo(tmp_path / "status_repo")
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)
    try:
        # Commit a real .kvlayer first
        overlay = tmp_path / "overlay_v1"
        (overlay / "src" / "turbo").mkdir(parents=True)
        (overlay / "src" / "turbo" / "extra.py").write_text("def extra_fn() -> int:\n    return 42\n", encoding="utf-8")
        ws.commit_layer("layer_real", source_dir=overlay)

        # Also append a synthetic 13,000-block layer record to prove zero bloat at massive scale
        big_layer = LayerRecord(
            name="layer_13k_blocks",
            parent="layer_real",
            mode="lexical",
            base_bid=200_000_000,
            added_bids=list(range(200_000_000, 200_013_000)),
            added_files=[f"src/mod_{i}.py" for i in range(650)],
            shadowed_bids=list(range(1, 2001)),
            whiteout_paths=["old/deprecated.py"],
            content_sha256="abcdef0123456789" * 4,
        )
        ws._layer_stack.append(big_layer)

        # Measure verbose (old bloated style) vs compact default
        mcp = MCPServer(ws, profile="agent")
        verbose_out, verbose_raw = _rpc_call_raw(mcp, 1, "kvhawk_status", {"verbose": True})
        compact_out, compact_raw = _rpc_call_raw(mcp, 2, "kvhawk_status", {})

        verbose_lines = len(verbose_raw.splitlines())
        compact_lines = len(compact_raw.splitlines())
        assert verbose_lines > 15_000, f"Expected massive verbose line count, got {verbose_lines}"
        assert compact_lines < 80, f"Expected compact kvhawk_status < 80 lines, got {compact_lines}:\n{compact_raw}"

        # Verify compact layer fields and absence of raw bid/file arrays
        assert len(compact_out["layers"]) == 2
        big_compact = compact_out["layers"][1]
        for forbidden_key in ("added_bids", "tombstoned_bids", "shadowed_bids", "added_files", "whiteout_paths"):
            assert forbidden_key not in big_compact, f"Raw list leaked into kvhawk_status: {forbidden_key}"
        assert big_compact["name"] == "layer_13k_blocks"
        assert big_compact["parent"] == "layer_real"
        assert big_compact["mode"] == "lexical"
        assert big_compact["base_bid"] == 200_000_000
        assert big_compact["n_added_bids"] == 13_000
        assert big_compact["n_tombstoned_bids"] == 2_000
        assert big_compact["n_files"] == 650

        # Verbose opt-in still preserves full arrays
        assert len(verbose_out["layers"][1]["added_bids"]) == 13_000
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 2. Default-On Chief-of-Staff in profile="agent" + <=35-word descriptions
# ---------------------------------------------------------------------------
def test_agent_profile_default_chief_of_staff_and_terse_descriptions(tmp_path: Path):
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    repo = _seed_repo(tmp_path / "profile_repo")
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)
    try:
        mcp_default = MCPServer(ws, profile="agent")
        tools_default = mcp_default.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
        names_default = {t["name"] for t in tools_default}

        expected_cos = {
            "kvhawk_brief",
            "kvhawk_preflight",
            "kvhawk_select_tests",
            "kvhawk_remember",
            "kvhawk_recall",
            "kvhawk_forget",
            "kvhawk_read_many",
            "kvhawk_handoff",
            "kvhawk_pickup",
        }
        assert expected_cos <= names_default, f"Missing default Chief-of-Staff tools: {expected_cos - names_default}"
        assert len(tools_default) == 14
        assert len(tools_default) == len(names_default)

        # Every tool description in profile="agent" must be terse (<= 35 words)
        for tool in tools_default:
            wc = len(str(tool["description"]).split())
            assert wc <= 35, f"Tool {tool['name']} description too long ({wc} words): {tool['description']}"

        # Opt-out enable_chief_of_staff=False restores 5-tool minimal surface
        mcp_min = MCPServer(ws, profile="agent", enable_chief_of_staff=False)
        tools_min = mcp_min.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
        assert len(tools_min) == 5

        # CLI --no-chief-of-staff opt-out check via subprocess
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        proc = subprocess.run(
            [
                sys.executable, "-m", "kvhawk.mcp_server",
                "--repo", str(repo), "--mode", "lexical", "--profile", "agent", "--no-chief-of-staff",
            ],
            input=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n",
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        reply = json.loads(proc.stdout.strip().splitlines()[0])
        assert len(reply["result"]["tools"]) == 5
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 3. kvhawk_brief Edit-Ready Verbatim Snippets + Session Delta Tracking
# ---------------------------------------------------------------------------
def test_kvhawk_brief_snippets_and_session_delta_tracking(tmp_path: Path):
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    repo = _seed_repo(tmp_path / "brief_repo")
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)
    try:
        mcp = MCPServer(ws, profile="agent", store_dir=tmp_path / "brief_store")
        task = "Inspect `compute_quote` in `src/turbo/engine.py` and `quote_endpoint` in `src/turbo/api.py`"

        # Call 1: returns verbatim line-numbered snippets (top <=3, <=25 lines each)
        b1, _ = _rpc_call_raw(mcp, 10, "kvhawk_brief", {
            "task": task,
            "include_snippets": True,
            "session_id": "s1",
            "max_tokens": 500,
        })
        assert b1["ok"] is True
        assert b1["session_id"] == "s1"
        assert 1 <= len(b1["snippets"]) <= 3
        assert b1["n_snippets_skipped_unchanged"] == 0
        for sn in b1["snippets"]:
            assert sn["status"] == "fresh"
            assert sn["n_lines"] <= 25
            assert "text" in sn and sn["text"]
            # Exact `line_num: text` prefix on every line
            for ln in sn["text"].splitlines():
                prefix, _sep, _rest = ln.partition(": ")
                assert prefix.isdigit(), f"Missing line_num prefix: {ln!r}"
        engine_sn1 = next(
            s for s in b1["snippets"] if s["file"] == "src/turbo/engine.py" and s["symbol"] == "compute_quote"
        )
        assert "def compute_quote" in engine_sn1["text"]
        hash_before = engine_sn1["content_hash"]

        # Call 2 (same session_id="s1", no edits): skips unchanged snippets
        b2, _ = _rpc_call_raw(mcp, 11, "kvhawk_brief", {
            "task": task,
            "include_snippets": True,
            "session_id": "s1",
            "max_tokens": 500,
        })
        assert b2["n_snippets_skipped_unchanged"] == len(b2["snippets"])
        for sn in b2["snippets"]:
            assert sn["status"] == "unchanged_since_prev_turn"
            assert "unchanged_since_prev_turn" in sn["ref"]
            assert "text" not in sn

        # Edit file on disk + commit .kvlayer -> Call 3 re-emits updated snippet
        new_engine = (
            '"""Turbo pricing engine (v2 discount)."""\n\n'
            "def compute_quote(units: int, unit_price: float = 10.0, discount: float = 0.0) -> float:\n"
            '    """Compute deterministic quote total with optional discount."""\n'
            "    if units < 0:\n"
            '        raise ValueError("units must be non-negative")\n'
            "    return round(units * unit_price * (1.0 - discount), 2)\n\n"
            "def format_quote(label: str, total: float) -> str:\n"
            '    return f"{label}: ${total:.2f}"\n'
        )
        (repo / "src" / "turbo" / "engine.py").write_text(new_engine, encoding="utf-8")
        layer_src = tmp_path / "layer_edit"
        (layer_src / "src" / "turbo").mkdir(parents=True)
        (layer_src / "src" / "turbo" / "engine.py").write_text(new_engine, encoding="utf-8")
        ws.commit_layer("discount_edit", source_dir=layer_src)

        b3, _ = _rpc_call_raw(mcp, 12, "kvhawk_brief", {
            "task": task,
            "include_snippets": True,
            "session_id": "s1",
            "max_tokens": 500,
        })
        engine_sn3 = next(
            s for s in b3["snippets"] if s["file"] == "src/turbo/engine.py" and s["symbol"] == "compute_quote"
        )
        assert engine_sn3["status"] == "updated"
        assert engine_sn3["content_hash"] != hash_before
        assert "discount: float = 0.0" in engine_sn3["text"]
        # Unchanged sibling blocks in the same session still stay compact
        api_sn3 = next(s for s in b3["snippets"] if s["file"] == "src/turbo/api.py")
        assert api_sn3["status"] == "unchanged_since_prev_turn"
        assert "text" not in api_sn3
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 4. One-Call Compound kvhawk_preflight() (auto git diff HEAD + secret block)
# ---------------------------------------------------------------------------
def test_kvhawk_preflight_auto_git_diff_and_secret_block(tmp_path: Path):
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    repo = _seed_repo(tmp_path / "git_preflight_repo")

    def _git(*args: str) -> None:
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)

    _git("init", "-q")
    _git("config", "user.email", "test@kvhawk.local")
    _git("config", "user.name", "KVHawk Test")
    _git("add", ".")
    _git("commit", "-q", "-m", "initial")

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)
    try:
        mcp = MCPServer(ws, profile="agent", store_dir=tmp_path / "pf_store")

        # Modify engine.py to rename compute_quote -> calculate_quote_v2 (breaking!)
        (repo / "src" / "turbo" / "engine.py").write_text(
            '"""Turbo pricing engine."""\n\n'
            "def calculate_quote_v2(units: int, unit_price: float, currency: str) -> float:\n"
            '    """Compute deterministic quote total."""\n'
            "    if units < 0:\n"
            '        raise ValueError("units must be non-negative")\n'
            "    return round(units * unit_price, 2)\n\n"
            "def format_quote(label: str, total: float) -> str:\n"
            '    return f"{label}: ${total:.2f}"\n',
            encoding="utf-8",
        )

        # Zero-arg kvhawk_preflight() auto-reads `git diff HEAD`
        pf_warn, pf_warn_raw = _rpc_call_raw(mcp, 20, "kvhawk_preflight", {})
        assert pf_warn["ok"] is True
        assert pf_warn["diff_source"] == "git_diff_head"
        assert pf_warn["verdict"] == "warn"
        assert pf_warn["risk_level"] == "high"
        assert any("compute_quote" in w for w in pf_warn["breaking_warnings"])
        assert "tests/test_engine.py" in pf_warn["selected_tests"]
        assert "tests/test_engine.py" in pf_warn["pytest_command"]
        assert pf_warn["secrets_found"] == []
        # Compact < 300-token payload
        assert (len(pf_warn_raw) + 3) // 4 < 300, f"Preflight payload too large: {len(pf_warn_raw)} chars"

        # Now add a fake sk-... secret key in an added `+` line -> must block!
        fake_sk = "sk-" + "proj-" + "ZzYyXx9876543210AaBbCcDdEeFfGgHh"
        (repo / "src" / "turbo" / "engine.py").write_text(
            '"""Turbo pricing engine."""\n'
            f'API_KEY = "{fake_sk}"\n\n'
            "def compute_quote(units: int, unit_price: float = 10.0) -> float:\n"
            "    return round(units * unit_price, 2)\n",
            encoding="utf-8",
        )
        pf_block, pf_block_raw = _rpc_call_raw(mcp, 21, "kvhawk_preflight", {})
        assert pf_block["verdict"] == "block_secret"
        assert pf_block["n_secrets_found"] >= 1
        assert len(pf_block["secrets_found"]) >= 1
        assert fake_sk not in pf_block_raw, "Raw secret leaked into kvhawk_preflight output!"
        assert (len(pf_block_raw) + 3) // 4 < 300
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 5. Auto-Discover Running `kvhawk up` Daemon via `.kvhawk/up_state.json`
# ---------------------------------------------------------------------------
def test_auto_discover_up_state_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from kvhawk.chief_of_staff import ChiefOfStaffEngine
    from kvhawk.workspace import KVHawkWorkspace

    monkeypatch.delenv("KVHAWK_UP_URL", raising=False)
    repo = _seed_repo(tmp_path / "autodiscover_repo")

    class _MockUpDaemon(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({"ok": True, "status": "ready"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({
                "choices": [{
                    "message": {
                        "content": (
                            "1. src/turbo/engine.py:3-7 defines compute_quote.\n"
                            "2. src/turbo/api.py:4-6 calls compute_quote.\n"
                            "3. Auto-discovered local kvhawk up daemon."
                        )
                    }
                }]
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _MockUpDaemon)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)
    try:
        # Write `.kvhawk/up_state.json` with `base_url` ending in `/v1`
        kvhawk_dir = repo / ".kvhawk"
        kvhawk_dir.mkdir(parents=True, exist_ok=True)
        (kvhawk_dir / "up_state.json").write_text(
            json.dumps({
                "schema": "kvhawk.up_state/v1",
                "status": "running",
                "base_url": f"http://127.0.0.1:{port}/v1",
            }),
            encoding="utf-8",
        )

        eng = ChiefOfStaffEngine(ws, repo_root=repo, store_dir=tmp_path / "other_store")
        discovered = eng.discover_up_url()
        assert discovered == f"http://127.0.0.1:{port}/v1"

        # Calling brief() with zero env vars and no upstream_local_url hooks into discovered daemon
        res = eng.brief("Explain `compute_quote` in `src/turbo/engine.py`", max_tokens=400)
        assert res["synthesis_mode"] == "upstream_local_llm"
        assert "Auto-discovered local kvhawk up daemon" in res["summary"]
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()
