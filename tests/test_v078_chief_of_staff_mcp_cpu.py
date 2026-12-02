#!/usr/bin/env python3
"""v0.7.8 Chief-of-Staff MCP End-to-End CPU Test Suite (0.00 CU, strict Zero-PyTorch).

Covers real MCP JSON-RPC (`initialize`, `tools/list`, `tools/call`) on BOTH:
  1. A multi-file synthetic fixture repository (with cross-file calls, unified diffs,
     multi-language defs, secret redaction, restart persistence, and upstream LLM polish).
  2. The real `kvhawk` repository itself (`src/kvhawk/*` + `tests/test_*.py`).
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]


def _rpc_call(mcp: Any, req_id: int, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    resp = mcp.handle_message({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    })
    assert resp is not None, f"Empty JSON-RPC reply for {tool_name}"
    assert "result" in resp, f"Unexpected JSON-RPC error for {tool_name}: {resp}"
    assert not resp["result"]["isError"], f"MCP tool {tool_name} failed: {resp['result']['content']}"
    return json.loads(resp["result"]["content"][0]["text"])


def _seed_fixture_repo(root: Path) -> Path:
    """Create a realistic multi-file Python repo with large enough files to prove >75% token savings."""
    (root / "src" / "acme").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)

    # Pad modules with realistic docstrings/helpers so full-file token counts are substantial (>2,500 tokens)
    filler_core = "\n".join(
        f"def _core_helper_{i}(x: int) -> int:\n"
        f"    \"\"\"Internal deterministic calibration helper #{i} for telemetry routing.\"\"\"\n"
        f"    return (x * {i + 3} + 17) % 997\n"
        for i in range(45)
    )
    (root / "src" / "acme" / "__init__.py").write_text('"""Acme telemetry package."""\n', encoding="utf-8")
    (root / "src" / "acme" / "billing.py").write_text(
        '"""Core invoice & ledger settlement logic."""\n\n'
        "def compute_invoice_total(subtotal: float, tax_rate: float = 0.08) -> float:\n"
        '    """Compute final invoice total including tax_rate."""\n'
        "    if subtotal < 0:\n"
        '        raise ValueError("subtotal must be non-negative")\n'
        "    return round(subtotal * (1.0 + tax_rate), 2)\n\n"
        "def format_receipt_line(item: str, amount: float) -> str:\n"
        "    return f'{item}: ${amount:.2f}'\n\n"
        + filler_core + "\n",
        encoding="utf-8",
    )

    filler_api = "\n".join(
        f"def _api_middleware_{i}(payload: dict) -> dict:\n"
        f"    \"\"\"Audit middleware stage #{i} validating request headers and trace IDs.\"\"\"\n"
        f"    return {{'stage': {i}, 'ok': bool(payload)}}\n"
        for i in range(40)
    )
    (root / "src" / "acme" / "checkout_api.py").write_text(
        '"""HTTP checkout endpoint delegating to billing."""\n'
        "from acme.billing import compute_invoice_total, format_receipt_line\n\n"
        "def handle_checkout_request(subtotal: float, tax_rate: float = 0.08) -> dict:\n"
        "    total = compute_invoice_total(subtotal, tax_rate=tax_rate)\n"
        '    line = format_receipt_line("order", total)\n'
        '    return {"total": total, "receipt": line}\n\n'
        + filler_api + "\n",
        encoding="utf-8",
    )

    filler_worker = "\n".join(
        f"def _batch_stage_{i}(batch_id: int) -> int:\n"
        f"    \"\"\"Nightly reconciliation batch stage #{i} for ledger compaction.\"\"\"\n"
        f"    return batch_id + {i}\n"
        for i in range(35)
    )
    (root / "src" / "acme" / "settlement_worker.py").write_text(
        '"""Background settlement worker."""\n'
        "from acme.billing import compute_invoice_total\n\n"
        "def settle_daily_batch(amounts: list[float]) -> float:\n"
        "    return sum(compute_invoice_total(a) for a in amounts)\n\n"
        + filler_worker + "\n",
        encoding="utf-8",
    )

    (root / "src" / "acme" / "leaf_util.py").write_text(
        '"""Isolated leaf utility with zero callers."""\n\n'
        "def isolated_leaf_formatter(val: str) -> str:\n"
        "    return val.strip().upper()\n",
        encoding="utf-8",
    )

    (root / "tests" / "test_billing.py").write_text(
        "from acme.billing import compute_invoice_total\n\n"
        "def test_invoice_basic():\n"
        "    assert compute_invoice_total(100.0, 0.10) == 110.0\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_checkout_api.py").write_text(
        "from acme.checkout_api import handle_checkout_request\n\n"
        "def test_checkout_endpoint():\n"
        '    res = handle_checkout_request(50.0)\n'
        '    assert res["total"] == 54.0\n',
        encoding="utf-8",
    )
    (root / "tests" / "test_unrelated_metrics.py").write_text(
        "def test_metrics_noop():\n"
        "    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )
    return root


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch Subprocess Import Verification
# ---------------------------------------------------------------------------
def test_zero_pytorch_default_imports_subprocess():
    """Verify importing kvhawk, kvhawk.mcp_server, and kvhawk.chief_of_staff never pulls torch/triton/transformers."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    code = (
        "import sys\n"
        "FORBIDDEN = ('torch', 'transformers', 'triton', 'modal')\n"
        "class Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in FORBIDDEN:\n"
        "            raise ImportError(f'blocked {name}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import kvhawk\n"
        "import kvhawk.mcp_server\n"
        "import kvhawk.chief_of_staff\n"
        "for m in FORBIDDEN:\n"
        "    assert m not in sys.modules, f'leaked {m}'\n"
        "print('ZERO_TORCH_COS_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert "ZERO_TORCH_COS_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Fixture Repo: Full MCP JSON-RPC E2E (all 6 Chief-of-Staff tools)
# ---------------------------------------------------------------------------
def test_chief_of_staff_mcp_fixture_repo_e2e(tmp_path: Path):
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    repo = _seed_fixture_repo(tmp_path / "acme_repo")
    store_dir = tmp_path / "cos_store"

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)
    try:
        mcp = MCPServer(ws, profile="full", store_dir=store_dir)

        # initialize
        init = mcp.handle_message({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"roots": [{"uri": repo.as_uri()}]},
        })
        assert init["result"]["serverInfo"]["name"] == "kvhawk-mcp"

        # tools/list registers all 6 Chief-of-Staff tools with zero duplicates
        lst = mcp.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in lst["result"]["tools"]]
        assert len(tool_names) == len(set(tool_names)), "Duplicate tool names in tools/list"
        required_cos = {
            "kvhawk_brief",
            "kvhawk_impact",
            "kvhawk_select_tests",
            "kvhawk_remember",
            "kvhawk_recall",
            "kvhawk_forget",
        }
        assert required_cos <= set(tool_names), f"Missing Chief-of-Staff tools: {required_cos - set(tool_names)}"

        # Also check agent profile default-on Chief-of-Staff vs opt-out 5 core tools
        mcp_agent_opt_out = MCPServer(ws, profile="agent", enable_chief_of_staff=False)
        agent_opt_out_names = [t["name"] for t in mcp_agent_opt_out.handle_message({"jsonrpc": "2.0", "id": 20, "method": "tools/list"})["result"]["tools"]]
        assert len(agent_opt_out_names) == 5

        mcp_agent_default = MCPServer(ws, profile="agent", store_dir=store_dir)
        agent_default_names = {t["name"] for t in mcp_agent_default.handle_message({"jsonrpc": "2.0", "id": 21, "method": "tools/list"})["result"]["tools"]}
        assert required_cos <= agent_default_names
        assert "kvhawk_preflight" in agent_default_names

        # --- A. kvhawk_remember / kvhawk_recall / secret redaction / restart survival ---
        fake_openai = "sk-" + "proj-" + "AbCdEf0123456789GhIjKlMnOpQrStUvWxYz"
        fake_ghp = "ghp_" + "9876543210fedcba9876543210fedcba9876"
        fake_pem = (
            "-----BEGIN " + "RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEAtokenpayload0123456789abcdef\n"
            "-----END " + "RSA PRIVATE KEY-----"
        )
        rem_res = _rpc_call(mcp, 3, "kvhawk_remember", {
            "key": "billing_rounding_rule",
            "fact": (
                f"Always round compute_invoice_total to 2 decimal places; "
                f"never embed keys like {fake_openai} or {fake_ghp} or {fake_pem}"
            ),
            "tags": ["billing", "security"],
        })
        assert rem_res["ok"] is True
        assert rem_res["key"] == "billing_rounding_rule"
        assert rem_res["secrets_redacted"] >= 3
        mem_file = Path(rem_res["store_path"])
        assert mem_file.is_file()
        raw_disk = mem_file.read_text(encoding="utf-8")
        assert "sk-" not in raw_disk
        assert "ghp_" not in raw_disk
        assert "MIIEowIBAAKCAQEA" not in raw_disk
        assert "Always round compute_invoice_total to 2 decimal places" in raw_disk

        # Fresh MCPServer instance (simulates /compact + server restart)
        mcp_restarted = MCPServer(ws, profile="full", store_dir=store_dir)
        rec_res = _rpc_call(mcp_restarted, 4, "kvhawk_recall", {
            "query": "compute_invoice_total rounding",
            "tags": ["billing"],
            "top_k": 5,
        })
        assert rec_res["ok"] is True
        assert rec_res["n_matches"] >= 1
        assert rec_res["matches"][0]["key"] == "billing_rounding_rule"
        assert "sk-" not in rec_res["matches"][0]["fact"]

        # --- B. kvhawk_brief: verified disk citations, token cap, >75% savings, invariants ---
        brief_res = _rpc_call(mcp_restarted, 5, "kvhawk_brief", {
            "task": "Refactor `compute_invoice_total` in `src/acme/billing.py` and check `handle_checkout_request`",
            "max_tokens": 450,
            "top_k": 6,
        })
        assert brief_res["ok"] is True
        assert brief_res["synthesis_mode"] == "deterministic_cpu"
        assert brief_res["tokens_brief"] <= 450
        assert brief_res["tokens_full_files"] > brief_res["tokens_brief"]
        assert brief_res["token_savings_pct"] > 75.0, f"Expected >75% savings, got {brief_res['token_savings_pct']}"
        assert len(brief_res["citations"]) >= 1
        assert all(c["verified"] is True for c in brief_res["citations"]), brief_res["citations"]
        # Cross-check every citation against real disk lines
        for cit in brief_res["citations"]:
            disk_lines = (repo / cit["file"]).read_text(encoding="utf-8").splitlines()
            assert 1 <= cit["start_line"] <= cit["end_line"] <= len(disk_lines)
        # Recalled invariant must surface in both structured field and summary
        assert any(inv["key"] == "billing_rounding_rule" for inv in brief_res["recalled_invariants"])
        assert "billing_rounding_rule" in brief_res["summary"]

        # Legacy kvhawk_brief(query=...) backward compatibility still works
        legacy_br = _rpc_call(mcp_restarted, 6, "kvhawk_brief", {
            "query": "compute_invoice_total",
            "page_blocks": 2,
        })
        assert "context_packet" in legacy_br

        # --- C. kvhawk_impact: unified diff renaming a function & changing params ---
        unified_diff = (
            "diff --git a/src/acme/billing.py b/src/acme/billing.py\n"
            "--- a/src/acme/billing.py\n"
            "+++ b/src/acme/billing.py\n"
            "@@ -3,7 +3,7 @@\n"
            "-def compute_invoice_total(subtotal: float, tax_rate: float = 0.08) -> float:\n"
            "+def calculate_invoice_total_v2(subtotal: float, tax_rate: float, currency: str) -> float:\n"
            '     """Compute final invoice total including tax_rate."""\n'
            "-def format_receipt_line(item: str, amount: float) -> str:\n"
            "+def format_receipt_line(item: str, amount: float, currency: str = 'USD') -> str:\n"
        )
        imp_res = _rpc_call(mcp_restarted, 7, "kvhawk_impact", {
            "diff_text": unified_diff,
        })
        assert imp_res["ok"] is True
        assert "src/acme/billing.py" in imp_res["changed_files"]
        assert "compute_invoice_total" in imp_res["symbols"]
        assert len(imp_res["breaking_warnings"]) >= 2, imp_res["breaking_warnings"]
        assert any("compute_invoice_total" in w for w in imp_res["breaking_warnings"])
        assert any("format_receipt_line" in w and "signature changed" in w.lower() for w in imp_res["breaking_warnings"])
        assert "src/acme/checkout_api.py" in imp_res["affected_files"]
        assert "src/acme/settlement_worker.py" in imp_res["affected_files"]
        assert len(imp_res["direct_callers"]) >= 2
        assert imp_res["risk_level"] == "high"

        # Isolated leaf symbol with no callers -> risk_level == "low"
        leaf_imp = _rpc_call(mcp_restarted, 8, "kvhawk_impact", {
            "changed_files": ["src/acme/leaf_util.py"],
            "symbols": ["isolated_leaf_formatter"],
        })
        assert leaf_imp["risk_level"] == "low"
        assert leaf_imp["breaking_warnings"] == []

        # --- D. kvhawk_select_tests: fixture repo ---
        sel_res = _rpc_call(mcp_restarted, 9, "kvhawk_select_tests", {
            "changed_files": ["src/acme/billing.py"],
            "symbols": ["compute_invoice_total"],
            "max_tests": 5,
        })
        assert sel_res["ok"] is True
        sel_files = [t["test_file"] for t in sel_res["selected_tests"]]
        assert "tests/test_billing.py" in sel_files
        assert "tests/test_unrelated_metrics.py" not in sel_files
        assert sel_res["pytest_command"].startswith("pytest -q ")
        assert "tests/test_billing.py" in sel_res["pytest_command"]

        # --- E. kvhawk_forget: removes cleanly and persists across restart ---
        fgt_res = _rpc_call(mcp_restarted, 10, "kvhawk_forget", {"key": "billing_rounding_rule"})
        assert fgt_res["ok"] is True
        assert fgt_res["removed"] is True
        assert fgt_res["total_entries"] == 0

        mcp_after_forget = MCPServer(ws, profile="full", store_dir=store_dir)
        rec_after = _rpc_call(mcp_after_forget, 11, "kvhawk_recall", {"query": "billing"})
        assert rec_after["n_matches"] == 0
        assert rec_after["total_entries"] == 0
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 3. Multi-language unified diff parsing (Rust / Go / TS) + Upstream LLM polish
# ---------------------------------------------------------------------------
def test_multilang_diff_parser_and_upstream_polish(tmp_path: Path):
    from kvhawk.chief_of_staff import ChiefOfStaffEngine, _parse_unified_diff
    from kvhawk.workspace import KVHawkWorkspace

    # Rust, Go, and TypeScript diff parsing
    poly_diff = (
        "diff --git a/crates/core/src/lib.rs b/crates/core/src/lib.rs\n"
        "--- a/crates/core/src/lib.rs\n"
        "+++ b/crates/core/src/lib.rs\n"
        "-pub fn quantize_block(x: &[f32]) -> Vec<u8> {\n"
        "+pub fn quantize_block_3bit(x: &[f32], group: usize) -> Vec<u8> {\n"
        "diff --git a/pkg/router/router.go b/pkg/router/router.go\n"
        "--- a/pkg/router/router.go\n"
        "+++ b/pkg/router/router.go\n"
        "-func (r *Router) Dispatch(ctx context.Context) error {\n"
        "+func (r *Router) Dispatch(ctx context.Context, timeoutMs int) error {\n"
        "diff --git a/web/src/client.ts b/web/src/client.ts\n"
        "--- a/web/src/client.ts\n"
        "+++ b/web/src/client.ts\n"
        "-export async function fetchBrief(task: string): Promise<void> {\n"
        "+export async function fetchBrief(task: string, maxTokens: number): Promise<void> {\n"
    )
    parsed = _parse_unified_diff(poly_diff)
    assert set(parsed["changed_files"]) == {
        "crates/core/src/lib.rs",
        "pkg/router/router.go",
        "web/src/client.ts",
    }
    assert "quantize_block" in parsed["removed_symbols"]
    assert "Dispatch" in parsed["signature_changed_symbols"]
    assert "fetchBrief" in parsed["signature_changed_symbols"]
    assert len(parsed["breaking_warnings"]) == 3

    # Upstream local LLM polish (mock local OpenAI-compatible server + unreachable fallback)
    repo = _seed_fixture_repo(tmp_path / "polish_repo")
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)

    class _MockUpHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps({
                "choices": [{
                    "message": {
                        "content": (
                            "1. src/acme/billing.py:3-7 defines compute_invoice_total.\n"
                            "2. Callers live in src/acme/checkout_api.py and src/acme/settlement_worker.py.\n"
                            "3. Keep 2-decimal rounding invariant intact."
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

    srv = http.server.HTTPServer(("127.0.0.1", 0), _MockUpHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        eng = ChiefOfStaffEngine(ws, repo_root=repo, store_dir=tmp_path / "polish_store")
        polished = eng.brief(
            "Explain `compute_invoice_total` in `src/acme/billing.py`",
            max_tokens=400,
            upstream_local_url=f"http://127.0.0.1:{port}",
        )
        assert polished["synthesis_mode"] == "upstream_local_llm"
        assert "compute_invoice_total" in polished["summary"]
        assert all(c["verified"] is True for c in polished["citations"])

        # Fallback to deterministic_cpu when upstream URL is unreachable
        fallback = eng.brief(
            "Explain `compute_invoice_total` in `src/acme/billing.py`",
            max_tokens=400,
            upstream_local_url="http://127.0.0.1:1",
        )
        assert fallback["synthesis_mode"] == "deterministic_cpu"
        assert fallback["tokens_brief"] <= 400
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()


# ---------------------------------------------------------------------------
# 4. Real `kvhawk` Repository E2E Verification via MCP JSON-RPC
# ---------------------------------------------------------------------------
def test_chief_of_staff_mcp_real_kvhawk_repo_e2e(tmp_path: Path):
    """Run all 6 Chief-of-Staff MCP tools directly against the real `kvhawk` codebase."""
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    store_dir = tmp_path / "real_kvhawk_cos_store"
    ws = KVHawkWorkspace(repo_path=REPO_ROOT, mode="lexical", ast_chunking=True)
    try:
        mcp = MCPServer(ws, profile="full", store_dir=store_dir)

        init = mcp.handle_message({"jsonrpc": "2.0", "id": 100, "method": "initialize", "params": {}})
        assert init["result"]["serverInfo"]["name"] == "kvhawk-mcp"

        # 1. Remember a real KVHawk invariant and confirm it surfaces in kvhawk_brief
        _rpc_call(mcp, 101, "kvhawk_remember", {
            "key": "zero_torch_default",
            "fact": "KVHawk default imports (kvhawk, mcp_server, chief_of_staff, firewall) must stay Zero-PyTorch.",
            "tags": ["architecture", "zero-torch"],
        })

        # 2. kvhawk_brief on real kvhawk codebase
        br = _rpc_call(mcp, 102, "kvhawk_brief", {
            "task": "Audit `redact_secrets` in `src/kvhawk/firewall.py` and its callers in `src/kvhawk/chief_of_staff.py`",
            "max_tokens": 500,
            "top_k": 6,
        })
        assert br["ok"] is True
        assert br["tokens_brief"] <= 500
        assert br["tokens_full_files"] > br["tokens_brief"]
        assert br["token_savings_pct"] > 75.0, f"Real repo brief savings too low: {br['token_savings_pct']}%"
        assert len(br["citations"]) >= 1
        assert all(c["verified"] is True for c in br["citations"]), br["citations"]
        assert any(c["file"] == "src/kvhawk/firewall.py" for c in br["citations"])
        assert any(inv["key"] == "zero_torch_default" for inv in br["recalled_invariants"])

        # 3. kvhawk_impact on real kvhawk codebase with unified diff modifying redact_secrets
        real_diff = (
            "diff --git a/src/kvhawk/firewall.py b/src/kvhawk/firewall.py\n"
            "--- a/src/kvhawk/firewall.py\n"
            "+++ b/src/kvhawk/firewall.py\n"
            "@@ -355,4 +355,4 @@\n"
            "-def redact_secrets(text: str) -> tuple[str, int]:\n"
            "+def redact_secrets(text: str, strict: bool = True) -> tuple[str, int]:\n"
        )
        imp = _rpc_call(mcp, 103, "kvhawk_impact", {"diff_text": real_diff})
        assert imp["ok"] is True
        assert "src/kvhawk/firewall.py" in imp["changed_files"]
        assert "redact_secrets" in imp["symbols"]
        assert len(imp["breaking_warnings"]) >= 1
        assert len(imp["affected_files"]) >= 1
        assert imp["risk_level"] == "high"

        # 4. kvhawk_select_tests on real src/kvhawk/images.py and src/kvhawk/up.py
        sel_images = _rpc_call(mcp, 104, "kvhawk_select_tests", {
            "changed_files": ["src/kvhawk/images.py"],
            "max_tests": 8,
        })
        assert sel_images["ok"] is True
        img_tests = [t["test_file"] for t in sel_images["selected_tests"]]
        assert len(img_tests) >= 1
        assert any("image" in tf or "hardening" in tf or "docker" in tf for tf in img_tests), img_tests
        assert sel_images["pytest_command"].startswith("pytest -q ")

        sel_up = _rpc_call(mcp, 105, "kvhawk_select_tests", {
            "changed_files": ["src/kvhawk/up.py"],
            "max_tests": 8,
        })
        assert sel_up["ok"] is True
        up_tests = [t["test_file"] for t in sel_up["selected_tests"]]
        assert len(up_tests) >= 1
        assert any("up" in tf for tf in up_tests), up_tests
        assert sel_up["pytest_command"].startswith("pytest -q ")

        # 5. Forget cleanup
        fgt = _rpc_call(mcp, 106, "kvhawk_forget", {"key": "zero_torch_default"})
        assert fgt["removed"] is True
    finally:
        ws.close()
