"""CPU-only Zero-PyTorch tests for `kvhawk up` and the v0.7.4 Hybrid Agent Shootout."""
from __future__ import annotations

import importlib.abc
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ---------------------------------------------------------------------------
# Strict Zero-PyTorch Import Blocker (`torch`, `triton`, `transformers`)
# ---------------------------------------------------------------------------
class _BlockHeavyMLImports(importlib.abc.MetaPathFinder):
    BLOCKED = ("torch", "triton", "transformers")

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        root = fullname.split(".", 1)[0]
        if root in self.BLOCKED:
            raise ImportError(f"Blocked forbidden heavy ML import in CPU test: {fullname}")
        return None


@pytest.fixture(autouse=True)
def _enforce_zero_pytorch(monkeypatch: pytest.MonkeyPatch):
    blocker = _BlockHeavyMLImports()
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])
    for mod in ("torch", "triton", "transformers"):
        assert mod not in sys.modules, f"{mod} was imported before test started"
    yield
    for mod in ("torch", "triton", "transformers"):
        assert mod not in sys.modules, f"{mod} was imported during CPU test"


def _make_fixture_repo(root: Path) -> Path:
    repo = root / "sample_repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "checksum.py").write_text(
        '"""Checksum utilities."""\n'
        "def calculate_legacy_checksum(data: bytes) -> int:\n"
        "    return sum(data) % 65521\n",
        encoding="utf-8",
    )
    (repo / "service.py").write_text(
        '"""Service caller."""\n'
        "from checksum import calculate_legacy_checksum\n\n"
        "def verify_payload(payload: bytes, expected: int) -> bool:\n"
        "    return calculate_legacy_checksum(payload) == expected\n",
        encoding="utf-8",
    )
    return repo


def _http_json(url: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Test 1: `kvhawk up --once` (mint, mount, self-check, remount, print-configs)
# ---------------------------------------------------------------------------
def test_kvhawk_up_once_and_remount(tmp_path: Path):
    from kvhawk.cli import main as cli_main

    repo = _make_fixture_repo(tmp_path)
    store = tmp_path / "kvstore"

    # 1a. --print-configs exits 0 with Claude Code / Cline / Continue / Aider snippets
    proc_cfg = subprocess.run(
        [sys.executable, "-m", "kvhawk.cli", "up", str(repo), "--print-configs", "--json"],
        capture_output=True,
        text=True,
        env={
            **{k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC")},
            "PYTHONPATH": str(SRC_DIR),
            "PATH": "",
        },
        check=False,
    )
    assert proc_cfg.returncode == 0, proc_cfg.stderr
    cfgs = json.loads(proc_cfg.stdout)
    assert "claude_code_mcp" in cfgs
    assert "cline" in cfgs and "continue" in cfgs and "aider" in cfgs

    # 1b. Cold mint + --once self-check
    proc1 = subprocess.run(
        [
            sys.executable, "-m", "kvhawk.cli", "up", str(repo),
            "--store", str(store), "--port", "0", "--once", "--json",
        ],
        capture_output=True,
        text=True,
        env={
            **{k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC")},
            "PYTHONPATH": str(SRC_DIR),
            "PATH": "",
        },
        check=False,
    )
    assert proc1.returncode == 0, proc1.stderr
    info1 = json.loads(proc1.stdout)
    assert info1["ok"] is True
    assert info1["remounted"] is False
    assert info1["self_check"]["ok"] is True
    assert info1["self_check"]["health_status"] == 200
    assert info1["self_check"]["models_count"] >= 2
    assert info1["self_check"]["search_status"] == 200
    assert info1["self_check"]["stats_status"] == 200

    # 1c. Warm remount on same persistent store
    proc2 = subprocess.run(
        [
            sys.executable, "-m", "kvhawk.cli", "up", str(repo),
            "--store", str(store), "--port", "0", "--once", "--json",
        ],
        capture_output=True,
        text=True,
        env={
            **{k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC")},
            "PYTHONPATH": str(SRC_DIR),
            "PATH": "",
        },
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    info2 = json.loads(proc2.stdout)
    assert info2["ok"] is True
    assert info2["remounted"] is True
    assert info2["self_check"]["ok"] is True
    assert cli_main is not None


# ---------------------------------------------------------------------------
# Test 2: Live file edit -> watcher commits `.kvlayer` -> 0 stale hits
# ---------------------------------------------------------------------------
def test_kvhawk_up_live_watcher_kvlayer_zero_stale(tmp_path: Path):
    from kvhawk.up import KVHawkUpRuntime

    repo = _make_fixture_repo(tmp_path)
    store = tmp_path / "kvstore_live"
    rt = KVHawkUpRuntime(
        repo_path=repo,
        host="127.0.0.1",
        port=0,
        store_dir=store,
        mode="lexical",
        gateway_mode="local_only",
        watch=True,
        poll_interval_ms=80,
    )
    try:
        info = rt.start()
        assert info["ok"] is True
        base = f"http://127.0.0.1:{rt.bound_port}"

        # Verify OpenAI-compatible /v1/models and /v1/chat/completions
        st_m, body_m = _http_json(f"{base}/v1/models")
        assert st_m == 200 and body_m["object"] == "list"

        st_c, body_c = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "kvhawk-local-system1",
                "messages": [{"role": "user", "content": "Where is calculate_legacy_checksum defined?"}],
            },
        )
        assert st_c == 200 and "choices" in body_c and len(body_c["choices"]) >= 1

        # Confirm original symbol is indexed
        st_s0, body_s0 = _http_json(f"{base}/v1/search", {"query": "calculate_legacy_checksum", "top_k": 5})
        assert st_s0 == 200
        hits0 = body_s0.get("hits", body_s0.get("results", []))
        assert any("calculate_legacy_checksum" in str(h.get("text", "")) for h in hits0)

        # Edit BOTH files on disk to rename calculate_legacy_checksum -> calculate_v2_checksum
        (repo / "checksum.py").write_text(
            '"""Checksum utilities."""\n'
            "def calculate_v2_checksum(data: bytes) -> int:\n"
            "    return sum(data) % 65521\n",
            encoding="utf-8",
        )
        (repo / "service.py").write_text(
            '"""Service caller."""\n'
            "from checksum import calculate_v2_checksum\n\n"
            "def verify_payload(payload: bytes, expected: int) -> bool:\n"
            "    return calculate_v2_checksum(payload) == expected\n",
            encoding="utf-8",
        )

        # Wait for background watcher to automatically commit coalesced `.kvlayer` patch(es)
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if rt.watcher is not None and rt.watcher.files_committed >= 2:
                break
            time.sleep(0.05)

        assert rt.watcher is not None and rt.watcher.layers_committed >= 1
        assert rt.watcher.files_committed >= 2

        # Search for NEW symbol -> must be found
        st_new, body_new = _http_json(f"{base}/v1/search", {"query": "calculate_v2_checksum", "top_k": 5})
        assert st_new == 200
        hits_new = body_new.get("hits", body_new.get("results", []))
        assert any("calculate_v2_checksum" in str(h.get("text", "")) for h in hits_new)

        # Search for OLD symbol -> MUST return 0 stale hits
        st_old, body_old = _http_json(
            f"{base}/v1/search",
            {"query": "calculate_legacy_checksum", "top_k": 8, "expand_graph": False},
        )
        assert st_old == 200
        hits_old = body_old.get("hits", body_old.get("results", []))
        stale_hits = [h for h in hits_old if "calculate_legacy_checksum" in str(h.get("text", ""))]
        assert len(stale_hits) == 0, f"Found stale hits after .kvlayer update: {stale_hits}"

        # Verify /v1/stats reports watcher activity
        st_st, body_st = _http_json(f"{base}/v1/stats")
        assert st_st == 200 and body_st["ok"] is True
        assert body_st["watcher"]["layers_committed"] >= 1
        assert body_st["watcher"]["files_committed"] >= 2
    finally:
        rt.stop()


# ---------------------------------------------------------------------------
# Test 3: Hybrid Agent Shootout JSON-vs-MD Parity & Live Smoke Check
# ---------------------------------------------------------------------------
def test_v074_shootout_report_parity_and_smoke():
    json_path = REPO_ROOT / "results" / "v074_hybrid_agent_shootout_report.json"
    md_path = REPO_ROOT / "results" / "V074_HYBRID_AGENT_SHOOTOUT_REPORT.md"
    assert json_path.is_file(), f"Missing {json_path}"
    assert md_path.is_file(), f"Missing {md_path}"

    rep = json.loads(json_path.read_text(encoding="utf-8"))
    md = md_path.read_text(encoding="utf-8")

    assert rep["compute_units"] == 0.0
    assert rep["kvhawk_setup"]["zero_pytorch"] is True
    s = rep["summary"]
    assert s["n_tasks"] == 20
    assert len(rep["tasks"]) == 20

    # Exact JSON-vs-MD parity checks on headline numbers
    assert f"{s['overall_token_cut_pct']:.2f}%" in md
    assert f"{s['mean_file_recall']:.4f}" in md
    assert f"{s['mean_symbol_recall']:.4f}" in md
    assert f"{s['pytest_passed']}/{s['n_tasks']}" in md
    assert f"{s['retrieval_ms_p50']:.2f} ms" in md
    assert f"{s['kvlayer_update_ms_p50']:.2f} ms" in md
    assert "Honest Scope Disclosure" in md
    assert "--live-openai-base-url" in md

    # Live 2-task smoke check of the shootout runner under Zero-PyTorch block
    sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "v074"))
    import eval_hybrid_agent_shootout as shootout

    smoke = shootout.run_shootout(max_tasks=2, write_reports=False)
    assert smoke["summary"]["n_tasks"] == 2
    assert smoke["summary"]["pytest_passed"] == 2
    assert smoke["summary"]["overall_token_cut_pct"] > 90.0
    assert smoke["kvhawk_setup"]["zero_pytorch"] is True
