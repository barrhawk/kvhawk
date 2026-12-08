"""CPU-only Zero-PyTorch tests for v0.7.5: `kvhawk up --gpu`, `--upstream` hybrid proxy, and `Dockerfile.cuda`."""
from __future__ import annotations

import importlib
import importlib.abc
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
# Test 1: Strict Zero-PyTorch Module-Level Import Invariant
# ---------------------------------------------------------------------------
def test_zero_pytorch_module_level_imports():
    for mod_name in ("kvhawk", "kvhawk.up", "kvhawk.gpu_live_backend", "kvhawk.server"):
        mod = importlib.import_module(mod_name)
        assert mod is not None
    for forbidden in ("torch", "triton", "transformers"):
        assert forbidden not in sys.modules


# ---------------------------------------------------------------------------
# Test 2: `kvhawk up --gpu --gpu-dry-run --once` + Watcher Incremental Re-Mint
# ---------------------------------------------------------------------------
def test_kvhawk_up_gpu_dry_run_once_and_incremental_remint(tmp_path: Path):
    from kvhawk.up import KVHawkUpRuntime

    repo = _make_fixture_repo(tmp_path)
    store = tmp_path / "kvstore_gpu"

    # 2a. CLI `kvhawk up --gpu --gpu-dry-run --once --json`
    proc = subprocess.run(
        [
            sys.executable, "-m", "kvhawk.cli", "up", str(repo),
            "--store", str(store), "--port", "0",
            "--gpu", "--gpu-dry-run", "--once", "--json",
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
    assert proc.returncode == 0, proc.stderr
    info_cli = json.loads(proc.stdout)
    assert info_cli["ok"] is True
    assert info_cli["self_check"]["ok"] is True
    assert info_cli["gpu"] is not None
    assert info_cli["gpu"]["dry_run"] is True
    assert info_cli["gpu"]["k_codec_mode"] == "pure3b_lloyd_max"
    assert info_cli["gpu"]["segment_tokens"] == 4096
    assert info_cli["gpu"]["left_ctx_tokens"] == 256
    assert info_cli["gpu"]["use_cuda_graph"] is True
    assert info_cli["gpu"]["full_mints"] == 1

    # 2b. Live runtime: watcher file edits automatically trigger `incremental_remint_files` + LSM compaction
    rt = KVHawkUpRuntime(
        repo_path=repo,
        host="127.0.0.1",
        port=0,
        store_dir=tmp_path / "kvstore_gpu_live",
        mode="lexical",
        gpu=True,
        gpu_dry_run=True,
        gpu_compaction_interval=2,
        watch=True,
        poll_interval_ms=60,
    )
    try:
        start_info = rt.start()
        assert start_info["ok"] is True
        assert rt.gpu_server is not None
        base = f"http://127.0.0.1:{rt.bound_port}"

        # /v1/chat/completions routes to Live3BitRepoServer in --gpu mode
        st_c, body_c = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "google/gemma-4-26B-A4B-it",
                "messages": [{"role": "user", "content": "Where is calculate_legacy_checksum defined?"}],
            },
        )
        assert st_c == 200
        assert body_c["x_kvhawk"]["backend"] == "live_3bit_dry_run"
        assert body_c["x_kvhawk"]["k_codec_mode"] == "pure3b_lloyd_max"
        assert body_c["x_kvhawk"]["pool0_generation"] == 1

        # Edit 1 -> watcher commits .kvlayer -> triggers incremental_remint_files
        (repo / "checksum.py").write_text(
            '"""Checksum utilities v2."""\n'
            "def calculate_v2_checksum(data: bytes) -> int:\n"
            "    return (sum(data) + 1) % 65521\n",
            encoding="utf-8",
        )
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if rt.gpu_server.stats()["incremental_remints"] >= 1:
                break
            time.sleep(0.05)

        gst1 = rt.gpu_server.stats()
        assert gst1["incremental_remints"] >= 1
        assert "checksum.py" in gst1["last_remint_paths"]
        assert gst1["pool0_generation"] >= 2

        # Edit 2 -> triggers periodic BackgroundKVLSMCompactor compaction (interval=2)
        (repo / "service.py").write_text(
            '"""Service caller v2."""\n'
            "from checksum import calculate_v2_checksum\n\n"
            "def verify_payload(payload: bytes, expected: int) -> bool:\n"
            "    return calculate_v2_checksum(payload) == expected\n",
            encoding="utf-8",
        )
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if rt.gpu_server.stats()["compactions_triggered"] >= 1:
                break
            time.sleep(0.05)

        gst2 = rt.gpu_server.stats()
        assert gst2["incremental_remints"] >= 2
        assert gst2["compactions_triggered"] >= 1

        st_s, body_s = _http_json(f"{base}/v1/stats")
        assert st_s == 200 and body_s["ok"] is True
        assert body_s["gpu"]["incremental_remints"] >= 2
        assert body_s["gpu"]["compactions_triggered"] >= 1
    finally:
        rt.stop()


# ---------------------------------------------------------------------------
# Test 3: End-to-End `--upstream` Hybrid Proxy vs Local Mock OpenAI Upstream
# ---------------------------------------------------------------------------
def test_kvhawk_up_upstream_hybrid_proxy_savings(tmp_path: Path):
    from kvhawk.up import KVHawkUpRuntime

    repo = _make_fixture_repo(tmp_path)
    received_upstream_requests: list[dict[str, Any]] = []

    class _MockUpstreamHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_upstream_requests.append(body)
            resp = {
                "id": "chatcmpl-mock-upstream-1",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "mock-gpt"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Refactored verify_payload to validate checksum cleanly.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstreamHandler)
    mock_port = mock_srv.server_address[1]
    mock_thread = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    mock_thread.start()

    rt = KVHawkUpRuntime(
        repo_path=repo,
        host="127.0.0.1",
        port=0,
        store_dir=tmp_path / "kvstore_proxy",
        mode="lexical",
        upstream_url=f"http://127.0.0.1:{mock_port}/v1",
        upstream_model="mock-gpt-4o",
        upstream_price_per_1m_in=3.00,
        upstream_price_per_1m_out=15.00,
        watch=False,
    )
    try:
        info = rt.start()
        assert info["ok"] is True
        assert info["proxy"]["enabled"] is True
        base = f"http://127.0.0.1:{rt.bound_port}"

        # (a) Direct symbol lookup -> answered locally with 0 upstream calls!
        st_a, body_a = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "mock-gpt-4o",
                "messages": [{"role": "user", "content": "Where is calculate_legacy_checksum defined?"}],
            },
        )
        assert st_a == 200
        assert len(received_upstream_requests) == 0, "Direct local lookup must NOT hit upstream"
        assert body_a["x_kvhawk"]["route"] == "local"
        assert body_a["x_kvhawk"]["upstream_forwarded"] is False
        assert "checksum.py" in body_a["choices"][0]["message"]["content"]

        # (b) Complex prompt with bloated raw repo file dump -> stripped + distilled + forwarded
        bloated_dump = (
            "```python\n"
            + "\n".join(f"# redundant raw repo line {i}: def dummy_helper_{i}(x): return x + {i}" for i in range(180))
            + "\n```\n\n"
            "Please refactor verify_payload in service.py to also log checksum mismatches and explain the design."
        )
        st_b, body_b = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "mock-gpt-4o",
                "messages": [{"role": "user", "content": bloated_dump}],
            },
        )
        assert st_b == 200
        assert len(received_upstream_requests) == 1
        assert body_b["x_kvhawk"]["route"] == "upstream"
        assert body_b["x_kvhawk"]["upstream_forwarded"] is True
        assert body_b["x_kvhawk"]["stripped_chars"] > 4000
        assert body_b["x_kvhawk"]["baseline_prompt_tokens"] > body_b["x_kvhawk"]["forwarded_prompt_tokens"]
        assert body_b["x_kvhawk"]["tokens_saved"] > 0
        assert body_b["x_kvhawk"]["usd_saved"] > 0.0

        # Confirm mock upstream actually received compact distilled context instead of raw dump
        fwd_msgs = received_upstream_requests[0]["messages"]
        fwd_joined = "\n".join(m["content"] for m in fwd_msgs)
        assert len(fwd_joined) < len(bloated_dump) * 0.4
        assert "[KVHAWK VERIFIED .KVIMAGE CONTEXT]" in fwd_joined

        # Verify /v1/stats exposes live savings counters
        st_st, body_st = _http_json(f"{base}/v1/stats")
        assert st_st == 200 and body_st["ok"] is True
        assert body_st["tokens_saved"] > 0
        assert body_st["usd_saved"] > 0.0
        assert body_st["local_handled"] == 1
        assert body_st["upstream_forwarded"] == 1
        assert body_st["proxy"]["tokens_saved"] == body_st["tokens_saved"]
        assert body_st["proxy"]["usd_saved"] == body_st["usd_saved"]
        assert body_st["proxy"]["baseline_prompt_tokens"] > body_st["proxy"]["forwarded_prompt_tokens"]
    finally:
        rt.stop()
        mock_srv.shutdown()
        mock_srv.server_close()


# ---------------------------------------------------------------------------
# Test 4: `Dockerfile.cuda` & `.dockerignore` Packaging Sanity Check
# ---------------------------------------------------------------------------
def test_dockerfile_cuda_and_dockerignore_sanity():
    df_path = REPO_ROOT / "Dockerfile.cuda"
    di_path = REPO_ROOT / ".dockerignore"
    assert df_path.is_file(), f"Missing {df_path}"
    assert di_path.is_file(), f"Missing {di_path}"

    df = df_path.read_text(encoding="utf-8")
    assert "nvidia/cuda:" in df
    assert "python3.12" in df
    assert ".[gpu,crypto]" in df
    assert "EXPOSE 8742" in df
    assert 'ENTRYPOINT ["kvhawk"]' in df
    assert 'CMD ["up", "/repo", "--gpu", "--host", "0.0.0.0", "--port", "8742"]' in df

    di = di_path.read_text(encoding="utf-8").splitlines()
    for required_ignore in (".git", "results/stage25", "*.pdf", "__pycache__", ".kvhawk"):
        assert required_ignore in di, f".dockerignore missing {required_ignore!r}"
