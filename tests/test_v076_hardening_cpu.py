"""CPU-only Zero-PyTorch production hardening tests for v0.7.6 (#1, #2, #4, #5)."""
from __future__ import annotations

import importlib.abc
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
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
    repo = root / "harden_repo"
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


def _http_raw(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read()
        hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        exc.close()
        return int(exc.code), hdrs, body


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 5.0) -> tuple[int, dict[str, Any]]:
    st, _hdrs, raw = _http_raw(url, payload=payload, timeout_s=timeout_s)
    return st, json.loads(raw.decode("utf-8"))


# ---------------------------------------------------------------------------
# #1A. Corrupt `.kvimage` on disk -> `kvhawk up --once` quarantines & auto-heals
# ---------------------------------------------------------------------------
def test_corrupt_kvimage_auto_heals_via_quarantine_and_remint(tmp_path: Path):
    repo = _make_fixture_repo(tmp_path)
    store = tmp_path / "kvstore_heal"

    # 1. Initial clean mint
    p1 = subprocess.run(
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
    assert p1.returncode == 0, p1.stderr
    info1 = json.loads(p1.stdout)
    assert info1["ok"] is True
    assert info1["auto_healed"] is False

    # 2. Corrupt binary artifact inside the minted `.kvimage`
    img_dirs = [p for p in (store / "images").glob("*/*") if p.is_dir()]
    assert len(img_dirs) == 1
    corrupt_target = img_dirs[0] / "chunk_records.bin"
    assert corrupt_target.is_file()
    corrupt_target.write_bytes(b"CORRUPT_TRUNCATED_BYTES_0xDEAD")

    # 3. `kvhawk up --once` must quarantine & cleanly re-mint (exit 0)
    p2 = subprocess.run(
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
    assert p2.returncode == 0, p2.stderr
    assert "WARNING: corrupt .kvimage quarantined" in p2.stderr
    info2 = json.loads(p2.stdout)
    assert info2["ok"] is True
    assert info2["auto_healed"] is True
    assert info2["remounted"] is False
    assert info2["self_check"]["ok"] is True
    q_path = Path(info2["quarantined_path"])
    assert q_path.is_dir()
    assert q_path.name.startswith("quarantine-")
    assert (q_path / "chunk_records.bin").read_bytes() == b"CORRUPT_TRUNCATED_BYTES_0xDEAD"


# ---------------------------------------------------------------------------
# #1B. Watcher burst debounce (10 writes -> 1 `.kvlayer`) + `.git/index.lock` hold-off
# ---------------------------------------------------------------------------
def test_watcher_burst_debounce_and_git_lock_holdoff(tmp_path: Path):
    from kvhawk.up import KVLayerLiveWatcher, mint_or_mount_repo

    repo = _make_fixture_repo(tmp_path)
    (repo / ".git").mkdir(parents=True, exist_ok=True)
    index_lock = repo / ".git" / "index.lock"

    store = tmp_path / "kvstore_debounce"
    mount = mint_or_mount_repo(repo, store_dir=store, mode="lexical")
    watcher = KVLayerLiveWatcher(
        mount.workspace,
        repo,
        store / "layers",
        initial_hashes=mount.file_hashes,
        poll_interval_ms=40,
        debounce_ms=220,
    )
    try:
        # Hold `.git/index.lock` during a 10-file burst (simulating `git rebase`)
        index_lock.write_text("locked", encoding="utf-8")
        watcher.start()

        for i in range(10):
            (repo / f"burst_mod_{i:02d}.py").write_text(
                f"def burst_func_{i:02d}() -> int:\n    return {i}\n",
                encoding="utf-8",
            )
            time.sleep(0.01)

        # Wait longer than debounce window while git lock is held -> MUST NOT commit yet
        time.sleep(0.45)
        assert watcher.layers_committed == 0, f"Committed while .git/index.lock held: {watcher.stats()}"
        assert watcher.git_lock_deferrals >= 1

        # Release `.git/index.lock` -> all 10 files must coalesce into ONE single `.kvlayer` commit
        index_lock.unlink()
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if watcher.layers_committed >= 1:
                break
            time.sleep(0.04)

        # Give an extra tick to ensure no split follow-up commits occur
        time.sleep(0.30)
        assert watcher.layers_committed == 1, f"Expected 1 coalesced .kvlayer, got {watcher.stats()}"
        assert watcher.files_committed == 10

        res = mount.workspace.search("burst_func_09", top_k=5)
        hits = res.get("hits") or res.get("results") or []
        assert any("burst_func_09" in str(h.get("text", "")) for h in hits)
    finally:
        watcher.stop()
        mount.workspace.close()


# ---------------------------------------------------------------------------
# #2. Secret-Leak & `.env` Hard-Wall + outbound `redact_secrets` + `/v1/stats`
# ---------------------------------------------------------------------------
def test_secret_firewall_and_outbound_redaction(tmp_path: Path):
    from kvhawk.firewall import redact_secrets
    from kvhawk.up import KVHawkUpRuntime

    # Unit check redact_secrets on all 5 required secret classes (constructed via concat)
    fake_sk = "sk-" + "liveTestSecretKey1234567890"
    fake_ghp = "ghp_" + "AbCdEfGhIjKlMnOpQrStUvWxYz1234"
    fake_aws = "AKIA" + "1234567890ABCDEF"
    fake_pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAtest\n-----END RSA PRIVATE KEY-----"
    fake_bearer = "Bearer " + "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9_payload"

    sample_text = f"a={fake_sk} b={fake_ghp} c={fake_aws}\n{fake_pem}\nauth={fake_bearer}"
    scrubbed, n_red = redact_secrets(sample_text)
    assert n_red >= 5
    for secret_val in (fake_sk, fake_ghp, fake_aws, "MIIEpAIBAAKCAQEAtest", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"):
        assert secret_val not in scrubbed
    assert "[REDACTED_SECRET]" in scrubbed

    # Repo hard-wall: secret filenames MUST NEVER enter `.kvimage` or search hits
    repo = _make_fixture_repo(tmp_path)
    (repo / ".env").write_text("DATABASE_URL=postgres://CANARY_ENV_SECRET_9911\n", encoding="utf-8")
    (repo / "id_rsa").write_text("CANARY_ID_RSA_KEY_9922\n", encoding="utf-8")
    (repo / "credentials.json").write_text('{"api_key": "CANARY_CREDS_JSON_9933"}\n', encoding="utf-8")
    (repo / "prod.credentials").write_text("token=CANARY_DOT_CREDS_9944\n", encoding="utf-8")
    (repo / "app_secret.json").write_text('{"secret": "CANARY_SECRET_JSON_9955"}\n', encoding="utf-8")

    received_bodies: list[dict[str, Any]] = []

    class _MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_bodies.append(body)
            resp = {
                "id": "chatcmpl-secret-check",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "mock-gpt"),
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Checked."}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    mock_port = mock_srv.server_address[1]
    mock_t = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    mock_t.start()

    rt = KVHawkUpRuntime(
        repo_path=repo,
        host="127.0.0.1",
        port=0,
        store_dir=tmp_path / "kvstore_sec",
        mode="lexical",
        upstream_url=f"http://127.0.0.1:{mock_port}/v1",
        upstream_model="mock-gpt",
        watch=False,
    )
    try:
        info = rt.start()
        assert info["n_files"] == 2  # only checksum.py & service.py
        base = f"http://127.0.0.1:{rt.bound_port}"

        for canary in (
            "CANARY_ENV_SECRET_9911",
            "CANARY_ID_RSA_KEY_9922",
            "CANARY_CREDS_JSON_9933",
            "CANARY_DOT_CREDS_9944",
            "CANARY_SECRET_JSON_9955",
        ):
            st_s, body_s = _http_json(f"{base}/v1/search", {"query": canary, "top_k": 5})
            assert st_s == 200
            hits = body_s.get("hits") or body_s.get("results") or []
            assert not any(canary in str(h.get("text", "")) for h in hits)

        # Outbound secret redaction before hitting mock `--upstream`
        st_c, body_c = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "mock-gpt",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Refactor service.py using key {fake_sk} and {fake_aws} with {fake_bearer}",
                    }
                ],
            },
        )
        assert st_c == 200
        assert len(received_bodies) == 1
        sent_dump = json.dumps(received_bodies[0])
        assert fake_sk not in sent_dump
        assert fake_aws not in sent_dump
        assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in sent_dump
        assert "[REDACTED_SECRET]" in sent_dump
        assert body_c["x_kvhawk"]["secrets_redacted"] >= 3

        st_st, stats = _http_json(f"{base}/v1/stats")
        assert st_st == 200
        assert stats["secrets_redacted"] >= 3
        assert stats["proxy"]["secrets_redacted"] >= 3
    finally:
        rt.stop()
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# #4A. `stream: true` SSE (local & upstream) + `tools`/`tool_calls` pass-through
# ---------------------------------------------------------------------------
def test_sse_streaming_and_tools_passthrough(tmp_path: Path):
    from kvhawk.up import KVHawkUpRuntime

    repo = _make_fixture_repo(tmp_path)
    received: list[dict[str, Any]] = []

    class _MockOpenAI(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(body)
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                chunk1 = {
                    "id": "chatcmpl-sse-up",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": body.get("model", "mock-gpt"),
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}, "finish_reason": None}],
                }
                chunk2 = {
                    "id": "chatcmpl-sse-up",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": body.get("model", "mock-gpt"),
                    "choices": [{"index": 0, "delta": {"content": "streamed!"}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(chunk1)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(chunk2)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            resp = {
                "id": "chatcmpl-tool-up",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "mock-gpt"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_abc123",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": '{"path":"checksum.py"}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAI)
    mock_port = mock_srv.server_address[1]
    mock_t = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    mock_t.start()

    rt = KVHawkUpRuntime(
        repo_path=repo,
        host="127.0.0.1",
        port=0,
        store_dir=tmp_path / "kvstore_sse",
        mode="lexical",
        upstream_url=f"http://127.0.0.1:{mock_port}/v1",
        upstream_model="mock-gpt",
        watch=False,
    )
    try:
        rt.start()
        base = f"http://127.0.0.1:{rt.bound_port}"

        # 1. Local lookup with `stream: true` -> valid SSE ending in `data: [DONE]`
        st_l, hdrs_l, raw_l = _http_raw(
            f"{base}/v1/chat/completions",
            {
                "model": "mock-gpt",
                "stream": True,
                "messages": [{"role": "user", "content": "Where is calculate_legacy_checksum defined?"}],
            },
        )
        assert st_l == 200
        assert "text/event-stream" in hdrs_l.get("content-type", "")
        text_l = raw_l.decode("utf-8")
        assert "data: [DONE]" in text_l
        data_lines_l = [ln[6:] for ln in text_l.splitlines() if ln.startswith("data: ") and ln != "data: [DONE]"]
        assert len(data_lines_l) >= 2
        parsed_chunks_l = [json.loads(dl) for dl in data_lines_l]
        assert all(c["object"] == "chat.completion.chunk" for c in parsed_chunks_l)
        combined_l = "".join(c["choices"][0]["delta"].get("content", "") for c in parsed_chunks_l)
        assert "calculate_legacy_checksum" in combined_l
        assert len(received) == 0  # answered locally, 0 upstream calls

        # 2. Upstream synthesis with `stream: true` -> valid SSE passthrough ending in `data: [DONE]`
        st_u, hdrs_u, raw_u = _http_raw(
            f"{base}/v1/chat/completions",
            {
                "model": "mock-gpt",
                "stream": True,
                "messages": [{"role": "user", "content": "Refactor checksum.py to use CRC32."}],
            },
        )
        assert st_u == 200
        assert "text/event-stream" in hdrs_u.get("content-type", "")
        text_u = raw_u.decode("utf-8")
        assert "data: [DONE]" in text_u
        assert "Hello " in text_u and "streamed!" in text_u
        assert len(received) == 1

        # 3. `tools` / `tool_choice` payload MUST pass through untouched (never hijacked locally!)
        tools_spec = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ]
        st_t1, body_t1 = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "mock-gpt",
                "tools": tools_spec,
                "tool_choice": "auto",
                "messages": [{"role": "user", "content": "Where is calculate_legacy_checksum defined?"}],
            },
        )
        assert st_t1 == 200
        assert len(received) == 2
        assert received[-1]["tools"] == tools_spec
        assert received[-1]["tool_choice"] == "auto"
        assert body_t1["x_kvhawk"]["tool_passthrough"] is True
        assert body_t1["choices"][0]["message"]["tool_calls"][0]["id"] == "call_abc123"

        # 4. Follow-up turn with `tool_calls` + `role == "tool"` passes through completely untouched
        tool_messages = [
            {"role": "user", "content": "Where is calculate_legacy_checksum defined?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"checksum.py"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_abc123",
                "name": "read_file",
                "content": "def calculate_legacy_checksum(data: bytes) -> int: return sum(data) % 65521",
            },
        ]
        st_t2, body_t2 = _http_json(
            f"{base}/v1/chat/completions",
            {"model": "mock-gpt", "messages": tool_messages},
        )
        assert st_t2 == 200
        assert len(received) == 3
        assert received[-1]["messages"] == tool_messages
        assert body_t2["x_kvhawk"]["tool_passthrough"] is True
    finally:
        rt.stop()
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# #4B. Backpressure Semaphore (503 + Retry-After) & Upstream 503 -> 200 Retry
# ---------------------------------------------------------------------------
def test_backpressure_503_and_upstream_retry(tmp_path: Path):
    from kvhawk.up import KVHawkUpRuntime

    repo = _make_fixture_repo(tmp_path)
    gate_entered = threading.Event()
    release_gate = threading.Event()
    attempt_counter = {"n": 0}
    mode_flag = {"mode": "retry"}

    class _FlakySlowUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if mode_flag["mode"] == "retry":
                attempt_counter["n"] += 1
                if attempt_counter["n"] == 1:
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "0.02")
                    body = b'{"error":"temporary overload"}'
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
            elif mode_flag["mode"] == "slow":
                gate_entered.set()
                release_gate.wait(timeout=3.0)

            resp = {
                "id": "chatcmpl-ok",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "mock-gpt",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FlakySlowUpstream)
    mock_port = mock_srv.server_address[1]
    mock_t = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    mock_t.start()

    rt = KVHawkUpRuntime(
        repo_path=repo,
        host="127.0.0.1",
        port=0,
        store_dir=tmp_path / "kvstore_bp",
        mode="lexical",
        upstream_url=f"http://127.0.0.1:{mock_port}/v1",
        upstream_model="mock-gpt",
        max_concurrent_requests=1,
        watch=False,
    )
    try:
        rt.start()
        base = f"http://127.0.0.1:{rt.bound_port}"

        # 1. Upstream 503 -> 200 retry succeeds transparently
        st_r, body_r = _http_json(
            f"{base}/v1/chat/completions",
            {"model": "mock-gpt", "messages": [{"role": "user", "content": "Refactor checksum.py cleanly."}]},
            timeout_s=10.0,
        )
        assert st_r == 200
        assert attempt_counter["n"] == 2
        assert body_r["choices"][0]["message"]["content"] == "OK"

        # Wait briefly if handler thread is still unwinding `finally: concurrency_sem.release()`
        st_st, stats = 503, {}
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            st_st, stats = _http_json(f"{base}/v1/stats", timeout_s=5.0)
            if st_st != 503:
                break
            time.sleep(0.02)
        assert st_st == 200
        assert stats["upstream_retries"] == 1

        # 2. Backpressure semaphore (`max_concurrent_requests=1`) returns 503 + Retry-After when saturated
        mode_flag["mode"] = "slow"
        first_res: dict[str, Any] = {}

        def _slow_call() -> None:
            st1, _, _ = _http_raw(
                f"{base}/v1/chat/completions",
                {"model": "mock-gpt", "messages": [{"role": "user", "content": "Refactor service.py cleanly."}]},
                timeout_s=10.0,
            )
            first_res["status"] = st1

        t1 = threading.Thread(target=_slow_call, daemon=True)
        t1.start()
        assert gate_entered.wait(timeout=8.0), "First request never reached upstream"

        # Second concurrent request must be immediately rejected with 503 + Retry-After
        st2, hdrs2, body2 = _http_raw(f"{base}/v1/search", {"query": "checksum", "top_k": 3}, timeout_s=3.0)
        assert st2 == 503, f"Expected 503 when saturated, got {st2}: {body2!r}"
        assert "retry-after" in hdrs2

        release_gate.set()
        t1.join(timeout=8.0)
        assert first_res.get("status") == 200
    finally:
        release_gate.set()
        rt.stop()
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# #5. On-Disk Schema Versioning & Auto-Migration (`Ridge-KV -> FCD` Gate)
# ---------------------------------------------------------------------------
def test_schema_versioning_and_fcd_migration_gate(tmp_path: Path):
    from kvhawk.images import KVIMAGE_FORMAT_VERSION, KVImageStore, check_image_compatibility
    from kvhawk.up import mint_or_mount_repo

    repo = _make_fixture_repo(tmp_path)
    store_dir = tmp_path / "kvstore_schema"
    img_store = KVImageStore(store_dir / "images")

    built = img_store.build_image(
        repo,
        "schema-test:v1",
        mode="lexical",
        model_weight_sha="weights_sha_v1",
    )
    assert built["format_version"] == KVIMAGE_FORMAT_VERSION
    assert built["model_weight_sha"] == "weights_sha_v1"
    img_dir = Path(built["image_dir"])

    # Exact match -> "mount"
    c_ok = check_image_compatibility(
        img_dir,
        expected_format_version=KVIMAGE_FORMAT_VERSION,
        expected_model_weight_sha="weights_sha_v1",
    )
    assert c_ok["action"] == "mount" and c_ok["compatible"] is True

    # format_version mismatch -> "remint_format_mismatch"
    c_fmt = check_image_compatibility(
        img_dir,
        expected_format_version="2.0",
        expected_model_weight_sha="weights_sha_v1",
    )
    assert c_fmt["action"] == "remint_format_mismatch" and c_fmt["compatible"] is False

    # Weight drift + BLOCKED_FCD_ROT -> "remint_fcd_blocked"
    c_rot = check_image_compatibility(
        img_dir,
        expected_format_version=KVIMAGE_FORMAT_VERSION,
        expected_model_weight_sha="weights_sha_v2",
        fcd_verdict="BLOCKED_FCD_ROT",
    )
    assert c_rot["action"] == "remint_fcd_blocked" and c_rot["compatible"] is False

    # Weight drift + PASS FCD -> "bridge_ridge_ok"
    c_bridge = check_image_compatibility(
        img_dir,
        expected_format_version=KVIMAGE_FORMAT_VERSION,
        expected_model_weight_sha="weights_sha_v2",
        fcd_verdict="PASS",
    )
    assert c_bridge["action"] == "bridge_ridge_ok" and c_bridge["compatible"] is True

    # End-to-end auto-migration in `mint_or_mount_repo`
    up_store = tmp_path / "kvstore_up_mig"
    m1 = mint_or_mount_repo(repo, store_dir=up_store, mode="lexical", model_weight_sha="weights_sha_v1")
    m1.workspace.close()
    assert m1.remounted is False

    # Drifted weights + BLOCKED_FCD_ROT -> triggers clean re-mint
    m2 = mint_or_mount_repo(
        repo,
        store_dir=up_store,
        mode="lexical",
        model_weight_sha="weights_sha_v2",
        fcd_verdict="BLOCKED_FCD_ROT",
    )
    m2.workspace.close()
    assert m2.remounted is False
    assert m2.migration_action == "remint_fcd_blocked"

    # Drifted weights + PASS FCD -> allows Ridge-KV bridge mount without re-mint
    m3 = mint_or_mount_repo(
        repo,
        store_dir=up_store,
        mode="lexical",
        model_weight_sha="weights_sha_v3",
        fcd_verdict="PASS",
    )
    m3.workspace.close()
    assert m3.remounted is True
    assert m3.migration_action == "bridge_ridge_ok"
