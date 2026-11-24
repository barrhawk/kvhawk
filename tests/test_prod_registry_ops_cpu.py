"""CPU tests for Phase-1 image signing, OCI Distribution v2 / file:// registries, and ops utilities."""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import re
import socketserver
import sys
import threading
import types
import urllib.parse
from pathlib import Path
from unittest import mock

import pytest

from kvhawk.images import KVImageStore, OCIRegistryClient, generate_signing_key
from kvhawk.ops import init_mcp_config, pull_onnx_model, run_doctor
from kvhawk.workspace import KVHawkWorkspace


def _build_sample_repo(repo: Path, extra_body: str = "return x + 1") -> None:
    (repo / "src").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "math_ops.py").write_text(
        f"def add_one(x: int) -> int:\n    {extra_body}\n",
        encoding="utf-8",
    )
    (repo / "src" / "service.py").write_text(
        "from src.math_ops import add_one\ndef run_service(n: int) -> int:\n    return add_one(n) * 2\n",
        encoding="utf-8",
    )


def test_signing_keys_sign_verify_tamper_and_export_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo = tmp_path / "repo"
    _build_sample_repo(repo)

    store_a = KVImageStore(tmp_path / "store_a")
    store_b = KVImageStore(tmp_path / "store_b")
    man = store_a.build_image(repo, "svc:v1", mode="hybrid_cpu", dense_model="hash_int8_test")
    img_dir = Path(man["image_dir"])

    # Unsigned verification passes when require_signature=False, fails when require_signature=True
    un_res = store_a.verify_image("svc:v1", require_signature=False)
    assert un_res["verified"] is True
    assert un_res["signature_verified"] is False
    with pytest.raises(ValueError):
        store_a.verify_image("svc:v1", require_signature=True)

    # Unsigned export -> import must succeed when require_signature=False
    unsigned_tar = tmp_path / "unsigned.kvimg.tar.gz"
    exp_un = store_a.export_image("svc:v1", unsigned_tar)
    assert exp_un["signed"] is False
    imp_un = store_b.import_image(unsigned_tar, ref="svc-un:v1", verify=True)
    assert imp_un["verified"] is True
    assert imp_un["signature_verified"] is False

    # 1) Ed25519 keygen ("auto" picks ed25519 when cryptography is installed)
    ed_dir = tmp_path / "keys_ed"
    ed_keys = generate_signing_key(ed_dir, scheme="auto")
    assert ed_keys["scheme"] == "ed25519"
    priv_p = Path(ed_keys["private_key_path"])
    pub_p = Path(ed_keys["public_key_path"])
    if os.name != "nt":
        assert (priv_p.stat().st_mode & 0o777) == 0o600
    assert pub_p.is_file()

    sig_meta = store_a.sign_image("svc:v1", key_path=priv_p)
    assert sig_meta["scheme"] == "ed25519"
    assert (img_dir / "image_signature.json").is_file()

    ver_pub = store_a.verify_image("svc:v1", key_path=pub_p, require_signature=True)
    assert ver_pub["verified"] is True
    assert ver_pub["signature_verified"] is True
    assert ver_pub["signature_scheme"] == "ed25519"

    # Wrong Ed25519 key must fail verification
    other_keys = generate_signing_key(tmp_path / "keys_other", scheme="ed25519")
    with pytest.raises(ValueError):
        store_a.verify_image("svc:v1", key_path=other_keys["public_key_path"], require_signature=True)

    # Signature tamper detection (even when require_signature=False!)
    sig_file = img_dir / "image_signature.json"
    orig_sig_txt = sig_file.read_text(encoding="utf-8")
    tampered_sig = json.loads(orig_sig_txt)
    tampered_sig["signature"] = "A" * len(tampered_sig["signature"])
    sig_file.write_text(json.dumps(tampered_sig), encoding="utf-8")
    with pytest.raises(ValueError):
        store_a.verify_image("svc:v1", key_path=pub_p, require_signature=False)
    sig_file.write_text(orig_sig_txt, encoding="utf-8")

    # Export/import preserves image_signature.json
    signed_tar = tmp_path / "signed_ed.kvimg.tar.gz"
    exp_sig = store_a.export_image("svc:v1", signed_tar)
    assert exp_sig["signed"] is True
    imp_sig = store_b.import_image(signed_tar, verify=True, key_path=pub_p, require_signature=True)
    assert imp_sig["verified"] is True
    assert imp_sig["signature_verified"] is True
    assert (Path(imp_sig["image_dir"]) / "image_signature.json").is_file()
    assert store_b.verify_image("svc:v1", key_path=pub_p, require_signature=True)["signature_verified"] is True

    # 2) Zero-dependency HMAC-SHA256 signing & env-var verification
    hmac_dir = tmp_path / "keys_hmac"
    hmac_keys = generate_signing_key(hmac_dir, scheme="hmac-sha256")
    assert hmac_keys["scheme"] == "hmac-sha256"
    hmac_p = Path(hmac_keys["key_path"])
    if os.name != "nt":
        assert (hmac_p.stat().st_mode & 0o777) == 0o600

    store_a.sign_image("svc:v1", key_path=hmac_p)
    # Without key: require_signature=True must reject; require_signature=False reports signature_verified=False
    with pytest.raises(ValueError):
        store_a.verify_image("svc:v1", require_signature=True)
    no_key_res = store_a.verify_image("svc:v1", require_signature=False)
    assert no_key_res["verified"] is True and no_key_res["signature_verified"] is False

    monkeypatch.setenv("KVHAWK_SIGNING_KEY", str(hmac_p))
    env_res = store_a.verify_image("svc:v1", require_signature=True)
    assert env_res["signature_verified"] is True
    assert env_res["signature_scheme"] == "hmac-sha256"

    # 3) scheme="auto" falls back to hmac-sha256 when cryptography is unavailable
    with mock.patch("kvhawk.images._ed25519_backend", return_value=None):
        fb_keys = generate_signing_key(tmp_path / "keys_fallback", scheme="auto")
    assert fb_keys["scheme"] == "hmac-sha256"
    if os.name != "nt":
        assert (Path(fb_keys["key_path"]).stat().st_mode & 0o777) == 0o600


class _MockOCIRegistryState:
    def __init__(self, expected_token: str | None = None):
        self.expected_token = expected_token
        self.lock = threading.Lock()
        self.blobs: dict[str, bytes] = {}
        self.uploads: dict[str, str] = {}
        self.manifests: dict[tuple[str, str], bytes] = {}
        self.upload_seq = 0


def _make_oci_handler(state: _MockOCIRegistryState):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _check_auth(self) -> bool:
            if state.expected_token is None:
                return True
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {state.expected_token}":
                self.send_response(401)
                self.end_headers()
                return False
            return True

        def do_HEAD(self) -> None:
            if not self._check_auth():
                return
            m = re.match(r"^/v2/(.+)/blobs/(sha256:[0-9a-f]{64})$", self.path)
            if not m:
                self.send_response(404)
                self.end_headers()
                return
            digest = m.group(2)
            with state.lock:
                data = state.blobs.get(digest)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Docker-Content-Digest", digest)
            self.end_headers()

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            m_blob = re.match(r"^/v2/(.+)/blobs/(sha256:[0-9a-f]{64})$", self.path)
            if m_blob:
                digest = m_blob.group(2)
                with state.lock:
                    data = state.blobs.get(digest)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()
                self.wfile.write(data)
                return

            m_man = re.match(r"^/v2/(.+)/manifests/([^/?]+)$", self.path)
            if m_man:
                repo, tag = m_man.group(1), m_man.group(2)
                with state.lock:
                    data = state.manifests.get((repo, tag))
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Type", "application/vnd.oci.image.manifest.v1+json")
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            m = re.match(r"^/v2/(.+)/blobs/uploads/?$", self.path)
            if not m:
                self.send_response(404)
                self.end_headers()
                return
            repo = m.group(1)
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            with state.lock:
                state.upload_seq += 1
                uid = f"up-{state.upload_seq}"
                state.uploads[uid] = repo
            self.send_response(202)
            self.send_header("Location", f"/v2/{repo}/blobs/uploads/{uid}")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_PUT(self) -> None:
            if not self._check_auth():
                return
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""

            m_up = re.match(r"^/v2/(.+)/blobs/uploads/([^/]+)$", parsed.path)
            if m_up:
                uid = m_up.group(2)
                qs = urllib.parse.parse_qs(parsed.query)
                digest = (qs.get("digest") or [""])[0]
                actual = f"sha256:{hashlib.sha256(body).hexdigest()}"
                if uid not in state.uploads or digest != actual:
                    self.send_response(400)
                    self.end_headers()
                    return
                with state.lock:
                    state.blobs[digest] = body
                self.send_response(201)
                self.send_header("Docker-Content-Digest", digest)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            m_man = re.match(r"^/v2/(.+)/manifests/([^/]+)$", parsed.path)
            if m_man:
                repo, tag = m_man.group(1), m_man.group(2)
                with state.lock:
                    state.manifests[(repo, tag)] = body
                self.send_response(201)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            self.send_response(404)
            self.end_headers()

    return _Handler


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def test_oci_registry_client_http_v2_and_file_registry(tmp_path: Path):
    repo = tmp_path / "oci_repo"
    _build_sample_repo(repo, extra_body="return x + 10")

    keys = generate_signing_key(tmp_path / "keys", scheme="ed25519")
    store_push = KVImageStore(tmp_path / "store_push")
    store_push.build_image(repo, "myapp:v1", mode="hybrid_cpu", dense_model="hash_int8_test")
    store_push.sign_image("myapp:v1", key_path=keys["private_key_path"])

    # Modify a single file and build v2 (unchanged artifacts remain identical -> dedup skips blobs!)
    (repo / "src" / "math_ops.py").write_text("def add_one(x: int) -> int:\n    return x + 11\n", encoding="utf-8")
    store_push.build_image(repo, "myapp:v2", mode="hybrid_cpu", dense_model="hash_int8_test")
    store_push.sign_image("myapp:v2", key_path=keys["private_key_path"])

    # 1) Local ThreadingHTTPServer OCI Distribution v2 test
    state = _MockOCIRegistryState(expected_token="oci-secret-tok")
    srv = _ThreadingHTTPServer(("127.0.0.1", 0), _make_oci_handler(state))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        http_client = OCIRegistryClient(f"http://127.0.0.1:{port}", token="oci-secret-tok", store=store_push)
        push_v1 = http_client.push_image("myapp:v1", remote_ref="team/myapp:v1")
        assert push_v1["uploaded_blobs"] > 0
        assert push_v1["skipped_blobs"] == 0

        # v2 rebuild push must deduplicate unchanged blobs via HEAD
        push_v2 = http_client.push_image("myapp:v2", remote_ref="team/myapp:v2")
        assert push_v2["skipped_blobs"] > 0

        # Re-pushing v1 skips every single blob
        push_v1_again = http_client.push_image("myapp:v1", remote_ref="team/myapp:v1")
        assert push_v1_again["uploaded_blobs"] == 0
        assert push_v1_again["skipped_blobs"] == push_v1_again["total_blobs"]

        # Clean pull into fresh store with signature enforcement
        store_pull = KVImageStore(tmp_path / "store_pull_http")
        pull_client = OCIRegistryClient(f"http://127.0.0.1:{port}", token="oci-secret-tok", store=store_pull)
        pulled = pull_client.pull_image(
            "team/myapp:v1",
            verify=True,
            require_signature=True,
            key_path=keys["public_key_path"],
        )
        assert pulled["verified"] is True
        assert pulled["signature_verified"] is True
        assert pulled["ref"] == "myapp:v1"

        # Pulled image mounts zero-reencode in KVHawkWorkspace
        ws = KVHawkWorkspace(repo_path=None, mode="hybrid_cpu", dense_model="hash_int8_test")
        try:
            mnt = ws.mount_image("app", "myapp:v1", namespace="app", verify=True, store_dir=store_pull.root)
            assert mnt["reencoded_files"] == 0
            hits = ws.locate("run_service", namespace="app", top_k=2)["hits"]
            assert any(h["rel_path"] == "src/service.py" for h in hits)
        finally:
            ws.close()
    finally:
        srv.shutdown()
        srv.server_close()

    # 2) file:// local directory registry test
    file_reg_dir = tmp_path / "file_registry"
    file_client = OCIRegistryClient(f"file://{file_reg_dir}", store=store_push)
    fp1 = file_client.push_image("myapp:v1", remote_ref="org/myapp:v1")
    assert fp1["uploaded_blobs"] > 0 and fp1["skipped_blobs"] == 0
    assert (file_reg_dir / "manifests" / "org" / "myapp" / "v1.json").is_file()
    blobs_root = file_reg_dir / "blobs" / "sha256"
    assert blobs_root.is_dir() and any(blobs_root.iterdir())

    fp2 = file_client.push_image("myapp:v2", remote_ref="org/myapp:v2")
    assert fp2["skipped_blobs"] > 0

    store_file_pull = KVImageStore(tmp_path / "store_pull_file")
    file_pull_client = OCIRegistryClient(f"file://{file_reg_dir}", store=store_file_pull)
    pulled_f = file_pull_client.pull_image(
        "org/myapp:v1",
        verify=True,
        require_signature=True,
        key_path=keys["public_key_path"],
    )
    assert pulled_f["verified"] is True
    assert pulled_f["signature_verified"] is True


def test_ops_doctor_pull_onnx_and_init_mcp_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Ensure at least 1 .kvimage in store for run_doctor()
    repo = tmp_path / "doc_repo"
    _build_sample_repo(repo)
    store = KVImageStore(tmp_path / "doc_store")
    store.build_image(repo, "doc:v1", mode="hybrid_cpu", dense_model="hash_int8_test")

    doc = run_doctor(store_dir=store.root)
    assert doc["ok"] is True
    assert doc["platform"]["physical_cpu_cores"] >= 1
    assert doc["onnxruntime"]["available"] is True
    assert "CPUExecutionProvider" in doc["onnxruntime"]["providers"]
    assert doc["tree_sitter"]["language_count"] >= 1
    assert doc["image_store"]["kvimage_count"] == 1
    assert doc["optional_gpu"]["torch_imported"] is False
    assert doc["optional_gpu"]["triton_imported"] is False
    assert doc["optional_gpu"]["transformers_imported"] is False
    for forbidden in ("torch", "transformers", "triton"):
        assert forbidden not in sys.modules

    # Test UDS daemon health path when kvhawk.local_daemon is present
    fake_mod = types.ModuleType("kvhawk.local_daemon")

    class _FakeUDSClient:
        def __init__(self, socket_path=None):
            self.socket_path = socket_path

        def health(self):
            return {"ok": True, "pid": 12345}

    fake_mod.UnixSocketKVHawkClient = _FakeUDSClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kvhawk.local_daemon", fake_mod)
    doc_uds = run_doctor(store_dir=store.root, socket_path=tmp_path / "kvhawk.sock")
    assert doc_uds["uds_daemon"]["available"] is True
    assert doc_uds["uds_daemon"]["healthy"] is True

    # pull_onnx_model(): local path override
    local_onnx_dir = tmp_path / "local_onnx"
    (local_onnx_dir / "onnx").mkdir(parents=True)
    tok_bytes = b'{"version": "1.0", "model": {"vocab": {"[PAD]": 0}}}'
    onnx_bytes = b"MOCK_INT8_ONNX_PAYLOAD_001"
    (local_onnx_dir / "tokenizer.json").write_bytes(tok_bytes)
    (local_onnx_dir / "onnx" / "model_quantized.onnx").write_bytes(onnx_bytes)

    cache_dir = tmp_path / "onnx_cache"
    pin_local = pull_onnx_model(str(local_onnx_dir), cache_dir=cache_dir)
    assert pin_local["source"] == "local"
    assert pin_local["onnx_sha256"] == hashlib.sha256(onnx_bytes).hexdigest()
    assert pin_local["tokenizer_sha256"] == hashlib.sha256(tok_bytes).hexdigest()
    assert Path(pin_local["receipt_path"]).is_file()

    # pull_onnx_model(): preset resolution + mocked huggingface_hub download
    hf_stage = tmp_path / "hf_mock_files"
    hf_stage.mkdir()
    hf_tok = hf_stage / "tokenizer.json"
    hf_onnx = hf_stage / "model_quantized.onnx"
    hf_tok.write_bytes(b'{"tokenizer":"arctic"}')
    hf_onnx.write_bytes(b"ARCTIC_XS_INT8_WEIGHTS")

    def _fake_hf_download(repo_id: str, filename: str, cache_dir: str | None = None) -> str:
        assert repo_id == "Snowflake/snowflake-arctic-embed-xs"
        if filename == "tokenizer.json":
            return str(hf_tok)
        if filename == "onnx/model_quantized.onnx":
            return str(hf_onnx)
        raise FileNotFoundError(filename)

    with mock.patch("huggingface_hub.hf_hub_download", side_effect=_fake_hf_download):
        pin_hf = pull_onnx_model("arctic-xs", cache_dir=cache_dir)
    assert pin_hf["preset"] == "arctic-xs"
    assert pin_hf["model_id"] == "Snowflake/snowflake-arctic-embed-xs"
    assert pin_hf["max_tokens"] == 512
    assert pin_hf["source"] == "huggingface_hub"
    assert pin_hf["onnx_sha256"] == hashlib.sha256(b"ARCTIC_XS_INT8_WEIGHTS").hexdigest()
    parsed_receipt = json.loads(Path(pin_hf["receipt_path"]).read_text(encoding="utf-8"))
    assert parsed_receipt["onnx_sha256"] == pin_hf["onnx_sha256"]

    # init_mcp_config(): dry-run vs atomic non-destructive merge
    mcp_root = tmp_path / "mcp_workspace"
    (mcp_root / ".cursor").mkdir(parents=True)
    (mcp_root / ".gemini" / "antigravity").mkdir(parents=True)

    claude_cfg = mcp_root / ".mcp.json"
    cursor_cfg = mcp_root / ".cursor" / "mcp.json"
    agy_cfg = mcp_root / ".gemini" / "antigravity" / "mcp_config.json"

    claude_cfg.write_text(
        json.dumps({"theme": "dark", "mcpServers": {"existing_git": {"command": "git-mcp"}}}),
        encoding="utf-8",
    )
    cursor_cfg.write_text(
        json.dumps({"mcpServers": {"linter": {"command": "ruff"}}}),
        encoding="utf-8",
    )
    agy_cfg.write_text(
        json.dumps({"mcpServers": {"browser": {"command": "playwright"}}}),
        encoding="utf-8",
    )

    preview = init_mcp_config(
        mcp_root,
        clients=("claude", "cursor", "antigravity"),
        project_dir=str(repo),
        mode="hybrid_cpu",
        write=False,
    )
    assert preview["write"] is False
    assert "kvhawk" not in json.loads(claude_cfg.read_text(encoding="utf-8"))["mcpServers"]

    written = init_mcp_config(
        mcp_root,
        clients=("claude", "cursor", "antigravity"),
        project_dir=str(repo),
        mode="hybrid_cpu",
        write=True,
    )
    assert written["write"] is True
    expected_args = ["run", str(repo), "--mode", "hybrid_cpu", "--profile", "agent"]

    for cfg_p, preserved_key in (
        (claude_cfg, "existing_git"),
        (cursor_cfg, "linter"),
        (agy_cfg, "browser"),
    ):
        data = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert preserved_key in data["mcpServers"]
        assert data["mcpServers"]["kvhawk"]["command"] == "kvhawk"
        assert data["mcpServers"]["kvhawk"]["args"] == expected_args
        # Verify no leftover temp files
        assert not [p for p in cfg_p.parent.iterdir() if p.name.endswith(".tmp")]

    assert json.loads(claude_cfg.read_text(encoding="utf-8"))["theme"] == "dark"
