"""Focused CPU-only, ZERO_TORCH_OK tests for KVHawk v2.7.4 prosumer upgrades."""

from __future__ import annotations

import json
import sys
import threading
import time
import tomllib
import urllib.request
from pathlib import Path

import pytest

from kvhawk.ast_chunker import format_ast_breadcrumb, prepend_ast_breadcrumb
from kvhawk.cli import main as kvhawk_cli_main
from kvhawk.images import KVImageStore
from kvhawk.onnx_embedder import ONNX_MODEL_METADATA, ONNX_MODEL_PRESETS, resolve_onnx_model_spec
from kvhawk.ops import MCP_CLIENT_RELATIVE_PATHS, init_mcp_config, pull_onnx_model
from kvhawk.retrieval_rrf import rrf_fuse_ranked_lists
from kvhawk.server import READ_ROUTES, create_server
from kvhawk.top.attach import LiveAttachSession
from kvhawk.top.cli import main as top_cli_main
from kvhawk.top.cli import resolve_bare_top_startup
from kvhawk.top.protocol import KVFrame, assert_zero_torch
from kvhawk.up_gateway import KVHawkUpGateway
from kvhawk.workspace import KVHawkWorkspace


def _make_sample_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "auth.py").write_text(
        "class TokenVerifier:\n"
        "    def verify_bearer(self, token: str) -> bool:\n"
        "        return bool(token) and token.startswith('kv_')\n\n"
        "def authenticate_request(hdr: str) -> bool:\n"
        "    verifier = TokenVerifier()\n"
        "    return verifier.verify_bearer(hdr)\n",
        encoding="utf-8",
    )
    (root / "db.py").write_text(
        "def connect_pool(dsn: str) -> dict:\n"
        "    return {'dsn': dsn, 'max_conns': 16}\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "# Auth Guide\n\nUse verify_bearer and connect_pool to configure the service.\n",
        encoding="utf-8",
    )
    return root


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Live KVFrameRingEmitter in kvhawkd & kvhawk up (/v1/kv/snapshot & stream)
# ---------------------------------------------------------------------------
def test_kvhawkd_live_emitter_snapshot_stream_and_up_gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "/v1/kv/snapshot" in READ_ROUTES
    assert "/v1/kv/stream" in READ_ROUTES

    repo = _make_sample_repo(tmp_path / "repo")
    cart_dir = tmp_path / "cartridge"
    cart_dir.mkdir()
    (cart_dir / "extra.py").write_text("def cart_helper():\n    return 42\n", encoding="utf-8")

    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False, git_layers=False)
    srv = create_server(ws, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Initial snapshot before any requests
        st0, snap0 = _http_json(f"{base}/v1/kv/snapshot")
        assert st0 == 200
        assert snap0["schema"] == "kv_frame/v1"
        assert snap0["step"] == 0

        # Live /v1/search -> emits compact <2 KB KVFrame
        st_s, res_s = _http_json(f"{base}/v1/search", method="POST", body={"query": "verify_bearer", "top_k": 3})
        assert st_s == 200 and res_s["hits"]
        st1, snap1 = _http_json(f"{base}/v1/kv/snapshot")
        assert st1 == 200
        assert snap1["step"] >= 1
        assert len(json.dumps(snap1, separators=(",", ":")).encode("utf-8")) < 2048
        assert snap1["strace"][-1]["o"] == "KV_GREP"

        # Live /v1/brief
        st_b, _ = _http_json(f"{base}/v1/brief", method="POST", body={"query": "TokenVerifier"})
        assert st_b == 200
        _, snap_b = _http_json(f"{base}/v1/kv/snapshot")
        assert snap_b["step"] > snap1["step"]
        assert snap_b["strace"][-1]["o"] == "KV_BRIEF"

        # Live /v1/mount
        st_m, _ = _http_json(
            f"{base}/v1/mount",
            method="POST",
            body={"name": "cart_extra", "path": str(cart_dir)},
        )
        assert st_m == 200
        _, snap_m = _http_json(f"{base}/v1/kv/snapshot")
        assert snap_m["step"] > snap_b["step"]
        assert snap_m["strace"][-1]["o"] == "KV_MOUNT"
        assert len(json.dumps(snap_m, separators=(",", ":")).encode("utf-8")) < 2048

        # Live /v1/layers/commit
        st_l, _ = _http_json(
            f"{base}/v1/layers/commit",
            method="POST",
            body={"name": "hotfix_v1", "files": {"hot.py": "def hot():\n    return 1\n"}},
        )
        assert st_l == 200
        _, snap_l = _http_json(f"{base}/v1/kv/snapshot")
        assert snap_l["step"] > snap_m["step"]
        assert snap_l["strace"][-1]["o"] == "KV_COMMIT"

        # Verify SSE /v1/kv/stream emits kv_frame events
        req_sse = urllib.request.Request(f"{base}/v1/kv/stream?max_frames=1", method="GET")
        with urllib.request.urlopen(req_sse, timeout=5.0) as resp:
            raw_sse = resp.read().decode("utf-8")
        assert "event: kv_frame" in raw_sse
        assert "data: " in raw_sse

        # Verify emitter non-blocking speed & LiveAttachSession consuming kvhawkd /v1/kv/snapshot
        emitter = srv.kvhawk_kv_emitter  # type: ignore[attr-defined]
        assert emitter is not None
        assert emitter.stats()["emitted"] >= 4
        assert emitter.stats()["last_emit_us"] < 5000.0

        monkeypatch.setenv("KVHAWK_HOME", str(tmp_path / "home_empty"))
        sess = LiveAttachSession(host="127.0.0.1", dogfood_path=tmp_path / "missing.jsonl", kvhawkd_url=base)
        attached_frames = sess.initial_frames()
        assert len(attached_frames) == 1
        assert attached_frames[0].step == snap_l["step"]
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()

    # Also verify KVHawkUpGateway attaches kv_emitter & emits on chat/search/commit
    gw = KVHawkUpGateway(
        repo_path=repo,
        store_dir=tmp_path / "up_store",
        host="127.0.0.1",
        port=0,
        mode="lexical",
        watch=False,
    )
    try:
        info = gw.start()
        assert info["ok"] is True
        assert gw.kv_emitter is not None
        gw_base = f"http://127.0.0.1:{gw.bound_port}"
        st_c, chat_out = _http_json(
            f"{gw_base}/v1/chat/completions",
            method="POST",
            body={"model": "kvhawk-managed-hybrid", "messages": [{"role": "user", "content": "Where is verify_bearer?"}]},
        )
        assert st_c == 200 and chat_out["choices"]
        _, gw_snap = _http_json(f"{gw_base}/v1/kv/snapshot")
        assert gw_snap["step"] >= 1
        assert gw_snap["strace"][-1]["o"] == "KV_GEN"
        assert len(json.dumps(gw_snap, separators=(",", ":")).encode("utf-8")) < 2048
        assert gw.mcp_status()["kv_emitter"]["emitted"] >= 1
    finally:
        gw.stop()
    assert_zero_torch()


# ---------------------------------------------------------------------------
# 2. Code-Native Retrieval: AST Breadcrumbs + "code" Preset + Domain RRF
# ---------------------------------------------------------------------------
def test_ast_breadcrumb_code_onnx_preset_and_domain_rrf(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bc = format_ast_breadcrumb(
        "src/auth.py",
        "verify_bearer",
        "TokenVerifier",
        ["hmac_compare", "decode_jwt"],
        ["authenticate_request"],
    )
    assert bc == "[FILE: src/auth.py | SYM: TokenVerifier.verify_bearer | CALLS: hmac_compare, decode_jwt | CALLED_BY: authenticate_request]"

    raw_code = "def verify_bearer(self, token):\n    return True"
    with_bc = prepend_ast_breadcrumb(raw_code, "src/auth.py", "verify_bearer", "TokenVerifier", ["hmac_compare"], enabled=True)
    assert with_bc.startswith("[FILE: src/auth.py | SYM: TokenVerifier.verify_bearer | CALLS: hmac_compare]\n")
    assert with_bc.endswith(raw_code)
    assert prepend_ast_breadcrumb(raw_code, "src/auth.py", "verify_bearer", enabled=False) == raw_code

    # Verify workspace opt-out preserves exact source text / line_start / line_end offsets
    repo = _make_sample_repo(tmp_path / "repo_bc")
    ws_on = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test", ast_breadcrumbs=True, watch=False)
    ws_off = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test", ast_breadcrumbs=False, watch=False)
    try:
        assert ws_on.ast_breadcrumbs is True
        assert ws_off.ast_breadcrumbs is False
        b_on = sorted(ws_on.blocks.values(), key=lambda b: (b.rel_path, b.line_start))
        b_off = sorted(ws_off.blocks.values(), key=lambda b: (b.rel_path, b.line_start))
        assert [(b.rel_path, b.line_start, b.line_end, b.text) for b in b_on] == [
            (b.rel_path, b.line_start, b.line_end, b.text) for b in b_off
        ]
    finally:
        ws_on.close()
        ws_off.close()

    # Verify "code" ONNX preset registration + metadata + pull_onnx_model
    assert "code" in ONNX_MODEL_PRESETS
    assert ONNX_MODEL_PRESETS["code"] == ("jinaai/jina-embeddings-v2-base-code", 512)
    assert resolve_onnx_model_spec("code") == ("jinaai/jina-embeddings-v2-base-code", 512)
    assert ONNX_MODEL_METADATA["code"]["repo_id"] == "jinaai/jina-embeddings-v2-base-code"
    assert ONNX_MODEL_METADATA["code"]["domain"] == "code"

    fake_code_model = tmp_path / "local_code_onnx"
    (fake_code_model / "onnx").mkdir(parents=True)
    (fake_code_model / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (fake_code_model / "onnx" / "model_quantized.onnx").write_bytes(b"FAKE_ONNX_CODE_INT8")
    pin_cache = tmp_path / "onnx_pins"
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(ONNX_MODEL_PRESETS, "code", (str(fake_code_model), 512))
        receipt = pull_onnx_model("code", cache_dir=pin_cache)
        assert receipt["preset"] == "code"
        assert receipt["max_tokens"] == 512
        assert Path(receipt["receipt_path"]).is_file()

    # Domain-aware federated RRF fusion: code + docs
    lex_list = [(10.0, "doc_readme"), (9.0, "code_auth"), (7.0, "doc_guide")]
    dense_list = [(0.91, "doc_readme"), (0.89, "code_auth"), (0.85, "code_db")]
    domain_map = {"doc_readme": "docs", "doc_guide": "docs", "code_auth": "code", "code_db": "code"}

    code_focused = rrf_fuse_ranked_lists(
        {"lexical": lex_list, "dense": dense_list},
        weights={"lexical": 0.65, "dense": 1.35},
        k=15.0,
        domain_by_id=domain_map,
        domain_multipliers={"code": 1.25, "docs": 0.30},
    )
    assert code_focused[0][1] == "code_auth"

    docs_focused = rrf_fuse_ranked_lists(
        {"lexical": lex_list, "dense": dense_list},
        weights={"lexical": 0.65, "dense": 1.35},
        k=15.0,
        domain_by_id=domain_map,
        domain_multipliers={"code": 0.70, "docs": 1.35},
    )
    assert docs_focused[0][1] == "doc_readme"
    assert_zero_torch()


# ---------------------------------------------------------------------------
# 3. Zero-Flag `kvhawk top` Auto-Attach + `stats --card` + `init opencode/codex`
# ---------------------------------------------------------------------------
def test_zero_flag_top_stats_card_and_init_opencode_codex(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home_dir = tmp_path / "kvhawk_home"
    home_dir.mkdir()
    monkeypatch.setenv("KVHAWK_HOME", str(home_dir))

    # 3a. Bare `kvhawk top` with NO live sources -> opens Demo Player menu
    with monkeypatch.context() as mp:
        # Ensure probe finds zero alive TCP services on localhost ports
        mp.setattr(
            "kvhawk.top.cli.probe_attach_sources",
            lambda host="127.0.0.1", dogfood_path=None, timeout=0.25: type(
                "_Inv",
                (),
                {
                    "dogfood_exists": False,
                    "alive_services": staticmethod(lambda: []),
                },
            )(),
        )
        frames_demo, mode_demo, sess_demo, open_menu, _ = resolve_bare_top_startup()
        assert mode_demo == "DEMO"
        assert sess_demo is None
        assert open_menu is True
        assert frames_demo

        rc_menu = top_cli_main(["--once", "--width", "100", "--height", "28"])
        assert rc_menu == 0
        out_menu = capsys.readouterr().out
        assert "INTERACTIVE DEMO" in out_menu

    # Bare `kvhawk top` WITH live dogfood.jsonl -> auto-attaches in LIVE mode
    df_path = home_dir / "dogfood.jsonl"
    df_rows = [
        {
            "ts": "2026-12-10T18:00:00Z",
            "cmd": "search",
            "source": "opencode",
            "elapsed_ms": 6.5,
            "brief_toks": 1200,
            "full_toks": 120000,
            "hits": 3,
            "file": "src/auth.py",
        },
        {
            "ts": "2026-12-11T19:00:00Z",
            "cmd": "brief",
            "source": "codex",
            "elapsed_ms": 8.1,
            "brief_toks": 1800,
            "full_toks": 210000,
            "hits": 4,
            "file": "src/db.py",
        },
    ]
    df_path.write_text("\n".join(json.dumps(r) for r in df_rows) + "\n", encoding="utf-8")
    frames_live, mode_live, sess_live, open_menu_live, _ = resolve_bare_top_startup(dogfood_path=df_path)
    assert mode_live == "LIVE"
    assert sess_live is not None
    assert open_menu_live is False
    assert frames_live[-1].tokens_saved > 0

    capsys.readouterr()
    rc_live = top_cli_main(["--once", "--dogfood", str(df_path), "--width", "110", "--height", "28"])
    assert rc_live == 0
    out_live = capsys.readouterr().out
    assert "Saved:" in out_live

    # 3b. `kvhawk stats --card [out.html]`
    card_out = tmp_path / "weekly_card.html"
    orig_argv = sys.argv
    try:
        sys.argv = ["kvhawk", "stats", "--card", str(card_out), "--json"]
        kvhawk_cli_main()
    finally:
        sys.argv = orig_argv
    stats_res = json.loads(capsys.readouterr().out)
    assert stats_res["ok"] is True
    assert card_out.is_file()
    html_text = card_out.read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "KVHAWK WEEKLY SAVINGS CARD" in html_text
    assert "WEEKLY TOKEN SAVINGS" in html_text
    assert "github.com/barrhawk/kvhawk" in html_text
    for cdn in ("cdnjs.", "unpkg.com", "jsdelivr.net", "fonts.googleapis.com", "<script src=", '<link rel="stylesheet"'):
        assert cdn not in html_text

    # 3c. `kvhawk init --client opencode --client codex`
    assert MCP_CLIENT_RELATIVE_PATHS["opencode"] == ".config/opencode/opencode.json"
    assert MCP_CLIENT_RELATIVE_PATHS["codex"] == ".codex/config.toml"

    init_target = tmp_path / "client_home"
    (init_target / ".config" / "opencode").mkdir(parents=True)
    (init_target / ".codex").mkdir(parents=True)
    (init_target / ".config" / "opencode" / "opencode.json").write_text(
        json.dumps({"theme": "tokyonight", "mcp": {"existing_tool": {"type": "local", "command": ["echo"]}}}),
        encoding="utf-8",
    )
    (init_target / ".codex" / "config.toml").write_text(
        'model = "gpt-5-codex"\n\n[mcp_servers.other]\ncommand = "other-mcp"\nargs = ["--stdio"]\n',
        encoding="utf-8",
    )

    try:
        sys.argv = [
            "kvhawk",
            "init",
            str(init_target),
            "--client",
            "opencode",
            "--client",
            "codex",
            "--project-dir",
            str(tmp_path),
            "--write",
        ]
        kvhawk_cli_main()
    finally:
        sys.argv = orig_argv
    init_res = json.loads(capsys.readouterr().out)
    assert init_res["write"] is True
    assert set(init_res["configs"].keys()) == {"opencode", "codex"}

    oc_data = json.loads((init_target / ".config" / "opencode" / "opencode.json").read_text(encoding="utf-8"))
    assert oc_data["theme"] == "tokyonight"
    assert "existing_tool" in oc_data["mcp"]
    assert oc_data["mcp"]["kvhawk"]["type"] == "local"
    assert oc_data["mcp"]["kvhawk"]["enabled"] is True
    assert oc_data["mcp"]["kvhawk"]["command"][0] == "kvhawk"

    codex_toml_txt = (init_target / ".codex" / "config.toml").read_text(encoding="utf-8")
    codex_parsed = tomllib.loads(codex_toml_txt)
    assert codex_parsed["model"] == "gpt-5-codex"
    assert "other" in codex_parsed["mcp_servers"]
    assert codex_parsed["mcp_servers"]["kvhawk"]["command"] == "kvhawk"
    assert "run" in codex_parsed["mcp_servers"]["kvhawk"]["args"]
    assert_zero_torch()


# ---------------------------------------------------------------------------
# 4. AOT Repo Token Shortlist (`kvhawk build --shortlist`)
# ---------------------------------------------------------------------------
def test_build_shortlist_extraction_and_sha256_verification(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _make_sample_repo(tmp_path / "repo_sl")
    store_dir = tmp_path / "img_store"

    orig_argv = sys.argv
    try:
        sys.argv = [
            "kvhawk",
            "build",
            str(repo),
            "-t",
            "shortlist-demo:v1",
            "--mode",
            "lexical",
            "--shortlist",
            "--shortlist-k",
            "16",
            "--store",
            str(store_dir),
        ]
        kvhawk_cli_main()
    finally:
        sys.argv = orig_argv
    built = json.loads(capsys.readouterr().out)

    assert built["shortlist_k"] == 16
    assert built["shortlist_sha256"]
    assert len(built["top_tokens"]) <= 16
    assert len(built["top_tokens"]) >= 1
    token_names = {entry["token"] for entry in built["top_tokens"]}
    assert "verify_bearer" in token_names or "TokenVerifier" in token_names

    img_dir = Path(built["image_dir"])
    shortlist_file = img_dir / "shortlist.json"
    assert shortlist_file.is_file()
    sl_json = json.loads(shortlist_file.read_text(encoding="utf-8"))
    assert sl_json["schema"] == "kvhawk.shortlist/v1"
    assert sl_json["shortlist_k"] == 16
    assert built["files_sha256"]["shortlist.json"] == built["shortlist_sha256"]

    store = KVImageStore(store_dir)
    verified = store.verify_image("shortlist-demo:v1")
    assert verified["verified"] is True

    # Tampering shortlist.json must fail SHA-256 verification
    shortlist_file.write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        store.verify_image("shortlist-demo:v1")
    assert_zero_torch()
