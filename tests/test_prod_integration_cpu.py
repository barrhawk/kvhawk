"""Phase-2 integration tests: zero-copy mount_image(), RWLock concurrency stress, and end-to-end CLI/UDS flows."""
from __future__ import annotations

import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from kvhawk.images import KVImageStore
from kvhawk.local_daemon import create_unix_server
from kvhawk.mcp_server import TOOLS_SPEC
from kvhawk.workspace import KVHawkWorkspace


def _run_cli(
    *cli_args: str,
    env: dict[str, str] | None = None,
    stdin_txt: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    run_env = dict(os.environ if env is None else env)
    run_env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    return subprocess.run(
        [sys.executable, "-m", "kvhawk.cli", *cli_args],
        input=stdin_txt,
        env=run_env,
        capture_output=True,
        text=True,
        check=check,
        timeout=30,
    )


def test_zero_copy_mount_image_lazy_hydration_and_clean_unmount(tmp_path: Path):
    pkg_repo = tmp_path / "pkg_repo"
    (pkg_repo / "pkg").mkdir(parents=True)
    # Seed 12 distinct modules so hit blocks and untouched blocks are clearly separated
    for i in range(10):
        (pkg_repo / "pkg" / f"mod_{i:02d}.py").write_text(
            f"def unrelated_worker_{i:02d}(v: int) -> int:\n    return v + {100 + i}\n",
            encoding="utf-8",
        )
    (pkg_repo / "pkg" / "codec.py").write_text(
        "def decode_frame_header(raw: bytes) -> int:\n    return len(raw) * 7\n",
        encoding="utf-8",
    )
    (pkg_repo / "pkg" / "pipeline.py").write_text(
        "from pkg.codec import decode_frame_header\n"
        "def process_telemetry_packet(buf: bytes) -> int:\n"
        "    return decode_frame_header(buf) + 1\n",
        encoding="utf-8",
    )

    store_dir = tmp_path / "img_store"
    store = KVImageStore(store_dir)
    built = store.build_image(
        pkg_repo,
        "telemetry-lib:1.0",
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        ast_chunking=True,
    )
    img_dir = Path(built["image_dir"])
    assert (img_dir / "symbol_graph.bin").is_file()
    assert "symbol_graph.bin" in built["files_sha256"]

    app_repo = tmp_path / "app_repo"
    app_repo.mkdir()
    (app_repo / "app.py").write_text("def app_main() -> str:\n    return 'APP_BOOT_OK'\n", encoding="utf-8")

    ws = KVHawkWorkspace(
        repo_path=app_repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        namespace="app",
    )
    try:
        base_blocks_count = len(ws.blocks)
        mnt = ws.mount_image("telemetry", "telemetry-lib:1.0", namespace="telemetry", verify=True, store_dir=store_dir)
        assert mnt["mounted_blocks"] == 12
        assert mnt["reencoded_files"] == 0
        assert set(ws.list_namespaces()) == {"app", "telemetry"}

        # Critical invariant: ZERO blocks hydrated immediately after mount_image()
        mount_entry = ws.blocks._mounts["telemetry"]
        snap = mount_entry.snap
        assert len(snap._hydrated) == 0
        assert len(mount_entry.hydrated) == 0

        # Query a single hit -> only hit block(s) hydrate while untouched blocks remain lazy
        sr = ws.search("process_telemetry_packet", top_k=1, namespace="telemetry", expand_graph=False)
        assert sr["hits"] and sr["hits"][0]["rel_path"] == "pkg/pipeline.py"
        assert 1 <= len(snap._hydrated) < snap.n_records

        # Graph neighbors, impact_analysis, and verify_citations work seamlessly on mounted image
        gn = ws.graph_neighbors(symbol="process_telemetry_packet", direction="out", depth=1, namespace="telemetry")
        assert any(n["rel_path"] == "pkg/codec.py" for n in gn["neighbors"])

        imp = ws.impact_analysis(changed_files=["pkg/codec.py"], depth=1, namespace="telemetry")
        assert "pkg/pipeline.py" in imp["impacted_files"]

        ver = ws.verify_citations(
            symbols=["decode_frame_header", "process_telemetry_packet"],
            files=["pkg/codec.py", "pkg/pipeline.py"],
            namespace="telemetry",
        )
        assert ver["all_verified"] is True

        # Unmount must leave 0 leaked blocks, symbols, namespaces, or open mmap file handles
        unm = ws.unmount_repo("telemetry")
        assert unm["unmounted_blocks"] == 12
        assert snap._fhs == []
        assert "telemetry" not in ws.blocks._mounts
        assert "telemetry" not in ws._mount_tlbs.mount_names()
        assert "telemetry" not in ws._sym_graph._mounted_graphs
        assert ws._cpu_dense is not None and "telemetry" not in ws._cpu_dense._mounts
        assert ws.list_namespaces() == ["app"]
        assert len(ws.blocks) == base_blocks_count
        assert ws.find_symbol("process_telemetry_packet", namespace="telemetry")["n_matches"] == 0
    finally:
        ws.close()


def test_rwlock_concurrent_readers_writer_stress_and_reentrancy(tmp_path: Path):
    repo = tmp_path / "rw_repo"
    repo.mkdir()
    (repo / "core.py").write_text(
        "def stable_core_fn(x: int) -> int:\n    return x * 3\n",
        encoding="utf-8",
    )
    (repo / "worker.py").write_text(
        "from core import stable_core_fn\n"
        "def run_worker(n: int) -> int:\n"
        "    return stable_core_fn(n) + 7\n",
        encoding="utf-8",
    )
    (repo / "mutable.py").write_text(
        "def mutable_token_v0() -> int:\n    return 0\n",
        encoding="utf-8",
    )

    cache_dir = tmp_path / "rw_cache"
    ws1 = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        cache_dir=cache_dir,
    )
    ws1.close()

    # Reload from mmap so concurrent readers also exercise lazy SymbolGraphIndex loading
    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        cache_dir=cache_dir,
    )
    try:
        # Same-thread RWLock reentrancy checks (nested read, writer->reader downgrade, fail-safe read->write upgrade)
        with ws._rlock:
            with ws._rlock:
                st = ws.stats()
                assert st["active_blocks"] >= 3
            with ws._wlock:
                assert ws.list_namespaces() == ["default"]

        errors: list[BaseException] = []
        stop_evt = threading.Event()
        barrier = threading.Barrier(9)

        def _reader_loop(tid: int):
            try:
                barrier.wait(timeout=5.0)
                for i in range(30):
                    s_res = ws.search("stable_core_fn", top_k=3)
                    assert s_res["hits"]
                    l_res = ws.locate("run_worker", top_k=3)
                    assert l_res["hits"]
                    f_res = ws.find_symbol("stable_core_fn")
                    assert f_res["n_matches"] >= 1
                    v_res = ws.verify_citations(
                        symbols=["stable_core_fn", "run_worker"],
                        files=["core.py", "worker.py"],
                    )
                    assert v_res["all_verified"] is True, f"thread {tid} iter {i}: {v_res}"
                    if stop_evt.is_set():
                        break
            except BaseException as exc:
                errors.append(exc)

        def _writer_loop():
            try:
                barrier.wait(timeout=5.0)
                for v in range(1, 16):
                    ws.patch_content(
                        "mutable.py",
                        f"def mutable_token_v{v}() -> int:\n    return {v}\n",
                    )
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_reader_loop, args=(idx,)) for idx in range(8)]
        threads.append(threading.Thread(target=_writer_loop))
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=25.0)
            assert not th.is_alive(), "RWLock stress thread timed out (possible deadlock)"
        stop_evt.set()

        assert not errors, f"Concurrent RWLock errors: {errors!r}"
        final_ver = ws.verify_citations(
            symbols=["stable_core_fn", "mutable_token_v15", "mutable_token_v0"],
            files=["core.py", "mutable.py"],
        )
        assert final_ver["symbols"]["stable_core_fn"]["status"] == "verified"
        assert final_ver["symbols"]["mutable_token_v15"]["status"] == "verified"
        assert final_ver["symbols"]["mutable_token_v0"]["status"] == "stale_tombstoned"
    finally:
        ws.close()


def test_end_to_end_cli_signing_registry_init_and_uds_daemon(tmp_path: Path):
    # 1) Verify public exports and zero GPU imports
    import kvhawk

    for sym in (
        "CacheFileLock",
        "safe_replace",
        "IvfInt8Index",
        "MultiMmapTLB",
        "OCIRegistryClient",
        "generate_signing_key",
        "UnixSocketKVHawkClient",
        "ensure_local_daemon",
        "run_doctor",
        "pull_onnx_model",
        "init_mcp_config",
    ):
        assert hasattr(kvhawk, sym), f"Missing export {sym!r} in kvhawk.__init__"

    # 2) kvhawk doctor --json
    store_push = tmp_path / "store_push"
    store_pull = tmp_path / "store_pull"
    keys_dir = tmp_path / "keys"
    reg_dir = tmp_path / "file_reg"

    doc_res = json.loads(_run_cli("doctor", "--store", str(store_push), "--json").stdout)
    assert "python" in doc_res and "onnxruntime" in doc_res
    assert doc_res["optional_gpu"]["torch_imported"] is False
    assert doc_res["optional_gpu"]["triton_imported"] is False
    assert doc_res["optional_gpu"]["transformers_imported"] is False

    # 3) keygen -> build -> sign -> verify-image --require-signature -> push file:// -> pull file:// --require-signature
    kg_res = json.loads(_run_cli("keygen", "--out-dir", str(keys_dir), "--scheme", "auto").stdout)
    priv_key = kg_res["private_key_path"]
    pub_or_verify_key = kg_res.get("public_key_path") or kg_res["key_path"]

    repo = tmp_path / "cli_src"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "router.py").write_text(
        "def dispatch_uds_job(job_id: int) -> int:\n    return job_id + 42\n",
        encoding="utf-8",
    )

    build_res = json.loads(
        _run_cli(
            "build",
            str(repo),
            "-t",
            "prod-app:v1",
            "--mode",
            "hybrid_cpu",
            "--dense-model",
            "hash_int8_test",
            "--store",
            str(store_push),
        ).stdout
    )
    assert build_res["ref"] == "prod-app:v1"

    sign_res = json.loads(
        _run_cli("sign", "prod-app:v1", "--key", str(priv_key), "--store", str(store_push)).stdout
    )
    assert sign_res["scheme"] == kg_res["scheme"]

    ver_res = json.loads(
        _run_cli(
            "verify-image",
            "prod-app:v1",
            "--require-signature",
            "--key",
            str(pub_or_verify_key),
            "--store",
            str(store_push),
        ).stdout
    )
    assert ver_res["verified"] is True
    assert ver_res["signature_verified"] is True

    reg_url = f"file://{reg_dir}"
    push_res = json.loads(
        _run_cli(
            "push",
            "prod-app:v1",
            reg_url,
            "--remote-ref",
            "org/prod-app:v1",
            "--store",
            str(store_push),
        ).stdout
    )
    assert push_res["uploaded_blobs"] > 0

    pull_res = json.loads(
        _run_cli(
            "pull",
            "org/prod-app:v1",
            reg_url,
            "-t",
            "pulled-app:v1",
            "--require-signature",
            "--key",
            str(pub_or_verify_key),
            "--store",
            str(store_pull),
        ).stdout
    )
    assert pull_res["verified"] is True
    assert pull_res["signature_verified"] is True
    assert pull_res["ref"] == "pulled-app:v1"

    # 4) kvhawk init --write
    init_target = tmp_path / "ide_proj"
    init_target.mkdir()
    init_res = json.loads(
        _run_cli(
            "init",
            str(init_target),
            "--client",
            "claude",
            "--client",
            "cursor",
            "--project-dir",
            str(repo),
            "--mode",
            "hybrid_cpu",
            "--write",
        ).stdout
    )
    assert init_res["write"] is True
    assert (init_target / ".mcp.json").is_file()
    assert (init_target / ".cursor" / "mcp.json").is_file()

    # 5) kvhawk search --use-daemon --unix-socket & MCP --unix-socket against live create_unix_server
    if hasattr(socketserver, "ThreadingUnixStreamServer"):
        with tempfile.TemporaryDirectory(prefix="kh_it_") as short_td:
            sock_p = Path(short_td) / "k.sock"
            ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test")
            srv = create_unix_server(ws, socket_path=sock_p)
            srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_th.start()
            try:
                srch = json.loads(
                    _run_cli(
                        "search",
                        str(repo),
                        "dispatch_uds_job",
                        "--use-daemon",
                        "--unix-socket",
                        str(sock_p),
                    ).stdout
                )
                assert srch["hits"] and srch["hits"][0]["rel_path"] == "src/router.py"

                mcp_msgs = "\n".join(
                    [
                        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": 3,
                                "method": "tools/call",
                                "params": {"name": "kvhawk_search", "arguments": {"query": "dispatch_uds_job", "top_k": 2}},
                            }
                        ),
                    ]
                ) + "\n"

                env = dict(os.environ)
                env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
                mcp_agent_proc = subprocess.run(
                    [sys.executable, "-m", "kvhawk.mcp_server", "--unix-socket", str(sock_p), "--profile", "agent"],
                    input=mcp_msgs,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=30,
                )
                replies = [json.loads(ln) for ln in mcp_agent_proc.stdout.strip().splitlines() if ln.strip()]
                assert len(replies) == 3
                agent_names = {t["name"] for t in replies[1]["result"]["tools"]}
                assert len(agent_names) == 14
                assert {"kvhawk_search", "kvhawk_graph", "kvhawk_read", "kvhawk_read_many", "kvhawk_impact", "kvhawk_status", "kvhawk_brief", "kvhawk_preflight", "kvhawk_select_tests", "kvhawk_remember", "kvhawk_recall", "kvhawk_forget", "kvhawk_handoff", "kvhawk_pickup"} == agent_names
                sr_mcp = json.loads(replies[2]["result"]["content"][0]["text"])
                assert sr_mcp["hits"][0]["rel_path"] == "src/router.py"
                assert "context_packet" in sr_mcp and "text" not in sr_mcp["hits"][0]

                mcp_full_proc = _run_cli(
                    "run",
                    str(repo),
                    "--unix-socket",
                    str(sock_p),
                    "--profile",
                    "full",
                    stdin_txt=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n",
                )
                full_reply = json.loads(mcp_full_proc.stdout.strip().splitlines()[0])
                full_names = [t["name"] for t in full_reply["result"]["tools"]]
                assert len(full_names) == len(TOOLS_SPEC) == 30 and len(set(full_names)) == len(TOOLS_SPEC)
            finally:
                srv.shutdown()
                srv.server_close()
                ws.close()

    # 6) Clean subprocess zero GPU import check across kvhawk imports + CLI
    check_code = """
import sys
import kvhawk
from kvhawk import (
    CacheFileLock, safe_replace, IvfInt8Index, MultiMmapTLB,
    OCIRegistryClient, generate_signing_key, UnixSocketKVHawkClient,
    ensure_local_daemon, run_doctor, pull_onnx_model, init_mcp_config,
)
for mod in ("torch", "transformers", "triton"):
    assert mod not in sys.modules, f"Forbidden module imported: {mod}"
print("ZERO_GPU_INTEGRATION_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    p_chk = subprocess.run(
        [sys.executable, "-c", check_code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "ZERO_GPU_INTEGRATION_OK" in p_chk.stdout


def test_dogfooding_bugfixes_mcp_dedup_watcher_auto_mode_and_win_uris(tmp_path: Path):
    import pytest
    from unittest import mock
    from kvhawk.images import OCIRegistryClient
    from kvhawk.mcp_server import MCPServer
    from kvhawk.ops import init_mcp_config
    from kvhawk.watcher import WorkspaceWatcher

    # 1) MCP kvhawk_search strips duplicate "text" from hits while preserving context_packet & metadata
    repo = tmp_path / "dogfood_repo"
    repo.mkdir()
    (repo / "auth.py").write_text("def verify_session_tok(tok: str) -> bool:\n    return len(tok) > 8\n", encoding="utf-8")
    ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test")
    try:
        mcp = MCPServer(ws, profile="agent")
        call_res = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "kvhawk_search", "arguments": {"query": "verify_session_tok", "top_k": 2}},
            }
        )
        payload = json.loads(call_res["result"]["content"][0]["text"])
        assert "verify_session_tok" in payload["context_packet"]
        assert payload["hits"] and payload["hits"][0]["rel_path"] == "auth.py"
        assert "text" not in payload["hits"][0]

        # 2) WorkspaceWatcher survives transient patch_file() errors cleanly
        watcher = WorkspaceWatcher(ws, repo, debounce_ms=25)
        watcher._pending_paths.add("auth.py")
        watcher._next_flush = 0.0
        calls = {"n": 0}
        orig_patch = ws.patch_file

        def _flaky_patch(rel):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("transient editor rename lock")
            return orig_patch(rel)

        with mock.patch.object(ws, "patch_file", side_effect=_flaky_patch):
            watcher._stop_evt.clear()
            th = threading.Thread(target=watcher._run_loop, daemon=True)
            th.start()
            import time as _t

            deadline = _t.monotonic() + 2.0
            while watcher.errors < 1 and _t.monotonic() < deadline:
                _t.sleep(0.02)
            assert watcher.errors >= 1 and "transient editor rename lock" in (watcher.last_error or "")
            (repo / "auth.py").write_text("def verify_session_tok_v2(tok: str) -> bool:\n    return True\n", encoding="utf-8")
            watcher._enqueue(str(repo / "auth.py"))
            deadline2 = _t.monotonic() + 2.0
            while calls["n"] < 2 and _t.monotonic() < deadline2:
                _t.sleep(0.02)
            watcher._stop_evt.set()
            watcher._wakeup.set()
            th.join(timeout=2.0)
        assert calls["n"] >= 2
        assert any("verify_session_tok_v2" in h["text"] for h in ws.search("verify_session_tok_v2", top_k=2)["hits"])
    finally:
        ws.close()

    # 3) mode="auto" resolves to "hybrid_cpu" without importing torch
    auto_chk = """
import sys
from pathlib import Path
from kvhawk.workspace import KVHawkWorkspace
ws = KVHawkWorkspace(repo_path=None, mode="auto")
assert ws.mode == "hybrid_cpu", f"Expected hybrid_cpu, got {ws.mode}"
for m in ("torch", "transformers", "triton"):
    assert m not in sys.modules, f"Forbidden torch import in mode=auto: {m}"
ws.close()
print("AUTO_HYBRID_ZERO_TORCH_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    p_auto = subprocess.run([sys.executable, "-c", auto_chk], env=env, capture_output=True, text=True, check=True, timeout=15)
    assert "AUTO_HYBRID_ZERO_TORCH_OK" in p_auto.stdout

    # 4) ensure_local_daemon refuses silent repo mismatch when socket already serves another repo
    if hasattr(socketserver, "ThreadingUnixStreamServer"):
        from kvhawk.local_daemon import ensure_local_daemon

        other_repo = tmp_path / "other_repo"
        other_repo.mkdir()
        with tempfile.TemporaryDirectory(prefix="kh_mis_") as td:
            sock_m = Path(td) / "m.sock"
            ws_live = KVHawkWorkspace(repo_path=repo, mode="lexical")
            srv_m = create_unix_server(ws_live, socket_path=sock_m)
            th_m = threading.Thread(target=srv_m.serve_forever, daemon=True)
            th_m.start()
            try:
                with pytest.raises(RuntimeError, match="cannot reuse"):
                    ensure_local_daemon(sock_m, repo_path=other_repo, mode="lexical")
            finally:
                srv_m.shutdown()
                srv_m.server_close()
                ws_live.close()

    # 5) Windows file:// URI drive letter handling (forward & backslash) & init_mcp_config remote/resolved modes
    win_reg = OCIRegistryClient("file://C:/temp/kvhawk_reg")
    assert win_reg._is_file is True and str(win_reg._file_root).replace("\\", "/").lower().endswith("c:/temp/kvhawk_reg")
    win_reg_bs = OCIRegistryClient(r"file://C:\temp\kvhawk_reg_bs")
    assert win_reg_bs._is_file is True and str(win_reg_bs._file_root).replace("\\", "/").lower().endswith("c:/temp/kvhawk_reg_bs")

    init_dir = tmp_path / "init_opts"
    init_dir.mkdir()
    rem_cfg = init_mcp_config(
        init_dir / "rem.json",
        clients=("claude",),
        remote_url="http://100.64.0.42:8420",
        token="read-tok-1",
    )
    rem_entry = rem_cfg["entry"]
    assert "--remote-url" in rem_entry["args"] and "http://100.64.0.42:8420" in rem_entry["args"]

    res_cfg = init_mcp_config(init_dir / "loc.json", clients=("claude",), project_dir=repo, resolve_python=True)
    assert Path(res_cfg["entry"]["command"]).is_file() or res_cfg["entry"]["command"] == sys.executable

    # 6) kvhawkd --mount-image --help CLI flags exist without runtime error
    p_help = subprocess.run(
        [sys.executable, "-m", "kvhawk.server", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "--mount-image" in p_help.stdout and "--require-signature" in p_help.stdout
