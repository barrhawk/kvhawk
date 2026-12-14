"""CPU tests covering KVHawk Tier 0 architecture:
1. Future-proof AST/symbol/edge binary mmap persistence & <50ms cold reload + header validation
2. Commit-SHA-pinned .kvlayer git branch/detached/rebase swapping + sha256 blob reuse + compaction
3. Debounced inotify atomic file saves (<15ms post-debounce) + .git/index.lock pause guard
4. .gitignore/.kvhawkignore + un-negatable secret filenames + inline secret firewall (block & redact)
5. Multi-repo namespace isolation + clean-subprocess zero-PyTorch runtime guarantee
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from kvhawk.firewall import InlineSecretScanner
from kvhawk.mmap_store import MMAP_FORMAT_VERSION
from kvhawk.workspace import KVHawkWorkspace


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path, branch: str = "master") -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", branch, str(repo)], check=True, capture_output=True, text=True)
    _git(repo, "config", "user.name", "KVHawk Test")
    _git(repo, "config", "user.email", "test@kvhawk.local")


def _wait_until(pred, timeout_s: float = 4.0, step_s: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(step_s)
    return bool(pred())


def _sample_secrets() -> dict[str, str]:
    # Constructed at runtime so static hygiene scans see zero hardcoded secret literals.
    return {
        "openai": "sk-" + "dummy0123456789abcdefghij",
        "ghp": "ghp_" + "DummyToken0123456789ABCDEF",
        "ghpat": "github_pat_" + "11DUMMY_0123456789abcdef",
        "aws": "AKIA" + "DUMMYKEY01234567",
        "google": "AIza" + "SyDummyKey0123456789abcd",
        "pem": "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\n-----END " + "RSA PRIVATE KEY-----",
    }


def _active_contains(ws: KVHawkWorkspace, needle: str) -> bool:
    for bid in list(ws.blocks.keys()):
        if bid in ws.tombstones:
            continue
        if needle in ws.blocks[bid].text or needle in ws.blocks[bid].rel_path:
            return True
    return False


def test_mmap_cold_reload_speed_ast_fields_and_header_invalidation(tmp_path: Path):
    # 1) Small repo testing AST/edge metadata round-trip + header invalidation under hybrid_cpu
    repo_ast = tmp_path / "repo_ast"
    repo_ast.mkdir()
    (repo_ast / "alpha.py").write_text("def compute_zeta(x):\n    return x * 42\n", encoding="utf-8")
    (repo_ast / "beta.py").write_text("from alpha import compute_zeta\n", encoding="utf-8")
    cache_ast = tmp_path / "cache_ast"

    ws1 = KVHawkWorkspace(
        repo_path=repo_ast,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        cache_dir=cache_ast,
        dense_max_tokens=128,
    )
    try:
        assert ws1.loaded_from_mmap is False
        # Populate future-proof Item 5 AST & graph edge fields on block 0 before saving mmap snapshot
        b0 = ws1.blocks[0]
        b0.symbol_name = "compute_zeta"
        b0.enclosing_scope = "module.alpha"
        b0.ast_kind = "function_definition"
        b0.edge_ids = (1, 7)
        ws1.save_mmap_cache()

        man = json.loads((cache_ast / "cache_manifest.json").read_text(encoding="utf-8"))
        assert man["format_version"] == MMAP_FORMAT_VERSION
        assert man["model_id"] == "hash_int8_test"
        assert man["vector_dim"] == 128
        assert man["quant_dtype"] == "int8_sym_f16scale"
        assert man["max_tokens"] == 128
    finally:
        ws1.close()

    ws2 = KVHawkWorkspace(
        repo_path=repo_ast,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        cache_dir=cache_ast,
        dense_max_tokens=128,
    )
    try:
        st2 = ws2.stats()
        assert st2["loaded_from_mmap"] is True
        assert st2["reencoded_files"] == 0
        assert st2["cold_reload_ms"] < (500.0 if os.environ.get("CI") else 50.0)
        rb0 = ws2.blocks[0]
        assert rb0.symbol_name == "compute_zeta"
        assert rb0.enclosing_scope == "module.alpha"
        assert rb0.ast_kind == "function_definition"
        assert rb0.edge_ids == (1, 7)
        loc = ws2.locate("compute_zeta", top_k=2)
        assert loc["hits"] and loc["hits"][0]["rel_path"] == "alpha.py"
    finally:
        ws2.close()

    # Changing max_tokens in workspace constructor must invalidate manifest cleanly & rebuild
    ws3 = KVHawkWorkspace(
        repo_path=repo_ast,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        cache_dir=cache_ast,
        dense_max_tokens=256,
    )
    try:
        assert ws3.loaded_from_mmap is False
        man3 = json.loads((cache_ast / "cache_manifest.json").read_text(encoding="utf-8"))
        assert man3["max_tokens"] == 256
    finally:
        ws3.close()

    # 2) Larger 1,250-file cold mmap reload timing assertion (<50ms, 0 re-encoded clean files)
    big_repo = tmp_path / "big_1250"
    big_repo.mkdir()
    for i in range(1250):
        sub = big_repo / f"pkg_{i // 100:02d}"
        sub.mkdir(exist_ok=True)
        (sub / f"mod_{i:04d}.h").write_text(
            f"#define KVHAWK_SYM_{i:04d} {i}\nstatic inline int fn_{i:04d}(int v) {{ return v + {i}; }}\n",
            encoding="utf-8",
        )
    big_cache = tmp_path / "big_cache"

    wbig1 = KVHawkWorkspace(repo_path=big_repo, mode="lexical", persist=True, cache_dir=big_cache)
    try:
        assert wbig1.stats()["n_files"] == 1250
    finally:
        wbig1.close()

    wbig2 = KVHawkWorkspace(repo_path=big_repo, mode="lexical", persist=True, cache_dir=big_cache)
    try:
        st_big = wbig2.stats()
        assert st_big["loaded_from_mmap"] is True
        assert st_big["reencoded_files"] == 0
        assert st_big["cold_reload_ms"] < (500.0 if os.environ.get("CI") else 50.0), f"Cold mmap reload too slow: {st_big['cold_reload_ms']}ms"
        res = wbig2.locate("KVHAWK_SYM_0987", top_k=3)
        assert any("mod_0987.h" in h["rel_path"] for h in res["hits"])
    finally:
        wbig2.close()


def test_git_commit_sha_branch_switch_rebase_detached_and_compaction(tmp_path: Path):
    repo = tmp_path / "git_repo"
    _init_git_repo(repo, branch="master")

    (repo / "common.py").write_text("COMMON_CONST_111 = 111\n", encoding="utf-8")
    (repo / "master_only.py").write_text("ONLY_MASTER_TOKEN_117 = 117\n", encoding="utf-8")
    (repo / "shared.py").write_text("def baseline_fn():\n    return 'base_v1'\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init master")
    master_sha = _git(repo, "rev-parse", "HEAD")

    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        git_layers=True,
    )
    try:
        assert ws.stats()["base_commit_sha"] == master_sha
        assert any("master_only.py" in h["rel_path"] for h in ws.locate("ONLY_MASTER_TOKEN_117", top_k=5)["hits"])

        # Switch to feature branch feat-a: add, modify, delete
        _git(repo, "checkout", "-b", "feat-a")
        (repo / "master_only.py").unlink()
        (repo / "shared.py").write_text("def feature_alpha_fn():\n    return 'feat_v2'\n", encoding="utf-8")
        (repo / "feat_alpha.py").write_text("FEAT_ALPHA_TOKEN_991 = 991\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "feat alpha changes")

        sync1 = ws.sync_git_state(allow_background_compact=False)
        assert sync1["git"] is True and sync1["swapped"] is True
        assert ws.stats()["git_swaps"] >= 1
        assert any("feat_alpha.py" in h["rel_path"] for h in ws.locate("FEAT_ALPHA_TOKEN_991", top_k=5)["hits"])
        assert not any(
            "ONLY_MASTER_TOKEN_117" in h["text"] or "master_only.py" in h["rel_path"]
            for h in ws.locate("ONLY_MASTER_TOKEN_117", top_k=10)["hits"]
        )
        assert not _active_contains(ws, "ONLY_MASTER_TOKEN_117")

        # Detached HEAD back on master -> O(1) pop_layer restore with 0% stale cross-branch reads
        _git(repo, "checkout", "--detach", master_sha)
        ws.sync_git_state(allow_background_compact=False)
        assert not any(
            "FEAT_ALPHA_TOKEN_991" in h["text"] or "feat_alpha.py" in h["rel_path"]
            for h in ws.locate("FEAT_ALPHA_TOKEN_991", top_k=10)["hits"]
        )
        assert not _active_contains(ws, "FEAT_ALPHA_TOKEN_991")
        assert any("master_only.py" in h["rel_path"] for h in ws.locate("ONLY_MASTER_TOKEN_117", top_k=5)["hits"])

        # Rebase-like rewritten commit on another branch containing identical blob content from feat-a
        _git(repo, "checkout", "-b", "rebased-branch", master_sha)
        (repo / "feat_alpha_rebased.py").write_text("FEAT_ALPHA_TOKEN_991 = 991\n", encoding="utf-8")
        _git(repo, "add", "feat_alpha_rebased.py")
        _git(repo, "commit", "-m", "rewritten commit with identical sha256 blob")
        rebased_sha = _git(repo, "rev-parse", "HEAD")

        ws.sync_git_state(allow_background_compact=False)
        assert ws.stats()["reused_blob_files"] >= 1
        assert any("feat_alpha_rebased.py" in h["rel_path"] for h in ws.locate("FEAT_ALPHA_TOKEN_991", top_k=5)["hits"])

        # Compact base cleanly advances base_commit_sha to current HEAD & clears tombstones
        comp = ws.compact_base()
        assert comp["compacted"] is True
        assert comp["base_commit_sha"] == rebased_sha
        assert comp["tombstoned_blocks"] == 0
    finally:
        ws.close()


def test_debounced_inotify_atomic_save_and_git_index_lock_guard(tmp_path: Path):
    repo = tmp_path / "watch_repo"
    _init_git_repo(repo, branch="master")
    (repo / "alpha.py").write_text("OLD_ATOMIC_TOKEN_404 = 404\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")

    # Create a dormant second branch with its own file while keeping master checked out
    _git(repo, "checkout", "-b", "feat-b")
    (repo / "branch_b.py").write_text("LOCKED_BRANCH_TOKEN_882 = 882\n", encoding="utf-8")
    _git(repo, "add", "branch_b.py")
    _git(repo, "commit", "-m", "branch b")
    _git(repo, "checkout", "master")

    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        watch=True,
        git_layers=True,
        debounce_ms=60,
    )
    try:
        assert any("alpha.py" in h["rel_path"] for h in ws.locate("OLD_ATOMIC_TOKEN_404", top_k=3)["hits"])

        # Atomic editor save sequence: write tmp -> rename over alpha.py
        swp = repo / ".alpha.py.swp.tmp"
        swp.write_text("NEW_ATOMIC_TOKEN_707 = 707\n", encoding="utf-8")
        os.replace(swp, repo / "alpha.py")

        assert _wait_until(
            lambda: any("NEW_ATOMIC_TOKEN_707" in h["text"] for h in ws.locate("NEW_ATOMIC_TOKEN_707", top_k=3)["hits"]),
            timeout_s=5.0,
        ), f"Watcher failed to index atomic save: {ws.stats()}"

        assert not _active_contains(ws, "OLD_ATOMIC_TOKEN_404")
        wstats = ws.stats()["watcher_stats"]
        assert wstats is not None
        assert wstats["last_patch_ms"] < (150.0 if os.environ.get("CI") else 15.0), f"Post-debounce patch took {wstats['last_patch_ms']}ms"

        # Commit atomic edit on master before git mutation test
        _git(repo, "add", "alpha.py")
        _git(repo, "commit", "-m", "update alpha")
        ws.sync_git_state(allow_background_compact=False)
        if ws._watcher is not None:
            with ws._watcher._lock:
                ws._watcher._pending_paths.clear()
                ws._watcher._git_dirty = False
        before_pauses = int((ws.stats()["watcher_stats"] or {}).get("lock_pauses", 0))

        # Hold .git/index.lock during branch mutation & file write to verify lock-pause guard
        lock_file = repo / ".git" / "index.lock"
        lock_file.write_text("locked", encoding="utf-8")
        try:
            feat_b_sha = _git(repo, "rev-parse", "feat-b")
            _git(repo, "symbolic-ref", "HEAD", "refs/heads/feat-b")
            (repo / "branch_b.py").write_text("LOCKED_BRANCH_TOKEN_882 = 882\n", encoding="utf-8")

            assert _wait_until(
                lambda: int((ws.stats()["watcher_stats"] or {}).get("lock_pauses", 0)) > before_pauses,
                timeout_s=4.0,
            ), f"Expected .git/index.lock pause to increment lock_pauses: {ws.stats()['watcher_stats']}"
            assert ws.stats()["git_head_sha"] != feat_b_sha
            assert not _active_contains(ws, "LOCKED_BRANCH_TOKEN_882")
        finally:
            lock_file.unlink(missing_ok=True)

        assert _wait_until(
            lambda: any("LOCKED_BRANCH_TOKEN_882" in h["text"] for h in ws.locate("LOCKED_BRANCH_TOKEN_882", top_k=3)["hits"]),
            timeout_s=5.0,
        ), f"Watcher did not reconcile git state after .git/index.lock cleared: {ws.stats()}"
    finally:
        ws.close()


def test_filename_and_inline_secret_firewall_and_gitignore(tmp_path: Path):
    secrets = _sample_secrets()

    # 1) Block policy
    repo = tmp_path / "fw_block_repo"
    repo.mkdir()
    # Even if user tries to un-ignore .env in .gitignore, hard secret globs MUST stay blocked
    (repo / ".gitignore").write_text("ignored_dir/\n*.log\n!keep.log\n!.env\n", encoding="utf-8")
    (repo / ".kvhawkignore").write_text("scratch/\n", encoding="utf-8")

    (repo / "keep.log").write_text("KEEP_LOG_UNIQUE_314\n", encoding="utf-8")
    (repo / "drop.log").write_text("DROP_LOG_UNIQUE_999\n", encoding="utf-8")
    (repo / "ignored_dir").mkdir()
    (repo / "ignored_dir" / "secret_note.txt").write_text("IGNORED_DIR_TOKEN_555\n", encoding="utf-8")
    (repo / "scratch").mkdir()
    (repo / "scratch" / "draft.py").write_text("SCRATCH_TOKEN_666 = 1\n", encoding="utf-8")

    (repo / ".env").write_text(f"API_KEY={secrets['openai']}\nENV_UNIQUE_TAG\n", encoding="utf-8")
    (repo / ".env.local").write_text("LOCAL_ENV_UNIQUE_TAG\n", encoding="utf-8")
    (repo / "server.pem").write_text(secrets["pem"] + "\nPEM_UNIQUE_TAG\n", encoding="utf-8")
    (repo / "service_token").write_text("TOKFILE_UNIQUE_TAG\n", encoding="utf-8")
    (repo / "id_rsa").write_text("IDRSA_UNIQUE_TAG\n", encoding="utf-8")

    (repo / "clean_src.py").write_text("def healthy_router():\n    return 'CLEAN_SRC_OK_101'\n", encoding="utf-8")
    (repo / "tainted_openai.py").write_text(f"OPENAI_VAR = '{secrets['openai']}'\nTAINTED_OAI_TAG\n", encoding="utf-8")
    (repo / "tainted_ghp.py").write_text(f"GH = '{secrets['ghp']}'\nPAT = '{secrets['ghpat']}'\n", encoding="utf-8")
    (repo / "tainted_cloud.py").write_text(
        f"AWS = '{secrets['aws']}'\nGOOG = '{secrets['google']}'\nKEY = \"\"\"{secrets['pem']}\"\"\"\n",
        encoding="utf-8",
    )

    cache_dir = tmp_path / "fw_block_cache"
    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        cache_dir=cache_dir,
        secret_firewall=True,
        secret_policy="block",
    )
    try:
        st = ws.stats()
        assert st["secrets_blocked_files"] >= 5
        assert st["secrets_blocked_chunks"] >= 3
        assert any("clean_src.py" in h["rel_path"] for h in ws.locate("CLEAN_SRC_OK_101", top_k=3)["hits"])
        assert any("keep.log" in h["rel_path"] for h in ws.locate("KEEP_LOG_UNIQUE_314", top_k=3)["hits"])

        for forbidden_q in (
            "DROP_LOG_UNIQUE_999",
            "IGNORED_DIR_TOKEN_555",
            "SCRATCH_TOKEN_666",
            "ENV_UNIQUE_TAG",
            "LOCAL_ENV_UNIQUE_TAG",
            "PEM_UNIQUE_TAG",
            "TOKFILE_UNIQUE_TAG",
            "IDRSA_UNIQUE_TAG",
            "TAINTED_OAI_TAG",
        ):
            assert not _active_contains(ws, forbidden_q), f"Forbidden content indexed: {forbidden_q}"
            assert not any(forbidden_q in h["text"] for h in ws.locate(forbidden_q, top_k=10)["hits"])

        for raw_sec in secrets.values():
            prefix = raw_sec.splitlines()[0]
            assert not _active_contains(ws, prefix)
            assert not any(prefix in h["text"] for h in ws.locate(prefix, top_k=10)["hits"])
            for bin_p in cache_dir.glob("*"):
                if bin_p.is_file():
                    assert prefix.encode("utf-8") not in bin_p.read_bytes(), f"Raw secret leaked to disk cache {bin_p.name}"
    finally:
        ws.close()

    # 2) Redact policy: non-secret chunk text preserved while secret string is replaced & never reaches disk
    repo_red = tmp_path / "fw_redact_repo"
    repo_red.mkdir()
    (repo_red / "handler.py").write_text(
        f"def public_handler():\n    token = '{secrets['ghp']}'\n    return 'PUBLIC_HANDLER_TAG'\n",
        encoding="utf-8",
    )
    cache_red = tmp_path / "fw_redact_cache"
    ws_red = KVHawkWorkspace(
        repo_path=repo_red,
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        persist=True,
        cache_dir=cache_red,
        secret_firewall=True,
        secret_policy="redact",
    )
    try:
        hits = ws_red.locate("PUBLIC_HANDLER_TAG", top_k=3)["hits"]
        assert hits and "[REDACTED_SECRET]" in hits[0]["text"]
        assert secrets["ghp"] not in hits[0]["text"]
        for bin_p in cache_red.glob("*"):
            if bin_p.is_file():
                assert secrets["ghp"].encode("utf-8") not in bin_p.read_bytes()

        scanner = InlineSecretScanner()
        assert scanner.scan_chunk("hello world", policy="block") == (True, "hello world", [])
    finally:
        ws_red.close()


def test_multi_repo_namespace_isolation_and_zero_torch_subprocess(tmp_path: Path):
    repo_a = tmp_path / "repo_core"
    repo_b = tmp_path / "repo_payments"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_a / "core_auth.py").write_text("SHARED_API_TAG = 'core'\nCORE_ONLY_901 = 901\n", encoding="utf-8")
    (repo_b / "stripe_bill.py").write_text("SHARED_API_TAG = 'payments'\nPAY_ONLY_902 = 902\n", encoding="utf-8")

    ws = KVHawkWorkspace(repo_path=repo_a, mode="hybrid_cpu", dense_model="hash_int8_test", namespace="core")
    try:
        mnt = ws.mount_repo("payments", repo_b)
        assert mnt["namespace"] == "payments"
        assert set(ws.list_namespaces()) == {"core", "payments"}

        both = ws.locate("SHARED_API_TAG", top_k=6)["hits"]
        assert {h["namespace"] for h in both} == {"core", "payments"}

        only_core = ws.locate("SHARED_API_TAG", top_k=6, namespace="core")["hits"]
        assert only_core and all(h["namespace"] == "core" for h in only_core)

        only_pay = ws.locate("SHARED_API_TAG", top_k=6, namespaces=["payments"])["hits"]
        assert only_pay and all(h["namespace"] == "payments" for h in only_pay)

        brief_pay = ws.brief("SHARED_API_TAG", page_blocks=4, namespace="payments")
        assert "stripe_bill.py" in brief_pay["context_packet"]
        assert "core_auth.py" not in brief_pay["context_packet"]

        ws.unmount_repo("payments")
        assert ws.list_namespaces() == ["core"]
        assert not _active_contains(ws, "PAY_ONLY_902")
        assert not any("PAY_ONLY_902" in h["text"] for h in ws.locate("PAY_ONLY_902", top_k=5)["hits"])
    finally:
        ws.close()

    # Subprocess check: full CPU + mmap + git + MCP path executes with ZERO torch/transformers/triton imports
    script = """
import json, sys, tempfile
from pathlib import Path
import kvhawk
from kvhawk import KVHawkWorkspace, OnnxInt8Embedder, IgnoreFirewall, InlineSecretScanner
from kvhawk.mcp_server import MCPServer

with tempfile.TemporaryDirectory() as td:
    root = Path(td) / "r"
    root.mkdir()
    (root / "m.py").write_text("def subproc_fn():\\n    return 7\\n", encoding="utf-8")
    cdir = Path(td) / "c"
    ws1 = KVHawkWorkspace(repo_path=root, mode="hybrid_cpu", dense_model="hash_int8_test", persist=True, cache_dir=cdir)
    ws1.close()
    ws2 = KVHawkWorkspace(repo_path=root, mode="hybrid_cpu", dense_model="hash_int8_test", persist=True, cache_dir=cdir)
    assert ws2.loaded_from_mmap is True
    srv = MCPServer(ws2)
    resp = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "kvhawk_locate", "arguments": {"query": "subproc_fn", "top_k": 3}}})
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["hits"][0]["rel_path"] == "m.py"
    ws2.close()

# If cached default ONNX INT8 model exists locally on this host, verify instantiating real ORT embedder imports zero torch/transformers
from huggingface_hub import hf_hub_download
has_local_onnx = False
try:
    hf_hub_download("sentence-transformers/all-MiniLM-L6-v2", "onnx/model_quint8_avx2.onnx", local_files_only=True)
    has_local_onnx = True
except Exception:
    has_local_onnx = False

if has_local_onnx:
    emb = OnnxInt8Embedder()
    vec, sc = emb.encode_int8(["def ok(): return 1"])
    assert vec.shape == (1, 384) and vec.dtype.name == "int8" and sc.dtype.name == "float16"

for mod in ("torch", "transformers", "triton"):
    assert mod not in sys.modules, f"Forbidden module imported on CPU/MCP path: {mod}"
print("ZERO_PYTORCH_RUNTIME_OK")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "ZERO_PYTORCH_RUNTIME_OK" in proc.stdout
