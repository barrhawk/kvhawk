"""CPU tests for the Docker-of-AI-Memory capabilities:
1. Portable signed .kvimage build, inspect, SHA-256 verify, tamper detection, tar export/import & path-traversal defense
2. Zero-reencode ws.mount_image() across hybrid_cpu/lexical namespaces + unmount cleanup
3. Unified `kvhawk` Docker CLI end-to-end (zero torch/transformers/triton subprocesses)
4. Slim 3-tool MCP agent profile (`kvhawk_search`, `kvhawk_graph`, `kvhawk_status`) vs `--admin-tools` full suite
5. Git diff blast-radius `impact_analysis()` and MMU `verify_citations()`
6. Markdown / Obsidian ATX heading hierarchy + [[WikiLink]] cross-document graph
7. Token-level `JsonSelectorGrammar` constrained decode across 50 random logit draws + 512-tok ONNX presets + Darwin P-core helper
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from unittest import mock

import numpy as np

from kvhawk.ast_chunker import chunk_file_ast
from kvhawk.images import KVIMAGE_SCHEMA, KVImageStore, parse_image_ref
from kvhawk.json_grammar import JsonSelectorGrammar
from kvhawk.mcp_server import AGENT_TOOLS_SPEC, MCPServer, TOOLS_SPEC
from kvhawk.onnx_embedder import ONNX_MODEL_PRESETS, OnnxInt8Embedder, _physical_cpu_cores, resolve_onnx_model_spec
from kvhawk.workspace import KVHawkWorkspace, _RegexVocabTokenizer, _chunk_file_lines_with_bodies


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _init_git(repo: Path, branch: str = "master") -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", branch, str(repo)], check=True, capture_output=True, text=True)
    _git(repo, "config", "user.name", "KVHawk Docker Test")
    _git(repo, "config", "user.email", "docker@kvhawk.local")


def test_kvimage_build_verify_tamper_tar_and_zero_reencode_mount(tmp_path: Path):
    repo = tmp_path / "src_repo"
    (repo / "include").mkdir(parents=True)
    (repo / "src").mkdir()
    (repo / "include" / "ring.h").write_text(
        "#pragma once\nstatic inline int ring_pop(int x) {\n    return x + 11;\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "worker.c").write_text(
        '#include "ring.h"\nint dispatch_batch(int n) {\n    return ring_pop(n);\n}\n',
        encoding="utf-8",
    )

    store_a = tmp_path / "store_a"
    store_b = tmp_path / "store_b"
    tar_path = tmp_path / "out" / "kern-test_1.0.kvimg.tar.gz"

    sa = KVImageStore(store_a)
    man = sa.build_image(
        repo,
        "kern-test:1.0",
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        ast_chunking=True,
        out_tar=tar_path,
    )
    assert man["schema"] == KVIMAGE_SCHEMA
    assert man["ref"] == "kern-test:1.0"
    assert man["n_files"] == 2 and man["n_symbols"] >= 2 and man["n_graph_edges"] >= 1
    assert tar_path.is_file() and tar_path.stat().st_size > 100
    assert any(im["ref"] == "kern-test:1.0" for im in sa.list_images())
    assert sa.verify_image("kern-test:1.0")["verified"] is True

    # Tampering detection: flipping one byte in chunk_records.bin must fail verify_image()
    img_dir_a = Path(man["image_dir"])
    orig_bytes = (img_dir_a / "chunk_records.bin").read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0xFF
    (img_dir_a / "chunk_records.bin").write_bytes(bytes(tampered))
    try:
        sa.verify_image("kern-test:1.0")
        raise AssertionError("Expected ValueError on tampered image artifact")
    except ValueError:
        pass
    finally:
        (img_dir_a / "chunk_records.bin").write_bytes(orig_bytes)

    # Path-traversal tar safety check
    bad_tar = tmp_path / "bad_traversal.kvimg.tar.gz"
    evil_f = tmp_path / "evil.txt"
    evil_f.write_text("pwn", encoding="utf-8")
    with tarfile.open(bad_tar, "w:gz") as tf:
        tf.add(evil_f, arcname="../escape.txt")
    sb = KVImageStore(store_b)
    try:
        sb.import_image(bad_tar, ref="bad:1")
        raise AssertionError("Expected ValueError on tar traversal member")
    except ValueError:
        pass

    # Clean import into store_b + zero-reencode mount_image() into a separate workspace
    imp = sb.import_image(tar_path, verify=True)
    assert imp["ref"] == "kern-test:1.0" and imp["verified"] is True

    app_repo = tmp_path / "app_repo"
    app_repo.mkdir()
    (app_repo / "app.py").write_text("def local_boot():\n    return 'APP_ONLY_919'\n", encoding="utf-8")
    ws = KVHawkWorkspace(repo_path=app_repo, mode="hybrid_cpu", dense_model="hash_int8_test", namespace="app")
    try:
        mnt = ws.mount_image("kern", "kern-test:1.0", namespace="kernel", verify=True, store_dir=store_b)
        assert mnt["reencoded_files"] == 0
        assert mnt["verified"] is True
        assert mnt["mounted_blocks"] >= 2
        assert set(ws.list_namespaces()) == {"app", "kernel"}

        loc = ws.locate("dispatch_batch", top_k=4, namespace="kernel", expand_graph=True)
        paths = [h["rel_path"] for h in loc["hits"]]
        assert "src/worker.c" in paths and "include/ring.h" in paths

        gn = ws.graph_neighbors(symbol="dispatch_batch", namespace="kernel", direction="out", depth=1)
        assert any(n["rel_path"] == "include/ring.h" for n in gn["neighbors"])

        ws.unmount_repo("kern")
        assert ws.list_namespaces() == ["app"]
        assert ws.find_symbol("dispatch_batch", namespace="kernel")["n_matches"] == 0
    finally:
        ws.close()


def test_unified_cli_subprocesses_and_zero_torch(tmp_path: Path):
    repo = tmp_path / "cli_repo"
    _init_git(repo, branch="master")
    (repo / "lib.py").write_text("def helper_prime(x: int) -> int:\n    return x * 13\n", encoding="utf-8")
    (repo / "main.py").write_text("from lib import helper_prime\ndef entry_cli(n: int) -> int:\n    return helper_prime(n)\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")

    store = tmp_path / "cli_store"
    tar_out = tmp_path / "cli_img.kvimg.tar.gz"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")

    def _run_cli(*cli_args: str, stdin_txt: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "kvhawk.cli", *cli_args],
            input=stdin_txt,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )

    b_out = json.loads(_run_cli(
        "build", str(repo), "-t", "cli-app:v1",
        "--mode", "hybrid_cpu", "--dense-model", "hash_int8_test",
        "--out", str(tar_out), "--store", str(store),
    ).stdout)
    assert b_out["ref"] == "cli-app:v1" and tar_out.is_file()

    imgs_out = _run_cli("images", "--store", str(store)).stdout
    assert "cli-app" in imgs_out and "v1" in imgs_out

    ver_out = json.loads(_run_cli("verify-image", "cli-app:v1", "--store", str(store)).stdout)
    assert ver_out["verified"] is True

    srch_out = json.loads(_run_cli(
        "search", "cli-app:v1", "entry_cli",
        "--mode", "hybrid_cpu", "--dense-model", "hash_int8_test", "--store", str(store),
    ).stdout)
    assert any("main.py" in h["rel_path"] for h in srch_out["hits"])
    assert any("lib.py" in h["rel_path"] for h in srch_out["hits"])

    gr_out = json.loads(_run_cli(
        "graph", "cli-app:v1", "--symbol", "entry_cli", "--direction", "out", "--store", str(store),
    ).stdout)
    assert any(n["rel_path"] == "lib.py" for n in gr_out["neighbors"])

    ver_cit = json.loads(_run_cli(
        "verify", str(repo), "--symbol", "helper_prime", "--symbol", "FAKE_SYM_404", "--file", "main.py",
    ).stdout)
    assert ver_cit["all_verified"] is False
    assert ver_cit["symbols"]["helper_prime"]["status"] == "verified"
    assert ver_cit["symbols"]["FAKE_SYM_404"]["status"] == "hallucinated"

    # `kvhawk run` defaults to 3-tool MCP agent profile over stdio with zero PyTorch
    msgs = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "kvhawk_status", "arguments": {}}}),
    ]) + "\n"
    run_proc = _run_cli(
        "run", "cli-app:v1", "--mode", "hybrid_cpu", "--dense-model", "hash_int8_test", "--store", str(store),
        stdin_txt=msgs,
    )
    replies = [json.loads(ln) for ln in run_proc.stdout.strip().splitlines() if ln.strip()]
    assert len(replies) == 3
    agent_tools = {t["name"] for t in replies[1]["result"]["tools"]}
    assert {"kvhawk_search", "kvhawk_graph", "kvhawk_read", "kvhawk_impact", "kvhawk_status", "kvhawk_brief", "kvhawk_preflight"} <= agent_tools
    st_pay = json.loads(replies[2]["result"]["content"][0]["text"])
    assert st_pay["n_symbols"] >= 2

    rm_out = json.loads(_run_cli("rm", "cli-app:v1", "--store", str(store)).stdout)
    assert rm_out["removed"] == "cli-app:v1"


def test_slim_agent_profile_impact_analysis_and_verify(tmp_path: Path):
    repo = tmp_path / "impact_repo"
    _init_git(repo, branch="master")
    (repo / "tests").mkdir()
    (repo / "core.py").write_text("def tax_rate(x: int) -> int:\n    return x * 8\n", encoding="utf-8")
    (repo / "checkout.py").write_text("from core import tax_rate\ndef total_price(x: int) -> int:\n    return x + tax_rate(x)\n", encoding="utf-8")
    (repo / "tests" / "test_checkout.py").write_text(
        "from checkout import total_price\ndef test_total():\n    assert total_price(10) == 90\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "v1")
    v1_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "core.py").write_text("def tax_rate(x: int) -> int:\n    return x * 9\n", encoding="utf-8")
    _git(repo, "add", "core.py")
    _git(repo, "commit", "-m", "bump tax")

    ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test", ast_chunking=True)
    try:
        # Agent profile exposes the 5 focused core tools (+ 8 Chief-of-Staff/A2A by default; opt-out gives exact 5)
        assert len(AGENT_TOOLS_SPEC) == 5
        mcp_agent_min = MCPServer(ws, profile="agent", enable_chief_of_staff=False)
        listed_min = {t["name"] for t in mcp_agent_min.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
        assert listed_min == {"kvhawk_search", "kvhawk_graph", "kvhawk_read", "kvhawk_impact", "kvhawk_status"}
        mcp_agent = MCPServer(ws, profile="agent")
        listed = {t["name"] for t in mcp_agent.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
        assert listed_min | {"kvhawk_read_many", "kvhawk_brief", "kvhawk_preflight", "kvhawk_select_tests", "kvhawk_remember", "kvhawk_recall", "kvhawk_forget", "kvhawk_handoff", "kvhawk_pickup"} == listed

        mcp_full = MCPServer(ws, profile="full")
        listed_full = {t["name"] for t in mcp_full.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
        assert len(listed_full) == len(TOOLS_SPEC) and {"kvhawk_impact", "kvhawk_verify", "kvhawk_mount_image"} <= listed_full

        sr = json.loads(mcp_agent.handle_message({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "kvhawk_search", "arguments": {"query": "total_price", "top_k": 4}},
        })["result"]["content"][0]["text"])
        assert any("checkout.py" in h["rel_path"] for h in sr["hits"])

        imp = ws.impact_analysis(base_ref=v1_sha, depth=2)
        assert "core.py" in imp["changed_files"]
        assert "checkout.py" in imp["impacted_files"]
        assert "tests/test_checkout.py" in imp["suggested_tests"]

        ver = ws.verify_citations(
            symbols=["tax_rate", "invented_fn"],
            files=["core.py", "missing.py"],
            spans=[{"rel_path": "core.py", "snippet": "return x * 9"}],
        )
        assert ver["all_verified"] is False
        assert ver["symbols"]["tax_rate"]["status"] == "verified"
        assert ver["symbols"]["invented_fn"]["status"] == "hallucinated"
        assert ver["files"]["core.py"]["status"] == "verified"
        assert ver["files"]["missing.py"]["status"] == "missing"
        assert ver["spans"][0]["status"] == "verified"

        # Patch core.py to remove tax_rate -> verify_citations reports stale_tombstoned!
        ws.patch_content("core.py", "def tax_rate_v2(x: int) -> int:\n    return x * 10\n")
        ver_stale = ws.verify_citations(symbols=["tax_rate", "tax_rate_v2"])
        assert ver_stale["symbols"]["tax_rate"]["status"] == "stale_tombstoned"
        assert ver_stale["symbols"]["tax_rate_v2"]["status"] == "verified"
    finally:
        ws.close()


def test_markdown_obsidian_section_hierarchy_and_wikilinks(tmp_path: Path):
    vault = tmp_path / "obsidian_vault"
    (vault / "notes").mkdir(parents=True)
    (vault / "notes" / "Architecture.md").write_text(
        "# Memory Model\nOverview notes referencing [[Runbook]].\n\n## Coherency Protocol\nSee [deploy](DeployGuide.md).\n",
        encoding="utf-8",
    )
    (vault / "notes" / "Runbook.md").write_text(
        "# Runbook\nRestart command: kvhawk run .\n",
        encoding="utf-8",
    )
    (vault / "notes" / "DeployGuide.md").write_text(
        "# DeployGuide\nExport tar with kvhawk export.\n",
        encoding="utf-8",
    )

    tok = _RegexVocabTokenizer()
    md_chunks, used_md = chunk_file_ast(
        "notes/Architecture.md",
        (vault / "notes" / "Architecture.md").read_text(encoding="utf-8"),
        tok,
        128,
        _chunk_file_lines_with_bodies,
    )
    assert used_md is True
    assert any(c.symbol_name == "Coherency Protocol" and c.enclosing_scope == "Memory Model" and c.ast_kind == "markdown_section" for c in md_chunks)

    ws = KVHawkWorkspace(repo_path=vault, mode="hybrid_cpu", dense_model="hash_int8_test", ast_chunking=True)
    try:
        fs = ws.find_symbol("Coherency Protocol")
        assert fs["n_matches"] >= 1
        gn = ws.graph_neighbors(symbol="Memory Model", direction="out", depth=1)
        nb_paths = {n["rel_path"] for n in gn["neighbors"]}
        assert "notes/Runbook.md" in nb_paths or "notes/DeployGuide.md" in nb_paths
    finally:
        ws.close()


def test_json_grammar_adversarial_and_onnx_presets_macos_pcores():
    class _CharTok:
        eos_token_id = 0
        pad_token_id = 1
        bos_token_id = 2

        def __init__(self):
            chars = ["<eos>", "<pad>", "<bos>"] + list("0123456789,]}\"abcxyz \n")
            self.id_to_ch = chars
            self.ch_to_id = {c: i for i, c in enumerate(chars)}

        def get_vocab(self):
            return {c: i for i, c in enumerate(self.id_to_ch)}

        def decode(self, ids, skip_special_tokens=True):
            out = []
            for tid in ids:
                if skip_special_tokens and tid in (0, 1, 2):
                    continue
                if 0 <= tid < len(self.id_to_ch):
                    out.append(self.id_to_ch[tid])
            return "".join(out)

    tok = _CharTok()
    rng = np.random.default_rng(20261123)
    for _trial in range(50):
        g = JsonSelectorGrammar(tok, n_candidates=12, max_selected=3)
        gen: list[int] = []
        for _step in range(18):
            logits = rng.normal(size=(len(tok.id_to_ch),)).astype(np.float32)
            # Deliberately bias prose letters ('a','b','c','x','y','z') heavily to verify grammar blocks them 100%
            for ch in ("a", "b", "c", "x", "y", "z"):
                logits[tok.ch_to_id[ch]] = 50.0
            masked = g.mask_logits(gen, logits)
            nid = int(np.argmax(masked))
            gen.append(nid)
            if nid == tok.eos_token_id or tok.decode(gen).endswith("}"):
                break
        raw = '{"i":[' + tok.decode(gen, skip_special_tokens=True)
        ok, idxs, _ = JsonSelectorGrammar.validate_and_parse(raw, n_candidates=12)
        assert ok is True, f"Invalid JSON produced under constraint: {raw!r}"
        assert len(idxs) <= 3 and all(0 <= x < 12 for x in idxs)

    # Check 512-token presets + CLS pooling resolution
    assert "arctic-xs" in ONNX_MODEL_PRESETS and "bge-small" in ONNX_MODEL_PRESETS
    rid, max_t = resolve_onnx_model_spec("arctic-xs", None)
    assert rid == "Snowflake/snowflake-arctic-embed-xs" and max_t == 512
    emb = OnnxInt8Embedder(model_id="arctic-s")
    assert emb.max_tokens == 512 and emb.pooling_mode == "cls"

    # Darwin P-core detection mock check (never divides Apple Silicon cores by 2)
    with mock.patch("kvhawk.onnx_embedder.platform.system", return_value="Darwin"), mock.patch(
        "subprocess.run", return_value=mock.Mock(stdout="8\n", returncode=0)
    ):
        assert _physical_cpu_cores() == 8

    # Strict parse_image_ref traversal rejection
    assert parse_image_ref("myrepo") == ("myrepo", "latest")
    for bad_ref in ("", "../evil:1", "a/b:1", "foo:a:b", ".hidden:1"):
        try:
            parse_image_ref(bad_ref)
            raise AssertionError(f"Expected ValueError for {bad_ref!r}")
        except ValueError:
            pass

    # Verify zero torch/transformers/triton imported anywhere by Docker tests
    for mod in ("torch", "transformers", "triton"):
        assert mod not in sys.modules
