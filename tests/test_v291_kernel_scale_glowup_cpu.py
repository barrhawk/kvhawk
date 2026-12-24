"""Deterministic Zero-PyTorch CPU tests for KVHawk v2.9.1 kernel-scale performance & retrieval upgrades."""
from __future__ import annotations

import importlib.abc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class _BlockTorchImports(importlib.abc.MetaPathFinder):
    BLOCKED = ("torch", "triton", "transformers")

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        root = fullname.split(".", 1)[0]
        if root in self.BLOCKED:
            raise ImportError(f"Blocked forbidden heavy ML import: {fullname}")
        return None


@pytest.fixture(autouse=True)
def _enforce_zero_pytorch(monkeypatch: pytest.MonkeyPatch):
    blocker = _BlockTorchImports()
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])
    for mod in ("torch", "triton", "transformers"):
        assert mod not in sys.modules
    yield
    for mod in ("torch", "triton", "transformers"):
        assert mod not in sys.modules


def _install_counting_colbert(reranker: Any, dim: int = 128) -> dict[str, int]:
    """Attach deterministic synthetic ONNX encoder + call counters to a ColBertCodeReranker."""
    stats = {"encode_chunk_calls": 0, "encode_query_calls": 0}
    reranker._sess = object()
    reranker._query_tok = object()
    reranker._chunk_tok = object()
    reranker.last_status = "ready"

    def _fake_ensure_loaded() -> bool:
        return True

    def _fake_encode_raw(texts: list[str], *, use_query_tok: bool) -> np.ndarray:
        if use_query_tok:
            stats["encode_query_calls"] += 1
        else:
            stats["encode_chunk_calls"] += 1
        out = np.zeros((len(texts), 4, 128), dtype=np.float32)
        for i, raw in enumerate(texts):
            low = raw.lower()
            if any(k in low for k in ("madv_guard", "guard", "madvise", "pte")):
                out[i, :, 0] = 1.0
            elif any(k in low for k in ("devmem", "net_devmem_lock_dev", "dmabuf")):
                out[i, :, 1] = 1.0
            elif any(k in low for k in ("swapops", "swap", "folio")):
                out[i, :, 2] = 1.0
            else:
                out[i, :, 3] = 1.0
            out[i, :, 8] = (len(low) % 13) * 0.01
            norms = np.linalg.norm(out[i], axis=-1, keepdims=True)
            out[i] = out[i] / np.maximum(norms, 1e-9)
        return out

    reranker.ensure_loaded = _fake_ensure_loaded
    reranker._encode_raw = _fake_encode_raw
    assert reranker.dim == dim
    return stats


# ---------------------------------------------------------------------------
# 1. C-file AST chunking skips _extract_inherits_for_span & preserves boundaries/symbols
# ---------------------------------------------------------------------------
def test_c_ast_chunking_skips_inherits_and_preserves_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    import kvhawk.ast_chunker as ac
    from kvhawk.workspace import _RegexVocabTokenizer

    c_src = (
        '#include <linux/mm.h>\n'
        '#include "swapops.h"\n\n'
        'struct guard_ctx {\n'
        '    unsigned long addr;\n'
        '    int flags;\n'
        '};\n\n'
        'static int apply_guard_pte(struct guard_ctx *ctx, unsigned long pfn)\n'
        '{\n'
        '    if (!ctx)\n'
        '        return -EINVAL;\n'
        '    return set_pte_guard_entry(ctx->addr, pfn);\n'
        '}\n\n'
        'int madvise_guard_install(struct guard_ctx *ctx)\n'
        '{\n'
        '    return apply_guard_pte(ctx, 0);\n'
        '}\n'
    )

    def _forbid_inherits(*args, **kwargs):
        raise AssertionError("_extract_inherits_for_span must NOT be called for C files")

    monkeypatch.setattr(ac, "_extract_inherits_for_span", _forbid_inherits)
    tok = _RegexVocabTokenizer()
    chunks, used_ast = ac.chunk_file_ast("mm/madvise.c", c_src, tok, block_size=120)
    assert used_ast is True
    assert len(chunks) >= 2
    assert chunks[0].line_start == 1
    assert chunks[-1].line_end == len(c_src.splitlines())
    syms = {c.symbol_name for c in chunks if c.symbol_name}
    assert {"guard_ctx", "apply_guard_pte", "madvise_guard_install"} <= syms
    assert all(c.inherits == () for c in chunks)
    # Single-pass span index still captures call targets and imports accurately
    install_chunk = next(c for c in chunks if c.symbol_name == "madvise_guard_install")
    assert "apply_guard_pte" in install_chunk.references
    assert "linux/mm.h" in install_chunk.imports
    assert "swapops.h" in install_chunk.imports

    # OOP language (Python) STILL extracts class inheritance cleanly via single-pass index
    py_src = (
        "class BaseGuard:\n"
        "    pass\n\n"
        "class LeafGuard(BaseGuard):\n"
        "    def run(self) -> int:\n"
        "        return 1\n"
    )
    py_chunks, py_ast = ac.chunk_file_ast("src/guard.py", py_src, tok, block_size=120)
    assert py_ast is True
    leaf_chunk = next(c for c in py_chunks if c.symbol_name == "LeafGuard")
    assert "BaseGuard" in leaf_chunk.inherits


# ---------------------------------------------------------------------------
# 2. Exact-Anchor Fastpath: cold bypass, warm MaxSim, NL & Lean 4 safety
# ---------------------------------------------------------------------------
def test_exact_anchor_fastpath_cold_warm_and_nl_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kvhawk.colbert_reranker import ColBertCodeReranker
    from kvhawk.workspace import KVHawkWorkspace, _extract_exact_code_anchors

    assert _extract_exact_code_anchors("how does MADV_GUARD_INSTALL work in mm") == ["MADV_GUARD_INSTALL"]
    assert _extract_exact_code_anchors("explain net_devmem_lock_dev synchronization") == ["net_devmem_lock_dev"]
    assert _extract_exact_code_anchors("how does page table guard protection work in linux") == []
    assert _extract_exact_code_anchors("verify jwt token signature in python") == []

    repo = tmp_path / "kernel_mini"
    (repo / "mm").mkdir(parents=True)
    (repo / "net" / "core").mkdir(parents=True)
    (repo / "mm" / "madvise.c").write_text(
        "#define MADV_GUARD_INSTALL 102\n"
        "/* Install lightweight guard page markers without splitting VMAs. */\n"
        "int madvise_guard_behavior(int behavior, unsigned long start)\n"
        "{\n"
        "    if (behavior == MADV_GUARD_INSTALL)\n"
        "        return 0;\n"
        "    return -1;\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "net" / "core" / "devmem.c").write_text(
        "/* Lock net devmem device before registering rx dmabuf queues. */\n"
        "int net_devmem_lock_dev(void *dev)\n"
        "{\n"
        "    return dev ? 0 : -1;\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "mm" / "notes.c").write_text(
        "/* Generic virtual memory allocation helper without guard markers. */\n"
        "int generic_vm_helper(int x) { return x + 1; }\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("KVHAWK_OFFLINE", "1")
    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="lexical",
        persist=True,
        watch=False,
        ast_chunking=False,
    )
    try:
        cache_path = repo / ".kvhawk" / "colbert_code_v4_cache.npz"
        rr = ColBertCodeReranker("mock-colbert-v4", dim=128, cache_path=cache_path)
        stats = _install_counting_colbert(rr, dim=128)

        # (A) Cold cache + exact ALL_CAPS_MACRO in multi-word query -> bypasses cold ONNX!
        res_macro = ws.locate(
            "how does MADV_GUARD_INSTALL handle behavior in madvise",
            top_k=3,
            expand_graph=False,
            reranker=rr,
        )
        assert res_macro["reranker_applied"] is False
        assert res_macro["reranker_status"] == "exact_anchor_fastpath"
        assert res_macro["reranker_skipped"] == "exact_anchor"
        assert res_macro["hits"][0]["rel_path"] == "mm/madvise.c"
        assert stats["encode_chunk_calls"] == 0
        assert stats["encode_query_calls"] == 0

        # (B) Cold cache + exact multi_underscore_ident -> bypasses cold ONNX!
        res_snake = ws.locate(
            "where is net_devmem_lock_dev implemented",
            top_k=3,
            expand_graph=False,
            reranker=rr,
        )
        assert res_snake["reranker_applied"] is False
        assert res_snake["reranker_status"] == "exact_anchor_fastpath"
        assert res_snake["hits"][0]["rel_path"] == "net/core/devmem.c"
        assert stats["encode_chunk_calls"] == 0

        # (C) Pure natural-language conceptual query -> NEVER triggers fastpath, runs full ColBERT!
        res_nl = ws.locate(
            "how does lightweight guard page marker work without splitting VMAs",
            top_k=3,
            expand_graph=False,
            reranker=rr,
        )
        assert res_nl["reranker_applied"] is True
        assert res_nl["reranker_status"] == "applied"
        assert res_nl["reranker_skipped"] is None
        assert stats["encode_chunk_calls"] >= 1
        assert stats["encode_query_calls"] == 1

        # (D) Warm cache (0 misses among top-K) -> runs warm MaxSim even with exact anchor!
        # Ensure all blocks in the mini repo are warmed first
        all_cands = [
            {
                "block_id": bm.block_id,
                "rel_path": bm.rel_path,
                "symbol_name": bm.symbol_name,
                "enclosing_scope": bm.enclosing_scope,
                "ast_kind": bm.ast_kind,
                "text": bm.text,
            }
            for bm in ws.blocks.values()
        ]
        rr.warm_chunks(all_cands)
        chunk_calls_before = stats["encode_chunk_calls"]
        misses_before = rr.cache_misses
        res_warm = ws.locate(
            "how does MADV_GUARD_INSTALL handle behavior in madvise",
            top_k=3,
            expand_graph=False,
            reranker=rr,
        )
        assert res_warm["reranker_applied"] is True
        assert res_warm["reranker_status"] == "applied"
        assert stats["encode_chunk_calls"] == chunk_calls_before  # 0 new chunk encodings!
        assert rr.cache_misses == misses_before
    finally:
        ws.close()


def test_exact_anchor_fastpath_never_triggers_on_lean_tactic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvhawk.lean_colbert_reranker import ColBertLeanReranker
    from kvhawk.workspace import KVHawkWorkspace

    repo = tmp_path / "lean_repo"
    repo.mkdir()
    (repo / "Basic.lean").write_text(
        "theorem list_len_append_aux (xs ys : List Nat) : (xs ++ ys).length = xs.length + ys.length := by\n"
        "  induction xs <;> simp [*]\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("KVHAWK_OFFLINE", "1")
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", persist=False, watch=False)
    try:
        rr = ColBertLeanReranker("mock-lean-colbert", cache_path=tmp_path / "lean_cache.npz")
        rr._sess = object()
        rr._tok = object()
        rr.last_status = "ready"
        rr.ensure_loaded = lambda: True  # type: ignore[method-assign]
        rr._encode_tokens_raw = lambda texts, batch_size=32: (  # type: ignore[method-assign]
            [np.ones((4, 128), dtype=np.float32) / np.sqrt(128.0) for _ in texts],
            [np.ones((4,), dtype=np.float32) for _ in texts],
        )

        # Even if a Lean tactic state contains an uppercase/snake_case identifier, it MUST run ColBERT!
        res = ws.locate(
            "xs ys : List Nat\n⊢ list_len_append_aux xs ys = MADV_DUMMY_FLAG",
            top_k=2,
            expand_graph=False,
            reranker=rr,
        )
        assert res["reranker_applied"] is True
        assert res["reranker_status"] == "applied"
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 3. 1-hop C #include header discovery (ast_chunking=False, expand_graph=True)
# ---------------------------------------------------------------------------
def test_c_1hop_include_header_discovery_expand_graph(tmp_path: Path) -> None:
    from kvhawk.workspace import KVHawkWorkspace

    repo = tmp_path / "linux_mini"
    (repo / "io_uring").mkdir(parents=True)
    (repo / "net" / "core").mkdir(parents=True)
    (repo / "include" / "linux").mkdir(parents=True)
    (repo / "include" / "uapi" / "linux").mkdir(parents=True)

    (repo / "io_uring" / "zcrx.h").write_text(
        "#ifndef IO_URING_ZCRX_H\n#define IO_URING_ZCRX_H\nstruct io_zcrx_ifq { int rx_ring_id; };\n#endif\n",
        encoding="utf-8",
    )
    (repo / "include" / "linux" / "swapops.h").write_text(
        "#ifndef _LINUX_SWAPOPS_H\n#define _LINUX_SWAPOPS_H\nstatic inline int is_guard_pte_entry(int v) { return v == 1; }\n#endif\n",
        encoding="utf-8",
    )
    (repo / "include" / "uapi" / "linux" / "io_uring.h").write_text(
        "#define IO_URING_ABI_VERSION 1\n",
        encoding="utf-8",
    )
    (repo / "net" / "core" / "devmem.h").write_text(
        "struct net_devmem_dmabuf_binding { int id; };\n",
        encoding="utf-8",
    )
    # Create >5 headers included by zcrx.c to verify bounding (<= 5)
    for idx in range(4):
        (repo / "include" / "linux" / f"extra_{idx}.h").write_text(
            f"#define EXTRA_HDR_{idx} {idx}\n",
            encoding="utf-8",
        )
    (repo / "io_uring" / "zcrx.c").write_text(
        '#include <linux/swapops.h>\n'
        '#include <uapi/linux/io_uring.h>\n'
        '#include <linux/extra_0.h>\n'
        '#include <linux/extra_1.h>\n'
        '#include <linux/extra_2.h>\n'
        '#include <linux/extra_3.h>\n'
        '#include <linux/nonexistent_sys_header.h>\n'
        '#include "zcrx.h"\n\n'
        'int io_zcrx_ctrl_dispatch(struct io_zcrx_ifq *ifq)\n'
        '{\n'
        '    return ifq ? ifq->rx_ring_id : -1;\n'
        '}\n',
        encoding="utf-8",
    )
    (repo / "net" / "core" / "devmem.c").write_text(
        '#include "devmem.h"\n'
        'int net_devmem_lock_dev_stub(struct net_devmem_dmabuf_binding *b) { return b->id; }\n',
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="lexical",
        persist=False,
        watch=False,
        ast_chunking=False,
    )
    try:
        # expand_graph=False -> no related_headers attached
        res_off = ws.locate("io_zcrx_ctrl_dispatch", top_k=1, expand_graph=False)
        assert "related_headers" not in res_off

        # expand_graph=True -> surfaces local + kernel headers cleanly, bounded <= 5, zero full-file dump
        res_on = ws.locate("io_zcrx_ctrl_dispatch", top_k=1, expand_graph=True)
        assert res_on["hits"][0]["rel_path"] == "io_uring/zcrx.c"
        rel_hdrs = res_on.get("related_headers") or []
        assert 1 <= len(rel_hdrs) <= 5
        hdr_paths = [h["rel_path"] for h in rel_hdrs]
        assert "io_uring/zcrx.h" in hdr_paths
        assert "include/linux/swapops.h" in hdr_paths
        assert "include/uapi/linux/io_uring.h" in hdr_paths
        # Nonexistent headers are never emitted; local header prioritized first; no full-file text dump
        assert all("nonexistent" not in p for p in hdr_paths)
        assert hdr_paths[0] == "io_uring/zcrx.h"
        assert all("text" not in h and "content" not in h for h in rel_hdrs)
        assert "io_uring/zcrx.c -> io_uring/zcrx.h" in res_on["graph_dependencies"]

        # search() context_packet includes compact <related_headers> tag
        sr = ws.search("io_zcrx_ctrl_dispatch", top_k=2, expand_graph=True)
        assert "<related_headers>" in sr["context_packet"]
        assert "io_uring/zcrx.h" in sr["context_packet"]
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 4. Relevance-Ranked C #include Discovery (demotes boilerplate, boosts query-matched headers)
# ---------------------------------------------------------------------------
def test_c_1hop_include_header_discovery_relevance_ranking(tmp_path: Path) -> None:
    from kvhawk.workspace import KVHawkWorkspace

    repo = tmp_path / "linux_rel_hdrs"
    (repo / "mm").mkdir(parents=True)
    (repo / "block").mkdir(parents=True)
    (repo / "include" / "linux").mkdir(parents=True)

    boilerplate_names = (
        "types.h", "kernel.h", "errno.h", "slab.h", "module.h",
        "init.h", "spinlock.h", "mutex.h", "err.h", "list.h",
    )
    for hdr in boilerplate_names:
        (repo / "include" / "linux" / hdr).write_text(f"/* {hdr} */\n", encoding="utf-8")

    (repo / "include" / "linux" / "swapops.h").write_text(
        "static inline int is_guard_pte_entry(unsigned long val) { return val == 1; }\n",
        encoding="utf-8",
    )
    (repo / "include" / "linux" / "blk_types.h").write_text(
        "#define BIO_ZONE_WRITE_PLUGGING 1\nstruct bio { unsigned int bi_opf; };\n",
        encoding="utf-8",
    )

    boilerplate_incs = "\n".join(f"#include <linux/{h}>" for h in boilerplate_names)
    (repo / "mm" / "madvise.c").write_text(
        f"{boilerplate_incs}\n"
        "#include <linux/swapops.h>\n\n"
        "int madvise_guard_pte_install(unsigned long pte)\n"
        "{\n"
        "    return is_guard_pte_entry(pte);\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "block" / "blk-zoned.c").write_text(
        f"{boilerplate_incs}\n"
        "#include <linux/blk_types.h>\n\n"
        "void blk_zone_bio_endio(struct bio *bio)\n"
        "{\n"
        "    bio->bi_opf |= BIO_ZONE_WRITE_PLUGGING;\n"
        "}\n",
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="lexical",
        persist=False,
        watch=False,
        ast_chunking=False,
    )
    try:
        res_mm = ws.locate("how does madvise_guard_pte_install use swapops", top_k=2, expand_graph=True)
        mm_hdrs = [h["rel_path"] for h in (res_mm.get("related_headers") or [])]
        assert "include/linux/swapops.h" in mm_hdrs
        assert mm_hdrs[0] == "include/linux/swapops.h"
        for bp in ("kernel.h", "types.h", "slab.h", "errno.h", "module.h"):
            assert f"include/linux/{bp}" in mm_hdrs or mm_hdrs.index("include/linux/swapops.h") == 0
            if f"include/linux/{bp}" in mm_hdrs:
                assert mm_hdrs.index("include/linux/swapops.h") < mm_hdrs.index(f"include/linux/{bp}")

        res_blk = ws.locate("how does blk_zone_bio_endio use blk_types", top_k=2, expand_graph=True)
        blk_hdrs = [h["rel_path"] for h in (res_blk.get("related_headers") or [])]
        assert blk_hdrs[0] == "include/linux/blk_types.h"
        for bp in ("kernel.h", "types.h", "slab.h", "errno.h", "module.h"):
            if f"include/linux/{bp}" in blk_hdrs:
                assert blk_hdrs.index("include/linux/blk_types.h") < blk_hdrs.index(f"include/linux/{bp}")
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# 5. Compact-First locate(), MCP kvhawk_locate, and CLI --compact
# ---------------------------------------------------------------------------
def test_locate_compact_mode_single_line_and_payload_budget(tmp_path: Path) -> None:
    import json
    from kvhawk.cli import main as cli_main
    from kvhawk.mcp_server import MCPServer
    from kvhawk.workspace import KVHawkWorkspace

    repo = tmp_path / "compact_repo"
    (repo / "mm").mkdir(parents=True)
    for idx in range(10):
        long_body = "\n".join(
            f"    acc += (arg_{idx} + {j}) * 3; /* padding comment line {j} for chunk bloat */"
            for j in range(12)
        )
        (repo / "mm" / f"guard_{idx}.c").write_text(
            f"/* Multi-line header comment for guard_{idx} */\n"
            f"int guard_handler_{idx}(unsigned long arg_{idx}, unsigned int flags_{idx}_extra_long_param_name)\n"
            "{\n"
            "    int acc = 0;\n"
            f"{long_body}\n"
            "    return acc;\n"
            "}\n",
            encoding="utf-8",
        )
    for idx in range(40):
        (repo / "mm" / f"other_{idx}.c").write_text(
            f"int other_helper_{idx}(int x) {{ return x + {idx}; }}\n",
            encoding="utf-8",
        )

    ws = KVHawkWorkspace(
        repo_path=repo,
        mode="lexical",
        persist=False,
        watch=False,
        ast_chunking=True,
    )
    try:
        # Backward-compatible default: compact=False returns multi-line chunks
        full_res = ws.locate("guard_handler", top_k=8, compact=False)
        assert len(full_res["hits"]) == 8
        assert any("\n" in h["text"] for h in full_res["hits"])
        assert "retrieval_route" in full_res

        # Compact mode: single-line <=140-char previews and total payload < 1,600 chars for top_k=8
        comp_res = ws.locate("guard_handler", top_k=8, compact=True)
        assert comp_res["compact"] is True
        assert len(comp_res["hits"]) == 8
        for h in comp_res["hits"]:
            assert {"rel_path", "line_start", "line_end", "symbol_name", "score", "text"} <= set(h.keys())
            assert "\n" not in h["text"] and "\r" not in h["text"]
            assert 0 < len(h["text"]) <= 140
        serialized_comp = json.dumps(comp_res)
        assert len(serialized_comp) < 1600

        # MCP kvhawk_locate defaults to compact=True and supports compact=False opt-out
        mcp = MCPServer(ws, profile="agent", log_dogfood=False)
        mcp_comp = mcp.handle_message({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "kvhawk_locate", "arguments": {"query": "guard_handler", "top_k": 8}},
        })
        mcp_comp_payload = json.loads(mcp_comp["result"]["content"][0]["text"])
        assert mcp_comp_payload["compact"] is True
        assert all("\n" not in h["text"] and len(h["text"]) <= 140 for h in mcp_comp_payload["hits"])

        mcp_verb = mcp.handle_message({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "kvhawk_locate", "arguments": {"query": "guard_handler", "top_k": 4, "compact": False}},
        })
        mcp_verb_payload = json.loads(mcp_verb["result"]["content"][0]["text"])
        assert "compact" not in mcp_verb_payload
        assert any("\n" in h["text"] for h in mcp_verb_payload["hits"])
    finally:
        ws.close()

    # CLI `kvhawk search --compact` smoke check
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli_main([
            "search", str(repo), "guard_handler",
            "--mode", "lexical", "--top-k", "4", "--compact", "--no-expand-graph",
        ])
    cli_out = json.loads(buf.getvalue())
    assert cli_out["compact"] is True
    assert "context_packet" not in cli_out
    assert all("\n" not in h["text"] and len(h["text"]) <= 140 for h in cli_out["hits"])
