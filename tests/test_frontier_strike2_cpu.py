"""Regression & edge-case tests for KVHawk Frontier Strike 2 (Zero-PyTorch CPU)."""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from kvhawk.ann_index import IvfInt8Index
from kvhawk.ast_chunker import HAS_TREE_SITTER, chunk_file_ast
from kvhawk.selector_grammar_spec import (
    SelectorJSONGrammar,
    VocabPrefixIndex,
    speculative_decode_grammar,
)
from kvhawk.symbol_graph import SymbolGraphIndex
from kvhawk.tlb import NumpyTokenTLB
from kvhawk.workspace import (
    KVHawkWorkspace,
    _RegexVocabTokenizer,
    _chunk_file_lines_with_bodies,
    _expand_nl_stems,
    _is_doc_or_tutorial_path,
)


def _tok_id(s: str) -> int:
    return (zlib.crc32(s.encode("utf-8")) % 262130) + 10


def test_doc_or_tutorial_path_classifier_comprehensive():
    doc_paths = [
        "Documentation/filesystems/adfs.rst",
        "Documentation/ABI/stable/sysfs-block",
        "docs/architecture.md",
        "postgres/src/backend/access/nbtree/README",
        "postgres/src/backend/storage/lmgr/README-SSI",
        "triton/python/tutorials/10-block-scaled-matmul.py",
        "examples/quickstart.py",
        "cpython/Lib/pydoc_data/topics.py",
        "CHANGES",
        "LICENSE",
        "Makefile",
        "data/metrics.json",
    ]
    for p in doc_paths:
        assert _is_doc_or_tutorial_path(p) is True, f"Expected doc/tutorial=True for {p}"

    code_paths = [
        "fs/btrfs/transaction.c",
        "block/blk-merge.c",
        "crypto/gcm.c",
        "fs/bcachefs/acl.c",
        "postgres/src/backend/access/transam/xlog.c",
        "vllm/vllm/model_executor/layers/quantization/mxfp4.py",
        "cpython/Python/gc_free_threading.c",
        "pkg/controller/deployment/sync.go",
    ]
    for p in code_paths:
        assert _is_doc_or_tutorial_path(p) is False, f"Expected doc/tutorial=False for {p}"


def test_camelcase_acronym_splitting_and_stem_expansion():
    tok = _RegexVocabTokenizer()
    ids_http = set(tok.encode_with_pieces("HTTPServerConfig"))
    assert _tok_id("HTTPServerConfig") in ids_http
    assert _tok_id("http") in ids_http
    assert _tok_id("server") in ids_http
    assert _tok_id("config") in ids_http

    ids_btree = set(tok.encode_with_pieces("sqlite3BtreeInsert"))
    assert _tok_id("sqlite3BtreeInsert") in ids_btree
    assert _tok_id("sqlite") in ids_btree
    assert _tok_id("btree") in ids_btree
    assert _tok_id("insert") in ids_btree

    # CamelCase stopword guard: "Gemma4ForCausalLM" must not emit stopword "for"
    ids_gemma = set(tok.encode_with_pieces("Gemma4ForCausalLM"))
    assert _tok_id("Gemma4ForCausalLM") in ids_gemma
    assert _tok_id("causal") in ids_gemma
    assert _tok_id("for") not in ids_gemma

    stems = set(_expand_nl_stems(["blocks", "requests", "encryption", "subkeys", "microscaling", "retries"]))
    assert {"block", "request", "encrypt", "key", "scaling", "retry"}.issubset(stems)


@pytest.mark.skipif(not HAS_TREE_SITTER, reason="tree-sitter required")
def test_ast_chunker_continuation_chunks_do_not_hijack_symbol_lookup(tmp_path: Path):
    # Build a large Python function guaranteed to split into >= 3 chunks at block_size=96
    body_lines = [f"    acc += step_{i} * {i + 1}\n" for i in range(60)]
    src = "def mega_commit_transaction(seed):\n    acc = seed\n" + "".join(body_lines) + "    return acc\n"
    tok = _RegexVocabTokenizer()
    chunks, used_ast = chunk_file_ast("core/txn.py", src, tok, block_size=96, fallback_line_chunker=_chunk_file_lines_with_bodies)
    assert used_ast is True
    assert len(chunks) >= 3

    # Chunk 0 owns primary symbol definition; chunks 1+ retain enclosing_scope without hijacking exact lookup
    assert chunks[0].symbol_name == "mega_commit_transaction"
    assert "mega_commit_transaction" in chunks[0].defined_symbols
    for cont in chunks[1:]:
        assert cont.symbol_name == ""
        assert cont.defined_symbols == ()
        assert "mega_commit_transaction" in cont.enclosing_scope

    # End-to-end workspace find_symbol + kvhawk_read hits signature verbatim at rank #1
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "txn.py").write_text(src, encoding="utf-8")
    ws = KVHawkWorkspace(repo_path=repo, mode="lexical", ast_chunking=True)
    try:
        res = ws.locate("mega_commit_transaction", top_k=5)
        assert res["hits"]
        top1 = res["hits"][0]
        assert top1["line_start"] == 1
        rd = ws.read_file_span(top1["rel_path"], line_start=top1["line_start"], line_end=top1["line_end"] + 5)
        assert "def mega_commit_transaction" in rd["text"]
    finally:
        ws.close()


def test_find_symbol_earliest_line_start_tiebreak_on_legacy_multi_chunk_graph():
    """Verify tie-breaking works even on existing pre-built cartridges where chunks 0..N all register `sym`."""
    sg = SymbolGraphIndex()
    sg._register_symbol("GetSnapshotData", 102)
    sg._register_symbol("GetSnapshotData", 100)
    sg._register_symbol("GetSnapshotData", 101)
    sg.bid_to_meta[100] = ("procarray.c", "databases-core", "GetSnapshotData", "", "function_definition")
    sg.bid_to_meta[101] = ("procarray.c", "databases-core", "GetSnapshotData", "", "function_definition")
    sg.bid_to_meta[102] = ("procarray.c", "databases-core", "GetSnapshotData", "", "function_definition")
    sg.bid_to_meta[200] = ("procarray.h", "databases-core", "GetSnapshotData", "", "declaration")
    sg._register_symbol("GetSnapshotData", 200)

    line_starts = {100: 2113, 101: 2169, 102: 2458, 200: 45}
    hits = sg.find_symbol(
        "GetSnapshotData",
        tombstones=set(),
        top_k=5,
        line_start_fn=lambda b: line_starts.get(b),
    )
    # Implementation definition header (100, line 2113) must be rank #1 at 10.0;
    # continuation chunks (101, 102) must be demoted below 8.5 (to <= 6.0)!
    assert hits[0][0] == 100 and hits[0][1] == 10.0
    score_by_bid = {b: sc for b, sc, _ in hits}
    assert score_by_bid[101] <= 6.0
    assert score_by_bid[102] <= 6.0


def test_pre_scoring_filter_masking_no_starvation_tlb_and_ivf(tmp_path: Path):
    """Ensure selective path_glob does not starve on a capped Stage-A pool (TLB + IVF ANN)."""
    repo = tmp_path / "filter_repo"
    (repo / "noise").mkdir(parents=True)
    (repo / "target").mkdir(parents=True)
    # 160 high-TF noise files that would easily crowd out a post-hoc stage_pool=128
    for i in range(160):
        (repo / "noise" / f"n_{i:03d}.py").write_text(
            f"def noise_{i}():\n    # transaction commit journal durable flush\n    return 'transaction' * 10\n",
            encoding="utf-8",
        )
    (repo / "target" / "needle.py").write_text(
        "def commit_wal_entry():\n    return 'transaction'\n",
        encoding="utf-8",
    )

    ws = KVHawkWorkspace(repo_path=repo, mode="hybrid_cpu", dense_model="hash_int8_test", ast_chunking=True)
    try:
        res = ws.locate("transaction", top_k=3, path_glob="target/*")
        assert len(res["hits"]) >= 1
        assert all(h["rel_path"].startswith("target/") for h in res["hits"])
        assert res["hits"][0]["rel_path"] == "target/needle.py"
    finally:
        ws.close()

    # Direct IVF ANN selective pre-scoring mask test (N >= ivf_threshold so IVF clusters are active!)
    rng = np.random.default_rng(7)
    n, d = 600, 16
    raw = rng.standard_normal((n, d)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    sc = (np.max(np.abs(raw), axis=1) / 127.0).astype(np.float16)
    i8 = np.clip(np.rint(raw / np.maximum(sc.astype(np.float32)[:, None], 1e-8)), -127, 127).astype(np.int8)
    idx = IvfInt8Index(dim=d, ivf_threshold=100, nprobe=2, nlist=16)
    idx.build(i8, sc, np.arange(n, dtype=np.int64))
    # Restrict strictly to 3 bids that may sit outside the top-2 IVF clusters
    allowed = {7, 299, 588}
    res_ivf = idx.search(raw[0], top_k=3, allowed_bids=allowed)
    assert {b for b, _ in res_ivf} == allowed


def test_per_file_diversity_cap_nl_queries(tmp_path: Path):
    ws = KVHawkWorkspace(mode="lexical")
    try:
        # Simulate 6 chunks from bufmgr.c outscoring 3 distinct files
        meta = {
            1: ("bufmgr.c", "db", "f1", "", "function_definition"),
            2: ("bufmgr.c", "db", "f2", "", "function_definition"),
            3: ("bufmgr.c", "db", "f3", "", "function_definition"),
            4: ("xlog.c", "db", "f4", "", "function_definition"),
            5: ("wal.c", "db", "f5", "", "function_definition"),
            6: ("snapmgr.c", "db", "f6", "", "function_definition"),
        }
        scored = [(0.99, 1), (0.98, 2), (0.97, 3), (0.80, 4), (0.75, 5), (0.70, 6)]
        capped = ws._apply_per_file_diversity_cap(scored, is_nl=True, meta_cache=meta)
        top3_files = [meta[b][0] for _, b in capped[:3]]
        top5_files = [meta[b][0] for _, b in capped[:5]]
        # Max 1 chunk per file in top-3, max 2 per file in top-5
        assert len(set(top3_files)) == 3
        assert top3_files == ["bufmgr.c", "xlog.c", "wal.c"]
        assert top5_files.count("bufmgr.c") <= 2
    finally:
        ws.close()


def test_deterministic_grammar_budget_closure_and_abstention():
    class _ByteTok:
        bos_token_id = 1
        pad_token_id = 0
        eos_token_id = 2
        vocab_size = 256

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [min(255, b + 16) for b in text.encode("utf-8", errors="replace")]

    tok = _ByteTok()
    vidx = VocabPrefixIndex.from_tokenizer(tok)
    cand_bids = [101, 202, 303, 404, 505]
    cand_paths = ["very/long/subproject/module_alpha.py", "very/long/subproject/module_beta.py"]

    # Adversarial logits that ALWAYS prefer ',' and '"' (trying to keep extending until truncation!)
    comma_tid = tok.encode(",")[0]
    quote_tid = tok.encode('"')[0]

    def _adversarial_logits(_committed: list[int], draft: list[int]) -> np.ndarray:
        n_rows = len(draft) + 1
        lg = np.zeros((n_rows, vidx.vocab_size), dtype=np.float32)
        lg[:, comma_tid] = 10.0
        lg[:, quote_tid] = 9.0
        return lg

    for budget in (16, 20, 28, 40, 64):
        g_ser = SelectorJSONGrammar(vidx, cand_bids, cand_paths, max_selected=5, max_deps=4, allow_empty_bids=False)
        r_ser = speculative_decode_grammar(g_ser, _adversarial_logits, max_new_tokens=budget, max_draft_k=0)

        g_sp = SelectorJSONGrammar(vidx, cand_bids, cand_paths, max_selected=5, max_deps=4, allow_empty_bids=False)
        r_sp = speculative_decode_grammar(g_sp, _adversarial_logits, max_new_tokens=budget, max_draft_k=8)

        # 1) 100% bit-exact between serial C=1 and speculative C=8 even under budget closure
        assert r_sp.token_ids == r_ser.token_ids
        # 2) Mathematically guaranteed valid JSON with zero truncations!
        parsed = json.loads('{"bids":[' + r_sp.text)
        assert isinstance(parsed["bids"], list) and len(parsed["bids"]) >= 1
        assert all(b in cand_bids for b in parsed["bids"])

    # Abstention test (`allow_empty_bids=True` emits valid `{"bids":[],"deps":[]}`)
    rbrack_tid = tok.encode("]")[0]

    def _abstain_logits(_committed: list[int], draft: list[int]) -> np.ndarray:
        lg = np.zeros((len(draft) + 1, vidx.vocab_size), dtype=np.float32)
        lg[:, rbrack_tid] = 12.0
        return lg

    g_abs = SelectorJSONGrammar(vidx, cand_bids, cand_paths, max_selected=5, max_deps=4, allow_empty_bids=True)
    r_abs = speculative_decode_grammar(g_abs, _abstain_logits, max_new_tokens=32, max_draft_k=8)
    parsed_abs = json.loads('{"bids":[' + r_abs.text)
    assert parsed_abs == {"bids": [], "deps": []}


def test_grounded_emit_files_first_grammar_speculative_and_budget_closure():
    class _ByteTok:
        bos_token_id = 1
        pad_token_id = 0
        eos_token_id = 2
        vocab_size = 256

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [min(255, b + 16) for b in text.encode("utf-8", errors="replace")]

    tok = _ByteTok()
    vidx = VocabPrefixIndex.from_tokenizer(tok)
    cand_bids = [0, 1, 2, 3]
    cand_paths = ["include/linux/sockios.h", "include/linux/vhost.h", "requests/sessions.py"]

    comma_tid = tok.encode(",")[0]
    quote_tid = tok.encode('"')[0]

    def _adv_logits(_committed: list[int], draft: list[int]) -> np.ndarray:
        lg = np.zeros((len(draft) + 1, vidx.vocab_size), dtype=np.float32)
        lg[:, comma_tid] = 10.0
        lg[:, quote_tid] = 9.0
        return lg

    for budget in (48, 64, 96):
        g_ser = SelectorJSONGrammar(
            vidx, cand_bids, cand_paths, max_selected=3, max_deps=2, allow_empty_bids=False, emit_files_first=True,
        )
        r_ser = speculative_decode_grammar(g_ser, _adv_logits, max_new_tokens=budget, max_draft_k=0)

        g_sp = SelectorJSONGrammar(
            vidx, cand_bids, cand_paths, max_selected=3, max_deps=2, allow_empty_bids=False, emit_files_first=True,
        )
        r_sp = speculative_decode_grammar(g_sp, _adv_logits, max_new_tokens=budget, max_draft_k=8)

        assert r_sp.token_ids == r_ser.token_ids
        parsed = json.loads('{"files":[' + r_sp.text)
        assert isinstance(parsed["files"], list) and len(parsed["files"]) >= 1
        assert all(p in cand_paths for p in parsed["files"])
        assert isinstance(parsed["bids"], list) and len(parsed["bids"]) >= 1
        assert all(b in cand_bids for b in parsed["bids"])

    rbrack_tid = tok.encode("]")[0]

    def _abstain_logits(_committed: list[int], draft: list[int]) -> np.ndarray:
        lg = np.zeros((len(draft) + 1, vidx.vocab_size), dtype=np.float32)
        lg[:, rbrack_tid] = 12.0
        return lg

    g_abs = SelectorJSONGrammar(
        vidx, cand_bids, cand_paths, max_selected=3, max_deps=2, allow_empty_bids=True, emit_files_first=True,
    )
    r_abs = speculative_decode_grammar(g_abs, _abstain_logits, max_new_tokens=48, max_draft_k=8)
    parsed_abs = json.loads('{"files":[' + r_abs.text)
    assert parsed_abs == {"files": [], "bids": [], "deps": []}


def test_nl_merge_graph_expansion_preserves_top5_diversity_cap(tmp_path: Path):
    """Regression: `_merge_graph_expansion(..., tk=5, is_nl_query=True)` must never evict
    a distinct slot-#5 NL hit to inject a graph neighbor or same-file duplicate."""
    (tmp_path / "mod_0.py").write_text("from mod_5 import fn_5\ndef fn_0():\n    return fn_5()\n", encoding="utf-8")
    for idx in range(1, 6):
        (tmp_path / f"mod_{idx}.py").write_text(f"def fn_{idx}():\n    return {idx}\n", encoding="utf-8")
    ws = KVHawkWorkspace(mode="lexical")
    try:
        ws.index_repo(tmp_path)
        bids = list(ws.blocks.keys())[:6]
        assert len(bids) >= 6
        seed_scored = [(1.0 - 0.05 * i, b) for i, b in enumerate(bids)]
        out5, _ = ws._merge_graph_expansion(
            seed_scored, tk=5, allowed_bids=None, expand_graph=True, is_nl_query=True,
        )
        assert [b for _, b in out5] == bids[:5]
    finally:
        ws.close()
