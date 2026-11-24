"""Phase-1 CPU production storage, multi-mount TLB, IVF-INT8 ANN, and binary CSR symbol graph tests."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from kvhawk.ann_index import IVF_BINARY_MAGIC, IvfInt8Index
from kvhawk.mmap_store import (
    CacheFileLock,
    LazyBlockRegistry,
    open_mmap_snapshot,
    safe_replace,
    save_mmap_snapshot,
)
from kvhawk.onnx_embedder import OnnxInt8Embedder
from kvhawk.symbol_graph import SG_BINARY_MAGIC, SymbolGraphIndex
from kvhawk.tlb import MultiMmapTLB, NumpyTokenTLB


@dataclass
class _DummyBlock:
    block_id: int
    rel_path: str
    line_start: int
    line_end: int
    text: str
    token_ids: list[int]
    tok_set: set[int]
    source: str = "base"
    namespace: str = "default"
    file_sha256: str = ""
    symbol_name: str = ""
    enclosing_scope: str = ""
    ast_kind: str = ""
    edge_ids: tuple[int, ...] = ()
    flags: int = 0


def test_cache_file_lock_mutual_exclusion_and_safe_replace(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    with CacheFileLock(cache_dir, exclusive=True, timeout_s=2.0) as lk:
        lock_file = cache_dir / ".kvhawk.lock"
        assert lock_file.is_file()
        meta = json.loads(lock_file.read_text(encoding="utf-8"))
        assert meta["pid"] == os.getpid()
        assert meta["exclusive"] is True

        # Competing exclusive lock on another open file description must time out while held
        err_holder: list[BaseException] = []

        def _try_compete():
            try:
                with CacheFileLock(cache_dir, exclusive=True, timeout_s=0.12):
                    pass
            except BaseException as exc:
                err_holder.append(exc)

        th = threading.Thread(target=_try_compete)
        th.start()
        th.join(timeout=2.0)
        assert len(err_holder) == 1 and isinstance(err_holder[0], TimeoutError)
        assert lk._fd is not None

    # After release, another exclusive lock succeeds immediately
    with CacheFileLock(cache_dir, exclusive=True, timeout_s=1.0):
        pass

    # Shared locks coexist and block exclusive lock until released
    with CacheFileLock(cache_dir, exclusive=False, timeout_s=1.0):
        with CacheFileLock(cache_dir, exclusive=False, timeout_s=1.0):
            with pytest.raises(TimeoutError):
                with CacheFileLock(cache_dir, exclusive=True, timeout_s=0.1):
                    pass

    # safe_replace atomically swaps src -> dst
    src = tmp_path / "stage.tmp"
    dst = tmp_path / "nested" / "target.bin"
    src.write_bytes(b"new_payload_v2")
    safe_replace(src, dst)
    assert not src.exists()
    assert dst.read_bytes() == b"new_payload_v2"


def test_lazy_block_registry_zero_hydration_multi_mount(tmp_path: Path):
    def _build_snapshot_dir(out_dir: Path, n_blocks: int, prefix: str):
        blocks = [
            _DummyBlock(
                block_id=i,
                rel_path=f"{prefix}/f_{i}.py",
                line_start=1,
                line_end=5,
                text=f"def {prefix}_fn_{i}(): return {i}\n",
                token_ids=[10 + i, 20 + i],
                tok_set={10 + i, 20 + i},
                symbol_name=f"{prefix}_fn_{i}",
                enclosing_scope=f"mod_{prefix}",
                ast_kind="function_definition",
                edge_ids=((i + 1) % n_blocks,) if n_blocks > 1 else (),
            )
            for i in range(n_blocks)
        ]
        tlb = NumpyTokenTLB(
            np.array([[10 + i, 20 + i, 0, 0] for i in range(n_blocks)], dtype=np.uint32),
            vocab_size=256,
            top_rare_per_block=8,
        )
        man_meta = {
            "mode": "lexical",
            "model_id": "none",
            "vector_dim": 0,
            "quant_dtype": "none",
            "max_tokens": 0,
            "block_size": 4,
            "n_records": n_blocks,
        }
        save_mmap_snapshot(out_dir, blocks, None, None, tlb, {}, man_meta)
        return json.loads((out_dir / "cache_manifest.json").read_text(encoding="utf-8"))

    base_dir = tmp_path / "base_snap"
    mnt_dir = tmp_path / "mnt_snap"
    base_man = _build_snapshot_dir(base_dir, 3, "base")
    mnt_man = _build_snapshot_dir(mnt_dir, 4, "mnt")

    base_snap = open_mmap_snapshot(base_dir, base_man, _DummyBlock)
    mnt_snap = open_mmap_snapshot(mnt_dir, mnt_man, _DummyBlock)

    reg = LazyBlockRegistry()
    try:
        reg.attach_mmap(base_snap)
        assert len(base_snap._hydrated) == 0

        rng = reg.attach_mount_mmap("pkg_mnt", mnt_snap, start_bid=100, namespace="mounted_ns", source="kvimage:pkg")
        assert rng == (100, 104)
        # Critical zero-hydration invariant: attaching must NOT hydrate any BlockMeta
        assert len(mnt_snap._hydrated) == 0
        assert len(base_snap._hydrated) == 0

        assert len(reg) == 7
        assert 0 in reg and 2 in reg
        assert 100 in reg and 103 in reg
        assert 99 not in reg and 104 not in reg
        assert list(iter(reg)) == [0, 1, 2, 100, 101, 102, 103]

        # Accessing a single mounted block hydrates only that single block and remaps fields
        bm = reg[101]
        assert len(mnt_snap._hydrated) == 1
        assert bm.block_id == 101
        assert bm.namespace == "mounted_ns"
        assert bm.source == "kvimage:pkg"
        assert bm.edge_ids == (102,)
        assert bm.symbol_name == "mnt_fn_1"

        # Original snapshot block cache remains unmutated in local coordinate space
        raw_local = mnt_snap.get_block(1)
        assert raw_local.block_id == 1
        assert raw_local.edge_ids == (2,)

        # Detach closes mount snapshot and clears its range
        detached_rng = reg.detach_mount_mmap("pkg_mnt")
        assert detached_rng == (100, 104)
        assert mnt_snap._fhs == []
        assert 101 not in reg
        assert len(reg) == 3
        with pytest.raises(KeyError):
            _ = reg[101]
    finally:
        reg.clear()


def test_multi_mmap_tlb_attach_score_detach(tmp_path: Path):
    # Note: NumpyTokenTLB drops tokens with df > max(4, 0.25*N); use >= 6 blocks per mount
    # so unique tokens (df=1) are cleanly retained.
    arr_a = np.zeros((6, 4), dtype=np.uint32)
    arr_a[0] = [11, 12, 13, 14]
    arr_a[1] = [15, 16, 17, 18]
    arr_b = np.zeros((6, 4), dtype=np.uint32)
    arr_b[0] = [21, 22, 23, 24]
    arr_b[2] = [11, 25, 26, 27]

    dir_a = tmp_path / "tlb_a"
    dir_b = tmp_path / "tlb_b"
    NumpyTokenTLB(arr_a, vocab_size=64, top_rare_per_block=8).save_mmap(dir_a)
    NumpyTokenTLB(arr_b, vocab_size=64, top_rare_per_block=8).save_mmap(dir_b)

    tlb_a = NumpyTokenTLB.load_mmap(dir_a, n_blocks=6, block_size=4, vocab_size=64, top_rare_per_block=8)
    tlb_b = NumpyTokenTLB.load_mmap(dir_b, n_blocks=6, block_size=4, vocab_size=64, top_rare_per_block=8)

    # Direct score_query_bids check
    direct_b = tlb_b.score_query_bids([11, 25], bid_offset=1000, top_k=5)
    assert direct_b[0][0] == 1002
    assert direct_b[0][1] > 0.0

    multi = MultiMmapTLB()
    try:
        multi.attach("repo_a", tlb_a, bid_offset=0, namespace="ns_a")
        multi.attach("repo_b", tlb_b, bid_offset=1000, namespace="ns_b")
        assert len(multi) == 2

        hits_all = multi.score([11], top_k=10)
        hit_bids = {bid for bid, _sc in hits_all}
        assert hit_bids == {0, 1002}

        hits_ns_b = multi.score([11], namespaces=["ns_b"], top_k=10)
        assert [b for b, _ in hits_ns_b] == [1002]

        hits_tomb = multi.score([11], tombstones={1002}, top_k=10)
        assert [b for b, _ in hits_tomb] == [0]

        hits_allow = multi.score([11], allowed_bids={1002}, top_k=10)
        assert [b for b, _ in hits_allow] == [1002]

        assert multi.detach("repo_a") is True
        assert multi.detach("repo_a") is False
        assert [b for b, _ in multi.score([11], top_k=10)] == [1002]
    finally:
        multi.close()


def test_ivf_int8_index_exact_fallback_recall10_and_mmap_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(12345)
    dim = 128

    # 1) Exact INT8 cosine fallback when N < ivf_threshold
    n_small = 200
    x_small = rng.standard_normal((n_small, dim)).astype(np.float32)
    x_small /= np.linalg.norm(x_small, axis=1, keepdims=True)
    i8_s, sc_s = OnnxInt8Embedder.quantize_int8(x_small)
    bids_s = np.arange(1000, 1000 + n_small, dtype=np.int64)

    idx_small = IvfInt8Index(dim=dim, ivf_threshold=4096, nprobe=8)
    idx_small.build(i8_s, sc_s, bids_s)
    assert idx_small._use_ivf is False

    q_s = rng.standard_normal(dim).astype(np.float32)
    q_s /= np.linalg.norm(q_s)
    exact_scores = (i8_s.astype(np.float32) @ q_s) * sc_s.astype(np.float32)
    exact_top10 = [int(bids_s[i]) for i in np.argsort(-exact_scores)[:10]]
    got_top10 = [bid for bid, _sc in idx_small.search(q_s, top_k=10)]
    assert got_top10 == exact_top10

    # 2) IVF k-means++ routing on 5,000 INT8 vectors: Recall@10 >= 0.90 + mmap save/load
    n_big = 5000
    n_clusters = 64
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    labels = rng.integers(0, n_clusters, size=n_big)
    x_big = centers[labels] + (0.40 / np.sqrt(dim)) * rng.standard_normal((n_big, dim)).astype(np.float32)
    x_big /= np.linalg.norm(x_big, axis=1, keepdims=True)

    i8_big, sc_big = OnnxInt8Embedder.quantize_int8(x_big)
    bids_big = np.arange(10000, 10000 + n_big, dtype=np.int64)

    idx = IvfInt8Index(dim=dim, ivf_threshold=4096, nprobe=8)
    idx.build(i8_big, sc_big, bids_big)
    assert idx._use_ivf is True
    assert len(idx) == n_big

    n_queries = 40
    q_picks = rng.choice(n_big, size=n_queries, replace=False)
    queries = x_big[q_picks] + (0.20 / np.sqrt(dim)) * rng.standard_normal((n_queries, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    def _compute_recall_at_10(ann: IvfInt8Index) -> float:
        recalls: list[float] = []
        for qi in range(n_queries):
            qv = queries[qi]
            gt_scores = (i8_big.astype(np.float32) @ qv) * sc_big.astype(np.float32)
            gt_top10 = {int(bids_big[i]) for i in np.argpartition(-gt_scores, 9)[:10]}
            pred_top10 = {bid for bid, _sc in ann.search(qv, top_k=10)}
            recalls.append(len(gt_top10 & pred_top10) / 10.0)
        return float(np.mean(recalls))

    recall_mem = _compute_recall_at_10(idx)
    assert recall_mem >= 0.90, f"In-memory IVF Recall@10 too low: {recall_mem:.3f}"

    ann_dir = tmp_path / "ann_cache"
    idx.save_mmap(ann_dir)
    assert (ann_dir / "ann_centroids.bin").read_bytes()[:8] == IVF_BINARY_MAGIC
    assert (ann_dir / "ann_offsets.bin").is_file()
    assert (ann_dir / "ann_ids.bin").is_file()

    idx_loaded = IvfInt8Index.load_mmap(ann_dir)
    try:
        assert idx_loaded._use_ivf is True
        assert len(idx_loaded) == n_big
        recall_mmap = _compute_recall_at_10(idx_loaded)
        assert recall_mmap >= 0.90, f"Mmap IVF Recall@10 too low: {recall_mmap:.3f}"

        # Incremental add & remove_bids & tombstone/allowlist checks
        new_vec = queries[0:1].copy()
        new_i8, new_sc = OnnxInt8Embedder.quantize_int8(new_vec)
        idx_loaded.add(new_i8, new_sc, [999999])
        assert len(idx_loaded) == n_big + 1
        top_after_add = idx_loaded.search(queries[0], top_k=5)
        assert any(bid == 999999 for bid, _ in top_after_add)

        assert idx_loaded.remove_bids([999999, int(bids_big[0])]) == 2
        assert len(idx_loaded) == n_big - 1
        top_after_rm = idx_loaded.search(queries[0], top_k=10)
        assert all(bid not in {999999, int(bids_big[0])} for bid, _ in top_after_rm)
    finally:
        idx_loaded.close()
        idx.close()


def test_symbol_graph_binary_csr_roundtrip_and_mounted_graph(tmp_path: Path, monkeypatch):
    # Build base SymbolGraphIndex
    b0 = _DummyBlock(
        block_id=0,
        rel_path="core/leaf.py",
        line_start=1,
        line_end=3,
        text="def leaf_fn(): return 1\n",
        token_ids=[1, 2],
        tok_set={1, 2},
        namespace="core",
        symbol_name="leaf_fn",
        enclosing_scope="",
        ast_kind="function_definition",
    )
    b1 = _DummyBlock(
        block_id=1,
        rel_path="core/caller.py",
        line_start=1,
        line_end=4,
        text="from core.leaf import leaf_fn\ndef caller_fn(): return leaf_fn()\n",
        token_ids=[3, 4],
        tok_set={3, 4},
        namespace="core",
        symbol_name="caller_fn",
        enclosing_scope="",
        ast_kind="function_definition",
    )
    extra_base = {
        0: (("leaf_fn",), (), ()),
        1: (("caller_fn",), ("core.leaf",), ("leaf_fn",)),
    }

    sg = SymbolGraphIndex()
    sg.build_base([b0, b1], extra_base)
    assert sg.n_edges >= 1
    assert sg.get_out_edges(1) == (0,)

    sg_dir = tmp_path / "sg_bin"
    sg.save(sg_dir)
    bin_file = sg_dir / "symbol_graph.bin"
    assert bin_file.is_file()
    assert bin_file.read_bytes()[:8] == SG_BINARY_MAGIC

    # Load binary CSR with json.loads strictly forbidden -> proves zero JSON parsing!
    def _forbid_json(*_args, **_kwargs):
        raise AssertionError("json.loads must not be called on binary symbol_graph load")

    monkeypatch.setattr(json, "loads", _forbid_json)
    sg_loaded = SymbolGraphIndex()
    assert sg_loaded.load(sg_dir) is True
    monkeypatch.undo()

    assert sg_loaded.symbol_count == sg.symbol_count
    assert sg_loaded.n_edges == sg.n_edges
    assert sg_loaded.get_bid_meta(0) == ("core/leaf.py", "core", "leaf_fn", "", "function_definition")
    assert sg_loaded.get_out_edges(1) == (0,)
    assert sg_loaded.find_symbol("caller_fn", tombstones=set())[0][0] == 1
    disc_in, _ = sg_loaded.neighbors([0], tombstones=set(), direction="in", depth=1)
    assert disc_in == [1]

    # Verify JSON fallback compatibility when only symbol_graph.json exists
    json_dir = tmp_path / "sg_json_only"
    sg.save_json(json_dir)
    assert (json_dir / "symbol_graph.json").is_file()
    sg_from_json = SymbolGraphIndex()
    assert sg_from_json.load(json_dir) is True
    assert sg_from_json.find_symbol("leaf_fn", tombstones=set())[0][0] == 0

    # Build a separate image graph and attach/detach with bid_offset (zero BlockMeta iteration)
    m0 = _DummyBlock(
        block_id=0,
        rel_path="bill/tax.py",
        line_start=1,
        line_end=3,
        text="def tax_rate(): return 7\n",
        token_ids=[5, 6],
        tok_set={5, 6},
        namespace="default",
        symbol_name="tax_rate",
        ast_kind="function_definition",
    )
    m1 = _DummyBlock(
        block_id=1,
        rel_path="bill/invoice.py",
        line_start=1,
        line_end=4,
        text="from bill.tax import tax_rate\ndef total_bill(): return tax_rate()\n",
        token_ids=[7, 8],
        tok_set={7, 8},
        namespace="default",
        symbol_name="total_bill",
        ast_kind="function_definition",
    )
    sg_img = SymbolGraphIndex()
    sg_img.build_base([m0, m1], {0: (("tax_rate",), (), ()), 1: (("total_bill",), ("bill.tax",), ("tax_rate",))})
    img_dir = tmp_path / "img_mount"
    sg_img.save(img_dir)

    assert sg_loaded.attach_mounted_graph("billing_img", img_dir, bid_offset=5000, namespace="billing") is True
    hits = sg_loaded.find_symbol("total_bill", tombstones=set())
    assert hits and hits[0][0] == 5001
    assert sg_loaded.get_bid_meta(5001) == ("bill/invoice.py", "billing", "total_bill", "", "function_definition")
    assert sg_loaded.get_out_edges(5001) == (5000,)
    disc_m, ptrs_m = sg_loaded.expand_bids([5001], tombstones=set())
    assert disc_m == [5000]
    assert "bill/invoice.py -> bill/tax.py" in ptrs_m

    # Detach removes mounted graph cleanly while preserving base graph
    assert sg_loaded.detach_mounted_graph("billing_img") is True
    assert sg_loaded.detach_mounted_graph("billing_img") is False
    assert sg_loaded.find_symbol("total_bill", tombstones=set()) == []
    assert sg_loaded.get_bid_meta(5001) is None
    assert sg_loaded.find_symbol("caller_fn", tombstones=set())[0][0] == 1
    assert sg_loaded.get_out_edges(1) == (0,)


def test_zero_pytorch_imports_phase1_modules():
    for mod in ("torch", "transformers", "triton"):
        assert mod not in sys.modules, f"Forbidden module imported in test process: {mod}"

    script = """
import sys
from kvhawk.mmap_store import CacheFileLock, LazyBlockRegistry, safe_replace
from kvhawk.tlb import NumpyTokenTLB, MultiMmapTLB
from kvhawk.ann_index import IvfInt8Index
from kvhawk.symbol_graph import SymbolGraphIndex

for mod in ("torch", "transformers", "triton"):
    assert mod not in sys.modules, f"Forbidden module imported: {mod}"
print("PHASE1_ZERO_TORCH_OK")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True)
    assert "PHASE1_ZERO_TORCH_OK" in proc.stdout
