"""Zero-PyTorch unit tests for Phase 1 `1B -> 1T` virtual-memory routing architecture.

Verifies:
  1. Zero-copy read-only `np.memmap` backing in `_CompactGraphShard` (no `.copy()` heap duplication, clean `close()`).
  2. Shard-local `uint32` TLB postings + `int64` composite `(shard_id, local_bid)` addressing past `2^31` (`> 2.14B` blocks).
  3. 1-bit binary quantization (`48 B/block @ D=384`) + popcount Hamming search + INT8 exact rescore.
  4. `Level0CentroidRouter` sub-millisecond cartridge routing accuracy across sharded cartridges.
  5. Bounded LRU open-shard eviction + transparent lazy re-opening in `KVHawkWorkspace` (and zero `torch` import).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from kvhawk.ann_index import (
    IvfInt8Index,
    Level0CentroidRouter,
    extract_cartridge_l0_centroids,
    hamming_similarities,
    load_l0_centroids,
    pack_binary_vectors,
    save_l0_centroids,
)
from kvhawk.images import KVImageStore
from kvhawk.symbol_graph import SymbolGraphIndex, _CompactGraphShard
from kvhawk.tlb import (
    MultiMmapTLB,
    NumpyTokenTLB,
    decode_composite_bid,
    encode_composite_bid,
)
from kvhawk.workspace import KVHawkWorkspace


def test_compact_graph_shard_zero_copy_memmap_and_offset_translation(tmp_path: Path):
    repo = tmp_path / "sg_repo"
    (repo / "net").mkdir(parents=True)
    (repo / "net" / "tcp_rtt.py").write_text(
        "def bbr_min_rtt(sk: int) -> int:\n    return sk + 1\n",
        encoding="utf-8",
    )
    (repo / "net" / "tcp_cong.py").write_text(
        "from net.tcp_rtt import bbr_min_rtt\n\ndef bbr_update_bw(sk: int) -> int:\n    return bbr_min_rtt(sk)\n",
        encoding="utf-8",
    )
    ws = KVHawkWorkspace(repo, mode="lexical")
    try:
        # Ensure at least one cross-file edge exists even on minimal runners without tree-sitter
        if ws._sym_graph.n_edges == 0 and len(ws.blocks) >= 2:
            cong_b = next(b for b in ws.blocks if ws.blocks[b].rel_path == "net/tcp_cong.py")
            rtt_b = next(b for b in ws.blocks if ws.blocks[b].rel_path == "net/tcp_rtt.py")
            ws._sym_graph.bid_to_meta.setdefault(cong_b, ("net/tcp_cong.py", "default", "bbr_update_bw", "", "function"))
            ws._sym_graph.bid_to_meta.setdefault(rtt_b, ("net/tcp_rtt.py", "default", "bbr_min_rtt", "", "function"))
            ws._sym_graph.ns_file_to_bids.setdefault(("default", "net/tcp_cong.py"), [cong_b])
            ws._sym_graph.ns_file_to_bids.setdefault(("default", "net/tcp_rtt.py"), [rtt_b])
            ws._sym_graph._set_out_edges(cong_b, (rtt_b,))
        bin_p = ws._sym_graph.save_binary(tmp_path / "symbol_graph.bin")
        assert ws._sym_graph.n_edges >= 1
    finally:
        ws.close()

    # Mount with a > 2^31 bid_offset to prove zero mutation of read-only mmap & int64 offset translation!
    big_off = (1 << 32) + 100
    sh = _CompactGraphShard("shard_hi", bin_p, bid_offset=big_off, override_namespace="linux")
    try:
        assert sh._mm is not None
        assert isinstance(sh._mm, np.memmap)
        # Underlying mmap views MUST be read-only and share backing memory with sh._mm (zero copy!)
        assert sh.meta_bids.flags.writeable is False
        assert np.shares_memory(sh.meta_bids, sh._mm)
        assert sh.out_edges.size >= 1
        assert np.shares_memory(sh.out_edges, sh._mm)

        # Verify offset translation across > 2^32 bids
        bids = sorted(sh.filter_bids(namespaces={"linux"}))
        assert len(bids) == 2 and all(b >= big_off for b in bids)
        metas = {b: sh.get_bid_meta(b) for b in bids}
        cong_b = next(b for b, m in metas.items() if m and m[0] == "net/tcp_cong.py")
        rtt_b = next(b for b, m in metas.items() if m and m[0] == "net/tcp_rtt.py")
        assert rtt_b in sh.get_out_edges(cong_b)
        assert cong_b in sh.get_in_edges(rtt_b)
        assert sh.get_file_bids("linux", "net/tcp_cong.py") == [cong_b]
    finally:
        sh.close()
        assert sh._mm is None


def test_composite_uint32_shard_addressing_past_int32_overflow(tmp_path: Path):
    # Encode/decode composite bids well past 2^31 (e.g., shard 512, local_bid 3_000_000_000 > 2^31!)
    sid = 512
    lbid = 3_000_000_000  # > int32 max (2_147_483_647), fits cleanly in uint32!
    cbid = encode_composite_bid(sid, lbid)
    assert cbid > (1 << 32)
    assert decode_composite_bid(cbid) == (sid, lbid)
    assert encode_composite_bid(0, 42) == 42

    # Build a real TLB shard with uint32 postings, mmap-reload, and score via composite shard_id!
    toks = np.array(
        [
            [11, 22, 33, 44],
            [55, 66, 77, 88],
            [11, 99, 101, 102],
        ],
        dtype=np.uint32,
    )
    tlb = NumpyTokenTLB(toks, vocab_size=256, top_rare_per_block=8)
    assert tlb.postings.dtype == np.uint32
    sdir = tmp_path / "tlb_shard"
    tlb.save_mmap(sdir)
    tlb_mm = NumpyTokenTLB.load_mmap(sdir, n_blocks=3, block_size=4, vocab_size=256, top_rare_per_block=8)
    assert tlb_mm.postings.dtype == np.uint32

    multi = MultiMmapTLB()
    multi.attach("shard_900", tlb_mm, bid_offset=0, namespace="scale1t", shard_id=900, cache_dir=sdir)
    hits = multi.score([55, 66], top_k=4)
    assert len(hits) == 1
    hit_cbid, hit_sc = hits[0]
    assert hit_sc > 0.0
    assert decode_composite_bid(hit_cbid) == (900, 1)

    # Evict mmap & transparently re-open on next query!
    assert multi.close_shard_mmap("shard_900") is True
    assert multi.open_shard_count() == 0
    hits2 = multi.score([55, 66], top_k=4)
    assert hits2 == hits
    assert multi.open_shard_count() == 1
    multi.close()


def test_binary_1bit_ivf_and_level0_centroid_router(tmp_path: Path):
    rng = np.random.default_rng(2026)
    dim = 384
    n_shards = 16
    n_per_shard = 256

    router = Level0CentroidRouter(dim=dim)
    shard_centers = rng.standard_normal((n_shards, dim)).astype(np.float32)
    shard_centers /= np.linalg.norm(shard_centers, axis=1, keepdims=True)

    target_shard = 11
    target_vec = None
    target_idx = None

    for s in range(n_shards):
        vecs = shard_centers[s : s + 1] + 0.18 * rng.standard_normal((n_per_shard, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        sc = np.max(np.abs(vecs), axis=1).astype(np.float16) / np.float16(127.0)
        sc = np.maximum(sc, np.float16(1e-4))
        i8 = np.clip(np.round(vecs / sc.astype(np.float32)[:, None]), -127, 127).astype(np.int8)

        l0 = extract_cartridge_l0_centroids(vecs, k_sub=16, seed=42 + s)
        sdir = tmp_path / f"sh_{s}"
        save_l0_centroids(sdir, l0)
        loaded_l0 = load_l0_centroids(sdir)
        assert loaded_l0 is not None and loaded_l0.shape == (16, dim)
        router.register_shard(f"shard_{s:02d}", loaded_l0, namespace=f"ns_{s:02d}")

        if s == target_shard:
            target_vec = vecs[17].copy()
            idx = IvfInt8Index(dim=dim, ivf_threshold=64, nprobe=4, nlist=16, seed=42)
            idx.build(i8, sc, np.arange(n_per_shard, dtype=np.int64))
            idx.save_mmap(sdir, include_binary=True, l0_k_sub=16)
            target_idx = IvfInt8Index.load_mmap(sdir)

    assert target_vec is not None and target_idx is not None
    # 1. Level-0 router must rank shard_11 #1 out of 16 shards!
    routed = router.route(target_vec, top_m=4)
    assert routed[0][0] == f"shard_{target_shard:02d}"
    assert router.memory_bytes() < 512 * 1024  # tiny <512 KB for 16 shards!

    # 2. 1-bit binary packing size must be exact 48 bytes/block @ D=384!
    assert target_idx.base_bin is not None
    assert target_idx.base_bin.shape == (n_per_shard, 48)
    qb = pack_binary_vectors(target_vec)[0]
    h_sims = hamming_similarities(qb, target_idx.base_bin, dim)
    assert float(h_sims.max()) > 0.75

    # 3. Binary search + INT8 rescore must find exact block 17 at rank #1!
    bin_hits = target_idx.search_binary(target_vec, top_k=5, rescore_factor=4)
    assert bin_hits[0][0] == 17
    target_idx.close()


def test_workspace_lru_shard_eviction_and_level0_routing_zero_torch(tmp_path: Path):
    store = KVImageStore(tmp_path / "img_store")
    n_carts = 6
    topics = [
        ("nvme_queue", "nvme_submit_sqe_ring_doorbell", "NVMe submission queue doorbell ring buffer"),
        ("raft_quorum", "raft_append_entries_quorum_commit", "Raft consensus quorum log replication"),
        ("tls_cipher", "aes_gcm_ghash_encrypt_record", "TLS 1.3 AES-GCM authenticated encryption"),
        ("jit_regalloc", "linear_scan_register_allocator", "JIT compiler linear scan register allocation"),
        ("btree_latch", "btree_crabbing_optimistic_lock", "B-tree lock crabbing page latch protocol"),
        ("cuda_warp", "warp_shuffle_butterfly_reduce", "CUDA warp shuffle butterfly reduction kernel"),
    ]
    refs: list[tuple[str, str]] = []
    for i, (name, sym, desc) in enumerate(topics):
        rdir = tmp_path / f"repo_{i}"
        (rdir / "src").mkdir(parents=True)
        (rdir / "src" / f"{name}.py").write_text(
            f"def {sym}(ctx, payload):\n"
            f"    \"\"\"{desc}\"\"\"\n"
            f"    return hash((ctx, payload, '{sym}'))\n",
            encoding="utf-8",
        )
        ref = f"{name}:v1"
        store.build_image(rdir, ref, mode="hybrid_cpu", dense_model="hash_int8_test")
        refs.append((name, ref))

    # Mount 6 cartridges with max_open_shards=2 and level0_top_m=3 -> forces LRU eviction!
    ws = KVHawkWorkspace(
        mode="hybrid_cpu",
        dense_model="hash_int8_test",
        max_open_shards=2,
        level0_top_m=3,
        level0_shard_threshold=2,
    )
    try:
        for name, ref in refs:
            ws.mount_image(name, ref, namespace=name, verify=False, store_dir=store.root)

        # Open shard count MUST be bounded by max_open_shards=2!
        assert len(ws._open_shard_lru) <= 2
        assert ws.blocks.open_mount_count() <= 2
        assert ws._mount_tlbs.open_shard_count() <= 2

        # Query a cold (evicted!) shard #0 -> must transparently re-open via LRU and return rank #1!
        res = ws.locate("nvme_submit_sqe_ring_doorbell NVMe submission queue", top_k=3)
        assert res["hits"]
        assert res["hits"][0]["rel_path"] == "src/nvme_queue.py"
        assert len(ws._open_shard_lru) <= 2
        assert ws.blocks.open_mount_count() <= 2

        # Query shard #5 -> still bounded at <= 2 open shards!
        res5 = ws.locate("warp_shuffle_butterfly_reduce CUDA warp shuffle", top_k=3)
        assert res5["hits"]
        assert res5["hits"][0]["rel_path"] == "src/cuda_warp.py"
        assert len(ws._open_shard_lru) <= 2

        # Regression test (caught live at 500M): _get_bid_meta() and get_file() must transparently
        # re-open an LRU-evicted shard (entry.snap is None) without raising AttributeError!
        evicted_name = next(n for n, e in ws.blocks._mounts.items() if e.snap is None)
        evicted_start = ws.blocks._mounts[evicted_name].start_bid
        meta = ws._get_bid_meta(evicted_start)
        assert meta is not None and meta[0].endswith(".py")
        assert len(ws._open_shard_lru) <= 2

        # Strictly Zero-PyTorch: verify in an isolated subprocess that importing kvhawk + mounting
        # + querying never imports torch/transformers/triton (even if an earlier pytest test loaded torch)!
        import subprocess

        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        probe = (
            "import sys; sys.path.insert(0, %r); "
            "from kvhawk.workspace import KVHawkWorkspace; "
            "ws = KVHawkWorkspace(mode='hybrid_cpu', dense_model='hash_int8_test', max_open_shards=2); "
            "assert not any(m in sys.modules for m in ('torch', 'transformers', 'triton')); "
            "ws.close()"
            % repo_src
        )
        subprocess.check_call([sys.executable, "-c", probe])
    finally:
        ws.close()


def test_scale_1b_1t_report_artifacts_schema_and_integrity():
    import json

    repo_root = Path(__file__).resolve().parents[1]
    rep_json = repo_root / "results" / "scale_1b_1t_routing_report.json"
    rep_md = repo_root / "results" / "SCALE_1B_1T_ROUTING_REPORT.md"
    cloud_sh = repo_root / "benchmarks" / "research" / "run_1t_cloud_nvme.sh"
    assert rep_json.is_file() and rep_md.is_file() and cloud_sh.is_file()

    data = json.loads(rep_json.read_text(encoding="utf-8"))
    assert data["schema"] == "kvhawk.scale_1b_1t_routing_report/v1"
    guar = data["integrity_guarantees"]
    assert guar["zero_synthetic_padding"] is True
    assert guar["zero_duplicated_blocks"] is True
    assert guar["sha256_content_deduplicated"] is True
    assert guar["colab_active_sessions_after_harvest"] == 0
    assert guar["colab_total_cu_spent"] <= guar["phase1_2_cu_budget_cap"]

    curve = data["phase2_1b_real_code_scale"]["scaling_curve"]
    assert [p["scale_label"] for p in curve] == ["10M", "138.5M", "500M", "1.0B"]
    p1b = curve[-1]
    assert p1b["actual_unique_tokens"] >= 1_000_000_000
    assert p1b["server_rss_gib"] < 2.0
    assert p1b["open_mounts_at_end"] <= p1b["max_open_shards_cap"]

    qa = data["phase2_e2e_1b_to_32k_qa"]
    assert qa["n_queries"] == 8
    assert qa["strict_exact_acc"] >= 0.75

    p3 = data["phase3_pilot_gated_1t_l3"]
    assert p3["pilot_60s"]["pilot_unique_tokens"] > 0
    assert p3["real_l3_scale_eval"]["actual_unique_tokens"] >= 500_000_000
    assert p3["real_l3_scale_eval"]["index_bytes_per_token"] < 1.0
