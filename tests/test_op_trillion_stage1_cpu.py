"""Zero-PyTorch CPU unit tests for Operation Trillion Stage 1 engine upgrades.

Verifies:
  1. Voronoi centroid partitioning (`fit_voronoi_centroids` + `assign_voronoi_shards`) restores >95% L0 recall.
  2. Scale-free 4-bit quantized storage (`ann_q4.bin`, exact 192 B/blk @ D=384) rescues zero-stem rescore vs 1-bit noise.
  3. Global Level-0 exact-symbol shard bitset (`ann_l0_tokbits.bin`, 32 KB/shard) pins exact & multi-hop shards
     even when centroid similarity ranks the true shard outside top-M, without thrashing LRU.
  4. C++17 `native_ingest` matches pure-Python fallback bit-for-bit on tokenization, symbol bitset, and TLB packing.
  5. Sparse TLB fast path matches dense TLB scoring bit-for-bit.
  6. Strictly Zero-PyTorch default (no torch/transformers/triton imported).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from kvhawk import native_ingest as NI
from kvhawk.ann_index import (
    L0_TOKBITS_BUCKETS,
    IvfInt8Index,
    Level0CentroidRouter,
    assign_voronoi_shards,
    build_l0_tokbits_from_texts,
    extract_cartridge_l0_centroids,
    fit_voronoi_centroids,
    load_l0_tokbits,
    pack_q4_vectors,
    q4_cosine_similarities,
    save_l0_tokbits,
)
from kvhawk.images import KVImageStore
from kvhawk.tlb import NumpyTokenTLB
from kvhawk.workspace import KVHawkWorkspace


def test_voronoi_partitioning_and_q4_rescore(tmp_path: Path):
    rng = np.random.default_rng(1234)
    dim = 384
    k_vor = 8
    n_tot = 2048

    # Create realistic 384D clustered distribution (intra-cluster cosine ~0.65-0.85 like BGE-small)
    modes = rng.standard_normal((k_vor, dim)).astype(np.float32)
    modes /= np.linalg.norm(modes, axis=1, keepdims=True)
    labels = rng.integers(0, k_vor, size=n_tot)
    noise = rng.standard_normal((n_tot, dim)).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    vecs = modes[labels] + 0.55 * noise
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    # 1) Fit Voronoi centroids & assign chunks
    v_cents = fit_voronoi_centroids(vecs, k_voronoi=k_vor, seed=42, max_iters=12)
    assert v_cents.shape == (k_vor, dim)
    shard_ids = assign_voronoi_shards(vecs, v_cents)
    assert shard_ids.shape == (n_tot,)

    router = Level0CentroidRouter(dim=dim)
    for sid in range(k_vor):
        sub = vecs[shard_ids == sid]
        assert sub.shape[0] > 0
        l0_sub = extract_cartridge_l0_centroids(sub, k_sub=7, seed=42 + sid)
        l0_c = np.vstack([v_cents[sid : sid + 1], l0_sub])
        router.register_shard(f"v_sh_{sid:02d}", l0_c, namespace=f"v_{sid:02d}")

    # Query 64 realistic noisy probes (cosine ~0.85 to target doc) -> Voronoi L0 Recall@2 must be >= 95%!
    hits_at_2 = 0
    for qi in range(64):
        idx_i = qi * 25
        q_noise = rng.standard_normal((dim,)).astype(np.float32)
        q_noise /= np.linalg.norm(q_noise)
        qv = vecs[idx_i] + 0.50 * q_noise
        qv /= np.linalg.norm(qv)
        routed = [s for s, _ in router.route(qv, top_m=2)]
        if f"v_sh_{int(shard_ids[idx_i]):02d}" in routed:
            hits_at_2 += 1
    assert hits_at_2 / 64.0 >= 0.95, f"Voronoi L0 R@2 too low: {hits_at_2}/64"

    # 2) Verify 4-bit Q4 packing exact size (192 B/blk @ D=384) and cosine fidelity!
    q4 = pack_q4_vectors(vecs)
    assert q4.shape == (n_tot, 192) and q4.dtype == np.uint8
    q_test = vecs[17]
    true_cos = vecs @ q_test
    q4_cos = q4_cosine_similarities(q_test, q4, dim)
    assert int(np.argmax(q4_cos)) == 17
    mae = float(np.mean(np.abs(true_cos - q4_cos)))
    assert mae < 0.015, f"Q4 cosine MAE too high: {mae}"

    # 3) Verify IvfInt8Index persists & reloads `ann_q4.bin` and rescores via Q4!
    sc = np.maximum(np.max(np.abs(vecs), axis=1).astype(np.float32) / 127.0, 1e-5).astype(np.float16)
    i8 = np.clip(np.rint(vecs / sc.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    idx = IvfInt8Index(dim=dim, ivf_threshold=128, nprobe=4, nlist=16, seed=42)
    idx.build(i8, sc, np.arange(n_tot, dtype=np.int64))
    idx.save_mmap(tmp_path / "ivf_q4", include_binary=True, include_q4=True, l0_k_sub=8)
    assert (tmp_path / "ivf_q4" / "ann_q4.bin").stat().st_size == n_tot * 192

    mm = IvfInt8Index.load_mmap(tmp_path / "ivf_q4")
    try:
        assert mm.base_q4 is not None and mm.base_q4.shape == (n_tot, 192)
        res_q4 = mm.search_binary(q_test, top_k=5, rescore_factor=8, rescore_mode="q4")
        assert res_q4[0][0] == 17
        # Verify selective allowed_bids does NOT starve under IVF search_binary (even for adversarial opposite query!)
        res_allow = mm.search_binary(-q_test, top_k=1, allowed_bids={17}, rescore_mode="q4")
        assert len(res_allow) == 1 and res_allow[0][0] == 17
        # Verify incremental overlay vectors are visible to search_binary
        ov_v = q_test.reshape(1, dim).copy()
        ov_sc = np.maximum(np.max(np.abs(ov_v), axis=1) / 127.0, 1e-5).astype(np.float16)
        ov_i8 = np.clip(np.rint(ov_v / ov_sc.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
        mm.add(ov_i8, ov_sc, [99999])
        res_ov = mm.search_binary(q_test, top_k=5, allowed_bids={99999}, rescore_mode="q4")
        assert len(res_ov) == 1 and res_ov[0][0] == 99999
    finally:
        mm.close()


def test_l0_exact_symbol_bitset_pins_adversarial_shard_and_workspace_no_thrash(tmp_path: Path):
    rng = np.random.default_rng(77)
    dim = 384
    router = Level0CentroidRouter(dim=dim)

    # Create 16 shards with nearly identical centroids except shard 13 is deliberately opposite the query!
    base_dir = rng.standard_normal((1, dim)).astype(np.float32)
    base_dir /= np.linalg.norm(base_dir)
    q_vec = base_dir[0].copy()

    for s in range(16):
        c = (-base_dir if s == 13 else base_dir) + 0.05 * rng.standard_normal((4, dim)).astype(np.float32)
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        txt = (
            [f"int KVK_QUORUM_EPOCH_9041(void) {{ return dispatch_pipeline_stage_07(); }}"]
            if s == 13
            else [f"int generic_helper_func_{s}(void) {{ return {s}; }}"]
        )
        tb = build_l0_tokbits_from_texts(txt)
        sdir = tmp_path / f"tb_sh_{s}"
        p = save_l0_tokbits(sdir, tb)
        # Exact compact size: 32B header + 32768B payload = 32800B (~32 KB/shard!)
        assert p.stat().st_size == 32 + (L0_TOKBITS_BUCKETS // 8)
        loaded = load_l0_tokbits(sdir)
        assert loaded is not None and np.array_equal(loaded[0], tb)
        router.register_shard(f"sh_{s:02d}", c, namespace=f"ns_{s:02d}", tokbits=loaded[0])

    # Without tokbits: shard 13 is rank #16 (opposite centroid!) -> NOT in top-4
    no_tb = [s for s, _ in router.route(q_vec, top_m=4)]
    assert "sh_13" not in no_tb

    # With exact-symbol query token IDs: shard 13 MUST be pinned at rank #1!
    q_tids = NI.extract_exact_symbol_hash_ids("KVK_QUORUM_EPOCH_9041 calls dispatch_pipeline_stage_07")
    assert len(q_tids) >= 2
    with_tb, pinned = router.route_with_meta(q_vec, top_m=4, query_tok_ids=q_tids)
    assert with_tb[0][0] == "sh_13"
    assert "sh_13" in pinned

    # Namespace-scoped pinning MUST NOT be broken when an excluded shard has more exact-symbol hits!
    tb_partial = build_l0_tokbits_from_texts(["int KVK_QUORUM_EPOCH_9041(void) { return 1; }"])
    router.register_shard("sh_scoped_hit", -base_dir, namespace="ns_scoped", tokbits=tb_partial)
    router.register_shard("sh_scoped_miss", base_dir, namespace="ns_scoped", tokbits=build_l0_tokbits_from_texts(["int boring_fn(void) {}"]))
    scoped_pairs, scoped_pinned = router.route_with_meta(q_vec, top_m=1, namespaces={"ns_scoped"}, query_tok_ids=q_tids)
    assert scoped_pairs and scoped_pairs[0][0] == "sh_scoped_hit"
    assert "sh_scoped_hit" in scoped_pinned

    # Verify KVHawkWorkspace persists `ann_l0_tokbits.bin` on build_image & loads it on mount!
    store = KVImageStore(tmp_path / "store")
    rdir = tmp_path / "repo_a"
    (rdir / "src").mkdir(parents=True)
    (rdir / "src" / "quorum.c").write_text(
        "#define KVK_QUORUM_EPOCH_9041 0x9041\nint kvk_verify_quorum_epoch(void) { return KVK_QUORUM_EPOCH_9041; }\n",
        encoding="utf-8",
    )
    info = store.build_image(rdir, "quorum:v1", mode="hybrid_cpu", dense_model="hash_int8_test")
    assert (Path(info["image_dir"]) / "ann_l0_tokbits.bin").is_file()

    ws = KVHawkWorkspace(mode="hybrid_cpu", dense_model="hash_int8_test", max_open_shards=2, level0_top_m=2, level0_shard_threshold=1)
    try:
        ws.mount_image("quorum", "quorum:v1", namespace="quorum", verify=False, store_dir=store.root)
        assert ws._cpu_dense is not None and "quorum" in ws._cpu_dense._l0_router._tokbits
        res = ws.locate("KVK_QUORUM_EPOCH_9041", top_k=3)
        assert res["hits"] and res["hits"][0]["rel_path"] == "src/quorum.c"
    finally:
        ws.close()


def test_native_cpp17_ingest_and_sparse_tlb_bit_exact_parity():
    samples = [
        "#define GGML_CUDA_CC_BLACKWELL 1200\nstatic inline int bbr_update_bw(int x) { return 0x564D4442 + x; }",
        "def dispatch_pipeline_stage_07(req): return finalize_checksum_commit_07(req.buf, 4096)",
        "CanStoreViewTypes RegisterBitConstructors _PyFrame_SetStackPointer utf8_café_π",
        "",
    ]
    t_nat, l_nat, h_nat, b_nat = NI.fast_tokenize_and_hash_batch(samples, build_sym_bitset=True, use_native=True)
    t_py, l_py, h_py, b_py = NI.fast_tokenize_and_hash_batch(samples, build_sym_bitset=True, use_native=False)
    assert np.array_equal(l_nat, l_py)
    assert np.array_equal(h_nat, h_py), "WyHash64 native vs Python fallback diverged!"
    for i in range(len(samples)):
        ln = int(l_nat[i])
        assert np.array_equal(t_nat[i, :ln], t_py[i, :ln])
    assert np.array_equal(b_nat, b_py)

    # Verify WyHash64 parity across boundary string lengths (0..128 bytes: <=3, 4..16, 17..48, >48)
    edge_strs = ["", "a", "ab", "abc", "abcd", "0123456789abcdef", "x" * 17, "y" * 48, "z" * 49, "w" * 113]
    _, _, eh_nat, _ = NI.fast_tokenize_and_hash_batch(edge_strs, use_native=True)
    _, _, eh_py, _ = NI.fast_tokenize_and_hash_batch(edge_strs, use_native=False)
    assert np.array_equal(eh_nat, eh_py), "WyHash64 boundary-length parity failed!"

    # Verify TLB posting packing parity (C++17 vs pure-NumPy), INCLUDING tied-IDF > top_k tie-breaking!
    tok_lists = [t_nat[i, : int(l_nat[i])] for i in range(len(samples))] * 32
    tok_lists.append(np.arange(10, 210, 10, dtype=np.uint32))
    idf_n, off_n, post_n = NI.fast_pack_tlb_postings(tok_lists, vocab_size=4096, top_k=4, use_native=True)
    idf_p, off_p, post_p = NI.fast_pack_tlb_postings(tok_lists, vocab_size=4096, top_k=4, use_native=False)
    assert np.allclose(idf_n, idf_p, atol=1e-5)
    assert np.array_equal(off_n, off_p)
    assert np.array_equal(post_n, post_p)

    # Verify sparse TLB fast path (> 8192 blocks, few postings) matches exact expected block ID!
    n_blk = 10000
    tlb = NumpyTokenTLB(all_toks_u32=None, vocab_size=1024, top_rare_per_block=8)
    tlb.n_blocks = n_blk
    tlb.idf = np.full((1024,), 5.0, dtype=np.float32)
    tlb.offsets = np.zeros((1025,), dtype=np.int64)
    # Put token 777 in blocks [42, 9999] and token 888 in block [9999]
    tlb.postings = np.array([42, 9999, 9999], dtype=np.uint32)
    tlb.offsets[778:889] = 2
    tlb.offsets[889:] = 3
    hits = tlb.score_query_bids([777, 888], top_k=5)
    assert hits == [(9999, 10.0), (42, 5.0)]
    hits_tomb = tlb.score_query_bids([777, 888], tombstones={9999}, top_k=5)
    assert hits_tomb == [(42, 5.0)]


def test_zero_pytorch_import_invariant_after_stage1_upgrades():
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    probe = (
        "import sys; sys.path.insert(0, %r); "
        "import kvhawk.ann_index, kvhawk.native_ingest, kvhawk.tlb, kvhawk.workspace; "
        "assert not any(m in sys.modules for m in ('torch', 'transformers', 'triton'))"
        % repo_src
    )
    subprocess.check_call([sys.executable, "-c", probe])


def test_op_trillion_stage1_report_artifacts_integrity():
    import json

    repo = Path(__file__).resolve().parents[1]
    rpt_json = repo / "results" / "op_trillion_stage1_report.json"
    rpt_md = repo / "results" / "OP_TRILLION_STAGE1_REPORT.md"
    assert rpt_json.is_file() and rpt_md.is_file()
    data = json.loads(rpt_json.read_text(encoding="utf-8"))
    assert data["schema"] == "kvhawk.op_trillion_stage1_report/v1"
    ig = data["integrity_guarantees"]
    assert ig["zero_synthetic_padding"] is True
    assert ig["zero_duplicated_blocks"] is True
    assert ig["frozen_sha256sums_untouched"] is True
    assert ig["colab_active_sessions_after_harvest"] == 0
    assert ig["colab_total_cu_spent"] <= ig["colab_cu_budget_cap"]
    assert data["combined_real_unique_tokens_verified"] >= 1_500_000_000
    ga = data["gate_a_1b_code_scale"]["scaling_curve"][-1]
    assert ga["level0_shard_recall_at_8"] >= 0.95
    assert ga["server_p50_ms"] < 450.0
    assert ga["server_rss_gib"] < 0.75
    gb = data["gate_b_1b_to_32k_qa_forward"]
    assert gb["needle_in_top64_rate"] >= 0.875
    assert gb["strict_exact_acc"] >= 0.875
    assert gb["med_e2e_total_ms"] <= 1800.0
    assert gb["p95_e2e_total_ms"] <= 1800.0
    assert gb["gpu_bucket_pad_exact_diff"] == 0.0
    gc = data["gate_c_500m_voronoi_q4_fineweb"]["real_l3_voronoi_eval"]
    assert gc["level0_recall_at_8"] >= 0.90
    assert gc["by_class"]["B_zero_stem"]["sa_r96"] >= 0.55
    assert gc["index_bytes_per_token"] <= 1.35
    assert gc["fits_single_2tb_nvme_at_1t"] is True
    econ = data["verified_1t_build_economics"]
    assert econ["arms"]["colab_tpu_v5e1_jax_bf16_b2048"]["projected_1t_colab_cu"] < 2000.0
    assert (repo / econ["streaming_colab_r2_runner"]).is_file()
    assert (repo / econ["cloud_nvme_runner"]).is_file()

