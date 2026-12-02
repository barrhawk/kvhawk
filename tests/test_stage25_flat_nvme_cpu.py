#!/usr/bin/env python3
"""CPU verification unit tests (`TRITON_INTERPRET=1`) for Stage 2.5:
  1. `test_ste_1bit_gradient_flow_and_convergence`: STE 1-bit contrastive loss gradient flow & asymmetric convergence.
  2. `test_flat_nvme_shard_parity_and_triton_e2e`: Multi-shard `FlatNVMeKVShardStore` (`archive_batch`,
     `start_idx=1`) vs `NVMeTurboQuantKVStore` bit-exact `cache.buf_k`/`buf_v` parity + Triton decode.
  3. `test_two_stage_cascade_router`: `TwoStageCascadeRouter` (`1-bit` -> `INT8` + `BM25` RRF) Rank-1 retrieval.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import stage2_nope_kv_router as S2
import stage25_flat_nvme_kv as S25
import triton_turboquant_attn as TTQ


def _build_mock_model() -> Gemma4ForCausalLM:
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=10,
        num_kv_shared_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        hidden_size_per_layer_input=32,
        sliding_window=32,
        max_position_embeddings=512,
        layer_types=["sliding_attention"] * 4 + ["full_attention"] + ["sliding_attention"] * 4 + ["full_attention"],
        attention_k_eq_v=True,
    )
    return Gemma4ForCausalLM(cfg).eval()


def test_ste_1bit_gradient_flow_and_convergence():
    torch.manual_seed(555)
    h_dim, n_dim = 128, 64
    B, S, N = 32, 24, 64

    topics = torch.randn(N, h_dim)
    doc_h = torch.randn(N, S, h_dim) * 0.1 + topics.unsqueeze(1) * 1.5
    doc_k = torch.randn(N, S, n_dim) * 0.1 + topics[:, :n_dim].unsqueeze(1) * 1.5
    doc_mask = torch.ones((N, S), dtype=torch.bool)
    doc_mask[:, 0] = False

    rot_qh, _ = torch.linalg.qr(torch.randn(h_dim, h_dim))
    rot_qk, _ = torch.linalg.qr(torch.randn(n_dim, n_dim))
    q_h = torch.randn(N, 12, h_dim) * 0.2 + (topics @ rot_qh).unsqueeze(1) * 1.5
    q_k = torch.randn(N, 12, n_dim) * 0.2 + (topics[:, :n_dim] @ rot_qk).unsqueeze(1) * 1.5
    q_mask = torch.ones((N, 12), dtype=torch.bool)
    q_mask[:, 0] = False

    router = S2.NativeL14MultiVectorRouter(hidden_dim=h_dim, nope_dim=n_dim)
    rot_emb = TQ.FastRandomOrthogonal(128, seed=2026, device=torch.device("cpu"))
    opt = torch.optim.AdamW(router.parameters(), lr=3e-3, weight_decay=1e-4)

    losses = []
    for step in range(45):
        idx = torch.randperm(N)[:B]
        opt.zero_grad()
        dv = router.encode_doc(doc_h[idx], doc_k[idx], doc_mask[idx])
        qv = router.encode_query(q_h[idx], q_k[idx], q_mask[idx])
        loss, info = router.compute_contrastive_loss(
            qv, dv, mem_queue=None, rot_emb=rot_emb, ste_1bit_weight=0.35,
        )
        loss.backward()
        if step == 0:
            grad_norm = float(router.token_proj.weight.grad.abs().sum().item())
            assert info["loss_nce_1bit"] > 0.5 and grad_norm > 0.0
        opt.step()
        losses.append(info["loss_nce"])

    assert losses[0] > 1.0, f"Expected hard initial loss > 1.0, got {losses[0]:.3f}"
    assert losses[-1] < 0.25 * losses[0], f"STE router did not converge: {losses[0]:.3f} -> {losses[-1]:.3f}"

    with torch.no_grad():
        d_all = router.encode_doc(doc_h, doc_k, doc_mask)
        q_all = router.encode_query(q_h, q_k, q_mask)
        d_i8, d_sc = S2.quantize_router_int8(d_all)
        r1_i8 = float((S2.score_router_int8(q_all, d_i8, d_sc, 32).argmax(-1) == torch.arange(N)).float().mean().item())
        d_u8 = S2.quantize_router_1bit(d_all, rot_emb)
        r1_1b = float((S2.score_router_1bit(q_all, d_u8, rot_emb, 32).argmax(-1) == torch.arange(N)).float().mean().item())
        assert r1_i8 == 1.0 and r1_1b == 1.0, f"r1_i8={r1_i8} r1_1b={r1_1b}"

    print(f"[STAGE2.5 CPU TEST 1 PASS] STE 1-bit NCE {losses[0]:.3f} -> {losses[-1]:.3f} | INT8 R@1=100% | 1-bit R@1=100%")


def test_flat_nvme_shard_parity_and_triton_e2e():
    torch.manual_seed(666)
    flat_dir = Path("/tmp/test_stage25_flat_shards")
    pt_dir = Path("/tmp/test_stage25_pt_store")
    shutil.rmtree(flat_dir, ignore_errors=True)
    shutil.rmtree(pt_dir, ignore_errors=True)

    m = _build_mock_model()
    nope_mask = H1B.get_global_nope_mask(m)

    cache_flat = TTQ.PreallocTurboQuantKVCache(m, k_mse_bits=2, v_mse_bits=3, max_seq_len=256)
    cache_pt = TTQ.PreallocTurboQuantKVCache(m, k_mse_bits=2, v_mse_bits=3, max_seq_len=256)
    flat_store = S25.FlatNVMeKVShardStore(flat_dir, cache_flat.codecs, shard_max_bytes=4096)
    pt_store = S2.NVMeTurboQuantKVStore(pt_dir, cache_pt.codecs)

    lens = [10, 14, 18, 12, 16, 20, 15]
    max_s = max(lens)
    ids = torch.zeros((len(lens), max_s), dtype=torch.long)
    mask = torch.zeros((len(lens), max_s), dtype=torch.long)
    for b, l in enumerate(lens):
        ids[b, :l] = torch.randint(1, 200, (l,))
        mask[b, :l] = 1

    feats = S2.extract_batched_l14_features(m, ids, mask, nope_mask, return_kv=True)

    # Header block -1 with start_idx=0; doc blocks 0..5 with start_idx=1
    flat_store.archive_single(-1, feats["kv_global_pre"], row_idx=0, valid_len=lens[0], start_idx=0)
    pt_store.archive_block(-1, feats["kv_global_pre"], row_idx=0, valid_len=lens[0], start_idx=0)

    doc_feats = {
        li: (k[1:], v[1:]) for li, (k, v) in feats["kv_global_pre"].items()
    }
    flat_store.archive_batch(list(range(6)), doc_feats, lens[1:], start_indices=[1] * 6)
    for bi in range(6):
        pt_store.archive_block(bi, doc_feats, row_idx=bi, valid_len=lens[bi + 1], start_idx=1)

    st = flat_store.stats()
    assert st["n_shards"] >= 2, f"Expected multi-shard rollover with 4096B cap, got {st}"

    pick = [-1, 4, 1, 5]
    p_flat = flat_store.page_in_blocks_to_triton_cache(m, pick, cache_flat)
    p_pt = pt_store.page_in_blocks_to_triton_cache(m, pick, cache_pt)
    assert p_flat["paged_tokens"] == p_pt["paged_tokens"]
    T = p_flat["paged_tokens"]

    for li in cache_flat.codecs:
        for fk in cache_flat.buf_k[li]:
            diff_k = float((cache_flat.buf_k[li][fk][:, :, :T, :] - cache_pt.buf_k[li][fk][:, :, :T, :]).abs().max().item())
            assert diff_k == 0.0, f"Layer {li} buf_k[{fk}] parity diff={diff_k}"
        for fv in cache_flat.buf_v[li]:
            diff_v = float((cache_flat.buf_v[li][fv][:, :, :T, :] - cache_pt.buf_v[li][fv][:, :, :T, :]).abs().max().item())
            assert diff_v == 0.0, f"Layer {li} buf_v[{fv}] parity diff={diff_v}"

    q_ids = torch.randint(1, 200, (1, 8))
    out = TTQ.generate_from_cache_triton(
        m, cache_flat, q_ids, max_new_tokens=5, eos_ids={1}, chunk_size=16, use_bf16_dot=False,
    )
    assert len(out["generated_ids"]) >= 1

    # Also verify k_archive_bits=3 gives strictly lower Pre-RoPE K reconstruction MSE and clean Triton decode
    dir3 = Path("/tmp/test_stage25_flat_shards_k3")
    shutil.rmtree(dir3, ignore_errors=True)
    c3 = TTQ.PreallocTurboQuantKVCache(m, k_mse_bits=2, v_mse_bits=3, max_seq_len=256)
    s3 = S25.FlatNVMeKVShardStore(dir3, c3.codecs, shard_max_bytes=4096, k_archive_bits=3)
    s3.archive_single(-1, feats["kv_global_pre"], row_idx=0, valid_len=lens[0], start_idx=0)
    s3.archive_batch(list(range(6)), doc_feats, lens[1:], start_indices=[1] * 6)
    st3 = s3.stats()
    assert st3["n_shards"] >= 2 and st3["total_bytes_written"] > st["total_bytes_written"]
    p3 = s3.page_in_blocks_to_triton_cache(m, pick, c3)
    assert p3["paged_tokens"] == T
    out3 = TTQ.generate_from_cache_triton(
        m, c3, q_ids, max_new_tokens=5, eos_ids={1}, chunk_size=16, use_bf16_dot=False,
    )
    assert len(out3["generated_ids"]) >= 1

    # Compare Pre-RoPE reconstruction MSE directly for 3-bit vs 2-bit archive
    li0 = sorted(c3.codecs.keys())[0]
    raw_k = doc_feats[li0][0][0:1, :, 1:lens[1], :]
    p2_raw = _raw_k = flat_store.codecs[li0]
    kp2, _, _, _ = S25._quantize_pre_rope_batch_kv(raw_k, raw_k, p2_raw, k_bits=2, k_thresh=flat_store.k_arch_thresh[li0])
    kp3, _, _, _ = S25._quantize_pre_rope_batch_kv(raw_k, raw_k, p2_raw, k_bits=3, k_thresh=s3.k_arch_thresh[li0])
    # Dequantize with respective centroids/norms
    kn_f = raw_k.float().norm(dim=-1, keepdim=True).clamp(min=1e-8)
    k_rec2 = p2_raw.pi_k.inverse(flat_store.k_arch_centroids[li0][TQ.unpack_2bit(kp2)] * kn_f)
    k_rec3 = p2_raw.pi_k.inverse(s3.k_arch_centroids[li0][TQ.unpack_3bit(kp3)] * kn_f)
    mse2 = float((k_rec2 - raw_k.float()).pow(2).mean().item())
    mse3 = float((k_rec3 - raw_k.float()).pow(2).mean().item())
    assert mse3 < 0.4 * mse2, f"Expected 3-bit Pre-RoPE K MSE << 2-bit MSE, got mse3={mse3:.5f} mse2={mse2:.5f}"

    flat_store.cleanup()
    s3.cleanup()
    pt_store.cleanup()
    assert not flat_dir.exists() and not dir3.exists()
    print(f"[STAGE2.5 CPU TEST 2 PASS] Coalesced FlatNVMeKVShardStore diff=0.0 | k3_mse={mse3:.5f} << k2_mse={mse2:.5f} | Triton decode={out3['generated_ids']}")


def test_two_stage_cascade_router():
    torch.manual_seed(777)
    N, M_d, D = 4096, 4, 128
    rot = TQ.FastRandomOrthogonal(D, seed=2026, device=torch.device("cpu"))
    vecs = torch.nn.functional.normalize(torch.randn(N, M_d, D), dim=-1)
    target = 2731
    q_vec = torch.nn.functional.normalize(torch.randn(2, D), dim=-1)
    vecs[target, 0] = q_vec[0]
    vecs[target, 1] = q_vec[1]

    d_u8 = S2.quantize_router_1bit(vecs, rot)
    d_i8, d_sc = S2.quantize_router_int8(vecs)

    # Mock token array planting rare tokens 250, 251 exclusively in block `target`
    tok_arr = np.random.randint(10, 200, size=(N, 32), dtype=np.uint32)
    tok_arr[target, :2] = [250, 251]
    tlb = H1B.NativeGemmaTokenTLB(tok_arr, vocab_size=256, top_rare_per_block=8)

    cas = S25.TwoStageCascadeRouter(d_u8, d_i8, d_sc, rot, bm25_tlb=tlb)
    hits_no_rrf, _ = cas.search_cascade(q_vec, k_coarse=64, top_k=16, use_rrf=False)
    hits_rrf, _ = cas.search_cascade(q_vec, q_tok_ids=[250, 251], k_coarse=64, top_k=16, use_rrf=True)
    # Zero-BM25 gate check: absent query token must produce identical top-16 order to pure dense cascade
    hits_zero_bm, _ = cas.search_cascade(q_vec, q_tok_ids=[255], k_coarse=64, top_k=16, use_rrf=True)
    assert hits_no_rrf[0] == target and hits_rrf[0] == target
    assert hits_zero_bm == hits_no_rrf, f"Zero-BM25 RRF degraded order: zero={hits_zero_bm[:5]} dense={hits_no_rrf[:5]}"
    ev = cas.evaluate_modes(q_vec.unsqueeze(0), [[250, 251]], [{target}], k_coarse=64, top_k=16)
    assert ev["modes"]["v3_cascade_1bit_to_int8"]["r1_pct"] == 100.0
    assert ev["modes"]["v3_cascade_hybrid_rrf"]["r1_pct"] == 100.0
    print(f"[STAGE2.5 CPU TEST 3 PASS] TwoStageCascadeRouter N={N} VRAM={cas.vram_mib()} MiB RAM={cas.ram_mib()} MiB | R@1=100%")


def test_multipart_merge_and_ivf_cascade():
    torch.manual_seed(888)
    root = Path("/tmp/test_stage25_multipart")
    shutil.rmtree(root, ignore_errors=True)
    p0, p1, hdr_w = root / "part_00", root / "part_01", root / "hdr_work"

    m = _build_mock_model()
    nope_mask = H1B.get_global_nope_mask(m)
    lens = [10, 14, 18, 12, 16, 20, 15]
    max_s = max(lens)
    ids = torch.zeros((len(lens), max_s), dtype=torch.long)
    mask = torch.zeros((len(lens), max_s), dtype=torch.long)
    for b, l in enumerate(lens):
        ids[b, :l] = torch.randint(1, 200, (l,))
        mask[b, :l] = 1
    feats = S2.extract_batched_l14_features(m, ids, mask, nope_mask, return_kv=True)

    c_ref = TTQ.PreallocTurboQuantKVCache(m, k_mse_bits=2, v_mse_bits=3, max_seq_len=256)
    s0 = S25.FlatNVMeKVShardStore(p0, c_ref.codecs, shard_max_bytes=4096, k_archive_bits=3)
    s0.archive_batch([0, 1, 2], {li: (k[1:4], v[1:4]) for li, (k, v) in feats["kv_global_pre"].items()}, lens[1:4], [1, 1, 1])
    s0.save_manifest(p0 / "manifest.json")

    s1 = S25.FlatNVMeKVShardStore(p1, c_ref.codecs, shard_max_bytes=4096, k_archive_bits=3)
    s1.archive_batch([3, 4, 5], {li: (k[4:7], v[4:7]) for li, (k, v) in feats["kv_global_pre"].items()}, lens[4:7], [1, 1, 1])
    s1.save_manifest(p1 / "manifest.json")

    merged = S25.FlatNVMeKVShardStore.from_multi_part_dirs([p0, p1], c_ref.codecs, work_dir=hdr_w, k_archive_bits=3)
    merged.archive_single(-1, feats["kv_global_pre"], row_idx=0, valid_len=lens[0], start_idx=0)
    pick = [-1, 4, 1, 5]
    p_info = merged.page_in_blocks_to_triton_cache(m, pick, c_ref)
    assert p_info["paged_tokens"] == lens[0] + sum(lens[i + 1] - 1 for i in [4, 1, 5])
    out = TTQ.generate_from_cache_triton(m, c_ref, torch.randint(1, 200, (1, 8)), max_new_tokens=5, eos_ids={1}, chunk_size=16, use_bf16_dot=False)
    assert len(out["generated_ids"]) >= 1
    merged.cleanup()
    assert not hdr_w.exists() and (p0 / "manifest.json").exists()

    # IVF Stage-A Cascade check on N=4096 (fixed seed right before synthetic vectors)
    torch.manual_seed(444)
    N, M_d, D = 4096, 4, 128
    rot = TQ.FastRandomOrthogonal(D, seed=2026, device=torch.device("cpu"))
    vecs = torch.nn.functional.normalize(torch.randn(N, M_d, D), dim=-1)
    target = 2731
    q_vec = torch.nn.functional.normalize(torch.randn(2, D), dim=-1)
    vecs[target, 0] = q_vec[0]
    vecs[target, 1] = q_vec[1]
    d_u8 = S2.quantize_router_1bit(vecs, rot)
    d_i8, d_sc = S2.quantize_router_int8(vecs)
    means_rot = rot.forward(vecs).mean(dim=1).to(torch.float16)
    ivf = S2.TwoLevelIVFRouterIndex.from_1bit_and_means(d_u8, means_rot, n_lists=32, n_iters=6, sample_n=2048)

    tok_arr = np.random.randint(10, 200, size=(N, 32), dtype=np.uint32)
    tok_arr[target, :2] = [250, 251]
    tlb = H1B.NativeGemmaTokenTLB(tok_arr, vocab_size=256, top_rare_per_block=8)
    cas = S25.TwoStageCascadeRouter(d_u8, d_i8, d_sc, rot, bm25_tlb=tlb, ivf_index=ivf, n_probe=8)
    h1, _ = cas.search_cascade(q_vec, k_coarse=64, top_k=16, use_rrf=False)
    h2, _ = cas.search_cascade(q_vec, q_tok_ids=[250, 251], k_coarse=64, top_k=16, use_rrf=True)
    assert h1[0] == target and h2[0] == target
    shutil.rmtree(root, ignore_errors=True)
    print(f"[STAGE2.5 CPU TEST 4 PASS] Multi-part manifest merge ({p_info['paged_tokens']} tok) + IVF Stage-A cascade VRAM={cas.vram_mib()} MiB R@1=100%")


def main():
    test_ste_1bit_gradient_flow_and_convergence()
    test_flat_nvme_shard_parity_and_triton_e2e()
    test_two_stage_cascade_router()
    test_multipart_merge_and_ivf_cascade()
    print("ALL_STAGE25_FLAT_NVME_CPU_TESTS_PASSED!")


if __name__ == "__main__":
    main()
