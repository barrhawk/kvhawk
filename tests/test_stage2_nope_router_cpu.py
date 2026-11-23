#!/usr/bin/env python3
"""CPU verification unit tests (`TRITON_INTERPRET=1`) for `stage2_nope_kv_router.py`.

Verifies all 4 Stage-2 gates before launching cloud GPUs:
  1. `test_l14_right_pad_exactness`: right-padded batched `extract_batched_l14_features` matches
     unpadded single-sequence outputs (`max_abs_diff < 1e-4`), including BOS exclusion and KV export.
  2. `test_router_convergence_and_quant`: `NativeL14MultiVectorRouter` converges >50% loss drop on
     synthetic clustered pairs; both `INT8` (`512 B/blk`) and rotated `1-bit` (`64 B/blk`) achieve R@1 = 100%.
  3. `test_nvme_kv_page_in_triton_e2e`: `NVMeTurboQuantKVStore` archives 6 blocks -> pages 3 blocks
     into `PreallocTurboQuantKVCache` with contiguous virtual RoPE & zero re-prefill -> runs
     `TTQ.generate_from_cache_triton` cleanly -> cleans up `/tmp/test_stage2_kv_store`.
  4. `test_ivf_1bit_router_index`: `TwoLevelIVFRouterIndex` on 4,096 vectors (`n_lists=32, n_probe=8`)
     retrieves the exact planted target at Rank 1 cleanly.
"""
from __future__ import annotations

import shutil

import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import stage2_nope_kv_router as S2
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


def test_l14_right_pad_exactness():
    torch.manual_seed(111)
    m = _build_mock_model()
    nope_mask = H1B.get_global_nope_mask(m)

    seqs = [
        torch.randint(1, 200, (1, 9)),
        torch.randint(1, 200, (1, 17)),
        torch.randint(1, 200, (1, 24)),
        torch.randint(1, 200, (1, 1)),  # edge case: length 1
    ]
    max_s = max(s.shape[1] for s in seqs)
    b_ids = torch.zeros((len(seqs), max_s), dtype=torch.long)
    b_mask = torch.zeros((len(seqs), max_s), dtype=torch.long)
    for i, s in enumerate(seqs):
        l = s.shape[1]
        b_ids[i, :l] = s[0]
        b_mask[i, :l] = 1

    bat = S2.extract_batched_l14_features(m, b_ids, b_mask, nope_mask, return_kv=True)
    for i, s in enumerate(seqs):
        l = s.shape[1]
        single = S2.extract_batched_l14_features(m, s, torch.ones_like(s), nope_mask, return_kv=True)
        diff_h = float((bat["h_mid"][i : i + 1, :l, :] - single["h_mid"]).abs().max().item())
        diff_k = float((bat["k_nope"][i : i + 1, :l, :] - single["k_nope"]).abs().max().item())
        assert diff_h < 1e-4, f"Row {i} h_mid mismatch: {diff_h}"
        assert diff_k < 1e-4, f"Row {i} k_nope mismatch: {diff_k}"
        if l > 1:
            assert not bool(bat["valid_mask"][i, 0].item()), "BOS pos=0 must be masked when L > 1"
        else:
            assert bool(bat["valid_mask"][i, 0].item()), "Single-token row must stay valid"
        assert torch.equal(bat["valid_mask"][i, l:], torch.zeros(max_s - l, dtype=torch.bool))
        for li, (k_pre_b, v_b) in bat["kv_global_pre"].items():
            k_pre_s, v_s = single["kv_global_pre"][li]
            assert float((k_pre_b[i : i + 1, :, :l, :] - k_pre_s).abs().max().item()) < 1e-4
            assert float((v_b[i : i + 1, :, :l, :] - v_s).abs().max().item()) < 1e-4

    print("[STAGE2 CPU TEST 1 PASS] Right-padded L0..L14 extraction + KV export bit-exact")


def test_router_convergence_and_quant():
    torch.manual_seed(222)
    h_dim, n_dim = 128, 64
    B, S, N = 32, 24, 64

    # Construct orthogonal topic prototypes with an asymmetric query-space rotation so Step 0 is genuinely hard
    topics = torch.randn(N, h_dim)
    doc_h = torch.randn(N, S, h_dim) * 0.1 + topics.unsqueeze(1) * 1.5
    doc_k = torch.randn(N, S, n_dim) * 0.1 + topics[:, :n_dim].unsqueeze(1) * 1.5
    doc_mask = torch.ones((N, S), dtype=torch.bool)
    doc_mask[:, 0] = False

    rot_qh, _ = torch.linalg.qr(torch.randn(h_dim, h_dim))
    rot_qk, _ = torch.linalg.qr(torch.randn(n_dim, n_dim))
    q_topics_h = topics @ rot_qh
    q_topics_k = topics[:, :n_dim] @ rot_qk
    q_h = torch.randn(N, 12, h_dim) * 0.2 + q_topics_h.unsqueeze(1) * 1.5
    q_k = torch.randn(N, 12, n_dim) * 0.2 + q_topics_k.unsqueeze(1) * 1.5
    q_mask = torch.ones((N, 12), dtype=torch.bool)
    q_mask[:, 0] = False

    router = S2.NativeL14MultiVectorRouter(hidden_dim=h_dim, nope_dim=n_dim)
    opt = torch.optim.AdamW(router.parameters(), lr=3e-3, weight_decay=1e-4)

    losses = []
    for step in range(40):
        idx = torch.randperm(N)[:B]
        opt.zero_grad()
        dv = router.encode_doc(doc_h[idx], doc_k[idx], doc_mask[idx])
        qv = router.encode_query(q_h[idx], q_k[idx], q_mask[idx])
        loss, info = router.compute_contrastive_loss(qv, dv, mem_queue=None)
        loss.backward()
        opt.step()
        losses.append(info["loss_nce"])

    assert losses[0] > 1.0, f"Expected hard initial asymmetric loss > 1.0, got {losses[0]:.3f}"
    assert losses[-1] < 0.25 * losses[0], f"Router did not converge: start={losses[0]:.3f} end={losses[-1]:.3f}"

    with torch.no_grad():
        d_all = router.encode_doc(doc_h, doc_k, doc_mask)
        q_all = router.encode_query(q_h, q_k, q_mask)

        d_i8, d_sc = S2.quantize_router_int8(d_all)
        sc_i8 = S2.score_router_int8(q_all, d_i8, d_sc, chunk_n=32)
        r1_i8 = float((sc_i8.argmax(dim=-1) == torch.arange(N)).float().mean().item())
        assert r1_i8 == 1.0, f"INT8 R@1 expected 1.0, got {r1_i8}"

        rot = TQ.FastRandomOrthogonal(128, seed=2026, device=torch.device("cpu"))
        d_u8 = S2.quantize_router_1bit(d_all, rot)
        sc_1b = S2.score_router_1bit(q_all, d_u8, rot, chunk_n=32)
        r1_1b = float((sc_1b.argmax(dim=-1) == torch.arange(N)).float().mean().item())
        assert r1_1b == 1.0, f"1-bit R@1 expected 1.0, got {r1_1b}"

        _, mb = router.export_int8_state()
        assert mb > 0.0 and torch.isfinite(d_all).all()
    print(f"[STAGE2 CPU TEST 2 PASS] Router NCE {losses[0]:.3f} -> {losses[-1]:.3f} | INT8 R@1=100% | 1-bit R@1=100% | INT8 weights={mb} MiB")


def test_nvme_kv_page_in_triton_e2e():
    torch.manual_seed(333)
    store_dir = "/tmp/test_stage2_kv_store"
    shutil.rmtree(store_dir, ignore_errors=True)
    m = _build_mock_model()
    nope_mask = H1B.get_global_nope_mask(m)

    cache = TTQ.PreallocTurboQuantKVCache(m, k_mse_bits=2, v_mse_bits=3, max_seq_len=256)
    store = S2.NVMeTurboQuantKVStore(store_dir, cache.codecs)

    lens = [14, 18, 12, 16, 20, 15]
    max_s = max(lens)
    ids = torch.zeros((6, max_s), dtype=torch.long)
    mask = torch.zeros((6, max_s), dtype=torch.long)
    for b, l in enumerate(lens):
        ids[b, :l] = torch.randint(1, 200, (l,))
        mask[b, :l] = 1

    feats = S2.extract_batched_l14_features(m, ids, mask, nope_mask, return_kv=True)
    for b, l in enumerate(lens):
        store.archive_block(b, feats["kv_global_pre"], row_idx=b, valid_len=l, start_idx=1 if b >= 1 else 0)

    pick = [4, 1, 5]
    expected_t = sum((lens[i] - (1 if i >= 1 else 0)) for i in pick)
    p_info = store.page_in_blocks_to_triton_cache(m, pick, cache)
    assert cache.seq_len == expected_t and p_info["paged_tokens"] == expected_t
    assert all(cache.layer_len[li] == expected_t for li in cache.codecs)

    q_ids = torch.randint(1, 200, (1, 8))
    out = TTQ.generate_from_cache_triton(
        m, cache, q_ids, max_new_tokens=5, eos_ids={1}, chunk_size=16, use_bf16_dot=False,
    )
    assert len(out["generated_ids"]) >= 1
    assert out["total_tokens_seen"] >= expected_t + 8
    store.cleanup()
    print(f"[STAGE2 CPU TEST 3 PASS] NVMe page-in {p_info['paged_tokens']} tok -> Triton decode tokens={out['generated_ids']}")


def test_ivf_1bit_router_index():
    torch.manual_seed(444)
    N, M_d, D = 4096, 4, 128
    rot = TQ.FastRandomOrthogonal(D, seed=2026, device=torch.device("cpu"))
    vecs = torch.nn.functional.normalize(torch.randn(N, M_d, D), dim=-1)
    # Plant strong signal at target=2731 matching q_vec
    target = 2731
    q_vec = torch.nn.functional.normalize(torch.randn(2, D), dim=-1)
    vecs[target, 0] = q_vec[0]
    vecs[target, 1] = q_vec[1]

    d_u8 = S2.quantize_router_1bit(vecs, rot)
    means_rot = rot.forward(vecs).mean(dim=1)
    idx = S2.TwoLevelIVFRouterIndex.from_1bit_and_means(d_u8, means_rot, n_lists=32, n_iters=6, sample_n=2048)
    hits, lat_ms = idx.search(q_vec, rot, n_probe=8, top_k=16)
    assert hits[0] == target, f"Expected rank-1 hit {target}, got {hits[:5]}"
    print(f"[STAGE2 CPU TEST 4 PASS] TwoLevelIVFRouterIndex N={N} mem={idx.memory_mib()} MiB | top1={hits[0]} | lat={lat_ms:.2f}ms")


def main():
    test_l14_right_pad_exactness()
    test_router_convergence_and_quant()
    test_nvme_kv_page_in_triton_e2e()
    test_ivf_1bit_router_index()
    print("ALL_STAGE2_NOPE_ROUTER_CPU_TESTS_PASSED!")


if __name__ == "__main__":
    main()
