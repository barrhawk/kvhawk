#!/usr/bin/env python3
"""CPU verification unit tests (`TRITON_INTERPRET=1`) for Stage 2.5 `DynamicKVRepoOverlay`:
  1. D1: Live O(delta) append into active `FlatNVMeKVShardStore` + overlay (`0% -> 100%` R@1 + Triton decode).
  2. D2: Live O(1) tombstone of base block + patched block append (`0%` stale old block, `100%` patched R@1).
  3. D3: Standalone `.kvrepo` cartridge save -> hot `mount_cartridge` (`100%` R@1 + Triton decode) -> `unmount_cartridge` (`0%`).
  4. D4: Bit-identical top-4 non-regression on untouched base query while D1+D2 mutations remain active.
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


def test_dynamic_kv_repo_overlay_lifecycle():
    root = Path("/tmp/test_dynamic_kv_repo")
    shutil.rmtree(root, ignore_errors=True)
    base_dir = root / "base"
    work_dir = root / "work"
    cart_dir = root / "cartridge_b"

    try:
        m = _build_mock_model()
        nope_mask = H1B.get_global_nope_mask(m)
        cache = TTQ.PreallocTurboQuantKVCache(m, k_mse_bits=2, v_mse_bits=3, max_seq_len=512)

        # Base repo: 128 blocks (`0..127`), plus synthetic KV for blocks 0..127 and header -1
        N_base = 128
        D = 128
        torch.manual_seed(101)
        rot = TQ.FastRandomOrthogonal(D, seed=2026, device=torch.device("cpu"))
        base_vecs = torch.nn.functional.normalize(torch.randn(N_base, 4, D), dim=-1)

        # Distinct orthogonal directions for special test targets
        q_untouched = torch.nn.functional.normalize(torch.randn(2, D), dim=-1)
        q_patch = torch.nn.functional.normalize(torch.randn(2, D), dim=-1)
        q_append = torch.nn.functional.normalize(torch.randn(2, D), dim=-1)
        q_cart = torch.nn.functional.normalize(torch.randn(2, D), dim=-1)

        b_untouched = 17
        b_target_old = 42
        base_vecs[b_untouched, 0], base_vecs[b_untouched, 1] = q_untouched[0], q_untouched[1]
        base_vecs[b_target_old, 0], base_vecs[b_target_old, 1] = q_patch[0], q_patch[1]

        d_u8 = S2.quantize_router_1bit(base_vecs, rot)
        d_i8, d_sc = S2.quantize_router_int8(base_vecs)
        means_rot = rot.forward(base_vecs).mean(dim=1).to(torch.float16)
        ivf = S2.TwoLevelIVFRouterIndex.from_1bit_and_means(d_u8, means_rot, n_lists=8, n_iters=6, sample_n=128)

        rng = np.random.default_rng(7)
        tok_arr = rng.integers(10, 180, size=(N_base, 16), dtype=np.uint32)
        tok_arr[b_untouched, :2] = [210, 211]
        tok_arr[b_target_old, :2] = [220, 221]
        tlb = H1B.NativeGemmaTokenTLB(tok_arr, vocab_size=256, top_rare_per_block=8)

        # Build mock KV tensors for base blocks + header -1
        torch.manual_seed(202)
        ids_hdr_and_base = torch.randint(10, 180, (4, 16), dtype=torch.long)
        mask_hdr_and_base = torch.ones_like(ids_hdr_and_base)
        feats_base = S2.extract_batched_l14_features(m, ids_hdr_and_base, mask_hdr_and_base, nope_mask, return_kv=True)

        st_init = S25.FlatNVMeKVShardStore(base_dir, cache.codecs, shard_max_bytes=65536, k_archive_bits=3)
        st_init.archive_batch(
            list(range(N_base)),
            {li: (k[1:2].repeat(N_base, 1, 1, 1), v[1:2].repeat(N_base, 1, 1, 1)) for li, (k, v) in feats_base["kv_global_pre"].items()},
            [16] * N_base,
            start_indices=[1] * N_base,
        )
        st_init.save_manifest(base_dir / "manifest.json")
        st_init.close()

        store = S25.FlatNVMeKVShardStore.from_multi_part_dirs([base_dir], cache.codecs, work_dir=work_dir, k_archive_bits=3)
        store.archive_single(-1, feats_base["kv_global_pre"], row_idx=0, valid_len=12, start_idx=0)
        cascade = S25.TwoStageCascadeRouter(d_u8, d_i8, d_sc, rot, bm25_tlb=tlb, ivf_index=ivf, n_probe=8)
        overlay = S25.DynamicKVRepoOverlay(cascade, store, next_block_id=N_base)

        # Baseline untouched top-4 before any mutation
        untouched_before, _ = overlay.search(q_untouched, q_tok_ids=[210, 211], k_coarse=32, top_k=4, use_rrf=True)
        assert untouched_before[0] == b_untouched
        patch_before, _ = overlay.search(q_patch, q_tok_ids=[220, 221], k_coarse=32, top_k=4, use_rrf=True)
        assert patch_before[0] == b_target_old

        # --- D1: Live Append ---
        app_before, _ = overlay.search(q_append, q_tok_ids=[230, 231], k_coarse=32, top_k=4, use_rrf=True)
        assert all(b < N_base for b in app_before)

        app_vecs = torch.nn.functional.normalize(torch.randn(4, 4, D), dim=-1)
        app_vecs[0, 0], app_vecs[0, 1] = q_append[0], q_append[1]
        app_kv = {li: (k[:4], v[:4]) for li, (k, v) in feats_base["kv_global_pre"].items()}
        app_bids, app_ms = overlay.append_blocks(
            "v613_append", app_kv, app_vecs, [14, 14, 14, 14], [[230, 231, 11], [12, 13], [14, 15], [16, 17]], start_indices=[1] * 4,
        )
        assert app_bids == [128, 129, 130, 131]
        app_after, _ = overlay.search(q_append, q_tok_ids=[230, 231], k_coarse=32, top_k=4, use_rrf=True)
        assert app_after[0] == app_bids[0], f"D1 append missed rank 1: {app_after}"
        p_d1 = store.page_in_blocks_to_triton_cache(m, [-1] + app_after, cache)
        out_d1 = TTQ.generate_from_cache_triton(m, cache, torch.randint(10, 180, (1, 5)), max_new_tokens=3, eos_ids={1}, chunk_size=16, use_bf16_dot=False)
        assert p_d1["paged_tokens"] > 12 and len(out_d1["generated_ids"]) >= 1

        # --- D2: Live Tombstone + Patched Append ---
        tomb_ms = overlay.tombstone([b_target_old])
        patch_vecs = torch.nn.functional.normalize(torch.randn(2, 4, D), dim=-1)
        patch_vecs[1, 0], patch_vecs[1, 1] = q_patch[0], q_patch[1]
        patch_kv = {li: (k[:2], v[:2]) for li, (k, v) in feats_base["kv_global_pre"].items()}
        patch_bids, patch_ms = overlay.append_blocks(
            "v613_patch", patch_kv, patch_vecs, [15, 15], [[20, 21], [220, 221, 22]], start_indices=[1, 1],
        )
        assert patch_bids == [132, 133]
        patch_after, _ = overlay.search(q_patch, q_tok_ids=[220, 221], k_coarse=32, top_k=4, use_rrf=True)
        assert b_target_old not in patch_after, f"D2 leaked tombstoned block {b_target_old}: {patch_after}"
        assert patch_after[0] == patch_bids[1], f"D2 patched block not rank 1: {patch_after}"

        # --- D3: Standalone .kvrepo Cartridge Hot Mount & Unmount ---
        cart_vecs = torch.nn.functional.normalize(torch.randn(3, 4, D), dim=-1)
        cart_vecs[2, 0], cart_vecs[2, 1] = q_cart[0], q_cart[1]
        cart_kv = {li: (k[:3], v[:3]) for li, (k, v) in feats_base["kv_global_pre"].items()}
        S25.DynamicKVRepoOverlay.save_standalone_cartridge(
            cart_dir, cache.codecs, cart_kv, cart_vecs, [13, 13, 13], [[30, 31], [32, 33], [240, 241]],
            base_bid=overlay.next_bid, start_indices=[1, 1, 1],
        )
        cart_bids, mount_ms = overlay.mount_cartridge("enterprise_b", cart_dir)
        assert cart_bids == [134, 135, 136]
        cart_mounted_top4, _ = overlay.search(q_cart, q_tok_ids=[240, 241], k_coarse=32, top_k=4, use_rrf=True)
        assert cart_mounted_top4[0] == cart_bids[2], f"D3 cartridge target not rank 1: {cart_mounted_top4}"
        p_d3 = store.page_in_blocks_to_triton_cache(m, [-1] + cart_mounted_top4, cache)
        out_d3 = TTQ.generate_from_cache_triton(m, cache, torch.randint(10, 180, (1, 5)), max_new_tokens=3, eos_ids={1}, chunk_size=16, use_bf16_dot=False)
        assert p_d3["paged_tokens"] > 12 and len(out_d3["generated_ids"]) >= 1

        n_unm, unmount_ms = overlay.unmount_cartridge("enterprise_b")
        assert n_unm == 3
        cart_unmounted_top4, _ = overlay.search(q_cart, q_tok_ids=[240, 241], k_coarse=32, top_k=4, use_rrf=True)
        assert not any(b in cart_bids for b in cart_unmounted_top4), f"D3 unmounted block remained: {cart_unmounted_top4}"

        # --- D4: Non-Regression on Untouched Query ---
        untouched_after, _ = overlay.search(q_untouched, q_tok_ids=[210, 211], k_coarse=32, top_k=4, use_rrf=True)
        assert untouched_after == untouched_before, f"D4 regression: {untouched_before} != {untouched_after}"

        store.cleanup()
        print(
            f"[DYNAMIC KV REPO CPU TEST PASS] D1(append {app_ms}ms)->R@1=100% | "
            f"D2(tomb {tomb_ms}ms + patch {patch_ms}ms)->0% stale, 100% new | "
            f"D3(mount {mount_ms}ms / unmount {unmount_ms}ms)->100%/0% | D4 exact top-4 parity=100%"
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_boilerplate_oov_and_ood_dense_rrf():
    """Verify 25 unmatchable OOV prompt tokens + OOD random dense vectors cannot suppress exact rare matches."""
    root = Path("/tmp/test_dynamic_kv_repo_oov")
    shutil.rmtree(root, ignore_errors=True)
    base_dir = root / "base"
    work_dir = root / "work"
    cart_dir = root / "cartridge_oov"
    try:
        m = _build_mock_model()
        nope_mask = H1B.get_global_nope_mask(m)
        cache = TTQ.PreallocTurboQuantKVCache(m, k_mse_bits=2, v_mse_bits=3, max_seq_len=512)
        N_base, D = 128, 128
        torch.manual_seed(303)
        rot = TQ.FastRandomOrthogonal(D, seed=2026, device=torch.device("cpu"))
        base_vecs = torch.nn.functional.normalize(torch.randn(N_base, 4, D), dim=-1)
        d_u8 = S2.quantize_router_1bit(base_vecs, rot)
        d_i8, d_sc = S2.quantize_router_int8(base_vecs)
        means_rot = rot.forward(base_vecs).mean(dim=1).to(torch.float16)
        ivf = S2.TwoLevelIVFRouterIndex.from_1bit_and_means(d_u8, means_rot, n_lists=8, n_iters=6, sample_n=128)

        rng = np.random.default_rng(19)
        tok_arr = rng.integers(10, 150, size=(N_base, 16), dtype=np.uint32)
        b_base_gt = 27
        tok_arr[b_base_gt, :2] = [170, 171]
        tlb = H1B.NativeGemmaTokenTLB(tok_arr, vocab_size=256, top_rare_per_block=8)

        ids_base = torch.randint(10, 150, (4, 16), dtype=torch.long)
        feats_base = S2.extract_batched_l14_features(m, ids_base, torch.ones_like(ids_base), nope_mask, return_kv=True)
        st_init = S25.FlatNVMeKVShardStore(base_dir, cache.codecs, shard_max_bytes=65536, k_archive_bits=3)
        st_init.archive_batch(
            list(range(N_base)),
            {li: (k[1:2].repeat(N_base, 1, 1, 1), v[1:2].repeat(N_base, 1, 1, 1)) for li, (k, v) in feats_base["kv_global_pre"].items()},
            [16] * N_base,
            start_indices=[1] * N_base,
        )
        st_init.save_manifest(base_dir / "manifest.json")
        st_init.close()
        store = S25.FlatNVMeKVShardStore.from_multi_part_dirs([base_dir], cache.codecs, work_dir=work_dir, k_archive_bits=3)

        cascade = S25.TwoStageCascadeRouter(d_u8, d_i8, d_sc, rot, bm25_tlb=tlb, ivf_index=ivf, n_probe=8)
        overlay = S25.DynamicKVRepoOverlay(cascade, store, next_block_id=N_base)

        oov_boilerplate = list(range(200, 225))  # 25 tokens absent from both base TLB and overlay
        q_ood = torch.nn.functional.normalize(torch.randn(2, D), dim=-1)

        # 1) Base cascade search with OOV boilerplate + OOD dense vector
        base_top4, _ = cascade.search_cascade(q_ood, q_tok_ids=oov_boilerplate + [170, 171], k_coarse=32, top_k=4, use_rrf=True)
        assert base_top4[0] == b_base_gt, f"Base OOV/OOD RRF missed rank 1: {base_top4}"

        # 2) D1 Append with OOV tokens only in appended block + 25 OOV boilerplate tokens
        d1_vecs = torch.nn.functional.normalize(torch.randn(2, 4, D), dim=-1)
        d1_bids, _ = overlay.append_blocks(
            "d1_oov",
            {li: (k[:2], v[:2]) for li, (k, v) in feats_base["kv_global_pre"].items()},
            d1_vecs,
            [14, 14],
            [[172, 173], [20, 21]],
            start_indices=[1, 1],
        )
        d1_top4, _ = overlay.search(q_ood, q_tok_ids=oov_boilerplate + [172, 173], k_coarse=32, top_k=4, use_rrf=True)
        assert d1_top4[0] == d1_bids[0], f"D1 OOV/OOD RRF missed rank 1: {d1_top4}"

        # 3) D2 Tombstone + Patch (reuse base rare tokens 170, 171 in new patched block)
        overlay.tombstone([b_base_gt])
        d2_vecs = torch.nn.functional.normalize(torch.randn(1, 4, D), dim=-1)
        d2_bids, _ = overlay.append_blocks(
            "d2_oov",
            {li: (k[:1], v[:1]) for li, (k, v) in feats_base["kv_global_pre"].items()},
            d2_vecs,
            [14],
            [[170, 171]],
            start_indices=[1],
        )
        d2_top4, _ = overlay.search(q_ood, q_tok_ids=oov_boilerplate + [170, 171], k_coarse=32, top_k=4, use_rrf=True)
        assert b_base_gt not in d2_top4, f"Tombstoned block {b_base_gt} leaked into top4: {d2_top4}"
        assert d2_top4[0] == d2_bids[0], f"D2 OOV/OOD RRF missed patched rank 1: {d2_top4}"

        # 4) D3 Standalone Cartridge mount with unique rare tokens
        d3_vecs = torch.nn.functional.normalize(torch.randn(1, 4, D), dim=-1)
        S25.DynamicKVRepoOverlay.save_standalone_cartridge(
            cart_dir,
            cache.codecs,
            {li: (k[:1], v[:1]) for li, (k, v) in feats_base["kv_global_pre"].items()},
            d3_vecs,
            [13],
            [[174, 175]],
            base_bid=overlay.next_bid,
            start_indices=[1],
        )
        d3_bids, _ = overlay.mount_cartridge("cart_oov", cart_dir)
        d3_top4, _ = overlay.search(q_ood, q_tok_ids=oov_boilerplate + [174, 175], k_coarse=32, top_k=4, use_rrf=True)
        assert d3_top4[0] == d3_bids[0], f"D3 OOV/OOD RRF missed mounted rank 1: {d3_top4}"

        store.cleanup()
        print("[OOV + OOD RRF REGRESSION TEST PASS] Base + D1 + D2(tombstone/patch) + D3 all hit R@1=100% under 25 OOV boilerplate + random OOD vectors!")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    test_dynamic_kv_repo_overlay_lifecycle()
    test_boilerplate_oov_and_ood_dense_rrf()
    print("ALL_DYNAMIC_KV_REPO_CPU_TESTS_PASSED!")


if __name__ == "__main__":
    main()
