#!/usr/bin/env python3
"""Minimal end-to-end KVHawk `.kvrepo` virtual-memory quickstart (runs on CPU in ~5s)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

import kvhawk
import hawk1b_engine as H1B
import stage2_nope_kv_router as S2
import triton_turboquant_attn as TTQ


def _tiny_gemma4() -> Gemma4ForCausalLM:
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
        max_position_embeddings=256,
        layer_types=["sliding_attention"] * 4 + ["full_attention"] + ["sliding_attention"] * 4 + ["full_attention"],
        attention_k_eq_v=True,
    )
    return Gemma4ForCausalLM(cfg).eval()


@torch.no_grad()
def main():
    torch.manual_seed(0)
    work_dir = Path(tempfile.mkdtemp(prefix="kvhawk_quickstart_"))
    try:
        model = _tiny_gemma4()
        nope_mask = H1B.get_global_nope_mask(model)
        router = kvhawk.NativeL14MultiVectorRouter(hidden_dim=128, nope_dim=int(nope_mask.sum().item())).eval()
        rot_emb = H1B.TQ.FastRandomOrthogonal(router.embed_dim, seed=2026, device=torch.device("cpu"))

        # 1. Encode 6 synthetic blocks -> Pre-RoPE 3-bit KV shards + L14 router descriptors
        toks = torch.randint(2, 180, (6, 20), dtype=torch.long)
        toks[:, 0] = 1  # BOS
        toks[2, 5:8] = torch.tensor([191, 192, 193])  # Unique needle tokens in block 2
        feats = S2.extract_batched_l14_features(model, toks, torch.ones_like(toks), nope_mask, return_kv=True)
        d_vecs = router.encode_doc(feats["h_mid"], feats["k_nope"], feats["valid_mask"])

        cache = kvhawk.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=256)
        store = kvhawk.FlatNVMeKVShardStore(work_dir / "shards", cache.codecs, k_archive_bits=3)
        store.archive_batch(list(range(6)), feats["kv_global_pre"], [20] * 6, start_indices=[1] * 6)

        d_u8 = S2.quantize_router_1bit(d_vecs, rot_emb)
        d_i8, d_sc = S2.quantize_router_int8(d_vecs)
        d_means = rot_emb.forward(d_vecs).mean(dim=1).to(torch.float16)
        ivf = kvhawk.TwoLevelIVFRouterIndex.from_1bit_and_means(d_u8, d_means, n_lists=2, n_iters=4, sample_n=6)
        tlb = kvhawk.NativeGemmaTokenTLB(toks[:, 1:].numpy().astype(np.uint32), vocab_size=256, top_rare_per_block=16)

        cascade = kvhawk.TwoStageCascadeRouter(d_u8, d_i8, d_sc, rot_emb, bm25_tlb=tlb, ivf_index=ivf, n_probe=2)
        overlay = kvhawk.DynamicKVRepoOverlay(cascade, store, next_block_id=6)

        # 2. Search for block 2, then apply a live tombstone + replacement append
        q_ids = torch.tensor([[1, 191, 192, 193]], dtype=torch.long)
        qf = S2.extract_batched_l14_features(model, q_ids, torch.ones_like(q_ids), nope_mask, return_kv=False)
        q_vec = router.encode_query(qf["h_mid"], qf["k_nope"], qf["valid_mask"])[0]
        hits_v1, st1 = overlay.search(q_vec, q_tok_ids=[191, 192, 193], k_coarse=6, top_k=2, use_rrf=True)
        print(f"[1] Pre-patch search ({st1['total_ms']} ms): top2={hits_v1}")
        assert hits_v1[0] == 2

        tomb_ms = overlay.tombstone([2])
        patch_toks = torch.randint(2, 180, (1, 20), dtype=torch.long)
        patch_toks[:, 0] = 1
        patch_toks[0, 5:8] = torch.tensor([191, 192, 193])
        pf = S2.extract_batched_l14_features(model, patch_toks, torch.ones_like(patch_toks), nope_mask, return_kv=True)
        pv = router.encode_doc(pf["h_mid"], pf["k_nope"], pf["valid_mask"])
        new_bids, app_ms = overlay.append_blocks("git_patch", pf["kv_global_pre"], pv, [20], [patch_toks[0, 1:].tolist()], start_indices=[1])

        hits_v2, st2 = overlay.search(q_vec, q_tok_ids=[191, 192, 193], k_coarse=6, top_k=2, use_rrf=True)
        print(f"[2] Post-patch search (tomb={tomb_ms} ms, app={app_ms} ms, {st2['total_ms']} ms): top2={hits_v2}")
        assert 2 not in hits_v2 and hits_v2[0] == new_bids[0]

        # 3. Standalone `.kvrepo` cartridge save -> mount -> unmount
        cart_dir = work_dir / "demo.kvrepo"
        cart_toks = torch.randint(2, 180, (1, 20), dtype=torch.long)
        cart_toks[0, 0] = 1
        cart_toks[0, 6:9] = torch.tensor([211, 212, 213])
        cf = S2.extract_batched_l14_features(model, cart_toks, torch.ones_like(cart_toks), nope_mask, return_kv=True)
        cv = router.encode_doc(cf["h_mid"], cf["k_nope"], cf["valid_mask"])
        kvhawk.DynamicKVRepoOverlay.save_standalone_cartridge(
            cart_dir, cache.codecs, cf["kv_global_pre"], cv, [20], [cart_toks[0, 1:].tolist()],
            base_bid=overlay.next_bid, start_indices=[1],
        )
        c_bids, m_ms = overlay.mount_cartridge("demo_cart", cart_dir)
        print(f"[3] Mounted .kvrepo cartridge ({m_ms} ms) -> block_ids={c_bids}")

        # 4. Page in retrieved Pre-RoPE 3-bit KV blocks and run Fused Triton generation
        p_info = store.page_in_blocks_to_triton_cache(model, hits_v2 + c_bids, cache)
        gen = TTQ.generate_from_cache_triton(model, cache, q_ids, max_new_tokens=4, eos_ids={1}, use_bf16_dot=False)
        print(f"[4] Paged {p_info['paged_tokens']} tok in {p_info['disk_read_ms']:.2f} ms read + {p_info['page_in_ms']:.2f} ms RoPE -> gen_ids={gen['generated_ids']}")

        overlay.unmount_cartridge("demo_cart")
        store.close()
        print("KVHAWK_QUICKSTART_OK")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
