#!/usr/bin/env python3
"""Stage 2.5 -> 100M Real Unique Tokens Worker:
  1. `ingest_100m_shard`: Streams a strictly disjoint Parquet shard of `HuggingFaceFW/fineweb-edu`
     (`sample/10BT/{shard_idx:03d}_00000.parquet`), plants 4 held-out `SQuAD-validation` + 4 strict
     `0`-keyword paraphrase needles across global block IDs, extracts frozen `Gemma-4-E2B` `L0..L14`
     KV + Router v3 descriptors, and archives `3-bit` Pre-RoPE K + `3-bit` V (`1,164 B/tok`) into
     flat binary shards + compact `.npy` index arrays under `/persistent-storage/stage25_100m_shards/part_XX`.
  2. `eval_100m_merged`: Merges all `10` parts (`~196,000` blocks = `> 100,000,000` real unique tokens),
     builds `TwoLevelIVFRouterIndex` in VRAM + `NativeGemmaTokenTLB` in RAM, evaluates Stage-A IVF
     Two-Stage Cascade + zero-gated RRF across all `100M+` tokens, runs live `os.pread` NVMe ->
     Stage-1 Fused Triton Attention QA, saves `stage25_100m_nvme_results.json`, and cleans shards.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import statistics
import time
from pathlib import Path

import numpy as np
import torch

import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import stage2_nope_kv_router as S2
import stage25_flat_nvme_kv as S25
import triton_turboquant_attn as TTQ
import worker_stage2_nope_router as W


def log(msg: str):
    W.log(msg)


def _get_shard_root() -> Path:
    if os.path.isdir("/persistent-storage") and os.access("/persistent-storage", os.W_OK):
        return Path("/persistent-storage/stage25_100m_shards")
    return Path("/tmp/stage25_100m_shards")


def _load_sq40(seed: int = 202611) -> list[dict]:
    from datasets import load_dataset

    sq_ds = load_dataset("rajpurkar/squad", split="validation")
    rng = random.Random(seed)
    all_sq = list(sq_ds)
    rng.shuffle(all_sq)
    seen_ctx: set[str] = set()
    sq_40: list[dict] = []
    for r in all_sq:
        ctx = (r.get("context") or "").strip()
        q = (r.get("question") or "").strip()
        ans = r.get("answers", {}).get("text") or []
        if not ctx or not q or not ans or ctx in seen_ctx:
            continue
        seen_ctx.add(ctx)
        sq_40.append({"question": q, "context": ctx, "answers": ans})
        if len(sq_40) >= 40:
            break
    return sq_40


def _load_v3_router(out_p: Path, device: torch.device) -> tuple[S2.NativeL14MultiVectorRouter, Path]:
    ckpt_p = out_p / "stage2_v3_router_e2b.pt"
    if not ckpt_p.exists():
        alt = Path("/persistent-storage/stage25_out/stage2_v3_router_e2b.pt")
        if alt.exists():
            ckpt_p = alt
        else:
            raise FileNotFoundError(f"v3 router checkpoint not found at {ckpt_p}")
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    router = S2.NativeL14MultiVectorRouter(
        hidden_dim=cfg["hidden_dim"],
        nope_dim=cfg["nope_dim"],
        mlp_dim=512,
        pool_dim=cfg["pool_dim"],
        embed_dim=cfg["embed_dim"],
        n_doc_slots=cfg["n_doc_slots"],
        n_query_slots=cfg["n_query_slots"],
    ).to(device)
    router.load_state_dict(ckpt["state_dict_fp32"])
    router.eval()
    return router, ckpt_p


def ingest_100m_shard(
    out_dir: str | Path,
    shard_idx: int,
    n_shards: int = 10,
    blocks_per_shard: int = 19600,
    seed: int = 202611,
    plant_needles: bool = True,
) -> dict:
    from datasets import load_dataset

    sidx = int(shard_idx)
    assert 0 <= sidx < int(n_shards), f"Invalid shard_idx={sidx} for n_shards={n_shards}"
    shard_root = _get_shard_root()
    shard_root.mkdir(parents=True, exist_ok=True)
    part_dir = shard_root / f"part_{sidx:02d}"
    done_marker = part_dir / "DONE"
    info_path = part_dir / "part_info.json"
    man_path = part_dir / "manifest.json"
    if done_marker.exists() and info_path.exists() and man_path.exists():
        info = json.loads(info_path.read_text())
        log(f"[SHARD {sidx:02d}] Already completed cleanly ({info['unique_tokens']:,} tok); skipping.")
        return info

    shutil.rmtree(part_dir, ignore_errors=True)
    part_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    W.verify_zero_overlap_pairs()

    model, tok, bos_id, _, nope_mask = W.load_frozen_e2b(device)
    router, ckpt_p = _load_v3_router(out_p, device)
    rot_emb = TQ.FastRandomOrthogonal(router.embed_dim, seed=2026, device=device)

    base_bid = sidx * int(blocks_per_shard)
    needle_map: dict[int, tuple[str, int, str]] = {}
    needle_gt_map: dict[str, int] = {}
    if plant_needles:
        sq_40 = _load_sq40(seed=seed)
        assert len(sq_40) == 40 and len(W.STRICT_ZERO_OVERLAP_PAIRS) == 40
        needle_shards = min(int(n_shards), 10)
        assert 40 % needle_shards == 0, f"Expect needle_shards={needle_shards} dividing 40 cleanly"
        per_sq = 40 // needle_shards

        needles_here: list[tuple[str, int, str]] = []
        for k in range(per_sq):
            qi = sidx * per_sq + k
            needles_here.append(("squad", qi, f"[Passage {qi}]\n{sq_40[qi]['context']}\n"))
        for k in range(per_sq):
            qi = sidx * per_sq + k
            needles_here.append(("para", qi, W.STRICT_ZERO_OVERLAP_PAIRS[qi][1]))

        span = max(1, (int(blocks_per_shard) - 20) // max(1, len(needles_here)))
        for ni, (kind, qi, txt) in enumerate(needles_here):
            gbid = base_bid + 5 + ni * span
            needle_map[gbid] = (kind, qi, txt)
            needle_gt_map[f"{kind}_{qi}"] = int(gbid)

    if sidx < 10:
        parquet_url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/{sidx:03d}_00000.parquet"
    else:
        sub_chunk = (sidx - 10) % 10
        sub_part = 1 + ((sidx - 10) // 10)
        parquet_url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/100BT/{sub_chunk:03d}_{sub_part:05d}.parquet"
    log(f"[SHARD {sidx:02d}] Streaming disjoint Parquet {parquet_url} | base_bid={base_bid:,} n_blks={blocks_per_shard:,} plant_needles={bool(plant_needles)}")
    fw_iter = iter(load_dataset("parquet", data_files=parquet_url, split="train", streaming=True))
    tok_buf: list[int] = []

    def _next_511_chunk() -> list[int]:
        nonlocal tok_buf
        while len(tok_buf) < 511:
            texts = []
            for _ in range(64):
                try:
                    row = next(fw_iter)
                except StopIteration:
                    break
                t = (row.get("text") or "").strip()
                if len(t) >= 80:
                    texts.append(t)
            if not texts:
                break
            for ids in tok(texts, add_special_tokens=False)["input_ids"]:
                tok_buf.extend(ids)
                tok_buf.append(bos_id)
        chunk = tok_buf[:511]
        tok_buf = tok_buf[511:]
        return chunk

    cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=1024)
    store = S25.FlatNVMeKVShardStore(
        part_dir, cache.codecs, shard_max_bytes=(2 << 30 if sidx >= 10 else 1 << 30), k_archive_bits=3,
    )

    n_b = int(blocks_per_shard)
    d_u8_arr = np.empty((n_b, router.n_doc_slots, router.embed_dim // 8), dtype=np.uint8)
    d_means_arr = np.empty((n_b, router.embed_dim), dtype=np.float16)
    d_i8_arr = np.empty((n_b, router.n_doc_slots, router.embed_dim), dtype=np.int8)
    d_sc_arr = np.empty((n_b, router.n_doc_slots), dtype=np.float16)
    token_arr = np.zeros((n_b, 511), dtype=np.uint32)
    blk_lens = np.zeros((n_b,), dtype=np.int16)

    pad_id = int(tok.pad_token_id or 0)
    bs = 32
    unique_tokens = 0
    actual_b = 0
    t_ing0 = time.perf_counter()

    for loc_s in range(0, n_b, bs):
        loc_e = min(n_b, loc_s + bs)
        cur_b = loc_e - loc_s
        seqs: list[list[int]] = []
        g_bids: list[int] = []
        for off in range(cur_b):
            li_idx = loc_s + off
            gbid = base_bid + li_idx
            if gbid in needle_map:
                c_ids = tok.encode(needle_map[gbid][2], add_special_tokens=False)[:511]
            else:
                c_ids = _next_511_chunk()
            if not c_ids:
                break
            seqs.append([bos_id] + c_ids)
            g_bids.append(gbid)
            cl = len(c_ids)
            token_arr[li_idx, :cl] = np.asarray(c_ids, dtype=np.uint32)
            blk_lens[li_idx] = cl
            unique_tokens += cl

        cur_b = len(seqs)
        if cur_b == 0:
            break
        s_max = max(len(x) for x in seqs)
        b_ids = torch.full((cur_b, s_max), pad_id, dtype=torch.long)
        b_mask = torch.zeros((cur_b, s_max), dtype=torch.long)
        lens: list[int] = []
        for r_i, x in enumerate(seqs):
            l = len(x)
            b_ids[r_i, :l] = torch.tensor(x, dtype=torch.long)
            b_mask[r_i, :l] = 1
            lens.append(l)

        b_ids_g = b_ids.to(device, non_blocking=True)
        b_mask_g = b_mask.to(device, non_blocking=True)
        with torch.no_grad():
            feats = S2.extract_batched_l14_features(model, b_ids_g, b_mask_g, nope_mask, return_kv=True)
            dv = router.encode_doc(feats["h_mid"], feats["k_nope"], feats["valid_mask"])
            u8 = S2.quantize_router_1bit(dv, rot_emb).cpu().numpy()
            means_f16 = rot_emb.forward(dv).mean(dim=1).to(torch.float16).cpu().numpy()
            bi8, bsc = S2.quantize_router_int8(dv)
            d_u8_arr[loc_s : loc_s + cur_b] = u8
            d_means_arr[loc_s : loc_s + cur_b] = means_f16
            d_i8_arr[loc_s : loc_s + cur_b] = bi8.cpu().numpy()
            d_sc_arr[loc_s : loc_s + cur_b] = bsc.cpu().numpy()
            store.archive_batch(
                g_bids, feats["kv_global_pre"], lens,
                start_indices=[1 if l > 1 else 0 for l in lens],
            )
        actual_b = loc_s + cur_b
        if (loc_s // bs) % 100 == 0 and actual_b > bs:
            el = time.perf_counter() - t_ing0
            log(f"  [SHARD {sidx:02d}] {actual_b:,}/{n_b:,} blks | {unique_tokens:,} tok | {unique_tokens/max(1e-3,el):,.0f} tok/s | {store.total_bytes_written/float(1<<30):.2f} GiB")

    ingest_s = round(time.perf_counter() - t_ing0, 2)
    store.save_manifest(man_path)
    st_sum = store.stats()
    store.close()

    np.save(part_dir / "d_u8.npy", d_u8_arr[:actual_b])
    np.save(part_dir / "d_means_rot_f16.npy", d_means_arr[:actual_b])
    np.save(part_dir / "d_i8.npy", d_i8_arr[:actual_b])
    np.save(part_dir / "d_sc.npy", d_sc_arr[:actual_b])
    np.save(part_dir / "token_arr.npy", token_arr[:actual_b])
    np.save(part_dir / "blk_lens.npy", blk_lens[:actual_b])

    info = {
        "shard_idx": sidx,
        "parquet_url": parquet_url,
        "plant_needles": bool(plant_needles),
        "gpu": torch.cuda.get_device_name(0),
        "router_ckpt": str(ckpt_p),
        "base_bid": base_bid,
        "n_blocks": int(actual_b),
        "unique_tokens": int(unique_tokens),
        "ingest_s": ingest_s,
        "tok_per_s": round(unique_tokens / max(1.0, ingest_s), 1),
        "store_stats": st_sum,
        "needle_gt_map": needle_gt_map,
        "wall_s": round(time.time() - t0, 1),
    }
    info_path.write_text(json.dumps(info, indent=2))
    done_marker.write_text("ok\n")
    log(f"[SHARD {sidx:02d} DONE] {actual_b:,} blks | {unique_tokens:,} tok in {ingest_s}s ({info['tok_per_s']:,.0f} tok/s) | {st_sum['total_gib_written']} GiB")
    return info


@torch.no_grad()
def eval_100m_merged(
    out_dir: str | Path,
    n_shards: int = 10,
    cleanup_shards: bool = True,
    seed: int = 202611,
    out_filename: str | None = None,
    n_lists: int | None = None,
    n_probe: int | None = None,
) -> dict:
    t_start = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    W.verify_zero_overlap_pairs()

    n_lists_eff = int(n_lists) if n_lists is not None else (1024 if int(n_shards) >= 20 else 512)
    n_probe_eff = int(n_probe) if n_probe is not None else (96 if int(n_shards) >= 20 else 48)
    scale_tag = "100m" if int(n_shards) == 10 else f"{int(n_shards) * 10}m"
    res_name = out_filename or f"stage25_{scale_tag}_nvme_results.json"

    shard_root = _get_shard_root()
    part_dirs = [shard_root / f"part_{i:02d}" for i in range(int(n_shards))]
    for pdir in part_dirs:
        if not (pdir / "DONE").exists() or not (pdir / "manifest.json").exists():
            raise FileNotFoundError(f"Shard not complete at {pdir}")

    hdr_work = Path("/tmp/stage25_100m_hdr")
    shutil.rmtree(hdr_work, ignore_errors=True)

    store = None
    try:
        model, tok, bos_id, eos_ids, nope_mask = W.load_frozen_e2b(device)
        router, ckpt_p = _load_v3_router(out_p, device)
        rot_emb = TQ.FastRandomOrthogonal(router.embed_dim, seed=2026, device=device)

        part_infos = [json.loads((pd / "part_info.json").read_text()) for pd in part_dirs]
        sq_gt_blks: list[set[int]] = [set() for _ in range(40)]
        para_gt_blks: list[set[int]] = [set() for _ in range(40)]
        expected_base = 0
        total_unique_toks = 0
        ingest_wall_sum = 0.0
        for pi in part_infos:
            assert int(pi["base_bid"]) == expected_base, f"Non-contiguous base_bid={pi['base_bid']} != {expected_base}"
            expected_base += int(pi["n_blocks"])
            total_unique_toks += int(pi["unique_tokens"])
            ingest_wall_sum += float(pi["ingest_s"])
            for k, bid in pi["needle_gt_map"].items():
                kind, idx_s = k.split("_", 1)
                qi = int(idx_s)
                if kind == "squad":
                    sq_gt_blks[qi] = {int(bid)}
                else:
                    para_gt_blks[qi] = {int(bid)}

        assert all(sq_gt_blks) and all(para_gt_blks), "Missing planted ground-truth needle block IDs"

        log(f"[{scale_tag.upper()} MERGE] Loading {expected_base:,} blocks ({total_unique_toks:,} unique tok) from {n_shards} shards...")
        t_m0 = time.perf_counter()
        N_tot = int(expected_base)
        d_u8_cpu = np.empty((N_tot, router.n_doc_slots, router.embed_dim // 8), dtype=np.uint8)
        d_means_cpu = np.empty((N_tot, router.embed_dim), dtype=np.float16)
        d_i8_np = np.empty((N_tot, router.n_doc_slots, router.embed_dim), dtype=np.int8)
        d_sc_np = np.empty((N_tot, router.n_doc_slots), dtype=np.float16)
        token_arr = np.empty((N_tot, 511), dtype=np.uint32)
        blk_lens = np.empty((N_tot,), dtype=np.int16)
        off = 0
        for pd, pi in zip(part_dirs, part_infos):
            nb = int(pi["n_blocks"])
            d_u8_cpu[off : off + nb] = np.load(pd / "d_u8.npy")
            d_means_cpu[off : off + nb] = np.load(pd / "d_means_rot_f16.npy")
            d_i8_np[off : off + nb] = np.load(pd / "d_i8.npy")
            d_sc_np[off : off + nb] = np.load(pd / "d_sc.npy")
            token_arr[off : off + nb] = np.load(pd / "token_arr.npy")
            blk_lens[off : off + nb] = np.load(pd / "blk_lens.npy")
            off += nb
        d_i8_cpu = torch.from_numpy(d_i8_np)
        d_sc_cpu = torch.from_numpy(d_sc_np)

        d_u8_gpu = torch.from_numpy(d_u8_cpu).to(device)
        d_means_gpu = torch.from_numpy(d_means_cpu).to(device)
        del d_u8_cpu, d_means_cpu

        t_ivf0 = time.perf_counter()
        ivf_idx = S2.TwoLevelIVFRouterIndex.from_1bit_and_means(
            d_u8_gpu, d_means_gpu, n_lists=n_lists_eff, n_iters=6, sample_n=65536,
        )
        ivf_build_s = round(time.perf_counter() - t_ivf0, 2)
        ivf_idx_mib = ivf_idx.memory_mib()
        del d_means_gpu
        gc.collect()
        torch.cuda.empty_cache()

        tlb = H1B.NativeGemmaTokenTLB(token_arr, top_rare_per_block=64)
        tlb_mib = tlb.index_mib
        tlb_build_s = tlb.build_s
        merge_s = round(time.perf_counter() - t_m0, 2)
        log(f"[{scale_tag.upper()} INDEX READY] {expected_base:,} blks in {merge_s}s | IVF VRAM={ivf_idx_mib} MiB (build={ivf_build_s}s, lists={n_lists_eff}, probe={n_probe_eff}) | BM25 TLB={tlb_mib} MiB (build={tlb_build_s}s)")

        cascade = S25.TwoStageCascadeRouter(
            d_u8_gpu, d_i8_cpu, d_sc_cpu, rot_emb, bm25_tlb=tlb, ivf_index=ivf_idx, n_probe=n_probe_eff,
        )

        sq_40 = _load_sq40(seed=seed)
        sq_q_pack = W.encode_queries_features(model, router, tok, [it["question"] for it in sq_40], bos_id, nope_mask, 64, 40, device)
        suite_a = cascade.evaluate_modes(sq_q_pack["q_vecs"], sq_q_pack["q_tok_lists"], sq_gt_blks, k_coarse=512, top_k=16)

        para_qs = [pq for pq, _ in W.STRICT_ZERO_OVERLAP_PAIRS]
        para_q_pack = W.encode_queries_features(model, router, tok, para_qs, bos_id, nope_mask, 64, 40, device)
        suite_b = cascade.evaluate_modes(para_q_pack["q_vecs"], para_q_pack["q_tok_lists"], para_gt_blks, k_coarse=512, top_k=16)

        log(
            f"  [{scale_tag.upper()} SUITE A SQuAD] bm25={suite_a['modes']['native_bm25']['r16_pct']}% | 1bit={suite_a['modes']['v3_1bit_vram']['r16_pct']}% | "
            f"ivf_cas_i8={suite_a['modes']['v3_cascade_1bit_to_int8']['r16_pct']}% | ivf_cas_rrf={suite_a['modes']['v3_cascade_hybrid_rrf']['r16_pct']}%"
        )
        log(
            f"  [{scale_tag.upper()} SUITE B 0-KW ] bm25={suite_b['modes']['native_bm25']['r16_pct']}% | 1bit={suite_b['modes']['v3_1bit_vram']['r16_pct']}% | "
            f"ivf_cas_i8={suite_b['modes']['v3_cascade_1bit_to_int8']['r16_pct']}% | ivf_cas_rrf={suite_b['modes']['v3_cascade_hybrid_rrf']['r16_pct']}%"
        )

        # Free brute-force d_u8/d_i8 no longer needed once Suite C reads top4
        top4_lists = suite_a["top4_cascade_hybrid_rrf"]
        del d_u8_gpu, d_i8_cpu, d_sc_cpu, ivf_idx, cascade, tlb
        gc.collect()
        torch.cuda.empty_cache()

        cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=2560)
        store = S25.FlatNVMeKVShardStore.from_multi_part_dirs(part_dirs, cache.codecs, work_dir=hdr_work, k_archive_bits=3)
        store_summary = store.stats()

        sentinel = "<<<SQ_SLOT>>>"
        shell = f"Answer using ONLY the exact short span from the archive below.\n--- ARCHIVE ---\n{sentinel}"
        try:
            shell_txt = tok.apply_chat_template([{"role": "user", "content": shell}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
        except TypeError:
            shell_txt = tok.apply_chat_template([{"role": "user", "content": shell}], tokenize=False, add_generation_prompt=False)
        pre_txt, _ = shell_txt.split(sentinel, 1)
        hdr_ids = tok.encode(pre_txt, add_special_tokens=False)
        if not hdr_ids or hdr_ids[0] != bos_id:
            hdr_ids = [bos_id] + hdr_ids
        h_tens = torch.tensor([hdr_ids], dtype=torch.long, device=device)
        h_feat = S2.extract_batched_l14_features(model, h_tens, torch.ones_like(h_tens), nope_mask, return_kv=True)
        store.archive_single(-1, h_feat["kv_global_pre"], row_idx=0, valid_len=len(hdr_ids), start_idx=0)

        try:
            close_txt = tok.apply_chat_template([{"role": "user", "content": "Q_HERE"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            close_txt = tok.apply_chat_template([{"role": "user", "content": "Q_HERE"}], tokenize=False, add_generation_prompt=True)
        c_pre, c_post = close_txt.split("Q_HERE", 1)

        qa = {
            "top4_hits": 0,
            "closed_book": {"em": 0, "sub": 0, "f1": [], "lat_ms": []},
            "nvme_kv_page_in": {"em": 0, "sub": 0, "f1": [], "disk_ms": [], "page_in_ms": [], "q_gen_ms": [], "tot_ms": [], "paged_tokens": []},
            "raw_text_reprefill": {"em": 0, "sub": 0, "f1": [], "tot_ms": []},
            "hit_sub": {"n": 0, "nvme_em": 0, "nvme_sub": 0, "or_em": 0, "or_sub": 0},
        }
        for qi, it in enumerate(sq_40):
            qtxt, gts, top4 = it["question"], it["answers"], top4_lists[qi]
            gt_bid = next(iter(sq_gt_blks[qi]))
            is_hit = (gt_bid in top4)
            qa["top4_hits"] += int(is_hit)

            cb_raw = tok.encode(f"{c_pre}Answer concisely in as few words as possible.\nQuestion: {qtxt}{c_post}", add_special_tokens=False)
            if not cb_raw or cb_raw[0] != bos_id:
                cb_raw = [bos_id] + cb_raw
            cb_ids = torch.tensor([cb_raw], dtype=torch.long, device=device)
            t0 = time.perf_counter()
            cb_res = TTQ.chunked_prefill_and_generate_triton(model, cb_ids, chunk_size=512, max_new_tokens=20, eos_ids=eos_ids, use_bf16_dot=True)
            cb_ms = (time.perf_counter() - t0) * 1000.0
            em, sub, f1 = W._score_squad_pred(tok.decode(cb_res["generated_ids"], skip_special_tokens=True).strip(), gts)
            qa["closed_book"]["em"] += int(em); qa["closed_book"]["sub"] += int(sub)
            qa["closed_book"]["f1"].append(f1); qa["closed_book"]["lat_ms"].append(cb_ms)

            q_suf = f"\n--- END ARCHIVE ---\n\nQuestion: {qtxt}\nConcise exact answer:{c_post}"
            q_suf_ids = torch.tensor([tok.encode(q_suf, add_special_tokens=False)], dtype=torch.long, device=device)

            p_info = store.page_in_blocks_to_triton_cache(model, [-1] + top4, cache)
            t_q0 = time.perf_counter()
            kv_res = TTQ.generate_from_cache_triton(model, cache, q_suf_ids, max_new_tokens=20, eos_ids=eos_ids, chunk_size=512, use_bf16_dot=True)
            q_gen_ms = (time.perf_counter() - t_q0) * 1000.0
            kv_em, kv_sub, kv_f1 = W._score_squad_pred(tok.decode(kv_res["generated_ids"], skip_special_tokens=True).strip(), gts)
            qa["nvme_kv_page_in"]["em"] += int(kv_em); qa["nvme_kv_page_in"]["sub"] += int(kv_sub)
            qa["nvme_kv_page_in"]["f1"].append(kv_f1)
            qa["nvme_kv_page_in"]["disk_ms"].append(p_info["disk_read_ms"])
            qa["nvme_kv_page_in"]["page_in_ms"].append(p_info["page_in_ms"])
            qa["nvme_kv_page_in"]["q_gen_ms"].append(q_gen_ms)
            qa["nvme_kv_page_in"]["tot_ms"].append(p_info["disk_read_ms"] + p_info["page_in_ms"] + q_gen_ms)
            qa["nvme_kv_page_in"]["paged_tokens"].append(p_info["paged_tokens"])

            oracle_seq = list(hdr_ids)
            for bid in top4:
                oracle_seq.extend(token_arr[bid, : int(blk_lens[bid])].tolist())
            oracle_seq.extend(q_suf_ids[0].tolist())
            or_tens = torch.tensor([oracle_seq], dtype=torch.long, device=device)
            t_o0 = time.perf_counter()
            or_res = TTQ.chunked_prefill_and_generate_triton(model, or_tens, chunk_size=512, max_new_tokens=20, eos_ids=eos_ids, use_bf16_dot=True)
            or_ms = (time.perf_counter() - t_o0) * 1000.0
            or_em, or_sub, or_f1 = W._score_squad_pred(tok.decode(or_res["generated_ids"], skip_special_tokens=True).strip(), gts)
            qa["raw_text_reprefill"]["em"] += int(or_em); qa["raw_text_reprefill"]["sub"] += int(or_sub)
            qa["raw_text_reprefill"]["f1"].append(or_f1); qa["raw_text_reprefill"]["tot_ms"].append(or_ms)

            if is_hit:
                qa["hit_sub"]["n"] += 1
                qa["hit_sub"]["nvme_em"] += int(kv_em); qa["hit_sub"]["nvme_sub"] += int(kv_sub)
                qa["hit_sub"]["or_em"] += int(or_em); qa["hit_sub"]["or_sub"] += int(or_sub)

            if (qi + 1) % 10 == 0 or (qi + 1) == len(sq_40):
                log(f"    [{scale_tag.upper()} QA {qi+1}/{len(sq_40)}] top4={qa['top4_hits']} | nvme_sub={qa['nvme_kv_page_in']['sub']} | oracle_sub={qa['raw_text_reprefill']['sub']}")
    finally:
        if store is not None:
            store.cleanup()
        else:
            shutil.rmtree(hdr_work, ignore_errors=True)
        if cleanup_shards:
            log(f"Cleaning up {scale_tag.upper()} shard directory {shard_root}...")
            shutil.rmtree(shard_root, ignore_errors=True)

    nq = float(len(sq_40))
    nh = max(1, qa["hit_sub"]["n"])
    nvme_key = f"nvme_{scale_tag}_flat_kv_page_in"
    suite_c = {
        "n_questions": len(sq_40),
        "ivf_cascade_rrf_top4_recall_pct": round(100.0 * qa["top4_hits"] / nq, 1),
        "closed_book": {
            "em_pct": round(100.0 * qa["closed_book"]["em"] / nq, 1),
            "sub_pct": round(100.0 * qa["closed_book"]["sub"] / nq, 1),
            "f1_pct": round(100.0 * statistics.mean(qa["closed_book"]["f1"]), 1),
            "median_ms": round(statistics.median(qa["closed_book"]["lat_ms"]), 1),
        },
        nvme_key: {
            "em_pct": round(100.0 * qa["nvme_kv_page_in"]["em"] / nq, 1),
            "sub_pct": round(100.0 * qa["nvme_kv_page_in"]["sub"] / nq, 1),
            "f1_pct": round(100.0 * statistics.mean(qa["nvme_kv_page_in"]["f1"]), 1),
            "median_disk_ms": round(statistics.median(qa["nvme_kv_page_in"]["disk_ms"]), 2),
            "median_page_in_ms": round(statistics.median(qa["nvme_kv_page_in"]["page_in_ms"]), 1),
            "median_q_gen_ms": round(statistics.median(qa["nvme_kv_page_in"]["q_gen_ms"]), 1),
            "median_total_ms": round(statistics.median(qa["nvme_kv_page_in"]["tot_ms"]), 1),
            "median_paged_tokens": int(statistics.median(qa["nvme_kv_page_in"]["paged_tokens"])),
        },
        "raw_text_reprefill_oracle": {
            "em_pct": round(100.0 * qa["raw_text_reprefill"]["em"] / nq, 1),
            "sub_pct": round(100.0 * qa["raw_text_reprefill"]["sub"] / nq, 1),
            "f1_pct": round(100.0 * statistics.mean(qa["raw_text_reprefill"]["f1"]), 1),
            "median_total_ms": round(statistics.median(qa["raw_text_reprefill"]["tot_ms"]), 1),
        },
        "on_top4_retrieved_subset": {
            "n": qa["hit_sub"]["n"],
            "nvme_kv_em_pct": round(100.0 * qa["hit_sub"]["nvme_em"] / nh, 1),
            "nvme_kv_sub_pct": round(100.0 * qa["hit_sub"]["nvme_sub"] / nh, 1),
            "oracle_em_pct": round(100.0 * qa["hit_sub"]["or_em"] / nh, 1),
            "oracle_sub_pct": round(100.0 * qa["hit_sub"]["or_sub"] / nh, 1),
        },
    }

    for su in (suite_a, suite_b):
        su.pop("top4_cascade_hybrid_rrf", None)
        su.pop("top4_cascade_1bit_to_int8", None)

    results = {
        "stage": f"stage25_{scale_tag}_real_unique_ivf_flat_nvme",
        "k_archive_bits": 3,
        "rrf_mode": "zero_and_idf_gated_1_1_k15",
        "ivf_stage_a": {
            "n_lists": n_lists_eff,
            "n_probe": n_probe_eff,
            "k_coarse": 512,
            "build_s": ivf_build_s,
            "vram_mib": ivf_idx_mib,
        },
        "tlb_bm25": {"index_mib": tlb_mib, "build_s": tlb_build_s},
        "needle_placement": (
            "uniform_10_shards_0_to_195999"
            if int(n_shards) == 10
            else "blocks_0_to_195999_in_permutation_invariant_ivf_tlb"
        ),
        "gpu": torch.cuda.get_device_name(0),
        "router_ckpt": str(ckpt_p),
        "n_shards": int(n_shards),
        "actual_blocks": int(expected_base),
        "actual_unique_tokens": int(total_unique_toks),
        "total_gpu_ingest_s_sum": round(ingest_wall_sum, 1),
        "merge_and_index_s": merge_s,
        "flat_nvme_store": store_summary,
        "shard_gpus": [pi.get("gpu") for pi in part_infos],
        f"suite_a_squad_in_{scale_tag}": suite_a,
        f"suite_b_zero_kw_para_in_{scale_tag}": suite_b,
        f"suite_c_{scale_tag}_nvme_kv_qa": suite_c,
        "eval_wall_s": round(time.time() - t_start, 1),
    }
    res_p = out_p / res_name
    res_p.write_text(json.dumps(results, indent=2))
    log(
        f"[{scale_tag.upper()} DONE] {total_unique_toks:,} unique tok ({store_summary['total_gib_written']} GiB) | "
        f"SQuAD top4={suite_c['ivf_cascade_rrf_top4_recall_pct']}% | nvme={suite_c[nvme_key]['sub_pct']}% "
        f"(disk={suite_c[nvme_key]['median_disk_ms']}ms) | eval_wall={results['eval_wall_s']}s"
    )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ingest", "eval"], required=True)
    ap.add_argument("--out-dir", default="/tmp/stage25_100m_out")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=10)
    ap.add_argument("--blocks-per-shard", type=int, default=19600)
    ap.add_argument("--no-cleanup", action="store_true")
    ap.add_argument("--no-needles", action="store_true")
    ap.add_argument("--out-filename", default=None)
    ap.add_argument("--n-lists", type=int, default=None)
    ap.add_argument("--n-probe", type=int, default=None)
    args = ap.parse_args()
    if args.mode == "ingest":
        ingest_100m_shard(
            args.out_dir,
            shard_idx=args.shard_idx,
            n_shards=args.n_shards,
            blocks_per_shard=args.blocks_per_shard,
            plant_needles=not args.no_needles,
        )
    else:
        eval_100m_merged(
            args.out_dir,
            n_shards=args.n_shards,
            cleanup_shards=not args.no_cleanup,
            out_filename=args.out_filename,
            n_lists=args.n_lists,
            n_probe=args.n_probe,
        )


if __name__ == "__main__":
    main()
