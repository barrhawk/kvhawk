#!/usr/bin/env python3
"""Stage 2.5 GPU Worker:
  1. `run_v3_router`: Contrastive Native L14 Router v3 with Straight-Through Estimator (STE) 1-bit loss
     + multi-domain training (`MS-MARCO`, `NQ`, `SQuAD-train`, `PubMedQA`, `SciQ`, `CodeSearchNet`)
     preserving strict disjoint evaluation on `NQ-10K`, `SciFact OOD`, `40-pair 0-KW Para`, `SQuAD-val`,
     and `1B-token` IVF index, using the new `FlatNVMeKVShardStore` (`os.pread`).
  2. `run_10m_nvme_benchmark`: Live ingestion of `10,000,000` REAL unique tokens (`HuggingFaceFW/fineweb-edu`
     + buried `SQuAD-val` + `0-KW Para` blocks) into flat binary 3-bit TurboQuant NVMe shards (`972 B/tok`),
     evaluated with 2-Stage Cascade Routing (`1-bit VRAM` -> `INT8 + BM25 RAM`) and live `os.pread`
     zero-re-prefill Stage-1 Fused Triton Attention QA.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import stage2_nope_kv_router as S2
import stage25_flat_nvme_kv as S25
import triton_turboquant_attn as TTQ
import worker_stage2_nope_router as W


def log(msg: str):
    W.log(msg)


# ---------------------------------------------------------------------------
# Part A: Router v3 (STE 1-Bit + Multi-Domain Disjoint Training + Flat Eval 3)
# ---------------------------------------------------------------------------
def load_v3_multidomain_train(seed: int = 202611) -> dict[str, list[tuple[str, str]]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    log("Loading disjoint multi-domain v3 training sets (SQuAD-train, PubMedQA, SciQ, CodeSearchNet)...")

    sq_tr_ds = load_dataset("rajpurkar/squad", split="train")
    train_squad: list[tuple[str, str]] = []
    seen_sq: set[str] = set()
    all_sq_tr = list(sq_tr_ds)
    rng.shuffle(all_sq_tr)
    for r in all_sq_tr:
        q = (r.get("question") or "").strip()
        c = (r.get("context") or "").strip()
        if q and c and q not in seen_sq:
            seen_sq.add(q)
            train_squad.append((q, c))
            if len(train_squad) >= 12_000:
                break

    pm_ds = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train", streaming=True)
    train_pubmed: list[tuple[str, str]] = []
    for r in pm_ds:
        q = (r.get("question") or "").strip()
        ctxs = (r.get("context") or {}).get("contexts") or []
        doc = " ".join(str(x).strip() for x in ctxs if str(x).strip())
        if q and doc:
            train_pubmed.append((q, doc))
            if len(train_pubmed) >= 12_000:
                break

    sciq_ds = load_dataset("allenai/sciq", split="train")
    train_sciq: list[tuple[str, str]] = []
    for r in sciq_ds:
        q = (r.get("question") or "").strip()
        sup = (r.get("support") or "").strip()
        if q and sup:
            train_sciq.append((q, sup))

    code_ds = load_dataset("sentence-transformers/codesearchnet", "pair", split="train", streaming=True)
    train_code: list[tuple[str, str]] = []
    for r in code_ds:
        cm = (r.get("comment") or "").strip()
        cd = (r.get("code") or "").strip()
        if len(cm) >= 12 and len(cd) >= 24:
            train_code.append((cm, cd))
            if len(train_code) >= 10_000:
                break

    log(
        f"v3 multi-domain train ready | squad_tr={len(train_squad):,} | pubmedqa={len(train_pubmed):,} "
        f"| sciq={len(train_sciq):,} | codesearchnet={len(train_code):,}"
    )
    return {
        "train_squad": train_squad,
        "train_pubmed": train_pubmed,
        "train_sciq": train_sciq,
        "train_code": train_code,
    }


def train_stage2_v3_router(
    model,
    tok,
    bos_id: int,
    nope_mask: torch.Tensor,
    train_ms: list[tuple[str, str, str]],
    train_nq: list[tuple[str, str]],
    extra_domains: dict[str, list[tuple[str, str]]],
    device: torch.device,
    steps: int = 500,
    batch_size: int = 128,
    micro_batch_size: int = 64,
    max_doc_len: int = 192,
    max_q_len: int = 48,
    ste_1bit_weight: float = 0.35,
    seed: int = 2026,
) -> tuple[S2.NativeL14MultiVectorRouter, list[dict]]:
    rng = random.Random(seed)
    tm = W.YD.get_text_model(model)
    hidden_dim = int(tm.config.hidden_size)
    nope_dim = int(nope_mask.sum().item())

    router = S2.NativeL14MultiVectorRouter(
        hidden_dim=hidden_dim,
        nope_dim=nope_dim,
        mlp_dim=512,
        pool_dim=256,
        embed_dim=128,
        n_doc_slots=4,
        n_query_slots=2,
    ).to(device)
    rot_emb = TQ.FastRandomOrthogonal(router.embed_dim, seed=2026, device=device)

    opt = torch.optim.AdamW(router.parameters(), lr=5e-4, weight_decay=1e-2)
    warmup = min(40, steps // 5)

    def _lr_scale(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(max(1, warmup))
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_scale)

    def _extract_micro(b_ids: torch.LongTensor, b_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = b_ids.shape[0]
        if n <= micro_batch_size:
            f = S2.extract_batched_l14_features(model, b_ids, b_mask, nope_mask, return_kv=False)
            return f["h_mid"], f["k_nope"].to(f["h_mid"].dtype), f["valid_mask"]
        hs, ks, ms = [], [], []
        for s0 in range(0, n, micro_batch_size):
            e0 = min(n, s0 + micro_batch_size)
            f = S2.extract_batched_l14_features(model, b_ids[s0:e0], b_mask[s0:e0], nope_mask, return_kv=False)
            hs.append(f["h_mid"])
            ks.append(f["k_nope"].to(f["h_mid"].dtype))
            ms.append(f["valid_mask"])
        return torch.cat(hs, dim=0), torch.cat(ks, dim=0), torch.cat(ms, dim=0)

    train_sq = extra_domains["train_squad"]
    train_pm = extra_domains["train_pubmed"]
    train_sc = extra_domains["train_sciq"]
    train_cd = extra_domains["train_code"]

    n_ms = max(1, int(round(batch_size * 45 / 128)))
    n_nq = max(1, int(round(batch_size * 26 / 128)))
    n_sq = max(1, int(round(batch_size * 19 / 128)))
    n_pm = max(1, int(round(batch_size * 19 / 128)))
    n_sc = max(1, int(round(batch_size * 13 / 128)))
    n_cd = max(0, batch_size - (n_ms + n_nq + n_sq + n_pm + n_sc))

    history: list[dict] = []
    t0 = time.perf_counter()
    router.train()

    for st in range(1, steps + 1):
        queries: list[str] = []
        pos_docs: list[str] = []
        hard_docs: list[str] = []

        for _ in range(n_ms):
            q, p, h = train_ms[rng.randrange(len(train_ms))]
            queries.append(q); pos_docs.append(p); hard_docs.append(h)
        for _ in range(n_nq):
            q, a = train_nq[rng.randrange(len(train_nq))]
            queries.append(q); pos_docs.append(a)
        for _ in range(n_sq):
            q, c = train_sq[rng.randrange(len(train_sq))]
            queries.append(q); pos_docs.append(c)
        for _ in range(n_pm):
            q, d = train_pm[rng.randrange(len(train_pm))]
            queries.append(q); pos_docs.append(d)
        for _ in range(n_sc):
            q, s_txt = train_sc[rng.randrange(len(train_sc))]
            queries.append(q); pos_docs.append(s_txt)
        for _ in range(n_cd):
            q, cd = train_cd[rng.randrange(len(train_cd))]
            queries.append(q); pos_docs.append(cd)

        q_ids, q_mask = W.tokenize_batch(tok, queries, bos_id=bos_id, max_len=max_q_len, device=device)
        d_ids, d_mask = W.tokenize_batch(tok, pos_docs, bos_id=bos_id, max_len=max_doc_len, device=device)
        h_ids, h_mask = W.tokenize_batch(tok, hard_docs, bos_id=bos_id, max_len=max_doc_len, device=device)

        with torch.no_grad():
            qh, qk, qvm = _extract_micro(q_ids, q_mask)
            dh, dk, dvm = _extract_micro(d_ids, d_mask)
            hh, hk, hvm = _extract_micro(h_ids, h_mask)

        opt.zero_grad()
        q_vecs = router.encode_query(qh, qk, qvm)
        d_pos = router.encode_doc(dh, dk, dvm)
        d_hard = router.encode_doc(hh, hk, hvm)

        loss, info = router.compute_contrastive_loss(
            q_vecs, d_pos, d_hard=d_hard, mem_queue=None, div_weight=0.05,
            rot_emb=rot_emb, ste_1bit_weight=ste_1bit_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        opt.step()
        sched.step()

        if st == 1 or st % 50 == 0 or st == steps:
            el = time.perf_counter() - t0
            row = {"step": st, "elapsed_s": round(el, 1), **{k: round(v, 4) for k, v in info.items()}}
            history.append(row)
            log(
                f"  [V3 TRAIN {st:4d}/{steps}] nce={info['loss_nce']:.3f} (1bit={info['loss_nce_1bit']:.3f}) | "
                f"div={info['loss_div']:.4f} | acc={info['inbatch_acc']*100:5.1f}% | scale={info['logit_scale']:.1f} | {el:.1f}s"
            )

    router.eval()
    return router, history


@torch.no_grad()
def _score_cascade_matrix(
    corp_pack: dict,
    q_pack: dict,
    k_coarse: int = 256,
) -> tuple[torch.Tensor, float]:
    d_u8 = corp_pack["d_u8"]
    d_i8_cpu = corp_pack["d_i8"].cpu()
    d_sc_cpu = corp_pack["d_sc"].cpu()
    rot_emb = corp_pack["rot_emb"]
    q_vecs = q_pack["q_vecs"]
    dev = d_u8.device
    Q, N = q_vecs.shape[0], d_u8.shape[0]
    kc = min(int(k_coarse), N)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    sc_1bit = S2.score_router_1bit(q_vecs, d_u8, rot_emb, chunk_n=16384)
    cands = torch.topk(sc_1bit, k=kc, dim=-1).indices  # (Q, kc)

    # Gather Host RAM INT8 descriptors and score exact MaxSim per query
    sc_full = torch.full((Q, N), -1e9, dtype=torch.float32, device=dev)
    cands_cpu = cands.cpu()
    for qi in range(Q):
        idx_cpu = cands_cpu[qi]
        sub_i8 = d_i8_cpu[idx_cpu].to(dev)
        sub_sc = d_sc_cpu[idx_cpu].to(dev)
        sc_sub = S2.score_router_int8(q_vecs[qi : qi + 1], sub_i8, sub_sc, chunk_n=kc)[0]
        sc_full[qi, cands[qi]] = sc_sub
    if dev.type == "cuda":
        torch.cuda.synchronize()
    avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, Q)
    return sc_full, avg_ms


def evaluate_v3_all_modes(
    name: str,
    corp_pack: dict,
    q_pack: dict,
    gt_lists: list[set[int]],
    tlb: H1B.NativeGemmaTokenTLB,
    device: torch.device,
    slice_indices: dict[str, list[int]] | None = None,
) -> dict:
    res = W.evaluate_all_5_retrievers(name, corp_pack, q_pack, gt_lists, tlb, device, slice_indices=slice_indices)
    sc_cas, cas_ms = _score_cascade_matrix(corp_pack, q_pack, k_coarse=256)
    m_cas = W._eval_retrieval_metrics(sc_cas, gt_lists)
    m_cas["avg_query_ms"] = round(cas_ms, 3)
    res["retrievers"]["stage2_cascade_1bit_to_int8"] = m_cas
    if slice_indices:
        for sname, idxs in slice_indices.items():
            res["slices"][sname]["stage2_cascade_1bit_to_int8"] = W._eval_retrieval_metrics(sc_cas, gt_lists, q_indices=idxs)
    return res


@torch.no_grad()
def run_v3_squad_flat_eval(
    model,
    router: S2.NativeL14MultiVectorRouter,
    tok,
    bos_id: int,
    eos_ids: set[int],
    nope_mask: torch.Tensor,
    sq_docs: list[str],
    sq_40: list[dict],
    device: torch.device,
    store_dir: str = "/tmp/stage25_squad_flat_store",
) -> dict:
    log("Running v3 Eval 3 (SQuAD Flat-Binary os.pread NVMe 3-Bit KV Page-In vs Re-Prefill)...")
    cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=2048)
    shutil.rmtree(store_dir, ignore_errors=True)
    store = S25.FlatNVMeKVShardStore(store_dir, cache.codecs)

    try:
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

        N = len(sq_docs)
        doc_raw_toks: list[list[int]] = []
        d_vecs = torch.empty((N, router.n_doc_slots, router.embed_dim), dtype=torch.float32, device=device)
        t_arch0 = time.perf_counter()
        formatted_docs = [f"[Passage {i}]\n{d}\n" for i, d in enumerate(sq_docs)]
        for s in range(0, N, 32):
            e = min(N, s + 32)
            b_ids, b_mask = W.tokenize_batch(tok, formatted_docs[s:e], bos_id=bos_id, max_len=384, device=device)
            feats = S2.extract_batched_l14_features(model, b_ids, b_mask, nope_mask, return_kv=True)
            d_vecs[s:e] = router.encode_doc(feats["h_mid"], feats["k_nope"], feats["valid_mask"])
            lens = b_mask.sum(dim=1).cpu().tolist()
            starts = [1 if l > 1 else 0 for l in lens]
            ids_cpu = b_ids.cpu().tolist()
            for row_i, (s0, l) in enumerate(zip(starts, lens)):
                doc_raw_toks.append(ids_cpu[row_i][s0:l])
            store.archive_batch(list(range(s, e)), feats["kv_global_pre"], lens, start_indices=starts)
        archive_s = round(time.perf_counter() - t_arch0, 2)

        d_i8, d_sc = S2.quantize_router_int8(d_vecs)
        q_pack = W.encode_queries_features(model, router, tok, [it["question"] for it in sq_40], bos_id, nope_mask, 64, 32, device)
        sc_mat = S2.score_router_int8(q_pack["q_vecs"], d_i8, d_sc, chunk_n=2048)
        top4_lists = torch.topk(sc_mat, k=4, dim=-1).indices.cpu().tolist()

        stats = {
            "n_corpus_docs": N,
            "archive_1k_kv_s": archive_s,
            "store_stats": store.stats(),
            "n_questions": len(sq_40),
            "top4_retrieval_hits": 0,
            "nvme_kv_page_in": {"em": 0, "sub": 0, "f1": [], "disk_ms": [], "page_in_ms": [], "q_gen_ms": [], "tot_ms": [], "paged_tokens": []},
            "raw_text_reprefill": {"em": 0, "sub": 0, "f1": [], "tot_ms": []},
            "top4_hit_subset": {"nvme_em": 0, "nvme_sub": 0, "oracle_em": 0, "oracle_sub": 0, "n": 0},
        }
        for qi, it in enumerate(sq_40):
            qtxt, gts, top4 = it["question"], it["answers"], top4_lists[qi]
            is_hit = (it["gt_doc_id"] in top4)
            stats["top4_retrieval_hits"] += int(is_hit)

            q_suffix = f"\n--- END ARCHIVE ---\n\nQuestion: {qtxt}\nConcise exact answer:{c_post}"
            q_suf_ids = torch.tensor([tok.encode(q_suffix, add_special_tokens=False)], dtype=torch.long, device=device)

            p_info = store.page_in_blocks_to_triton_cache(model, [-1] + top4, cache)
            t_q0 = time.perf_counter()
            kv_res = TTQ.generate_from_cache_triton(model, cache, q_suf_ids, max_new_tokens=20, eos_ids=eos_ids, chunk_size=512, use_bf16_dot=True)
            q_gen_ms = (time.perf_counter() - t_q0) * 1000.0
            kv_pred = tok.decode(kv_res["generated_ids"], skip_special_tokens=True).strip()
            kv_em, kv_sub, kv_f1 = W._score_squad_pred(kv_pred, gts)
            stats["nvme_kv_page_in"]["em"] += int(kv_em)
            stats["nvme_kv_page_in"]["sub"] += int(kv_sub)
            stats["nvme_kv_page_in"]["f1"].append(kv_f1)
            stats["nvme_kv_page_in"]["disk_ms"].append(p_info["disk_read_ms"])
            stats["nvme_kv_page_in"]["page_in_ms"].append(p_info["page_in_ms"])
            stats["nvme_kv_page_in"]["q_gen_ms"].append(q_gen_ms)
            stats["nvme_kv_page_in"]["tot_ms"].append(p_info["disk_read_ms"] + p_info["page_in_ms"] + q_gen_ms)
            stats["nvme_kv_page_in"]["paged_tokens"].append(p_info["paged_tokens"])

            oracle_seq = list(hdr_ids)
            for bid in top4:
                oracle_seq.extend(doc_raw_toks[bid])
            oracle_seq.extend(q_suf_ids[0].tolist())
            or_tens = torch.tensor([oracle_seq], dtype=torch.long, device=device)
            t_o0 = time.perf_counter()
            or_res = TTQ.chunked_prefill_and_generate_triton(model, or_tens, chunk_size=512, max_new_tokens=20, eos_ids=eos_ids, use_bf16_dot=True)
            or_ms = (time.perf_counter() - t_o0) * 1000.0
            or_pred = tok.decode(or_res["generated_ids"], skip_special_tokens=True).strip()
            or_em, or_sub, or_f1 = W._score_squad_pred(or_pred, gts)
            stats["raw_text_reprefill"]["em"] += int(or_em)
            stats["raw_text_reprefill"]["sub"] += int(or_sub)
            stats["raw_text_reprefill"]["f1"].append(or_f1)
            stats["raw_text_reprefill"]["tot_ms"].append(or_ms)

            if is_hit:
                stats["top4_hit_subset"]["n"] += 1
                stats["top4_hit_subset"]["nvme_em"] += int(kv_em)
                stats["top4_hit_subset"]["nvme_sub"] += int(kv_sub)
                stats["top4_hit_subset"]["oracle_em"] += int(or_em)
                stats["top4_hit_subset"]["oracle_sub"] += int(or_sub)

            if (qi + 1) % 10 == 0 or (qi + 1) == len(sq_40):
                log(f"    v3 SQuAD {qi+1}/{len(sq_40)} | top4={stats['top4_retrieval_hits']} | nvme_sub={stats['nvme_kv_page_in']['sub']} | oracle_sub={stats['raw_text_reprefill']['sub']}")
    finally:
        store.cleanup()

    nq = float(len(sq_40))
    nh = max(1, stats["top4_hit_subset"]["n"])
    return {
        "n_corpus_docs": N,
        "archive_1k_kv_s": stats["archive_1k_kv_s"],
        "store_stats": stats["store_stats"],
        "n_questions": len(sq_40),
        "stage2_top4_recall_pct": round(100.0 * stats["top4_retrieval_hits"] / nq, 1),
        "nvme_kv_page_in": {
            "em_pct": round(100.0 * stats["nvme_kv_page_in"]["em"] / nq, 1),
            "sub_pct": round(100.0 * stats["nvme_kv_page_in"]["sub"] / nq, 1),
            "f1_pct": round(100.0 * statistics.mean(stats["nvme_kv_page_in"]["f1"]), 1),
            "median_disk_ms": round(statistics.median(stats["nvme_kv_page_in"]["disk_ms"]), 2),
            "median_page_in_ms": round(statistics.median(stats["nvme_kv_page_in"]["page_in_ms"]), 1),
            "median_q_gen_ms": round(statistics.median(stats["nvme_kv_page_in"]["q_gen_ms"]), 1),
            "median_total_ms": round(statistics.median(stats["nvme_kv_page_in"]["tot_ms"]), 1),
            "median_paged_tokens": int(statistics.median(stats["nvme_kv_page_in"]["paged_tokens"])),
        },
        "raw_text_reprefill": {
            "em_pct": round(100.0 * stats["raw_text_reprefill"]["em"] / nq, 1),
            "sub_pct": round(100.0 * stats["raw_text_reprefill"]["sub"] / nq, 1),
            "f1_pct": round(100.0 * statistics.mean(stats["raw_text_reprefill"]["f1"]), 1),
            "median_total_ms": round(statistics.median(stats["raw_text_reprefill"]["tot_ms"]), 1),
        },
        "on_top4_retrieved_subset": {
            "n": stats["top4_hit_subset"]["n"],
            "nvme_kv_em_pct": round(100.0 * stats["top4_hit_subset"]["nvme_em"] / nh, 1),
            "nvme_kv_sub_pct": round(100.0 * stats["top4_hit_subset"]["nvme_sub"] / nh, 1),
            "oracle_em_pct": round(100.0 * stats["top4_hit_subset"]["oracle_em"] / nh, 1),
            "oracle_sub_pct": round(100.0 * stats["top4_hit_subset"]["oracle_sub"] / nh, 1),
        },
    }


def run_v3_router(out_dir: str | Path, steps: int = 500, batch_size: int = 128) -> dict:
    t_start = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    W.verify_zero_overlap_pairs()

    data = W.load_real_datasets()
    extra_tr = load_v3_multidomain_train()
    model, tok, bos_id, eos_ids, nope_mask = W.load_frozen_e2b(device)
    log(f"Loaded frozen Gemma-4-E2B on {torch.cuda.get_device_name(0)} | nope_dim={int(nope_mask.sum().item())}")

    router, train_hist = train_stage2_v3_router(
        model, tok, bos_id, nope_mask,
        data["train_ms"], data["train_nq"], extra_tr,
        device=device, steps=steps, batch_size=batch_size, ste_1bit_weight=0.35,
    )
    q_state, int8_mib = router.export_int8_state()
    ckpt_path = out_p / "stage2_v3_router_e2b.pt"
    torch.save({
        "state_dict_fp32": {k: v.cpu() for k, v in router.state_dict().items()},
        "state_dict_int8": q_state,
        "int8_mib": int8_mib,
        "config": {
            "hidden_dim": router.hidden_dim,
            "nope_dim": router.nope_dim,
            "pool_dim": router.pool_dim,
            "embed_dim": router.embed_dim,
            "n_doc_slots": router.n_doc_slots,
            "n_query_slots": router.n_query_slots,
        },
    }, ckpt_path)
    log(f"Saved v3 router -> {ckpt_path} (INT8={int8_mib} MiB)")

    log("Encoding v3 Eval 1 (10,040 NQ + Zero-Overlap Paraphrase docs)...")
    nq_pack = W.encode_corpus_features_and_router(
        model, router, tok, data["eval_nq_docs"], bos_id, nope_mask,
        max_len=256, batch_size=64, device=device, keep_token_ids=True,
    )
    nq_tlb = W._build_native_bm25(nq_pack["token_rows"], block_len=256)
    nq_q_pack = W.encode_queries_features(model, router, tok, data["nq_queries"], bos_id, nope_mask, 64, 64, device)
    eval1 = evaluate_v3_all_modes(
        "nq_unseen_10k", nq_pack, nq_q_pack, data["nq_gts"], nq_tlb, device,
        slice_indices={"low_overlap_le1": data["low_ov_indices"]},
    )
    r = eval1["retrievers"]
    log(f"  [V3 EVAL 1 NQ-10K] int8={r['stage2_router_int8']['r16_pct']}% | 1bit={r['stage2_router_1bit']['r16_pct']}% | cascade={r['stage2_cascade_1bit_to_int8']['r16_pct']}% | rrf={r['stage2_hybrid_rrf']['r16_pct']}%")

    para_q_pack = W.encode_queries_features(model, router, tok, data["para_queries"], bos_id, nope_mask, 64, 40, device)
    eval2b = evaluate_v3_all_modes("strict_zero_overlap_40_in_10k", nq_pack, para_q_pack, data["para_gts"], nq_tlb, device)
    rp = eval2b["retrievers"]
    log(f"  [V3 EVAL 2b 0-KW] int8={rp['stage2_router_int8']['r16_pct']}% | 1bit={rp['stage2_router_1bit']['r16_pct']}% | cascade={rp['stage2_cascade_1bit_to_int8']['r16_pct']}%")

    eval4 = W.benchmark_1b_router_index(nq_pack["d_u8"], nq_pack["d_vecs_fp32"], nq_pack["rot_emb"], nq_q_pack["q_vecs"], device)
    log(f"  [V3 EVAL 4 1B INDEX] {eval4['n_blocks']:,} blks | {eval4['index_vram_mib']} MiB | med={eval4['median_search_ms']} ms")
    del nq_pack, nq_q_pack, para_q_pack, nq_tlb
    gc.collect(); torch.cuda.empty_cache()

    log("Encoding v3 Eval 2a (mteb/scifact 5,183 abstracts, strict zero-shot OOD)...")
    sf_pack = W.encode_corpus_features_and_router(
        model, router, tok, data["sf_docs"], bos_id, nope_mask,
        max_len=384, batch_size=32, device=device, keep_token_ids=True,
    )
    sf_tlb = W._build_native_bm25(sf_pack["token_rows"], block_len=384)
    sf_q_pack = W.encode_queries_features(model, router, tok, data["sf_queries"], bos_id, nope_mask, 64, 64, device)
    eval2a = evaluate_v3_all_modes("mteb_scifact_ood", sf_pack, sf_q_pack, data["sf_gts"], sf_tlb, device)
    rs = eval2a["retrievers"]
    log(f"  [V3 EVAL 2a SCIFACT] bm25={rs['native_bm25']['r16_pct']}% | int8={rs['stage2_router_int8']['r16_pct']}% | 1bit={rs['stage2_router_1bit']['r16_pct']}% | rrf={rs['stage2_hybrid_rrf']['r16_pct']}%")
    del sf_pack, sf_q_pack, sf_tlb
    gc.collect(); torch.cuda.empty_cache()

    eval3 = run_v3_squad_flat_eval(model, router, tok, bos_id, eos_ids, nope_mask, data["sq_docs"], data["sq_40"], device)
    log(f"  [V3 EVAL 3 SQUAD FLAT] arch={eval3['archive_1k_kv_s']}s | top4={eval3['stage2_top4_recall_pct']}% | nvme={eval3['nvme_kv_page_in']['sub_pct']}% (disk={eval3['nvme_kv_page_in']['median_disk_ms']}ms, tot={eval3['nvme_kv_page_in']['median_total_ms']}ms) | oracle={eval3['raw_text_reprefill']['sub_pct']}% ({eval3['raw_text_reprefill']['median_total_ms']}ms)")

    results = {
        "stage": "stage2_v3_ste_multidomain_flat_nvme",
        "gpu": torch.cuda.get_device_name(0),
        "router_params": sum(p.numel() for p in router.parameters()),
        "router_int8_mib": int8_mib,
        "train_config": {
            "steps": steps,
            "batch_size": batch_size,
            "ste_1bit_weight": 0.35,
            "datasets": ["msmarco-bm25", "natural-questions", "squad:train", "PubMedQA:pqa_artificial", "SciQ:train", "CodeSearchNet"],
            "strictly_disjoint_evals": ["nq_unseen_10k", "mteb/scifact", "squad:validation", "strict_zero_overlap_40"],
        },
        "train_history": train_hist,
        "eval1_nq_10k": eval1,
        "eval2a_scifact_ood": eval2a,
        "eval2b_zero_keyword_paraphrase": eval2b,
        "eval3_squad_nvme_kv_pagein": eval3,
        "eval4_1b_token_index": eval4,
        "wall_s": round(time.time() - t_start, 1),
    }
    res_p = out_p / "stage2_v3_results.json"
    res_p.write_text(json.dumps(results, indent=2))
    log(f"[V3 DONE] wall={results['wall_s']}s | saved {res_p}")
    return results


# ---------------------------------------------------------------------------
# Part B: Real 10,000,000 Unique Tokens -> Flat Binary NVMe + Cascade + Triton
# ---------------------------------------------------------------------------
def _pick_shard_mount(target_tokens: int, bytes_per_tok: int = 1164) -> tuple[Path, int, dict]:
    candidates = ["/tmp", "/persistent-storage", "."]
    info = {}
    free_by_mount: dict[str, int] = {}
    for p in candidates:
        if os.path.isdir(p) and os.access(p, os.W_OK):
            du = shutil.disk_usage(p)
            info[p] = round(du.free / float(1 << 30), 2)
            free_by_mount[p] = du.free
    assert free_by_mount, "No writable disk mount found"
    if free_by_mount.get("/tmp", 0) >= (14 << 30):
        best_path, best_free = "/tmp", free_by_mount["/tmp"]
    else:
        best_path, best_free = max(free_by_mount.items(), key=lambda kv: kv[1])
    reserve = 1200 << 20
    avail_bytes = max(0, best_free - reserve)
    max_blks_disk = avail_bytes // (511 * int(bytes_per_tok))
    want_blks = math.ceil(target_tokens / 511)
    target_blocks = max(160, min(want_blks, max_blks_disk))
    shard_dir = Path(best_path) / "stage25_10m_shards"
    return shard_dir, int(target_blocks), info


def run_10m_nvme_benchmark(
    out_dir: str | Path,
    router_ckpt_path: str | Path | None = None,
    target_tokens: int = 10_000_000,
    seed: int = 202611,
) -> dict:
    from datasets import load_dataset

    t_start = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    W.verify_zero_overlap_pairs()

    ckpt_p = Path(router_ckpt_path) if router_ckpt_path else (out_p / "stage2_v3_router_e2b.pt")
    if not ckpt_p.exists():
        alt = out_p.parent / "stage2_out" / "stage2_l14_router_e2b.pt"
        if alt.exists():
            ckpt_p = alt
        else:
            raise FileNotFoundError(f"Router checkpoint not found at {ckpt_p}")

    model, tok, bos_id, eos_ids, nope_mask = W.load_frozen_e2b(device)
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
    rot_emb = TQ.FastRandomOrthogonal(router.embed_dim, seed=2026, device=device)

    shard_dir, target_blocks, disk_info = _pick_shard_mount(target_tokens, bytes_per_tok=1164)
    log(f"10M NVMe target_blocks={target_blocks:,} (~{target_blocks*511:,} unique tok) | shard_dir={shard_dir} | mounts_gib={disk_info}")

    # Load exact 40 SQuAD validation items (seed=202611 matches Stage-2 Eval 3) + 40 0-keyword paraphrases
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

    needle_map: dict[int, tuple[str, int, str]] = {}  # blk_id -> (kind, q_idx, text)
    step_span = max(1, (target_blocks - 20) // 80)
    sq_gt_blks: list[set[int]] = [set() for _ in range(len(sq_40))]
    para_gt_blks: list[set[int]] = [set() for _ in range(len(W.STRICT_ZERO_OVERLAP_PAIRS))]
    all_needles: list[tuple[str, int, str]] = (
        [("squad", i, f"[Passage {i}]\n{it['context']}\n") for i, it in enumerate(sq_40)]
        + [("para", i, txt) for i, (_, txt) in enumerate(W.STRICT_ZERO_OVERLAP_PAIRS)]
    )
    for ni, (kind, qidx, txt) in enumerate(all_needles):
        bid = 5 + ni * step_span
        needle_map[bid] = (kind, qidx, txt)
        if kind == "squad":
            sq_gt_blks[qidx] = {bid}
        else:
            para_gt_blks[qidx] = {bid}

    # Streaming FineWeb-Edu tokenizer queue (0% padding waste on background blocks!)
    fw_iter = iter(load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True))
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
            enc_list = tok(texts, add_special_tokens=False)["input_ids"]
            for ids in enc_list:
                tok_buf.extend(ids)
                tok_buf.append(bos_id)  # document boundary separator inside token stream
        chunk = tok_buf[:511]
        tok_buf = tok_buf[511:]
        return chunk

    cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=2560)
    shutil.rmtree(shard_dir, ignore_errors=True)
    store = S25.FlatNVMeKVShardStore(shard_dir, cache.codecs, shard_max_bytes=1 << 30, k_archive_bits=3)

    d_u8_gpu = torch.empty((target_blocks, router.n_doc_slots, router.embed_dim // 8), dtype=torch.uint8, device=device)
    d_i8_cpu = torch.empty((target_blocks, router.n_doc_slots, router.embed_dim), dtype=torch.int8, device="cpu")
    d_sc_cpu = torch.empty((target_blocks, router.n_doc_slots), dtype=torch.float16, device="cpu")
    token_arr = np.zeros((target_blocks, 511), dtype=np.uint32)
    blk_content_lens = np.zeros((target_blocks,), dtype=np.int16)

    actual_blocks = 0
    unique_tokens_ingested = 0
    stopped_early_time = False

    try:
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

        pad_id = int(tok.pad_token_id or 0)
        bs = 32
        t_ing0 = time.perf_counter()

        for s in range(0, target_blocks, bs):
            if time.perf_counter() - t_ing0 > 1800.0 and s > max(needle_map.keys(), default=0):
                stopped_early_time = True
                log(f"[10M INGEST TIME CAP] stopping cleanly at s={s:,} blocks ({unique_tokens_ingested:,} tok)")
                break
            e = min(target_blocks, s + bs)
            cur_b = e - s
            seqs: list[list[int]] = []
            for bid in range(s, e):
                if bid in needle_map:
                    c_ids = tok.encode(needle_map[bid][2], add_special_tokens=False)[:511]
                else:
                    c_ids = _next_511_chunk()
                if not c_ids:
                    break
                seqs.append([bos_id] + c_ids)
                content_len = len(c_ids)
                token_arr[bid, :content_len] = np.asarray(c_ids, dtype=np.uint32)
                blk_content_lens[bid] = content_len
                unique_tokens_ingested += content_len
            if len(seqs) < cur_b:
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
                d_u8_gpu[s : s + cur_b] = S2.quantize_router_1bit(dv, rot_emb)
                bi8, bsc = S2.quantize_router_int8(dv)
                d_i8_cpu[s : s + cur_b] = bi8.cpu()
                d_sc_cpu[s : s + cur_b] = bsc.cpu()
                store.archive_batch(
                    list(range(s, s + cur_b)),
                    feats["kv_global_pre"],
                    lens,
                    start_indices=[1 if l > 1 else 0 for l in lens],
                )
            actual_blocks = s + cur_b
            if (s // bs) % 64 == 0 and actual_blocks > bs:
                el = time.perf_counter() - t_ing0
                tps = unique_tokens_ingested / max(1e-3, el)
                gib = store.total_bytes_written / float(1 << 30)
                log(f"  [10M INGEST {actual_blocks:,}/{target_blocks:,}] {unique_tokens_ingested:,} tok | {tps:,.0f} tok/s | {gib:.2f} GiB written | {el:.1f}s")

        ingest_s = round(time.perf_counter() - t_ing0, 2)
        store_summary = store.stats()
        log(f"[10M INGEST DONE] {actual_blocks:,} blks | {unique_tokens_ingested:,} unique tok in {ingest_s}s ({unique_tokens_ingested/max(1.0,ingest_s):,.0f} tok/s) | {store_summary['total_gib_written']} GiB flat shards")

        # Build BM25 TLB + 2-Stage Cascade Router across all actual_blocks
        t_bm0 = time.perf_counter()
        tlb = H1B.NativeGemmaTokenTLB(token_arr[:actual_blocks], top_rare_per_block=64)
        bm25_build_s = round(time.perf_counter() - t_bm0, 2)
        cascade = S25.TwoStageCascadeRouter(
            d_u8_gpu[:actual_blocks], d_i8_cpu[:actual_blocks], d_sc_cpu[:actual_blocks], rot_emb, bm25_tlb=tlb,
        )

        # Suite A: 40 SQuAD questions across the 10M corpus
        sq_q_pack = W.encode_queries_features(model, router, tok, [it["question"] for it in sq_40], bos_id, nope_mask, 64, 40, device)
        suite_a = cascade.evaluate_modes(sq_q_pack["q_vecs"], sq_q_pack["q_tok_lists"], sq_gt_blks, k_coarse=256, top_k=16)

        # Suite B: 40 zero-keyword paraphrases across the 10M corpus
        para_qs = [pq for pq, _ in W.STRICT_ZERO_OVERLAP_PAIRS]
        para_q_pack = W.encode_queries_features(model, router, tok, para_qs, bos_id, nope_mask, 64, 40, device)
        suite_b = cascade.evaluate_modes(para_q_pack["q_vecs"], para_q_pack["q_tok_lists"], para_gt_blks, k_coarse=256, top_k=16)

        log(
            f"  [10M SUITE A SQuAD] bm25={suite_a['modes']['native_bm25']['r16_pct']}% | 1bit={suite_a['modes']['v3_1bit_vram']['r16_pct']}% | "
            f"cas_i8={suite_a['modes']['v3_cascade_1bit_to_int8']['r16_pct']}% | cas_rrf={suite_a['modes']['v3_cascade_hybrid_rrf']['r16_pct']}%"
        )
        log(
            f"  [10M SUITE B 0-KW ] bm25={suite_b['modes']['native_bm25']['r16_pct']}% | 1bit={suite_b['modes']['v3_1bit_vram']['r16_pct']}% | "
            f"cas_i8={suite_b['modes']['v3_cascade_1bit_to_int8']['r16_pct']}% | int8={suite_b['modes']['v3_int8_exact']['r16_pct']}%"
        )

        # Suite C: Live os.pread NVMe 3-Bit KV Page-In -> Stage-1 Triton Attention QA across 10M tokens
        top4_lists = suite_a["top4_cascade_hybrid_rrf"]
        qa = {
            "top4_hits": 0,
            "closed_book": {"em": 0, "sub": 0, "f1": [], "lat_ms": []},
            "nvme_kv_page_in": {"em": 0, "sub": 0, "f1": [], "disk_ms": [], "page_in_ms": [], "q_gen_ms": [], "tot_ms": [], "paged_tokens": []},
            "raw_text_reprefill": {"em": 0, "sub": 0, "f1": [], "tot_ms": []},
            "hit_sub": {"n": 0, "nvme_em": 0, "nvme_sub": 0, "or_em": 0, "or_sub": 0},
        }
        with torch.no_grad():
            for qi, it in enumerate(sq_40):
                qtxt, gts, top4 = it["question"], it["answers"], top4_lists[qi]
                gt_bid = next(iter(sq_gt_blks[qi]))
                is_hit = (gt_bid in top4)
                qa["top4_hits"] += int(is_hit)

                cb_ids_raw = tok.encode(f"{c_pre}Answer concisely in as few words as possible.\nQuestion: {qtxt}{c_post}", add_special_tokens=False)
                if not cb_ids_raw or cb_ids_raw[0] != bos_id:
                    cb_ids_raw = [bos_id] + cb_ids_raw
                cb_ids = torch.tensor([cb_ids_raw], dtype=torch.long, device=device)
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
                    oracle_seq.extend(token_arr[bid, : int(blk_content_lens[bid])].tolist())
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
                    log(f"    [10M QA {qi+1}/{len(sq_40)}] top4={qa['top4_hits']} | nvme_sub={qa['nvme_kv_page_in']['sub']} | oracle_sub={qa['raw_text_reprefill']['sub']}")
    finally:
        store.cleanup()

    nq = float(len(sq_40))
    nh = max(1, qa["hit_sub"]["n"])
    suite_c = {
        "n_questions": len(sq_40),
        "cascade_rrf_top4_recall_pct": round(100.0 * qa["top4_hits"] / nq, 1),
        "closed_book": {
            "em_pct": round(100.0 * qa["closed_book"]["em"] / nq, 1),
            "sub_pct": round(100.0 * qa["closed_book"]["sub"] / nq, 1),
            "f1_pct": round(100.0 * statistics.mean(qa["closed_book"]["f1"]), 1),
            "median_ms": round(statistics.median(qa["closed_book"]["lat_ms"]), 1),
        },
        "nvme_10m_flat_kv_page_in": {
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

    # Drop heavyweight top4 lists from suite_a/suite_b JSON before serialization
    for su in (suite_a, suite_b):
        su.pop("top4_cascade_hybrid_rrf", None)
        su.pop("top4_cascade_1bit_to_int8", None)

    results = {
        "stage": "stage25_10m_real_flat_nvme_kv_v2",
        "k_archive_bits": 3,
        "rrf_mode": "zero_gated_1_1_k15",
        "gpu": torch.cuda.get_device_name(0),
        "router_ckpt": str(ckpt_p),
        "shard_dir": str(shard_dir),
        "mounts_free_gib_before": disk_info,
        "stopped_early_time": stopped_early_time,
        "actual_blocks": actual_blocks,
        "actual_unique_tokens": int(unique_tokens_ingested),
        "ingest_s": ingest_s,
        "ingest_tok_per_s": round(unique_tokens_ingested / max(1.0, ingest_s), 1),
        "bm25_build_s": bm25_build_s,
        "flat_nvme_store": store_summary,
        "suite_a_squad_in_10m": suite_a,
        "suite_b_zero_kw_para_in_10m": suite_b,
        "suite_c_10m_nvme_kv_qa": suite_c,
        "wall_s": round(time.time() - t_start, 1),
    }
    res_p = out_p / "stage25_10m_nvme_v2_results.json"
    res_p.write_text(json.dumps(results, indent=2))
    log(
        f"[10M DONE] {unique_tokens_ingested:,} tok ({store_summary['total_gib_written']} GiB) | "
        f"SQuAD top4={suite_c['cascade_rrf_top4_recall_pct']}% | nvme={suite_c['nvme_10m_flat_kv_page_in']['sub_pct']}% "
        f"(disk={suite_c['nvme_10m_flat_kv_page_in']['median_disk_ms']}ms) | wall={results['wall_s']}s"
    )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["v3", "10m", "both"], default="both")
    ap.add_argument("--out-dir", default="/tmp/stage25_out")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--target-tokens", type=int, default=10_000_000)
    args = ap.parse_args()
    if args.mode in ("v3", "both"):
        run_v3_router(args.out_dir, steps=args.steps, batch_size=args.batch_size)
    if args.mode in ("10m", "both"):
        run_10m_nvme_benchmark(args.out_dir, target_tokens=args.target_tokens)


if __name__ == "__main__":
    main()
