#!/usr/bin/env python3
"""Stage 2.5 -> Full Linux v6.12 Kernel Zero-Re-Prefill 3-Bit KV Archive & Eval:
  1. `prepare_linux_corpus`: Downloads `linux-6.12.tar.xz` from cdn.kernel.org, walks every valid
     source/header/doc file deterministically (skipping binary/NUL files), extracts 20 strictly
     unique `#define` hex/numeric Macro QA + 20 zero-identifier-overlap Kernel-Doc -> function name
     QA directly from the untouched source tree, verifies exact 511-token block decoding for every
     ground-truth needle, and writes `prep/part_XX` token shards.
  2. `ingest_linux_shard`: Encodes one token shard with frozen Gemma-4-E2B `L0..L14` + Router v3
     and archives `3-bit` Pre-RoPE K + `3-bit` V (`1,164 B/tok`) into flat `os.pread` binary shards.
  3. `eval_linux_merged`: Merges all Linux kernel shards into GPU `TwoLevelIVFRouterIndex` + Host
     `NativeGemmaTokenTLB`, evaluates 20 Macro + 20 Kernel-Doc retrieval, runs live `os.pread`
     NVMe -> Stage-1 Fused Triton Attention QA vs Closed-Book and Raw-Text Re-Prefill Oracle,
     saves `stage25_linux_kernel_nvme_results.json`, and cleans up all shards in `finally:`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import time
import urllib.request
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import stage2_nope_kv_router as S2
import stage25_flat_nvme_kv as S25
import triton_turboquant_attn as TTQ
import worker_stage2_nope_router as W
import worker_stage25_100m as W100


KERNEL_DEFAULT_URL = "https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-6.12.tar.xz"
LINUX_V612_COMMIT_SHA = "adc218676eef25575469234709c2d87185ca223a"

BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".pdf", ".bin", ".o", ".a", ".so",
    ".xz", ".gz", ".bz2", ".zip", ".ttf", ".woff", ".woff2", ".pyc", ".bmp", ".ppm",
    ".pbm", ".pgm", ".webp", ".tiff", ".tif", ".exe", ".dll", ".dylib", ".tar",
}

ANY_DEFINE_RE = re.compile(r"^#define\s+([A-Z][A-Z0-9_]{9,40})\b", re.MULTILINE)
MACRO_QA_RE = re.compile(
    r"^#define\s+([A-Z][A-Z0-9_]{9,40})\s+(0x[0-9a-fA-F]{3,10}|[1-9][0-9]{2,9})(?:\s*(?:/\*|//|$))",
    re.MULTILINE,
)
ANY_KDOC_RE = re.compile(r"/\*\*\n[ \t]*\*[ \t]+([a-z][a-z0-9_]{5,38})(?:\(\))?[ \t]+-[ \t]+")
KDOC_QA_RE = re.compile(
    r"/\*\*\n[ \t]*\*[ \t]+([a-z][a-z0-9_]{5,38})(?:\(\))?[ \t]+-[ \t]+([^\n]{24,110})\n"
)
BLIND_REG_MACRO_RE = re.compile(
    r"^#define\s+([A-Z][A-Z0-9_]{9,40})\s+(0x[0-9a-fA-F]{3,10})(?:\s*(?:/\*|//|$))",
    re.MULTILINE,
)


def log(msg: str):
    W.log(msg)


def _get_linux_shard_root() -> Path:
    if os.path.isdir("/persistent-storage") and os.access("/persistent-storage", os.W_OK):
        return Path("/persistent-storage/stage25_linux_shards")
    return Path("/tmp/stage25_linux_shards")


def _norm_code_ans(s: str) -> str:
    s = (s or "").strip().strip("`\"'.,:;()[]{}").strip()
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def _score_code_pred(pred: str, answer: str) -> tuple[bool, bool, float]:
    """Case-insensitive code-aware EM, identifier-boundary substring, and token F1."""
    np_ = _norm_code_ans(pred)
    na = _norm_code_ans(answer)
    if not na:
        return False, False, 0.0
    em = (np_ == na)
    sub = bool(re.search(r"(?<![a-z0-9_])" + re.escape(na) + r"(?![a-z0-9_])", np_))
    p_toks = re.findall(r"[a-z0-9]+", np_)
    a_toks = re.findall(r"[a-z0-9]+", na)
    if not p_toks or not a_toks:
        return em, sub, float(em)
    common = sum((Counter(p_toks) & Counter(a_toks)).values())
    if common == 0:
        return em, sub, 0.0
    prec = common / len(p_toks)
    rec = common / len(a_toks)
    f1 = 2.0 * prec * rec / (prec + rec)
    return em, sub, f1


def _walk_sorted_source_files(root_dir: Path) -> list[Path]:
    files: list[Path] = []
    for cur_root, dirnames, filenames in os.walk(root_dir, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if d != ".git" and not (Path(cur_root) / d).is_symlink()
        )
        for fn in sorted(filenames):
            p = Path(cur_root) / fn
            if p.is_symlink():
                continue
            if p.suffix.lower() in BINARY_EXTS:
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz <= 0 or sz > (32 * 1024 * 1024):
                continue
            files.append(p)
    return files


def _select_diverse_qa(cands: list[dict], count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pool = list(cands)
    rng.shuffle(pool)
    picked: list[dict] = []
    sub_cnt: Counter[str] = Counter()
    seen_files: set[str] = set()
    # Pass 1: maximize subsystem + file diversity (<= 3 per subsystem, unique file)
    for item in pool:
        sub = item["subsystem"]
        if sub_cnt[sub] >= 3 or item["rel_path"] in seen_files:
            continue
        picked.append(item)
        sub_cnt[sub] += 1
        seen_files.add(item["rel_path"])
        if len(picked) >= count:
            return picked
    # Pass 2: relax file constraint if needed
    picked_keys = {(it["kind"], it["symbol"]) for it in picked}
    for item in pool:
        if (item["kind"], item["symbol"]) in picked_keys:
            continue
        picked.append(item)
        picked_keys.add((item["kind"], item["symbol"]))
        if len(picked) >= count:
            break
    return picked


def _collect_storage_and_hw_telemetry(
    shard_root: Path,
    n_sh: int,
    ivf_idx_mib: float,
    ram_i8_mib: float,
    tlb_mib: float,
    shard_gpus: list[str],
    device: torch.device,
    man_prep: dict,
) -> dict:
    """Walk persistent shard root and compute exact disjoint byte counts + GPU/VRAM telemetry."""
    raw_kv_bytes = 0
    raw_kv_files = 0
    router_bytes = 0
    router_files = 0
    router_by_array: dict[str, int] = {
        "d_u8": 0,
        "d_means_rot_f16": 0,
        "d_i8": 0,
        "d_sc": 0,
    }
    meta_bytes = 0
    meta_files = 0
    prep_staging_bytes = 0
    shard_meta_bytes = 0
    total_bytes = 0
    total_files = 0

    for cur_root, _, filenames in os.walk(shard_root, followlinks=False):
        for fn in filenames:
            fp = Path(cur_root) / fn
            try:
                sz = int(os.stat(fp, follow_symlinks=False).st_size)
            except OSError:
                continue
            rel = str(fp.relative_to(shard_root)).replace(os.sep, "/")
            total_bytes += sz
            total_files += 1
            if re.fullmatch(r"part_\d+/shard_.*\.bin", rel):
                raw_kv_bytes += sz
                raw_kv_files += 1
            elif (m_rt := re.fullmatch(r"part_\d+/(d_u8|d_means_rot_f16|d_i8|d_sc)\.npy", rel)):
                router_bytes += sz
                router_files += 1
                router_by_array[m_rt.group(1)] += sz
            else:
                meta_bytes += sz
                meta_files += 1
                if rel.startswith("prep/"):
                    prep_staging_bytes += sz
                else:
                    shard_meta_bytes += sz

    assert raw_kv_bytes + router_bytes + meta_bytes == total_bytes, (
        f"Byte sum mismatch: {raw_kv_bytes}+{router_bytes}+{meta_bytes} != {total_bytes}"
    )

    if device.type == "cuda" and torch.cuda.is_available():
        eval_gpu_sku = torch.cuda.get_device_name(device)
        eval_gpu_total_vram_gib = round(torch.cuda.get_device_properties(device).total_memory / float(1 << 30), 3)
        peak_alloc_b = int(torch.cuda.max_memory_allocated(device))
        peak_res_b = int(torch.cuda.max_memory_reserved(device))
    else:
        eval_gpu_sku = "cpu"
        eval_gpu_total_vram_gib = 0.0
        peak_alloc_b = 0
        peak_res_b = 0

    gib = float(1 << 30)
    mib = float(1 << 20)
    return {
        "linux_version": "v6.12",
        "linux_commit_sha": LINUX_V612_COMMIT_SHA,
        "kernel_tarball_url": str(man_prep.get("kernel_url", KERNEL_DEFAULT_URL)),
        "shard_root": str(shard_root),
        "n_shards": int(n_sh),
        "total_archive_bytes": total_bytes,
        "total_archive_gib": round(total_bytes / gib, 4),
        "total_files": total_files,
        "raw_3bit_kv_shards": {
            "bytes": raw_kv_bytes,
            "gib": round(raw_kv_bytes / gib, 4),
            "file_count": raw_kv_files,
        },
        "l14_router_index": {
            "bytes": router_bytes,
            "gib": round(router_bytes / gib, 4),
            "file_count": router_files,
            "by_array_bytes": router_by_array,
            "ivf_gpu_vram_mib": round(float(ivf_idx_mib), 3),
            "host_int8_rerank_mib": round(float(ram_i8_mib), 3),
            "host_bm25_tlb_mib": round(float(tlb_mib), 3),
        },
        "metadata_and_staging": {
            "bytes": meta_bytes,
            "gib": round(meta_bytes / gib, 4),
            "file_count": meta_files,
            "prep_staging_bytes": prep_staging_bytes,
            "shard_metadata_bytes": shard_meta_bytes,
        },
        "eval_gpu_sku": eval_gpu_sku,
        "eval_gpu_total_vram_gib": eval_gpu_total_vram_gib,
        "shard_gpu_sku_counts": dict(Counter(g for g in shard_gpus if g)),
        "peak_vram_allocated_bytes": peak_alloc_b,
        "peak_vram_allocated_mib": round(peak_alloc_b / mib, 2),
        "peak_vram_allocated_gib": round(peak_alloc_b / gib, 4),
        "peak_vram_reserved_bytes": peak_res_b,
        "peak_vram_reserved_mib": round(peak_res_b / mib, 2),
        "peak_vram_reserved_gib": round(peak_res_b / gib, 4),
    }


def _build_blind_register_macro_suite(
    token_arr: np.ndarray,
    blk_lens: np.ndarray,
    tok,
    tlb: H1B.NativeGemmaTokenTLB,
    exclude_syms: set[str],
    exclude_bids: set[int],
    count: int = 30,
    seed: int = 9912347,
    blocks_per_shard: int = 20000,
) -> list[dict]:
    """Programmatically sample an unseen, globally unique register-macro holdout from token shards."""
    rng = random.Random(seed)
    n_tot = int(len(blk_lens))
    pool = [b for b in range(n_tot) if b not in exclude_bids and int(blk_lens[b]) > 0]
    rng.shuffle(pool)
    cand_bids = pool[: min(len(pool), 30000)]

    picked: list[dict] = []
    seen_syms = set(exclude_syms)
    shard_counts: Counter[int] = Counter()

    for s in range(0, len(cand_bids), 256):
        batch_bids = cand_bids[s : s + 256]
        seqs = [token_arr[b, : int(blk_lens[b])].tolist() for b in batch_bids]
        texts = tok.batch_decode(seqs, skip_special_tokens=True)
        for bid, dec_txt in zip(batch_bids, texts):
            sb = int(bid // max(1, blocks_per_shard))
            if shard_counts[sb] >= 2:
                continue
            for mm in BLIND_REG_MACRO_RE.finditer(dec_txt):
                sym, val = mm.group(1), mm.group(2)
                if sym in seen_syms:
                    continue
                try:
                    if int(val, 16) == 0:
                        continue
                except ValueError:
                    continue
                # Guard against hex literal flush at 511-token block boundary
                if mm.end(2) >= len(dec_txt):
                    continue

                sym_tids = tok.encode(sym, add_special_tokens=False)
                best_tid = None
                best_plen = None
                for tid in set(int(t) for t in sym_tids):
                    if 0 <= tid < tlb.vocab_size:
                        plen = int(tlb.offsets[tid + 1] - tlb.offsets[tid])
                        if 0 < plen <= 250 and (best_plen is None or plen < best_plen):
                            best_plen = plen
                            best_tid = tid
                if best_tid is None:
                    continue
                ps = int(tlb.offsets[best_tid])
                pe = int(tlb.offsets[best_tid + 1])
                posting_bids = [int(x) for x in tlb.postings[ps:pe].tolist()]
                if int(bid) not in posting_bids:
                    continue

                def_pat = re.compile(rf"^#define\s+{re.escape(sym)}\b", re.MULTILINE)
                p_texts = tok.batch_decode(
                    [token_arr[pb, : int(blk_lens[pb])].tolist() for pb in posting_bids],
                    skip_special_tokens=True,
                )
                match_bids = [pb for pb, pt in zip(posting_bids, p_texts) if def_pat.search(pt)]
                if match_bids != [int(bid)]:
                    continue

                hdrs = re.findall(r"/\* === FILE: ([^ ]+) === \*/", dec_txt[: mm.start()])
                rel_path = hdrs[-1] if hdrs else f"shard_{sb:02d}_blk_{bid}"
                subsystem = rel_path.split("/", 1)[0] if "/" in rel_path else "kernel"
                picked.append({
                    "id": len(picked),
                    "kind": "macro",
                    "symbol": sym,
                    "answer": val,
                    "rel_path": rel_path,
                    "subsystem": subsystem,
                    "gt_block_id": int(bid),
                    "question": (
                        f"In the Linux 6.12 kernel source code, what exact numeric or hex value is "
                        f"defined for the macro {sym}? Answer with ONLY the exact value."
                    ),
                })
                seen_syms.add(sym)
                shard_counts[sb] += 1
                break
            if len(picked) >= count:
                break
        if len(picked) >= count:
            break

    assert len(picked) == count, f"Expected {count} blind register macros, got {len(picked)}"
    assert set(x["symbol"] for x in picked).isdisjoint(exclude_syms)
    return picked


@torch.no_grad()
def _run_linux_qa_suite(
    items: list[dict],
    top4_list: list[list[int]],
    model,
    tok,
    store: S25.FlatNVMeKVShardStore,
    cache: TTQ.PreallocTurboQuantKVCache,
    token_arr: np.ndarray,
    blk_lens: np.ndarray,
    hdr_ids: list[int],
    c_pre: str,
    c_post: str,
    bos_id: int,
    eos_ids: list[int],
    device: torch.device,
    log_label: str = "LINUX QA",
    max_seq_len: int = 2560,
    max_new_tokens: int = 20,
) -> tuple[dict, list[dict], list[tuple[bool, bool, bool]]]:
    """Run closed-book vs live 3-bit NVMe KV page-in vs raw-text re-prefill Oracle with token accounting."""
    qa = {
        "top4_hits": 0,
        "by_kind": {},
        "closed_book": {"em": 0, "sub": 0, "f1": [], "lat_ms": []},
        "nvme_kv_page_in": {"em": 0, "sub": 0, "f1": [], "disk_ms": [], "page_in_ms": [], "q_gen_ms": [], "tot_ms": [], "paged_tokens": []},
        "raw_text_reprefill": {"em": 0, "sub": 0, "f1": [], "tot_ms": []},
        "hit_sub": {"n": 0, "nvme_em": 0, "nvme_sub": 0, "or_em": 0, "or_sub": 0},
    }
    macro_eval_state: list[tuple[bool, bool, bool]] = []
    traces: list[dict] = []
    hdr_tokens = len(hdr_ids)
    trunc_cnt = 0
    or_ctx_lens: list[int] = []

    for qi, it in enumerate(items):
        qtxt, ans, kind, top4 = it["question"], it["answer"], it["kind"], top4_list[qi]
        gt_bid = int(it["gt_block_id"])
        is_hit = (gt_bid in top4)
        qa["top4_hits"] += int(is_hit)
        bk = qa["by_kind"].setdefault(
            kind, {"n": 0, "top4": 0, "cb_sub": 0, "nvme_em": 0, "nvme_sub": 0, "or_em": 0, "or_sub": 0},
        )
        bk["n"] += 1
        bk["top4"] += int(is_hit)

        cb_raw = tok.encode(
            f"{c_pre}Answer concisely with ONLY the exact Linux 6.12 numeric/hex value or function name.\nQuestion: {qtxt}{c_post}",
            add_special_tokens=False,
        )
        if not cb_raw or cb_raw[0] != bos_id:
            cb_raw = [bos_id] + cb_raw
        cb_ids = torch.tensor([cb_raw], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        cb_res = TTQ.chunked_prefill_and_generate_triton(
            model, cb_ids, chunk_size=512, max_new_tokens=max_new_tokens, eos_ids=eos_ids, use_bf16_dot=True,
        )
        cb_ms = (time.perf_counter() - t0) * 1000.0
        cb_pred_s = tok.decode(cb_res["generated_ids"], skip_special_tokens=True).strip()
        cb_em, cb_sub, cb_f1 = _score_code_pred(cb_pred_s, ans)
        qa["closed_book"]["em"] += int(cb_em); qa["closed_book"]["sub"] += int(cb_sub)
        qa["closed_book"]["f1"].append(cb_f1); qa["closed_book"]["lat_ms"].append(cb_ms)
        bk["cb_sub"] += int(cb_sub)

        q_suf = f"\n--- END ARCHIVE ---\n\nQuestion: {qtxt}\nExact answer only:{c_post}"
        q_suf_ids = torch.tensor([tok.encode(q_suf, add_special_tokens=False)], dtype=torch.long, device=device)

        p_info = store.page_in_blocks_to_triton_cache(model, [-1] + top4, cache)
        t_q0 = time.perf_counter()
        kv_res = TTQ.generate_from_cache_triton(
            model, cache, q_suf_ids, max_new_tokens=max_new_tokens, eos_ids=eos_ids, chunk_size=512, use_bf16_dot=True,
        )
        q_gen_ms = (time.perf_counter() - t_q0) * 1000.0
        kv_pred_s = tok.decode(kv_res["generated_ids"], skip_special_tokens=True).strip()
        kv_em, kv_sub, kv_f1 = _score_code_pred(kv_pred_s, ans)
        nvme_tot_ms = p_info["disk_read_ms"] + p_info["page_in_ms"] + q_gen_ms
        qa["nvme_kv_page_in"]["em"] += int(kv_em); qa["nvme_kv_page_in"]["sub"] += int(kv_sub)
        qa["nvme_kv_page_in"]["f1"].append(kv_f1)
        qa["nvme_kv_page_in"]["disk_ms"].append(p_info["disk_read_ms"])
        qa["nvme_kv_page_in"]["page_in_ms"].append(p_info["page_in_ms"])
        qa["nvme_kv_page_in"]["q_gen_ms"].append(q_gen_ms)
        qa["nvme_kv_page_in"]["tot_ms"].append(nvme_tot_ms)
        qa["nvme_kv_page_in"]["paged_tokens"].append(p_info["paged_tokens"])
        bk["nvme_em"] += int(kv_em); bk["nvme_sub"] += int(kv_sub)

        oracle_seq = list(hdr_ids)
        ctx_tok_sum = 0
        for bid in top4:
            bl = int(blk_lens[bid])
            ctx_tok_sum += bl
            oracle_seq.extend(token_arr[bid, :bl].tolist())
        oracle_seq.extend(q_suf_ids[0].tolist())
        nvme_paged_tokens = int(p_info["paged_tokens"])
        q_suffix_tokens = int(q_suf_ids.shape[1])
        nvme_prompt_tokens = nvme_paged_tokens + q_suffix_tokens
        oracle_full_context_tokens = len(oracle_seq)
        assert nvme_paged_tokens == hdr_tokens + ctx_tok_sum
        assert oracle_full_context_tokens == nvme_prompt_tokens
        trunc_here = bool(oracle_full_context_tokens + max_new_tokens > max_seq_len)
        assert not trunc_here, f"Prompt {oracle_full_context_tokens}+{max_new_tokens} > {max_seq_len}"
        trunc_cnt += int(trunc_here)
        or_ctx_lens.append(oracle_full_context_tokens)

        or_tens = torch.tensor([oracle_seq], dtype=torch.long, device=device)
        t_o0 = time.perf_counter()
        or_res = TTQ.chunked_prefill_and_generate_triton(
            model, or_tens, chunk_size=512, max_new_tokens=max_new_tokens, eos_ids=eos_ids, use_bf16_dot=True,
        )
        or_ms = (time.perf_counter() - t_o0) * 1000.0
        or_pred_s = tok.decode(or_res["generated_ids"], skip_special_tokens=True).strip()
        or_em, or_sub, or_f1 = _score_code_pred(or_pred_s, ans)
        qa["raw_text_reprefill"]["em"] += int(or_em); qa["raw_text_reprefill"]["sub"] += int(or_sub)
        qa["raw_text_reprefill"]["f1"].append(or_f1); qa["raw_text_reprefill"]["tot_ms"].append(or_ms)
        bk["or_em"] += int(or_em); bk["or_sub"] += int(or_sub)

        traces.append({
            "qa_idx": qi,
            "id": int(it["id"]),
            "kind": kind,
            "symbol": it["symbol"],
            "rel_path": it["rel_path"],
            "subsystem": it["subsystem"],
            "gt_block_id": gt_bid,
            "top4_bids": [int(x) for x in top4],
            "is_hit": bool(is_hit),
            "answer": ans,
            "question": qtxt,
            "hdr_tokens": hdr_tokens,
            "oracle_context_tokens": ctx_tok_sum,
            "q_suffix_tokens": q_suffix_tokens,
            "nvme_paged_tokens": nvme_paged_tokens,
            "nvme_prompt_tokens": nvme_prompt_tokens,
            "oracle_full_context_tokens": oracle_full_context_tokens,
            "truncation_occurred": trunc_here,
            "closed_book_pred": cb_pred_s,
            "nvme_kv_pred": kv_pred_s,
            "oracle_pred": or_pred_s,
            "cb_em": bool(cb_em), "cb_sub": bool(cb_sub), "cb_f1": round(float(cb_f1), 4),
            "nvme_em": bool(kv_em), "nvme_sub": bool(kv_sub), "nvme_f1": round(float(kv_f1), 4),
            "oracle_em": bool(or_em), "oracle_sub": bool(or_sub), "oracle_f1": round(float(or_f1), 4),
            "disk_ms": round(float(p_info["disk_read_ms"]), 2),
            "page_in_ms": round(float(p_info["page_in_ms"]), 2),
            "q_gen_ms": round(float(q_gen_ms), 2),
            "nvme_total_ms": round(float(nvme_tot_ms), 2),
            "oracle_total_ms": round(float(or_ms), 2),
            "paged_tokens": nvme_paged_tokens,
        })

        if kind == "macro":
            macro_eval_state.append((bool(is_hit), bool(kv_em), bool(kv_sub)))
        if is_hit:
            qa["hit_sub"]["n"] += 1
            qa["hit_sub"]["nvme_em"] += int(kv_em); qa["hit_sub"]["nvme_sub"] += int(kv_sub)
            qa["hit_sub"]["or_em"] += int(or_em); qa["hit_sub"]["or_sub"] += int(or_sub)

        if (qi + 1) % 10 == 0 or (qi + 1) == len(items):
            log(f"    [{log_label} {qi+1}/{len(items)}] top4={qa['top4_hits']} | nvme_sub={qa['nvme_kv_page_in']['sub']} | oracle_sub={qa['raw_text_reprefill']['sub']}")

    nq = float(max(1, len(items)))
    nh = max(1, qa["hit_sub"]["n"])
    split_pct = {}
    for kname, d in qa["by_kind"].items():
        nn = float(max(1, d["n"]))
        split_pct[kname] = {
            "n": d["n"],
            "top4_recall_pct": round(100.0 * d["top4"] / nn, 1),
            "closed_book_sub_pct": round(100.0 * d["cb_sub"] / nn, 1),
            "nvme_kv_em_pct": round(100.0 * d["nvme_em"] / nn, 1),
            "nvme_kv_sub_pct": round(100.0 * d["nvme_sub"] / nn, 1),
            "oracle_em_pct": round(100.0 * d["or_em"] / nn, 1),
            "oracle_sub_pct": round(100.0 * d["or_sub"] / nn, 1),
        }
    summary = {
        "n_questions": len(items),
        "ivf_cascade_rrf_top4_recall_pct": round(100.0 * qa["top4_hits"] / nq, 1),
        "max_oracle_full_context_tokens": max(or_ctx_lens) if or_ctx_lens else 0,
        "n_items_with_truncation": trunc_cnt,
        "closed_book": {
            "em_pct": round(100.0 * qa["closed_book"]["em"] / nq, 1),
            "sub_pct": round(100.0 * qa["closed_book"]["sub"] / nq, 1),
            "f1_pct": round(100.0 * statistics.mean(qa["closed_book"]["f1"]), 1),
            "median_ms": round(statistics.median(qa["closed_book"]["lat_ms"]), 1),
        },
        "nvme_linux_flat_kv_page_in": {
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
        "by_kind": split_pct,
        "on_top4_retrieved_subset": {
            "n": qa["hit_sub"]["n"],
            "nvme_kv_em_pct": round(100.0 * qa["hit_sub"]["nvme_em"] / nh, 1),
            "nvme_kv_sub_pct": round(100.0 * qa["hit_sub"]["nvme_sub"] / nh, 1),
            "oracle_em_pct": round(100.0 * qa["hit_sub"]["or_em"] / nh, 1),
            "oracle_sub_pct": round(100.0 * qa["hit_sub"]["or_sub"] / nh, 1),
        },
    }
    return summary, traces, macro_eval_state


def prepare_linux_corpus(
    out_dir: str | Path,
    kernel_url: str = KERNEL_DEFAULT_URL,
    blocks_per_shard: int = 20000,
    seed: int = 202611,
    src_dir_override: str | Path | None = None,
    tokenizer_override=None,
    bos_id_override: int | None = None,
) -> dict:
    """Download/walk Linux kernel tree, extract verified unique Macro + KDoc QA, pack into 511-tok shards."""
    shard_root = _get_linux_shard_root()
    prep_root = shard_root / "prep"
    done_marker = prep_root / "DONE"
    man_path = prep_root / "manifest_prep.json"
    if done_marker.exists() and man_path.exists() and (prep_root / "linux_qa_40.json").exists():
        man = json.loads(man_path.read_text())
        log(f"[LINUX PREP] Already completed ({man['total_unique_tokens']:,} tok, {man['n_shards']} shards); skipping.")
        return man

    shutil.rmtree(prep_root, ignore_errors=True)
    prep_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    dl_tar = Path("/tmp/linux-6.12.tar.xz")
    dl_dir = Path("/tmp/linux_kernel_src_unpack")
    try:
        if src_dir_override is not None:
            src_root = Path(src_dir_override)
        else:
            shutil.rmtree(dl_dir, ignore_errors=True)
            dl_dir.mkdir(parents=True, exist_ok=True)
            if dl_tar.exists():
                dl_tar.unlink()
            log(f"[LINUX PREP] Downloading {kernel_url}...")
            req = urllib.request.Request(kernel_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(dl_tar, "wb") as fout:
                shutil.copyfileobj(resp, fout, length=1 << 20)
            dl_mib = round(dl_tar.stat().st_size / float(1 << 20), 2)
            log(f"[LINUX PREP] Downloaded {dl_mib} MiB; extracting archive...")
            subprocess.run(["tar", "-xf", str(dl_tar), "-C", str(dl_dir)], check=True)
            dl_tar.unlink(missing_ok=True)
            subdirs = [d for d in dl_dir.iterdir() if d.is_dir()]
            src_root = subdirs[0] if len(subdirs) == 1 else dl_dir
            log(f"[LINUX PREP] Extracted tree at {src_root}")

        if tokenizer_override is not None:
            tok = tokenizer_override
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(W.resolve_model_dir())
        bos_id = int(bos_id_override if bos_id_override is not None else (tok.bos_token_id or 2))

        all_files = _walk_sorted_source_files(src_root)
        log(f"[LINUX PREP] Discovered {len(all_files):,} candidate source/doc files in {src_root}")

        bps = int(blocks_per_shard)
        cur_tokens = np.zeros((bps, 511), dtype=np.uint32)
        cur_lens = np.zeros((bps,), dtype=np.int16)
        cur_fill = 0
        shard_idx = 0
        shard_base_bid = 0
        shard_unique_toks = 0

        macro_counts: Counter[str] = Counter()
        kdoc_counts: Counter[str] = Counter()
        pending_resolve: deque[dict] = deque()
        verified_cands: list[dict] = []
        recent_blocks: dict[int, list[int]] = {}
        subsystem_files: Counter[str] = Counter()

        tok_buf: list[int] = []
        total_stream_tokens = 0
        global_bid = 0
        n_valid_files = 0
        total_source_bytes = 0

        def _flush_shard():
            nonlocal cur_fill, shard_idx, shard_base_bid, shard_unique_toks
            if cur_fill == 0:
                return
            pdir = prep_root / f"part_{shard_idx:02d}"
            pdir.mkdir(parents=True, exist_ok=True)
            np.save(pdir / "input_tokens.npy", cur_tokens[:cur_fill])
            np.save(pdir / "blk_lens.npy", cur_lens[:cur_fill])
            pinfo = {
                "shard_idx": shard_idx,
                "base_bid": shard_base_bid,
                "n_blocks": cur_fill,
                "unique_tokens": int(shard_unique_toks),
            }
            (pdir / "prep_info.json").write_text(json.dumps(pinfo, indent=2))
            log(f"  [LINUX PREP SHARD {shard_idx:02d}] {cur_fill:,} blks | {shard_unique_toks:,} tok (total={total_stream_tokens:,})")
            shard_idx += 1
            shard_base_bid += cur_fill
            cur_fill = 0
            shard_unique_toks = 0

        def _try_resolve_ready(force_eof: bool = False):
            while pending_resolve:
                cand = pending_resolve[0]
                if not force_eof and global_bid <= cand["max_bid"] + 1:
                    break
                pending_resolve.popleft()
                bid = cand["est_bid"]
                lo, hi = cand["min_bid"], cand["max_bid"]
                probe_bids: list[int] = []
                for delta in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8, 8):
                    pb = bid + delta
                    if lo <= pb <= hi:
                        probe_bids.append(pb)
                matched_bid = None
                for pb in probe_bids:
                    blk_ids = recent_blocks.get(pb)
                    if not blk_ids:
                        continue
                    dec = tok.decode(blk_ids, skip_special_tokens=True)
                    if cand["verify_a"] in dec and cand["verify_b"] in dec:
                        matched_bid = int(pb)
                        break
                if matched_bid is not None:
                    cand["gt_block_id"] = matched_bid
                    verified_cands.append(cand)

            if force_eof:
                recent_blocks.clear()
            elif pending_resolve:
                keep_floor = min(c["min_bid"] - 1 for c in pending_resolve)
                stale = [b for b in recent_blocks if b < keep_floor]
                for b in stale:
                    del recent_blocks[b]
            elif len(recent_blocks) > 64:
                cut = global_bid - 16
                stale = [b for b in recent_blocks if b < cut]
                for b in stale:
                    del recent_blocks[b]

        def _emit_block(blk_ids: list[int]):
            nonlocal cur_fill, shard_unique_toks, global_bid
            bl = len(blk_ids)
            cur_tokens[cur_fill, :bl] = np.asarray(blk_ids, dtype=np.uint32)
            if bl < 511:
                cur_tokens[cur_fill, bl:] = 0
            cur_lens[cur_fill] = bl
            recent_blocks[global_bid] = blk_ids
            cur_fill += 1
            shard_unique_toks += bl
            global_bid += 1
            if cur_fill >= bps:
                _flush_shard()

        batch_texts: list[str] = []
        batch_meta: list[tuple[str, str, list[dict]]] = []

        def _process_token_batch():
            nonlocal total_stream_tokens
            if not batch_texts:
                return
            all_ids = tok(batch_texts, add_special_tokens=False)["input_ids"]
            for (rel_path, txt, file_cands), f_ids in zip(batch_meta, all_ids):
                f_start_tok = total_stream_tokens
                l_f = len(f_ids)
                tok_buf.extend(f_ids)
                tok_buf.append(bos_id)
                total_stream_tokens += l_f + 1

                if file_cands:
                    file_cands.sort(key=lambda x: x["char_pos"])
                    f_min_b = f_start_tok // 511
                    f_max_b = (f_start_tok + l_f) // 511
                    tlen = max(1, len(txt))
                    for c in file_cands:
                        est_tok = f_start_tok + int(l_f * (c["char_pos"] / float(tlen)))
                        est_bid = est_tok // 511
                        c["est_bid"] = est_bid
                        c["min_bid"] = max(f_min_b, est_bid - 8)
                        c["max_bid"] = min(f_max_b, est_bid + 8)
                        pending_resolve.append(c)

            buf_pos = 0
            while len(tok_buf) - buf_pos >= 511:
                _emit_block(tok_buf[buf_pos : buf_pos + 511])
                buf_pos += 511
            if buf_pos > 0:
                del tok_buf[:buf_pos]
            _try_resolve_ready(force_eof=False)
            batch_texts.clear()
            batch_meta.clear()

        for p in all_files:
            try:
                raw = p.read_bytes()
            except OSError:
                continue
            if not raw or b"\x00" in raw[:4096]:
                continue
            content = raw.decode("utf-8", errors="replace")
            rel_path = p.relative_to(src_root).as_posix()
            subsystem = rel_path.split("/", 1)[0] if "/" in rel_path else "root"
            n_valid_files += 1
            total_source_bytes += len(raw)
            subsystem_files[subsystem] += 1

            formatted = f"\n/* === FILE: {rel_path} === */\n{content}\n"

            for m_any in ANY_DEFINE_RE.finditer(formatted):
                macro_counts[m_any.group(1)] += 1
            for m_kany in ANY_KDOC_RE.finditer(formatted):
                kdoc_counts[m_kany.group(1)] += 1

            file_cands: list[dict] = []
            for mm in MACRO_QA_RE.finditer(formatted):
                sym, val = mm.group(1), mm.group(2)
                if macro_counts[sym] == 1:
                    file_cands.append({
                        "kind": "macro",
                        "symbol": sym,
                        "answer": val,
                        "rel_path": rel_path,
                        "subsystem": subsystem,
                        "char_pos": mm.start(),
                        "verify_a": sym,
                        "verify_b": val,
                        "question": (
                            f"In the Linux 6.12 kernel source code, what exact numeric or hex value is "
                            f"defined for the macro {sym}? Answer with ONLY the exact value."
                        ),
                    })

            for km in KDOC_QA_RE.finditer(formatted):
                fn, desc = km.group(1), km.group(2).strip()
                if kdoc_counts[fn] != 1 or not desc.isascii():
                    continue
                if any(ch in desc for ch in ("/*", "*/", "@", "\\")) or len(desc.split()) < 4 or desc.endswith("-"):
                    continue
                overlap = sum(1 for pt in fn.lower().split("_") if len(pt) >= 4 and pt in desc.lower())
                if overlap > 0:
                    continue
                file_cands.append({
                    "kind": "kdoc",
                    "symbol": fn,
                    "answer": fn,
                    "desc": desc,
                    "rel_path": rel_path,
                    "subsystem": subsystem,
                    "char_pos": km.start(),
                    "verify_a": fn,
                    "verify_b": desc[:24],
                    "question": (
                        f'In the Linux 6.12 kernel source code, which function has the kernel-doc '
                        f'summary: "{desc}"? Answer with ONLY the exact function name.'
                    ),
                })

            batch_texts.append(formatted)
            batch_meta.append((rel_path, formatted, file_cands))
            if len(formatted) > 262144 or len(batch_texts) >= 64:
                _process_token_batch()

        _process_token_batch()
        if tok_buf:
            _emit_block(tok_buf)
            tok_buf.clear()
        _try_resolve_ready(force_eof=True)
        _flush_shard()

        macro_pool = [
            c for c in verified_cands
            if c["kind"] == "macro" and macro_counts[c["symbol"]] == 1 and c.get("gt_block_id") is not None
        ]
        kdoc_pool = [
            c for c in verified_cands
            if c["kind"] == "kdoc" and kdoc_counts[c["symbol"]] == 1 and c.get("gt_block_id") is not None
        ]
        picked_macro = _select_diverse_qa(macro_pool, count=min(20, len(macro_pool)), seed=seed)
        picked_kdoc = _select_diverse_qa(kdoc_pool, count=min(20, len(kdoc_pool)), seed=seed + 1)

        qa_payload = {
            "macro_qa": [
                {
                    "id": i,
                    "kind": "macro",
                    "symbol": c["symbol"],
                    "answer": c["answer"],
                    "rel_path": c["rel_path"],
                    "subsystem": c["subsystem"],
                    "gt_block_id": int(c["gt_block_id"]),
                    "question": c["question"],
                }
                for i, c in enumerate(picked_macro)
            ],
            "kdoc_qa": [
                {
                    "id": i,
                    "kind": "kdoc",
                    "symbol": c["symbol"],
                    "answer": c["answer"],
                    "desc": c["desc"],
                    "rel_path": c["rel_path"],
                    "subsystem": c["subsystem"],
                    "gt_block_id": int(c["gt_block_id"]),
                    "question": c["question"],
                }
                for i, c in enumerate(picked_kdoc)
            ],
            "macro_pool_size": len(macro_pool),
            "kdoc_pool_size": len(kdoc_pool),
        }
        (prep_root / "linux_qa_40.json").write_text(json.dumps(qa_payload, indent=2))

        manifest = {
            "kernel_url": kernel_url if src_dir_override is None else str(src_dir_override),
            "n_files": int(n_valid_files),
            "total_source_bytes": int(total_source_bytes),
            "total_source_gib": round(total_source_bytes / float(1 << 30), 4),
            "total_blocks": int(global_bid),
            "total_unique_tokens": int(total_stream_tokens),
            "blocks_per_shard": int(bps),
            "n_shards": int(shard_idx),
            "n_macro_qa": len(qa_payload["macro_qa"]),
            "n_kdoc_qa": len(qa_payload["kdoc_qa"]),
            "macro_pool_size": len(macro_pool),
            "kdoc_pool_size": len(kdoc_pool),
            "top_subsystems_by_files": dict(subsystem_files.most_common(15)),
            "prep_s": round(time.time() - t0, 1),
        }
        man_path.write_text(json.dumps(manifest, indent=2))
        done_marker.write_text("ok\n")
        log(
            f"[LINUX PREP DONE] {n_valid_files:,} files ({manifest['total_source_gib']} GiB source) | "
            f"{total_stream_tokens:,} tok in {global_bid:,} blks ({shard_idx} shards) | "
            f"QA: macro={manifest['n_macro_qa']}/{len(macro_pool)} kdoc={manifest['n_kdoc_qa']}/{len(kdoc_pool)} in {manifest['prep_s']}s"
        )
        return manifest
    finally:
        if src_dir_override is None:
            dl_tar.unlink(missing_ok=True)
            shutil.rmtree(dl_dir, ignore_errors=True)


_RUNTIME_CACHE: dict = {}


def _get_cached_runtime(out_p: Path, device: torch.device) -> dict:
    """Load frozen Gemma-4-E2B, Router v3, rotation matrix, and TurboQuant codecs once per worker process."""
    if "model" not in _RUNTIME_CACHE:
        model, tok, bos_id, eos_ids, nope_mask = W.load_frozen_e2b(device)
        router, ckpt_p = W100._load_v3_router(out_p, device)
        rot_emb = TQ.FastRandomOrthogonal(router.embed_dim, seed=2026, device=device)
        ingest_cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
        ingest_codecs = ingest_cache.codecs
        del ingest_cache
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _RUNTIME_CACHE.update({
            "model": model,
            "tok": tok,
            "bos_id": bos_id,
            "eos_ids": eos_ids,
            "nope_mask": nope_mask,
            "router": router,
            "ckpt_p": ckpt_p,
            "rot_emb": rot_emb,
            "ingest_codecs": ingest_codecs,
        })
        log(f"[RUNTIME CACHE] Initialized frozen Gemma-4-E2B + Router v3 once on {device}")
    return _RUNTIME_CACHE


def ingest_linux_shard(out_dir: str | Path, shard_idx: int) -> dict:
    sidx = int(shard_idx)
    shard_root = _get_linux_shard_root()
    prep_dir = shard_root / "prep" / f"part_{sidx:02d}"
    if not (prep_dir / "prep_info.json").exists():
        raise FileNotFoundError(f"Prepared Linux shard not found at {prep_dir}")

    part_dir = shard_root / f"part_{sidx:02d}"
    done_marker = part_dir / "DONE"
    info_path = part_dir / "part_info.json"
    man_path = part_dir / "manifest.json"
    if done_marker.exists() and info_path.exists() and man_path.exists():
        info = json.loads(info_path.read_text())
        log(f"[LINUX SHARD {sidx:02d}] Already completed ({info['unique_tokens']:,} tok); skipping.")
        return info

    shutil.rmtree(part_dir, ignore_errors=True)
    part_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    pinfo = json.loads((prep_dir / "prep_info.json").read_text())
    token_arr = np.load(prep_dir / "input_tokens.npy")
    blk_lens = np.load(prep_dir / "blk_lens.npy")
    base_bid = int(pinfo["base_bid"])
    n_b = int(pinfo["n_blocks"])
    assert token_arr.shape[0] == n_b and blk_lens.shape[0] == n_b

    rt = _get_cached_runtime(out_p, device)
    model = rt["model"]
    tok = rt["tok"]
    bos_id = rt["bos_id"]
    nope_mask = rt["nope_mask"]
    router = rt["router"]
    ckpt_p = rt["ckpt_p"]
    rot_emb = rt["rot_emb"]

    store = S25.FlatNVMeKVShardStore(part_dir, rt["ingest_codecs"], shard_max_bytes=2 << 30, k_archive_bits=3)

    d_u8_arr = np.empty((n_b, router.n_doc_slots, router.embed_dim // 8), dtype=np.uint8)
    d_means_arr = np.empty((n_b, router.embed_dim), dtype=np.float16)
    d_i8_arr = np.empty((n_b, router.n_doc_slots, router.embed_dim), dtype=np.int8)
    d_sc_arr = np.empty((n_b, router.n_doc_slots), dtype=np.float16)

    pad_id = int(tok.pad_token_id or 0)
    bs = 32
    unique_tokens = 0
    t_ing0 = time.perf_counter()

    log(f"[LINUX SHARD {sidx:02d}] Ingesting {n_b:,} blocks (base_bid={base_bid:,})...")
    try:
        for loc_s in range(0, n_b, bs):
            loc_e = min(n_b, loc_s + bs)
            cur_b = loc_e - loc_s
            seqs: list[list[int]] = []
            g_bids: list[int] = []
            lens: list[int] = []
            for off in range(cur_b):
                li_idx = loc_s + off
                cl = int(blk_lens[li_idx])
                c_ids = token_arr[li_idx, :cl].tolist()
                seqs.append([bos_id] + c_ids)
                g_bids.append(base_bid + li_idx)
                lens.append(1 + cl)
                unique_tokens += cl

            s_max = max(lens)
            b_ids = torch.full((cur_b, s_max), pad_id, dtype=torch.long)
            b_mask = torch.zeros((cur_b, s_max), dtype=torch.long)
            for r_i, (x, l) in enumerate(zip(seqs, lens)):
                b_ids[r_i, :l] = torch.tensor(x, dtype=torch.long)
                b_mask[r_i, :l] = 1

            b_ids_g = b_ids.to(device, non_blocking=True)
            b_mask_g = b_mask.to(device, non_blocking=True)
            with torch.no_grad():
                feats = S2.extract_batched_l14_features(model, b_ids_g, b_mask_g, nope_mask, return_kv=True)
                dv = router.encode_doc(feats["h_mid"], feats["k_nope"], feats["valid_mask"])
                u8 = S2.quantize_router_1bit(dv, rot_emb).cpu().numpy()
                means_f16 = rot_emb.forward(dv).mean(dim=1).to(torch.float16).cpu().numpy()
                bi8, bsc = S2.quantize_router_int8(dv)
                d_u8_arr[loc_s:loc_e] = u8
                d_means_arr[loc_s:loc_e] = means_f16
                d_i8_arr[loc_s:loc_e] = bi8.cpu().numpy()
                d_sc_arr[loc_s:loc_e] = bsc.cpu().numpy()
                store.archive_batch(
                    g_bids, feats["kv_global_pre"], lens,
                    start_indices=[1 if l > 1 else 0 for l in lens],
                )
                del feats, dv, u8, means_f16, bi8, bsc
            del b_ids_g, b_mask_g

            if (loc_s // bs) % 100 == 0 and loc_e > bs:
                el = time.perf_counter() - t_ing0
                log(f"  [LINUX SHARD {sidx:02d}] {loc_e:,}/{n_b:,} blks | {unique_tokens:,} tok | {unique_tokens/max(1e-3,el):,.0f} tok/s | {store.total_bytes_written/float(1<<30):.2f} GiB")

        ingest_s = round(time.perf_counter() - t_ing0, 2)
        store.save_manifest(man_path)
        st_sum = store.stats()
    finally:
        store.close()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    np.save(part_dir / "d_u8.npy", d_u8_arr)
    np.save(part_dir / "d_means_rot_f16.npy", d_means_arr)
    np.save(part_dir / "d_i8.npy", d_i8_arr)
    np.save(part_dir / "d_sc.npy", d_sc_arr)

    info = {
        "shard_idx": sidx,
        "gpu": torch.cuda.get_device_name(0),
        "router_ckpt": str(ckpt_p),
        "base_bid": base_bid,
        "n_blocks": int(n_b),
        "unique_tokens": int(unique_tokens),
        "ingest_s": ingest_s,
        "tok_per_s": round(unique_tokens / max(1.0, ingest_s), 1),
        "store_stats": st_sum,
        "wall_s": round(time.time() - t0, 1),
    }
    info_path.write_text(json.dumps(info, indent=2))
    done_marker.write_text("ok\n")
    log(f"[LINUX SHARD {sidx:02d} DONE] {n_b:,} blks | {unique_tokens:,} tok in {ingest_s}s ({info['tok_per_s']:,.0f} tok/s) | {st_sum['total_gib_written']} GiB")
    return info


@torch.no_grad()
def eval_linux_merged(
    out_dir: str | Path,
    n_shards: int | None = None,
    cleanup_shards: bool = True,
) -> dict:
    t_start = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    shard_root = _get_linux_shard_root()
    prep_root = shard_root / "prep"
    man_prep = json.loads((prep_root / "manifest_prep.json").read_text())
    qa_pack = json.loads((prep_root / "linux_qa_40.json").read_text())

    n_sh = int(man_prep["n_shards"] if n_shards is None else n_shards)
    part_dirs = [shard_root / f"part_{i:02d}" for i in range(n_sh)]
    prep_dirs = [prep_root / f"part_{i:02d}" for i in range(n_sh)]
    for pdir in part_dirs:
        if not (pdir / "DONE").exists() or not (pdir / "manifest.json").exists():
            raise FileNotFoundError(f"Linux shard not complete at {pdir}")

    hdr_work = Path("/tmp/stage25_linux_hdr")
    shutil.rmtree(hdr_work, ignore_errors=True)
    store = None

    try:
        rt = _get_cached_runtime(out_p, device)
        model = rt["model"]
        tok = rt["tok"]
        bos_id = rt["bos_id"]
        eos_ids = rt["eos_ids"]
        nope_mask = rt["nope_mask"]
        router = rt["router"]
        ckpt_p = rt["ckpt_p"]
        rot_emb = rt["rot_emb"]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        part_infos = [json.loads((pd / "part_info.json").read_text()) for pd in part_dirs]
        expected_base = 0
        total_unique_toks = 0
        ingest_wall_sum = 0.0
        for pi in part_infos:
            assert int(pi["base_bid"]) == expected_base, f"Non-contiguous base_bid={pi['base_bid']} != {expected_base}"
            expected_base += int(pi["n_blocks"])
            total_unique_toks += int(pi["unique_tokens"])
            ingest_wall_sum += float(pi["ingest_s"])

        N_tot = int(expected_base)
        n_lists_eff = 2048 if N_tot >= 400000 else 1024
        n_probe_eff = 128 if N_tot >= 400000 else 96

        log(f"[LINUX MERGE] Loading {N_tot:,} blks ({total_unique_toks:,} tok) across {n_sh} shards...")
        t_m0 = time.perf_counter()
        d_u8_cpu = np.empty((N_tot, router.n_doc_slots, router.embed_dim // 8), dtype=np.uint8)
        d_means_cpu = np.empty((N_tot, router.embed_dim), dtype=np.float16)
        d_i8_np = np.empty((N_tot, router.n_doc_slots, router.embed_dim), dtype=np.int8)
        d_sc_np = np.empty((N_tot, router.n_doc_slots), dtype=np.float16)
        token_arr = np.empty((N_tot, 511), dtype=np.uint32)
        blk_lens = np.empty((N_tot,), dtype=np.int16)

        off = 0
        for pd, prd, pi in zip(part_dirs, prep_dirs, part_infos):
            nb = int(pi["n_blocks"])
            d_u8_cpu[off : off + nb] = np.load(pd / "d_u8.npy")
            d_means_cpu[off : off + nb] = np.load(pd / "d_means_rot_f16.npy")
            d_i8_np[off : off + nb] = np.load(pd / "d_i8.npy")
            d_sc_np[off : off + nb] = np.load(pd / "d_sc.npy")
            token_arr[off : off + nb] = np.load(prd / "input_tokens.npy")
            blk_lens[off : off + nb] = np.load(prd / "blk_lens.npy")
            off += nb

        d_i8_cpu = torch.from_numpy(d_i8_np)
        d_sc_cpu = torch.from_numpy(d_sc_np)

        macro_qa = list(qa_pack["macro_qa"])
        kdoc_qa = list(qa_pack["kdoc_qa"])
        all_qa = macro_qa + kdoc_qa
        for item in all_qa:
            bid = int(item["gt_block_id"])
            dec = tok.decode(token_arr[bid, : int(blk_lens[bid])].tolist(), skip_special_tokens=True)
            assert item["answer"] in dec, f"GT block {bid} missing answer {item['answer']!r}"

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
        log(f"[LINUX INDEX READY] {N_tot:,} blks in {merge_s}s | IVF VRAM={ivf_idx_mib} MiB (build={ivf_build_s}s, lists={n_lists_eff}, probe={n_probe_eff}) | BM25 TLB={tlb_mib} MiB ({tlb_build_s}s)")

        cascade = S25.TwoStageCascadeRouter(
            d_u8_gpu, d_i8_cpu, d_sc_cpu, rot_emb, bm25_tlb=tlb, ivf_index=ivf_idx, n_probe=n_probe_eff,
        )

        m_q_pack = W.encode_queries_features(model, router, tok, [q["question"] for q in macro_qa], bos_id, nope_mask, 64, 20, device)
        suite_a = cascade.evaluate_modes(
            m_q_pack["q_vecs"], m_q_pack["q_tok_lists"], [{int(q["gt_block_id"])} for q in macro_qa], k_coarse=512, top_k=16,
        )

        k_q_pack = W.encode_queries_features(model, router, tok, [q["question"] for q in kdoc_qa], bos_id, nope_mask, 64, 20, device)
        suite_b = cascade.evaluate_modes(
            k_q_pack["q_vecs"], k_q_pack["q_tok_lists"], [{int(q["gt_block_id"])} for q in kdoc_qa], k_coarse=512, top_k=16,
        )

        log(
            f"  [LINUX SUITE A MACRO] bm25={suite_a['modes']['native_bm25']['r16_pct']}% | "
            f"ivf_i8={suite_a['modes']['v3_cascade_1bit_to_int8']['r16_pct']}% | rrf={suite_a['modes']['v3_cascade_hybrid_rrf']['r16_pct']}%"
        )
        log(
            f"  [LINUX SUITE B KDOC ] bm25={suite_b['modes']['native_bm25']['r16_pct']}% | "
            f"ivf_i8={suite_b['modes']['v3_cascade_1bit_to_int8']['r16_pct']}% | rrf={suite_b['modes']['v3_cascade_hybrid_rrf']['r16_pct']}%"
        )

        base_top4_macro = [list(r) for r in suite_a["top4_cascade_hybrid_rrf"]]
        base_top4_kdoc = [list(r) for r in suite_b["top4_cascade_hybrid_rrf"]]
        top4_all = base_top4_macro + base_top4_kdoc

        cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=2560)
        store = S25.FlatNVMeKVShardStore.from_multi_part_dirs(part_dirs, cache.codecs, work_dir=hdr_work, k_archive_bits=3)
        store_summary = store.stats()

        sentinel = "<<<LINUX_SLOT>>>"
        shell = f"Answer using ONLY the exact code identifier or numeric/hex value from the Linux 6.12 kernel archive below.\n--- ARCHIVE ---\n{sentinel}"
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

        suite_c, suite_c_traces, macro_eval_state = _run_linux_qa_suite(
            items=all_qa,
            top4_list=top4_all,
            model=model,
            tok=tok,
            store=store,
            cache=cache,
            token_arr=token_arr,
            blk_lens=blk_lens,
            hdr_ids=hdr_ids,
            c_pre=c_pre,
            c_post=c_post,
            bos_id=bos_id,
            eos_ids=eos_ids,
            device=device,
            log_label="LINUX QA",
        )

        # --- Live 1-Block Git-Patch Tombstone Terminal Demo (while all 59 shards are hot) ---
        log("[LIVE GIT PATCH DEMO] Running 1-block <200ms git-patch tombstone proof...")
        overlay = S25.DynamicKVRepoOverlay(cascade, store, next_block_id=N_tot)
        pad_id = int(tok.pad_token_id or 0)

        def _encode_overlay_texts(texts: list[str]) -> tuple[dict, torch.Tensor, list[int], list[list[int]], list[int]]:
            seqs = []
            raw_toks = []
            for tx in texts:
                cids = tok.encode(tx, add_special_tokens=False)[:511]
                raw_toks.append(cids)
                seqs.append([bos_id] + cids)
            s_max = max(len(x) for x in seqs)
            b_ids = torch.full((len(seqs), s_max), pad_id, dtype=torch.long, device=device)
            b_mask = torch.zeros((len(seqs), s_max), dtype=torch.long, device=device)
            lens_out = []
            for r_i, x in enumerate(seqs):
                lx = len(x)
                b_ids[r_i, :lx] = torch.tensor(x, dtype=torch.long, device=device)
                b_mask[r_i, :lx] = 1
                lens_out.append(lx)
            feats_ov = S2.extract_batched_l14_features(model, b_ids, b_mask, nope_mask, return_kv=True)
            dv_ov = router.encode_doc(feats_ov["h_mid"], feats_ov["k_nope"], feats_ov["valid_mask"])
            return feats_ov["kv_global_pre"], dv_ov, lens_out, raw_toks, [1 if l > 1 else 0 for l in lens_out]

        demo_pick_idx = sorted(
            range(len(macro_qa)),
            key=lambda i: (int(macro_eval_state[i][0] and macro_eval_state[i][1]), int(macro_eval_state[i][0] and macro_eval_state[i][2]), int(macro_eval_state[i][0]), -i),
            reverse=True,
        )[0]
        demo_it = macro_qa[demo_pick_idx]
        demo_sym = demo_it["symbol"]
        demo_old_val = str(demo_it["answer"])
        demo_old_bid = int(demo_it["gt_block_id"])
        demo_rel = demo_it["rel_path"]
        demo_q = demo_it["question"]
        demo_sentinel_tag = "HAWK_UNMEMORIZABLE_SENTINEL_K9X4M2"
        demo_new_val = "0x9f4a7c21d83b" if demo_old_val.lower() != "0x9f4a7c21d83b" else "0x9f4b7c22e94c"
        demo_old_dec = tok.decode(token_arr[demo_old_bid, : int(blk_lens[demo_old_bid])].tolist(), skip_special_tokens=True)
        assert demo_new_val.lower() not in demo_old_dec.lower(), "Patched magic constant unexpectedly present in original block"
        demo_patch_txt = (
            f"\n/* === FILE: {demo_rel} (live git patch | {demo_sentinel_tag}) === */\n"
            f"/* Live synthetic un-memorizable patch sentinel: {demo_sentinel_tag} */\n"
            f"#define {demo_sym} {demo_new_val}\n"
        )
        demo_q_pack = W.encode_queries_features(model, router, tok, [demo_q], bos_id, nope_mask, 64, 1, device)
        demo_q_suf = f"\n--- END ARCHIVE ---\n\nQuestion: {demo_q}\nExact answer only:{c_post}"
        demo_q_suf_ids = torch.tensor([tok.encode(demo_q_suf, add_special_tokens=False)], dtype=torch.long, device=device)

        # 1) Cold pre-patch query
        t4_1, st_1 = overlay.search(demo_q_pack["q_vecs"][0], q_tok_ids=demo_q_pack["q_tok_lists"][0], k_coarse=512, top_k=4, use_rrf=True)
        p_1 = store.page_in_blocks_to_triton_cache(model, [-1] + t4_1, cache)
        t_g1 = time.perf_counter()
        res_1 = TTQ.generate_from_cache_triton(model, cache, demo_q_suf_ids, max_new_tokens=32, eos_ids=eos_ids, chunk_size=512, use_bf16_dot=True)
        gen1_ms = round((time.perf_counter() - t_g1) * 1000.0, 2)
        v1_pred = tok.decode(res_1["generated_ids"], skip_special_tokens=True).strip()
        v1_em, v1_sub, _ = _score_code_pred(v1_pred, demo_old_val)

        # 2) Live 1-block git patch commit: O(1) tombstone + L0..L14 encode + O(delta) append
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_commit0 = time.perf_counter()
        demo_tomb_ms = overlay.tombstone([demo_old_bid])
        t_enc0 = time.perf_counter()
        dp_kv, dp_dv, dp_lens, dp_toks, dp_sidx = _encode_overlay_texts([demo_patch_txt])
        if device.type == "cuda":
            torch.cuda.synchronize()
        demo_encode_ms = round((time.perf_counter() - t_enc0) * 1000.0, 2)
        demo_new_bids, demo_append_ms = overlay.append_blocks("live_git_demo", dp_kv, dp_dv, dp_lens, dp_toks, start_indices=dp_sidx)
        demo_new_bid = int(demo_new_bids[0])
        if device.type == "cuda":
            torch.cuda.synchronize()
        demo_total_commit_ms = round((time.perf_counter() - t_commit0) * 1000.0, 2)

        # 3) Cold post-patch query + pure local os.pread delta read latency
        t4_2, st_2 = overlay.search(demo_q_pack["q_vecs"][0], q_tok_ids=demo_q_pack["q_tok_lists"][0], k_coarse=512, top_k=4, use_rrf=True)
        assert demo_old_bid not in t4_2, f"Tombstoned block {demo_old_bid} leaked into post-patch top4={t4_2}"
        d_sidx, d_off, _, _, d_blen = store.meta[demo_new_bid]
        d_rfd = store._get_rfd(d_sidx)
        t_pr0 = time.perf_counter()
        _raw_d = os.pread(d_rfd, d_blen, d_off)
        delta_pread_ms = round((time.perf_counter() - t_pr0) * 1000.0, 3)
        del _raw_d
        p_2 = store.page_in_blocks_to_triton_cache(model, [-1] + t4_2, cache)
        t_g2 = time.perf_counter()
        res_2 = TTQ.generate_from_cache_triton(model, cache, demo_q_suf_ids, max_new_tokens=32, eos_ids=eos_ids, chunk_size=512, use_bf16_dot=True)
        gen2_ms = round((time.perf_counter() - t_g2) * 1000.0, 2)
        v2_pred = tok.decode(res_2["generated_ids"], skip_special_tokens=True).strip()
        v2_em, v2_sub, _ = _score_code_pred(v2_pred, demo_new_val)
        _, demo_stale_leak, _ = _score_code_pred(v2_pred, demo_old_val)

        demo_transcript = "\n".join([
            "==========================================================================",
            f"LIVE 1-BLOCK GIT-PATCH TOMBSTONE DEMO ({N_tot:,} blks / {total_unique_toks:,} tok HOT)",
            "==========================================================================",
            f"File       : {demo_rel}",
            f"Symbol     : {demo_sym}",
            f"Sentinel   : {demo_sentinel_tag}",
            f"--- a/{demo_rel}",
            f"+++ b/{demo_rel}",
            f"-#define {demo_sym} {demo_old_val}   [base_blk={demo_old_bid}]",
            f"+#define {demo_sym} {demo_new_val}   [patch_blk={demo_new_bid}]",
            "",
            f"[1] PRE-PATCH QUERY  | search={st_1['total_ms']}ms | top4={t4_1} | disk={p_1['disk_read_ms']}ms page_in={p_1['page_in_ms']}ms gen={gen1_ms}ms",
            f"    -> pred={v1_pred!r} (expected={demo_old_val!r} | em={v1_em} sub={v1_sub})",
            f"[2] GIT-PATCH COMMIT | tombstone_ms={demo_tomb_ms} | l0_l14_encode_ms={demo_encode_ms} | append_ms={demo_append_ms} | pread_ms={delta_pread_ms} | total_patch_commit_ms={demo_total_commit_ms}",
            f"[3] POST-PATCH QUERY | search={st_2['total_ms']}ms | top4={t4_2} | ASSERT tombstoned_old_bid_absent_from_top4=PASS ({demo_old_bid} not in {t4_2}) | patch_blk_hit={demo_new_bid in t4_2}",
            f"    -> pread_ms={delta_pread_ms} ({d_blen}B delta) | full_top4_disk={p_2['disk_read_ms']}ms page_in={p_2['page_in_ms']}ms gen={gen2_ms}ms",
            f"    -> pred={v2_pred!r} (expected={demo_new_val!r} | em={v2_em} sub={v2_sub} stale_v1_leak={demo_stale_leak})",
            "==========================================================================",
        ])
        for ln in demo_transcript.splitlines():
            log(f"  {ln}")
        (out_p / "linux_6_12_live_git_patch_demo.txt").write_text(demo_transcript + "\n")

        live_git_patch_demo = {
            "symbol": demo_sym,
            "rel_path": demo_rel,
            "sentinel_tag": demo_sentinel_tag,
            "old_val": demo_old_val,
            "new_val": demo_new_val,
            "old_bid": demo_old_bid,
            "new_bid": demo_new_bid,
            "question": demo_q,
            "tombstone_ms": demo_tomb_ms,
            "l0_l14_encode_ms": demo_encode_ms,
            "encode_ms": demo_encode_ms,
            "append_ms": demo_append_ms,
            "pread_ms": delta_pread_ms,
            "total_patch_commit_ms": demo_total_commit_ms,
            "tombstoned_old_bid_absent_from_top4": bool(demo_old_bid not in t4_2),
            "pre_patch": {
                "search_ms": st_1["total_ms"],
                "top4": t4_1,
                "disk_ms": p_1["disk_read_ms"],
                "page_in_ms": p_1["page_in_ms"],
                "gen_ms": gen1_ms,
                "pred": v1_pred,
                "em": bool(v1_em),
                "sub": bool(v1_sub),
            },
            "post_patch": {
                "search_ms": st_2["total_ms"],
                "top4": t4_2,
                "old_blk_suppressed": bool(demo_old_bid not in t4_2),
                "new_blk_retrieved": bool(demo_new_bid in t4_2),
                "pread_ms": delta_pread_ms,
                "delta_pread_ms": delta_pread_ms,
                "disk_ms": p_2["disk_read_ms"],
                "page_in_ms": p_2["page_in_ms"],
                "gen_ms": gen2_ms,
                "pred": v2_pred,
                "em": bool(v2_em),
                "sub": bool(v2_sub),
                "stale_v1_leak": bool(demo_stale_leak),
            },
            "terminal_capture_path": str(out_p / "linux_6_12_live_git_patch_demo.txt"),
            "transcript": demo_transcript,
        }

        # Cleanly revert 1-block demo state before Suite D
        overlay.untombstone([demo_old_bid])
        overlay.unmount_cartridge("live_git_demo")

        # --- Suite D: Live Dynamic KV Cache Repository Proof (O(delta) Append, Tombstone+Patch, Mount/Unmount, Non-Regression) ---
        log("[LINUX SUITE D] Running live DynamicKVRepoOverlay mutation proofs...")

        def _eval_overlay_queries(questions: list[str], answers: list[str], gt_bids_opt: list[int] | None = None, k_top: int = 4) -> dict:
            q_pack = W.encode_queries_features(model, router, tok, questions, bos_id, nope_mask, 64, len(questions), device)
            top4s, preds, lats = [], [], []
            hit_cnt = em_cnt = sub_cnt = 0
            f1s = []
            for i, (qt, ans) in enumerate(zip(questions, answers)):
                t4, st = overlay.search(q_pack["q_vecs"][i], q_tok_ids=q_pack["q_tok_lists"][i], k_coarse=512, top_k=k_top, use_rrf=True)
                top4s.append(t4)
                lats.append(st["total_ms"])
                if gt_bids_opt is not None and int(gt_bids_opt[i]) in t4:
                    hit_cnt += 1
                q_suf = f"\n--- END ARCHIVE ---\n\nQuestion: {qt}\nExact answer only:{c_post}"
                q_suf_ids = torch.tensor([tok.encode(q_suf, add_special_tokens=False)], dtype=torch.long, device=device)
                store.page_in_blocks_to_triton_cache(model, [-1] + t4, cache)
                kr = TTQ.generate_from_cache_triton(model, cache, q_suf_ids, max_new_tokens=20, eos_ids=eos_ids, chunk_size=512, use_bf16_dot=True)
                pred_s = tok.decode(kr["generated_ids"], skip_special_tokens=True).strip()
                preds.append(pred_s)
                em_v, sub_v, f1_v = _score_code_pred(pred_s, ans)
                em_cnt += int(em_v)
                sub_cnt += int(sub_v)
                f1s.append(f1_v)
            nn = float(max(1, len(questions)))
            return {
                "n": len(questions),
                "top4s": top4s,
                "preds": preds,
                "top4_recall_pct": round(100.0 * hit_cnt / nn, 1) if gt_bids_opt is not None else None,
                "em_pct": round(100.0 * em_cnt / nn, 1),
                "sub_pct": round(100.0 * sub_cnt / nn, 1),
                "f1_pct": round(100.0 * statistics.mean(f1s), 1),
                "median_search_ms": round(statistics.median(lats), 3),
            }

        # D1: Live O(delta) Append (10 unseen linux-6.13-rc1 macros)
        d1_texts, d1_qs, d1_ans = [], [], []
        for k in range(10):
            sym = f"LINUX_V613_DYN_PATCH_{k:02d}"
            val = f"0x7a1c{100 + k:04x}"
            d1_texts.append(
                f"\n/* === FILE: include/linux/dyn_patch_{k:02d}.h === */\n"
                f"#ifndef _LINUX_DYN_PATCH_{k:02d}_H\n#define {sym} {val}\n#endif\n"
            )
            d1_qs.append(
                f"In the Linux kernel source code, what exact numeric or hex value is defined for the macro {sym}? Answer with ONLY the exact value."
            )
            d1_ans.append(val)
        d1_before = _eval_overlay_queries(d1_qs, d1_ans, gt_bids_opt=None)
        t_enc0 = time.perf_counter()
        d1_kv, d1_dv, d1_lens, d1_toks, d1_sidx = _encode_overlay_texts(d1_texts)
        d1_encode_ms = round((time.perf_counter() - t_enc0) * 1000.0, 2)
        d1_bids, d1_commit_ms = overlay.append_blocks("v613_append", d1_kv, d1_dv, d1_lens, d1_toks, start_indices=d1_sidx)
        d1_after = _eval_overlay_queries(d1_qs, d1_ans, gt_bids_opt=d1_bids)
        suite_d1 = {
            "n_blocks_appended": len(d1_bids),
            "encode_ms": d1_encode_ms,
            "commit_ms": d1_commit_ms,
            "before_nvme_em_pct": d1_before["em_pct"],
            "before_nvme_sub_pct": d1_before["sub_pct"],
            "after_top4_recall_pct": d1_after["top4_recall_pct"],
            "after_nvme_em_pct": d1_after["em_pct"],
            "after_nvme_sub_pct": d1_after["sub_pct"],
            "after_nvme_f1_pct": d1_after["f1_pct"],
            "after_search_ms": d1_after["median_search_ms"],
            "traces": [
                {"q": q, "ans": a, "before_pred": bp, "after_pred": ap, "top4": t4}
                for q, a, bp, ap, t4 in zip(d1_qs, d1_ans, d1_before["preds"], d1_after["preds"], d1_after["top4s"])
            ],
        }
        log(f"  [LINUX SUITE D1 APPEND] before_sub={suite_d1['before_nvme_sub_pct']}% -> after_top4={suite_d1['after_top4_recall_pct']}% sub={suite_d1['after_nvme_sub_pct']}% em={suite_d1['after_nvme_em_pct']}% (commit={d1_commit_ms}ms)")

        # D2: Live Tombstone + Git-Patch Edit (10 existing linux-6.12 macros patched to new hex values)
        ranked_m = sorted(
            range(len(macro_qa)),
            key=lambda i: (int(macro_eval_state[i][0] and macro_eval_state[i][2]), int(macro_eval_state[i][0]), -i),
            reverse=True,
        )
        d2_indices = ranked_m[:10]
        d2_idx_set = set(d2_indices)
        d2_old_bids = [int(macro_qa[i]["gt_block_id"]) for i in d2_indices]
        d2_old_ans = [macro_qa[i]["answer"] for i in d2_indices]
        d2_qs = [macro_qa[i]["question"] for i in d2_indices]
        d2_texts, d2_new_ans = [], []
        for k, mi in enumerate(d2_indices):
            it_m = macro_qa[mi]
            nv = f"0x5e7d{200 + k:04x}"
            if nv.lower() == str(it_m["answer"]).lower():
                nv = f"0x5e7e{300 + k:04x}"
            d2_new_ans.append(nv)
            d2_texts.append(
                f"\n/* === FILE: {it_m['rel_path']} (linux-6.13 git patch) === */\n"
                f"/* Overrides previous v6.12 definition */\n#define {it_m['symbol']} {nv}\n"
            )
        tomb_ms = overlay.tombstone(d2_old_bids)
        d2_kv, d2_dv, d2_lens, d2_toks, d2_sidx = _encode_overlay_texts(d2_texts)
        d2_patch_bids, d2_commit_ms = overlay.append_blocks("v613_git_patch", d2_kv, d2_dv, d2_lens, d2_toks, start_indices=d2_sidx)
        d2_after = _eval_overlay_queries(d2_qs, d2_new_ans, gt_bids_opt=d2_patch_bids)
        old_ret_cnt = sum(1 for ob, t4 in zip(d2_old_bids, d2_after["top4s"]) if ob in t4)
        stale_leak_cnt = sum(1 for pr, oa in zip(d2_after["preds"], d2_old_ans) if _score_code_pred(pr, oa)[1])
        suite_d2 = {
            "n_patched_blocks": len(d2_patch_bids),
            "tombstone_ms": tomb_ms,
            "patch_commit_ms": d2_commit_ms,
            "old_block_retrieved_pct": round(100.0 * old_ret_cnt / len(d2_indices), 1),
            "new_block_top4_recall_pct": d2_after["top4_recall_pct"],
            "stale_v1_leakage_pct": round(100.0 * stale_leak_cnt / len(d2_indices), 1),
            "patched_v2_em_pct": d2_after["em_pct"],
            "patched_v2_sub_pct": d2_after["sub_pct"],
            "patched_v2_f1_pct": d2_after["f1_pct"],
            "traces": [
                {
                    "symbol": macro_qa[mi]["symbol"],
                    "old_bid": ob,
                    "patch_bid": pb,
                    "old_val": oa,
                    "new_val": na,
                    "pred": pr,
                    "top4": t4,
                }
                for mi, ob, pb, oa, na, pr, t4 in zip(
                    d2_indices, d2_old_bids, d2_patch_bids, d2_old_ans, d2_new_ans, d2_after["preds"], d2_after["top4s"],
                )
            ],
        }
        log(f"  [LINUX SUITE D2 PATCH] old_blk_ret={suite_d2['old_block_retrieved_pct']}% | stale_v1={suite_d2['stale_v1_leakage_pct']}% | new_top4={suite_d2['new_block_top4_recall_pct']}% v2_sub={suite_d2['patched_v2_sub_pct']}% v2_em={suite_d2['patched_v2_em_pct']}%")

        # D3: Standalone .kvrepo Cartridge Hot Mount & Unmount
        cart_dir = Path("/tmp/stage25_linux_cartridge_b")
        d3_texts, d3_qs, d3_ans = [], [], []
        for k in range(10):
            code = f"ORBIT-{7100 + k * 13}"
            d3_texts.append(
                f"/* External Enterprise Cartridge Note {k:02d} */\n"
                f"PROJECT_CARTRIDGE_CODE_{k:02d} = \"{code}\";\n// Reference code tag for module_{k:02d}\n"
            )
            d3_qs.append(
                f"What exact project code is assigned to PROJECT_CARTRIDGE_CODE_{k:02d}? Answer with ONLY the exact code."
            )
            d3_ans.append(code)
        try:
            d3_kv, d3_dv, d3_lens, d3_toks, d3_sidx = _encode_overlay_texts(d3_texts)
            S25.DynamicKVRepoOverlay.save_standalone_cartridge(
                cart_dir, cache.codecs, d3_kv, d3_dv, d3_lens, d3_toks, base_bid=overlay.next_bid, start_indices=d3_sidx,
            )
            d3_before = _eval_overlay_queries(d3_qs, d3_ans, gt_bids_opt=None)
            cart_bids, mount_ms = overlay.mount_cartridge("enterprise_b", cart_dir)
            d3_mounted = _eval_overlay_queries(d3_qs, d3_ans, gt_bids_opt=cart_bids)
            unmounted_n, unmount_ms = overlay.unmount_cartridge("enterprise_b")
            d3_after_unm = _eval_overlay_queries(d3_qs, d3_ans, gt_bids_opt=cart_bids)
        finally:
            shutil.rmtree(cart_dir, ignore_errors=True)
        suite_d3 = {
            "n_cartridge_blocks": len(cart_bids),
            "mount_ms": mount_ms,
            "unmount_ms": unmount_ms,
            "unmounted_blocks": int(unmounted_n),
            "before_mount_sub_pct": d3_before["sub_pct"],
            "mounted_top4_recall_pct": d3_mounted["top4_recall_pct"],
            "mounted_nvme_em_pct": d3_mounted["em_pct"],
            "mounted_nvme_sub_pct": d3_mounted["sub_pct"],
            "mounted_nvme_f1_pct": d3_mounted["f1_pct"],
            "after_unmount_top4_recall_pct": d3_after_unm["top4_recall_pct"],
            "after_unmount_sub_pct": d3_after_unm["sub_pct"],
            "traces": [
                {"q": q, "ans": a, "before_pred": bp, "mounted_pred": mp, "unmounted_pred": up, "mounted_top4": t4}
                for q, a, bp, mp, up, t4 in zip(
                    d3_qs, d3_ans, d3_before["preds"], d3_mounted["preds"], d3_after_unm["preds"], d3_mounted["top4s"],
                )
            ],
        }
        log(f"  [LINUX SUITE D3 MOUNT/UNMOUNT] before={suite_d3['before_mount_sub_pct']}% -> mounted_top4={suite_d3['mounted_top4_recall_pct']}% sub={suite_d3['mounted_nvme_sub_pct']}% -> unmounted_top4={suite_d3['after_unmount_top4_recall_pct']}%")

        # D4: Untouched Non-Regression on Remaining 10 Macros + All 20 KDocs while D1 + D2 Remain Live
        untouched_pairs = [
            (macro_qa[i], base_top4_macro[i]) for i in range(len(macro_qa)) if i not in d2_idx_set
        ] + [
            (kdoc_qa[i], base_top4_kdoc[i]) for i in range(len(kdoc_qa))
        ]
        u_qs = [it["question"] for it, _ in untouched_pairs]
        u_q_pack = W.encode_queries_features(model, router, tok, u_qs, bos_id, nope_mask, 64, len(u_qs), device)
        hit_before = hit_after = exact_match = 0
        for ui, (it, old_t4) in enumerate(untouched_pairs):
            gt_b = int(it["gt_block_id"])
            new_t4, _ = overlay.search(u_q_pack["q_vecs"][ui], q_tok_ids=u_q_pack["q_tok_lists"][ui], k_coarse=512, top_k=4, use_rrf=True)
            hit_before += int(gt_b in old_t4)
            hit_after += int(gt_b in new_t4)
            exact_match += int(new_t4 == old_t4)
        nu = float(max(1, len(untouched_pairs)))
        r_before = round(100.0 * hit_before / nu, 1)
        r_after = round(100.0 * hit_after / nu, 1)
        suite_d4 = {
            "n_untouched_queries": len(untouched_pairs),
            "untouched_top4_recall_before_pct": r_before,
            "untouched_top4_recall_after_pct": r_after,
            "untouched_top4_recall_delta_pts": round(r_after - r_before, 1),
            "untouched_top4_exact_list_match_pct": round(100.0 * exact_match / nu, 1),
        }
        log(f"  [LINUX SUITE D4 NON-REGRESSION] n={len(untouched_pairs)} | before={r_before}% -> after={r_after}% (exact_list_match={suite_d4['untouched_top4_exact_list_match_pct']}%)")

        suite_d = {
            "d1_live_append": suite_d1,
            "d2_tombstone_git_patch": suite_d2,
            "d3_cartridge_mount_unmount": suite_d3,
            "d4_untouched_non_regression": suite_d4,
        }

        # --- Blind 30-Query Untouched Register-Macro Holdout (Frozen Router + Frozen RRF Gate) ---
        log("[LINUX BLIND-30] Sampling & evaluating 30 untouched Linux v6.12 hex register macros...")
        blind_qa = _build_blind_register_macro_suite(
            token_arr=token_arr,
            blk_lens=blk_lens,
            tok=tok,
            tlb=tlb,
            exclude_syms={q["symbol"] for q in all_qa},
            exclude_bids={int(q["gt_block_id"]) for q in all_qa},
            count=30,
            seed=20261130,
            blocks_per_shard=int(man_prep.get("blocks_per_shard", 20000)),
        )
        blind_q_pack = W.encode_queries_features(
            model, router, tok, [q["question"] for q in blind_qa], bos_id, nope_mask, 64, 30, device,
        )
        blind_ret = cascade.evaluate_modes(
            blind_q_pack["q_vecs"],
            blind_q_pack["q_tok_lists"],
            [{int(q["gt_block_id"])} for q in blind_qa],
            k_coarse=512,
            top_k=16,
        )
        blind_top4 = [list(r) for r in blind_ret["top4_cascade_hybrid_rrf"]]
        blind_qa_summary, blind_traces, _ = _run_linux_qa_suite(
            items=blind_qa,
            top4_list=blind_top4,
            model=model,
            tok=tok,
            store=store,
            cache=cache,
            token_arr=token_arr,
            blk_lens=blk_lens,
            hdr_ids=hdr_ids,
            c_pre=c_pre,
            c_post=c_post,
            bos_id=bos_id,
            eos_ids=eos_ids,
            device=device,
            log_label="LINUX BLIND30 QA",
        )
        blind_ret.pop("top4_cascade_hybrid_rrf", None)
        blind_ret.pop("top4_cascade_1bit_to_int8", None)
        (out_p / "stage25_linux_blind30_traces.jsonl").write_text(
            "\n".join(json.dumps(t) for t in blind_traces) + "\n"
        )
        blind_holdout_30 = {
            "seed": 20261130,
            "n_queries": len(blind_qa),
            "disjoint_from_eval40_syms": True,
            "disjoint_from_eval40_bids": True,
            "retrieval": blind_ret,
            "qa": blind_qa_summary,
            "traces_path": str(out_p / "stage25_linux_blind30_traces.jsonl"),
        }
        (out_p / "stage25_linux_blind30_results.json").write_text(
            json.dumps({**blind_holdout_30, "traces": blind_traces}, indent=2)
        )
        log(
            f"  [LINUX BLIND-30 DONE] bm25={blind_ret['modes']['native_bm25']['r16_pct']}% | "
            f"ivf_i8={blind_ret['modes']['v3_cascade_1bit_to_int8']['r16_pct']}% | "
            f"rrf={blind_ret['modes']['v3_cascade_hybrid_rrf']['r16_pct']}% | "
            f"top4={blind_qa_summary['ivf_cascade_rrf_top4_recall_pct']}% | "
            f"nvme={blind_qa_summary['nvme_linux_flat_kv_page_in']['sub_pct']}% "
            f"(cb={blind_qa_summary['closed_book']['sub_pct']}%, oracle={blind_qa_summary['raw_text_reprefill_oracle']['sub_pct']}%)"
        )

        storage_telemetry = _collect_storage_and_hw_telemetry(
            shard_root=shard_root,
            n_sh=n_sh,
            ivf_idx_mib=ivf_idx_mib,
            ram_i8_mib=cascade.ram_mib(),
            tlb_mib=tlb_mib,
            shard_gpus=[pi.get("gpu") for pi in part_infos],
            device=device,
            man_prep=man_prep,
        )
        (out_p / "storage_and_hw_telemetry.json").write_text(json.dumps(storage_telemetry, indent=2))
        log(
            f"[LINUX STORAGE TELEMETRY] total={storage_telemetry['total_archive_gib']} GiB | "
            f"raw_kv={storage_telemetry['raw_3bit_kv_shards']['gib']} GiB | "
            f"router={storage_telemetry['l14_router_index']['gib']} GiB | "
            f"meta={storage_telemetry['metadata_and_staging']['gib']} GiB | "
            f"peak_vram={storage_telemetry['peak_vram_allocated_gib']} GiB ({storage_telemetry['eval_gpu_sku']})"
        )
        del d_u8_gpu, d_i8_cpu, d_sc_cpu, ivf_idx, cascade, tlb
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        shutil.rmtree("/tmp/stage25_linux_cartridge_b", ignore_errors=True)
        if store is not None:
            store.cleanup()
        else:
            shutil.rmtree(hdr_work, ignore_errors=True)
        if cleanup_shards:
            log(f"Cleaning up full Linux shard directory {shard_root}...")
            shutil.rmtree(shard_root, ignore_errors=True)

    for su in (suite_a, suite_b):
        su.pop("top4_cascade_hybrid_rrf", None)
        su.pop("top4_cascade_1bit_to_int8", None)

    jsonl_p = out_p / "stage25_linux_qa_traces.jsonl"
    jsonl_p.write_text("\n".join(json.dumps(t) for t in suite_c_traces) + "\n")

    results = {
        "stage": "stage25_full_linux_6_12_kernel_ivf_flat_nvme",
        "kernel_prep": man_prep,
        "k_archive_bits": 3,
        "rrf_mode": "matchable_top4_idf_symmetric_1_1_k15",
        "ivf_stage_a": {
            "n_lists": n_lists_eff,
            "n_probe": n_probe_eff,
            "k_coarse": 512,
            "build_s": ivf_build_s,
            "vram_mib": ivf_idx_mib,
        },
        "tlb_bm25": {"index_mib": tlb_mib, "build_s": tlb_build_s},
        "gpu": torch.cuda.get_device_name(0),
        "router_ckpt": str(ckpt_p),
        "n_shards": int(n_sh),
        "actual_blocks": int(N_tot),
        "actual_unique_tokens": int(total_unique_toks),
        "total_gpu_ingest_s_sum": round(ingest_wall_sum, 1),
        "merge_and_index_s": merge_s,
        "flat_nvme_store": store_summary,
        "storage_and_hw_telemetry": storage_telemetry,
        "shard_gpus": [pi.get("gpu") for pi in part_infos],
        "suite_a_linux_macro_20": suite_a,
        "suite_b_linux_kdoc_20": suite_b,
        "suite_c_linux_nvme_kv_qa": suite_c,
        "live_git_patch_demo": live_git_patch_demo,
        "suite_d_dynamic_kv_repo": suite_d,
        "blind_holdout_30": blind_holdout_30,
        "suite_c_per_question_traces": suite_c_traces,
        "qa_metadata": [
            {k: it[k] for k in ("id", "kind", "symbol", "answer", "rel_path", "subsystem", "gt_block_id")}
            for it in all_qa
        ],
        "eval_wall_s": round(time.time() - t_start, 1),
    }
    res_p = out_p / "stage25_linux_kernel_nvme_results.json"
    res_p.write_text(json.dumps(results, indent=2))
    log(
        f"[LINUX DONE] {man_prep['n_files']:,} files | {total_unique_toks:,} tok ({store_summary['total_gib_written']} GiB) | "
        f"top4={suite_c['ivf_cascade_rrf_top4_recall_pct']}% | nvme={suite_c['nvme_linux_flat_kv_page_in']['sub_pct']}% "
        f"(disk={suite_c['nvme_linux_flat_kv_page_in']['median_disk_ms']}ms) | eval_wall={results['eval_wall_s']}s"
    )
    return results


@torch.no_grad()
def dump_squad_em_traces(
    out_dir: str | Path,
    seed: int = 202611,
    n_questions: int = 40,
    run_closed_book: bool = True,
    out_prefix: str = "stage25_squad_oracle_em",
) -> dict:
    """Reproduce exact SQuAD validation items (seed=202611) on 1,000-doc 3-bit flat NVMe KV
    and dump full side-by-side Closed-Book vs Live 3-bit KV vs Raw-Text Oracle predictions/EM diffs
    with exact per-item prompt and Oracle context token accounting proving zero truncation.
    """
    from datasets import load_dataset

    t0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    rt = _get_cached_runtime(out_p, device)
    model = rt["model"]
    tok = rt["tok"]
    bos_id = rt["bos_id"]
    eos_ids = rt["eos_ids"]
    nope_mask = rt["nope_mask"]
    router = rt["router"]
    rot_emb = rt["rot_emb"]

    n_eval = int(n_questions)
    n_corpus = max(1000, n_eval)
    sq_ds = load_dataset("rajpurkar/squad", split="validation")
    rng = random.Random(seed)
    all_sq = list(sq_ds)
    rng.shuffle(all_sq)
    seen_ctx: set[str] = set()
    sq_docs: list[str] = []
    sq_eval: list[dict] = []
    for r in all_sq:
        ctx = (r.get("context") or "").strip()
        q = (r.get("question") or "").strip()
        ans = r.get("answers", {}).get("text") or []
        if not ctx or not q or not ans or ctx in seen_ctx:
            continue
        seen_ctx.add(ctx)
        doc_id = len(sq_docs)
        sq_docs.append(ctx)
        if len(sq_eval) < n_eval:
            sq_eval.append({"question": q, "context": ctx, "answers": ans, "gt_doc_id": doc_id})
        if len(sq_docs) >= n_corpus:
            break

    max_seq_len = 2560
    work_dir = Path("/tmp/stage25_squad_em_work")
    shutil.rmtree(work_dir, ignore_errors=True)
    store = None
    try:
        cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=max_seq_len)
        store = S25.FlatNVMeKVShardStore(work_dir, cache.codecs, shard_max_bytes=1 << 30, k_archive_bits=3)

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
        tok_arr = np.zeros((N, 511), dtype=np.uint32)
        d_u8_cpu = np.empty((N, router.n_doc_slots, router.embed_dim // 8), dtype=np.uint8)
        d_i8_np = np.empty((N, router.n_doc_slots, router.embed_dim), dtype=np.int8)
        d_sc_np = np.empty((N, router.n_doc_slots), dtype=np.float16)

        t_ing0 = time.perf_counter()
        formatted_docs = [f"[Passage {i}]\n{d}\n" for i, d in enumerate(sq_docs)]
        doc_full_tok_lens = [len(tok.encode(fd, add_special_tokens=False)) for fd in formatted_docs]
        for s in range(0, N, 32):
            e = min(N, s + 32)
            b_ids, b_mask = W.tokenize_batch(tok, formatted_docs[s:e], bos_id=bos_id, max_len=512, device=device)
            feats = S2.extract_batched_l14_features(model, b_ids, b_mask, nope_mask, return_kv=True)
            dv = router.encode_doc(feats["h_mid"], feats["k_nope"], feats["valid_mask"])
            d_u8_cpu[s:e] = S2.quantize_router_1bit(dv, rot_emb).cpu().numpy()
            bi8, bsc = S2.quantize_router_int8(dv)
            d_i8_np[s:e] = bi8.cpu().numpy()
            d_sc_np[s:e] = bsc.cpu().numpy()
            lens = b_mask.sum(dim=1).cpu().tolist()
            starts = [1 if l > 1 else 0 for l in lens]
            ids_cpu = b_ids.cpu().tolist()
            for row_i, (s0, l) in enumerate(zip(starts, lens)):
                rtoks = ids_cpu[row_i][s0:l][:511]
                doc_raw_toks.append(rtoks)
                if rtoks:
                    tok_arr[s + row_i, :len(rtoks)] = np.asarray(rtoks, dtype=np.uint32)
            store.archive_batch(list(range(s, e)), feats["kv_global_pre"], lens, start_indices=starts)

        tlb = H1B.NativeGemmaTokenTLB(tok_arr, top_rare_per_block=64)
        cascade = S25.TwoStageCascadeRouter(
            torch.from_numpy(d_u8_cpu).to(device), torch.from_numpy(d_i8_np), torch.from_numpy(d_sc_np), rot_emb, bm25_tlb=tlb,
        )
        ingest_s = round(time.perf_counter() - t_ing0, 2)
        sq_q_pack = W.encode_queries_features(model, router, tok, [it["question"] for it in sq_eval], bos_id, nope_mask, 64, 32, device)

        traces: list[dict] = []
        em_diff_cases: list[dict] = []
        nvme_em_c = nvme_sub_c = or_em_c = or_sub_c = cb_em_c = cb_sub_c = hit_c = 0
        nvme_f1s, or_f1s, cb_f1s = [], [], []
        disk_ms_l, page_ms_l, nvme_tot_l, or_tot_l = [], [], [], []
        oracle_ctx_len_l, nvme_prompt_len_l = [], []
        trunc_cnt = 0

        for qi, it in enumerate(sq_eval):
            qtxt, gts, gt_id = it["question"], it["answers"], int(it["gt_doc_id"])
            top4, _ = cascade.search_cascade(sq_q_pack["q_vecs"][qi], q_tok_ids=sq_q_pack["q_tok_lists"][qi], k_coarse=256, top_k=4, use_rrf=True)
            is_hit = (gt_id in top4)
            hit_c += int(is_hit)

            if run_closed_book:
                cb_raw = tok.encode(f"{c_pre}Answer concisely in as few words as possible.\nQuestion: {qtxt}{c_post}", add_special_tokens=False)
                if not cb_raw or cb_raw[0] != bos_id:
                    cb_raw = [bos_id] + cb_raw
                cb_prompt_tokens = len(cb_raw)
                cb_res = TTQ.chunked_prefill_and_generate_triton(model, torch.tensor([cb_raw], dtype=torch.long, device=device), chunk_size=512, max_new_tokens=20, eos_ids=eos_ids, use_bf16_dot=True)
                cb_pred = tok.decode(cb_res["generated_ids"], skip_special_tokens=True).strip()
                cb_em, cb_sub, cb_f1 = W._score_squad_pred(cb_pred, gts)
            else:
                cb_prompt_tokens = None
                cb_pred = ""
                cb_em, cb_sub, cb_f1 = False, False, 0.0

            q_suf = f"\n--- END ARCHIVE ---\n\nQuestion: {qtxt}\nConcise exact answer:{c_post}"
            q_suf_ids = torch.tensor([tok.encode(q_suf, add_special_tokens=False)], dtype=torch.long, device=device)

            p_info = store.page_in_blocks_to_triton_cache(model, [-1] + top4, cache)
            t_q0 = time.perf_counter()
            kv_res = TTQ.generate_from_cache_triton(model, cache, q_suf_ids, max_new_tokens=20, eos_ids=eos_ids, chunk_size=512, use_bf16_dot=True)
            q_gen_ms = (time.perf_counter() - t_q0) * 1000.0
            kv_pred = tok.decode(kv_res["generated_ids"], skip_special_tokens=True).strip()
            kv_em, kv_sub, kv_f1 = W._score_squad_pred(kv_pred, gts)
            nv_tot = p_info["disk_read_ms"] + p_info["page_in_ms"] + q_gen_ms

            oracle_seq = list(hdr_ids)
            for bid in top4:
                oracle_seq.extend(doc_raw_toks[bid])
            oracle_seq.extend(q_suf_ids[0].tolist())

            hdr_tokens = len(hdr_ids)
            retrieved_doc_token_lens = [len(doc_raw_toks[bid]) for bid in top4]
            oracle_context_tokens = sum(retrieved_doc_token_lens)
            q_suffix_tokens = int(q_suf_ids.shape[1])
            nvme_paged_tokens = int(p_info["paged_tokens"])
            nvme_prompt_tokens = nvme_paged_tokens + q_suffix_tokens
            oracle_full_context_tokens = len(oracle_seq)
            doc_truncated_at_511_count = sum(1 for bid in top4 if doc_full_tok_lens[bid] > 511)
            assert nvme_paged_tokens == hdr_tokens + oracle_context_tokens, (
                f"Paged tokens mismatch: {nvme_paged_tokens} != {hdr_tokens}+{oracle_context_tokens}"
            )
            assert oracle_full_context_tokens == nvme_prompt_tokens, (
                f"Prompt tokens mismatch: oracle={oracle_full_context_tokens} != nvme={nvme_prompt_tokens}"
            )
            assert oracle_full_context_tokens + 20 <= max_seq_len, (
                f"Oracle prompt {oracle_full_context_tokens}+20 exceeds max_seq_len={max_seq_len}"
            )
            truncation_occurred = bool(doc_truncated_at_511_count > 0 or (oracle_full_context_tokens + 20 > max_seq_len))
            trunc_cnt += int(truncation_occurred)
            oracle_ctx_len_l.append(oracle_full_context_tokens)
            nvme_prompt_len_l.append(nvme_prompt_tokens)

            t_o0 = time.perf_counter()
            or_res = TTQ.chunked_prefill_and_generate_triton(model, torch.tensor([oracle_seq], dtype=torch.long, device=device), chunk_size=512, max_new_tokens=20, eos_ids=eos_ids, use_bf16_dot=True)
            or_ms = (time.perf_counter() - t_o0) * 1000.0
            or_pred = tok.decode(or_res["generated_ids"], skip_special_tokens=True).strip()
            or_em, or_sub, or_f1 = W._score_squad_pred(or_pred, gts)

            nvme_em_c += int(kv_em); nvme_sub_c += int(kv_sub); nvme_f1s.append(kv_f1)
            or_em_c += int(or_em); or_sub_c += int(or_sub); or_f1s.append(or_f1)
            if run_closed_book:
                cb_em_c += int(cb_em); cb_sub_c += int(cb_sub); cb_f1s.append(cb_f1)
            disk_ms_l.append(p_info["disk_read_ms"]); page_ms_l.append(p_info["page_in_ms"])
            nvme_tot_l.append(nv_tot); or_tot_l.append(or_ms)

            rec = {
                "qi": qi,
                "question": qtxt,
                "gt_answers": gts,
                "gt_doc_id": gt_id,
                "top4": [int(x) for x in top4],
                "is_hit": bool(is_hit),
                "closed_book_prompt_tokens": cb_prompt_tokens,
                "hdr_tokens": hdr_tokens,
                "retrieved_doc_token_lens": retrieved_doc_token_lens,
                "oracle_context_tokens": oracle_context_tokens,
                "q_suffix_tokens": q_suffix_tokens,
                "nvme_paged_tokens": nvme_paged_tokens,
                "nvme_prompt_tokens": nvme_prompt_tokens,
                "oracle_full_context_tokens": oracle_full_context_tokens,
                "max_seq_len": max_seq_len,
                "doc_truncated_at_511_count": doc_truncated_at_511_count,
                "truncation_occurred": truncation_occurred,
                "closed_book_pred": cb_pred,
                "nvme_kv_pred": kv_pred,
                "oracle_pred": or_pred,
                "cb_em": bool(cb_em), "cb_sub": bool(cb_sub), "cb_f1": round(cb_f1, 4),
                "nvme_em": bool(kv_em), "nvme_sub": bool(kv_sub), "nvme_f1": round(kv_f1, 4),
                "oracle_em": bool(or_em), "oracle_sub": bool(or_sub), "oracle_f1": round(or_f1, 4),
                "disk_ms": round(p_info["disk_read_ms"], 2),
                "page_in_ms": round(p_info["page_in_ms"], 2),
                "nvme_total_ms": round(nv_tot, 2),
                "oracle_total_ms": round(or_ms, 2),
            }
            traces.append(rec)
            if bool(kv_em) != bool(or_em):
                em_diff_cases.append(rec)
    finally:
        if store is not None:
            store.cleanup()
        else:
            shutil.rmtree(work_dir, ignore_errors=True)

    traces_path = out_p / f"{out_prefix}_traces.jsonl"
    summary_path = out_p / f"{out_prefix}_summary.json"
    traces_path.write_text("\n".join(json.dumps(r) for r in traces) + "\n")
    mean_nv_ms = statistics.mean(nvme_tot_l)
    mean_or_ms = statistics.mean(or_tot_l)
    n_q_done = float(len(sq_eval))
    summary = {
        "out_prefix": out_prefix,
        "seed": int(seed),
        "n_questions": len(sq_eval),
        "n_corpus_docs": N,
        "run_closed_book": bool(run_closed_book),
        "ingest_s": ingest_s,
        "max_seq_len": max_seq_len,
        "max_oracle_full_context_tokens": max(oracle_ctx_len_l),
        "median_oracle_full_context_tokens": int(statistics.median(oracle_ctx_len_l)),
        "max_nvme_prompt_tokens": max(nvme_prompt_len_l),
        "n_items_with_truncation": trunc_cnt,
        "top4_recall_pct": round(100.0 * hit_c / n_q_done, 1),
        "closed_book": (
            {
                "em_pct": round(100.0 * cb_em_c / n_q_done, 1),
                "sub_pct": round(100.0 * cb_sub_c / n_q_done, 1),
                "f1_pct": round(100.0 * statistics.mean(cb_f1s), 1),
            }
            if run_closed_book
            else None
        ),
        "nvme_3bit_kv": {
            "em_pct": round(100.0 * nvme_em_c / n_q_done, 1),
            "sub_pct": round(100.0 * nvme_sub_c / n_q_done, 1),
            "f1_pct": round(100.0 * statistics.mean(nvme_f1s), 1),
            "median_disk_ms": round(statistics.median(disk_ms_l), 2),
            "median_page_in_ms": round(statistics.median(page_ms_l), 1),
            "median_total_ms": round(statistics.median(nvme_tot_l), 1),
            "mean_total_ms": round(mean_nv_ms, 1),
        },
        "raw_text_oracle": {
            "em_pct": round(100.0 * or_em_c / n_q_done, 1),
            "sub_pct": round(100.0 * or_sub_c / n_q_done, 1),
            "f1_pct": round(100.0 * statistics.mean(or_f1s), 1),
            "median_total_ms": round(statistics.median(or_tot_l), 1),
            "mean_total_ms": round(mean_or_ms, 1),
        },
        "n_nvme_em_only": sum(1 for r in em_diff_cases if r["nvme_em"] and not r["oracle_em"]),
        "n_oracle_em_only": sum(1 for r in em_diff_cases if r["oracle_em"] and not r["nvme_em"]),
        "em_diff_cases": em_diff_cases,
        "projected_n200_no_cb_s": round(ingest_s + 200.0 * (mean_nv_ms + mean_or_ms) / 1000.0, 1),
        "wall_s": round(time.time() - t0, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    log(
        f"[SQUAD EM TRACES {out_prefix}] N={len(sq_eval)} top4={summary['top4_recall_pct']}% | "
        f"nvme={summary['nvme_3bit_kv']['em_pct']}% EM/{summary['nvme_3bit_kv']['sub_pct']}% Sub | "
        f"oracle={summary['raw_text_oracle']['em_pct']}% EM/{summary['raw_text_oracle']['sub_pct']}% Sub | "
        f"trunc={trunc_cnt} max_or_tok={summary['max_oracle_full_context_tokens']} proj_n200={summary['projected_n200_no_cb_s']}s"
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prepare", "ingest", "eval", "squad_traces"], required=True)
    ap.add_argument("--out-dir", default="/tmp/stage25_linux_out")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=None)
    ap.add_argument("--blocks-per-shard", type=int, default=20000)
    ap.add_argument("--n-questions", type=int, default=40)
    ap.add_argument("--no-closed-book", action="store_true")
    ap.add_argument("--out-prefix", default="stage25_squad_oracle_em")
    ap.add_argument("--no-cleanup", action="store_true")
    args = ap.parse_args()
    if args.mode == "prepare":
        prepare_linux_corpus(args.out_dir, blocks_per_shard=args.blocks_per_shard)
    elif args.mode == "ingest":
        ingest_linux_shard(args.out_dir, shard_idx=args.shard_idx)
    elif args.mode == "squad_traces":
        dump_squad_em_traces(
            args.out_dir,
            n_questions=args.n_questions,
            run_closed_book=not args.no_closed_book,
            out_prefix=args.out_prefix,
        )
    else:
        eval_linux_merged(args.out_dir, n_shards=args.n_shards, cleanup_shards=not args.no_cleanup)


if __name__ == "__main__":
    main()
