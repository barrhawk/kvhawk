#!/usr/bin/env python3
"""KVHawk v0.2 Experiment Worker:
  1. Strict subsystem-disjoint Linux v6.12 split:
       - Train ONLY on `{"drivers", "arch", "sound"}` (Kernel-Doc zero-overlap, Macro `#define`, C intent comments/structs)
       - Eval ONLY on strictly unseen `{"mm", "kernel", "security", "crypto", "block", "lib", "fs", "net"}`
       - Asserts 0% overlap in subsystems, file paths, and symbols.
  2. Code-Contrastive Router v4 (`NativeL14MultiVectorRouter`, same 824K-param architecture as v3):
       - Warm-started from `checkpoints/stage2_v3_router_e2b.pt`
       - Mixed training: Linux code positives + diverse prose replay + in-file sibling 511-tok hard negatives + MoCo FIFO queue (`Q=1024`) + STE 1-bit loss.
  3. Prose Non-Regression A/B (v3 vs v4 on NQ-10K, SciFact OOD, 0-KW Para 40).
  4. Real Local NVMe Unseen Linux (~12M tok) Retrieval A/B (v3 vs v4) + Live 3-Bit KV Page-In QA (`Unseen-Blind-30`, `Unseen-KDoc-20`).
  5. Fair Local NVMe TTFT Crossover (`2K -> 64K` tokens) vs Native HF PyTorch BF16 SDPA Prefill (`logits_last_token_only`) + `POSIX_FADV_DONTNEED` cold NVMe proof.
  6. Clean Warmed Full-511-Token In-Place Live Git-Patch Tombstone Capture.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import statistics
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import gemma4_1m_yarn_delta_pt as YD
import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import stage2_nope_kv_router as S2
import stage25_flat_nvme_kv as S25
import triton_turboquant_attn as TTQ
import worker_stage2_nope_router as W
import worker_stage25_v3_and_10m as W25
import worker_stage25_linux_kernel as WL


TRAIN_SUBSYSTEMS = {"drivers", "arch", "sound"}
EVAL_SUBSYSTEMS = ("mm", "kernel", "security", "crypto", "block", "lib", "fs", "net")
assert TRAIN_SUBSYSTEMS.isdisjoint(set(EVAL_SUBSYSTEMS))

C_BLOCK_COMMENT_RE = re.compile(r"/\*\s*\n?\s*\*?\s*([^*]{36,200}?)\s*\*/", re.DOTALL)
C_STRUCT_RE = re.compile(r"\b(struct\s+[a-z_][a-z0-9_]{3,36})\s*\{([^{}]{24,220})\}", re.DOTALL)

KDOC_TEMPLATES = [
    "{desc}",
    "Linux kernel function that {desc_l}",
    "Kernel helper: {desc}",
    "Which Linux kernel C function handles: {desc_l}?",
    "In the Linux kernel source code, which function has the kernel-doc summary: \"{desc}\"?",
    "Find C implementation for: {desc_l}",
    "Linux subsystem routine responsible for {desc_l}",
    "Function summary in kernel docs: {desc}",
]

MACRO_TEMPLATES = [
    "{sym}",
    "#define {sym}",
    "Constant macro definition {sym}",
    "Numeric or hex value of Linux macro {sym}",
    "Where is #define {sym} declared?",
    "Linux kernel register or flag constant {sym}",
    "In the Linux 6.12 kernel source code, what exact numeric or hex value is defined for the macro {sym}?",
    "Kernel preprocessor symbol {sym} value",
]

INTENT_TEMPLATES = [
    "{desc}",
    "Linux kernel code implementing: {desc_l}",
    "Find C source block describing: {desc_l}",
    "Kernel internal comment: {desc}",
]


def log(msg: str):
    W.log(msg)


def _norm_comment(txt: str) -> str:
    lines = []
    for ln in txt.splitlines():
        ln = re.sub(r"^\s*\*+\s?", "", ln).strip()
        if ln:
            lines.append(ln)
    out = re.sub(r"\s+", " ", " ".join(lines)).strip()
    if any(b in out for b in ("SPDX-", "Copyright", "copyright", "=== FILE:", "http://", "https://")):
        return ""
    if not out.isascii() or len(out) < 36 or len(out.split()) < 6:
        return ""
    return out[:180]


def _encode_texts_fast(tok, texts: list[str], batch_size: int = 256) -> list[list[int]]:
    if hasattr(tok, "__call__"):
        out: list[list[int]] = []
        for s in range(0, len(texts), batch_size):
            batch = texts[s : s + batch_size]
            res = tok(batch, add_special_tokens=False)
            out.extend(res["input_ids"])
        return out
    return [tok.encode(t, add_special_tokens=False) for t in texts]


def _extract_kdoc_eval_candidates(
    dec_txt: str,
    rel_path: str,
    subsystem: str,
    bid: int,
    kdoc_counts: Counter[str],
    train_syms: set[str],
) -> list[dict]:
    out = []
    for km in WL.KDOC_QA_RE.finditer(dec_txt):
        fn, desc = km.group(1), km.group(2).strip()
        if kdoc_counts[fn] != 1 or fn in train_syms or not desc.isascii():
            continue
        if any(ch in desc for ch in ("/*", "*/", "@", "\\")) or len(desc.split()) < 4 or desc.endswith("-"):
            continue
        overlap = sum(1 for pt in fn.lower().split("_") if len(pt) >= 4 and pt in desc.lower())
        if overlap > 0:
            continue
        if fn in dec_txt and desc[:24] in dec_txt:
            out.append({
                "kind": "kdoc",
                "symbol": fn,
                "answer": fn,
                "desc": desc,
                "rel_path": rel_path,
                "subsystem": subsystem,
                "gt_block_id": int(bid),
                "question": (
                    f'In the Linux 6.12 kernel source code, which function has the kernel-doc '
                    f'summary: "{desc}"? Answer with ONLY the exact function name.'
                ),
            })
    return out


def _extract_macro_eval_candidates(
    dec_txt: str,
    rel_path: str,
    subsystem: str,
    bid: int,
    blk_len: int,
    macro_counts: Counter[str],
    train_syms: set[str],
) -> list[dict]:
    out = []
    for mm in WL.MACRO_QA_RE.finditer(dec_txt):
        sym, val = mm.group(1), mm.group(2)
        if macro_counts[sym] != 1 or sym in train_syms:
            continue
        if mm.end(2) >= len(dec_txt):
            continue
        out.append({
            "kind": "macro",
            "symbol": sym,
            "answer": val,
            "rel_path": rel_path,
            "subsystem": subsystem,
            "gt_block_id": int(bid),
            "blk_len": int(blk_len),
            "is_hex": bool(val.lower().startswith("0x")),
            "question": (
                f"In the Linux 6.12 kernel source code, what exact numeric or hex value is "
                f"defined for the macro {sym}? Answer with ONLY the exact value."
            ),
        })
    return out


def prepare_subsystem_disjoint_linux(
    tok,
    max_train_blocks: int = 80000,
    max_eval_blocks: int = 24000,
    block_size: int = 511,
    max_macro_eval: int = 50,
    max_kdoc_eval: int = 50,
    max_blind_eval: int = 30,
    seed: int = 20261201,
    src_dir_override: str | Path | None = None,
    kernel_url: str = WL.KERNEL_DEFAULT_URL,
) -> dict:
    """Walk Linux v6.12 tree once and emit strictly subsystem-disjoint train & eval corpora."""
    t0 = time.perf_counter()
    dl_tar = Path("/tmp/linux-6.12-v02.tar.xz")
    dl_dir = Path("/tmp/linux_kernel_src_v02")
    eval_sub_set = set(EVAL_SUBSYSTEMS)

    try:
        if src_dir_override is not None:
            src_root = Path(src_dir_override)
        else:
            shutil.rmtree(dl_dir, ignore_errors=True)
            dl_dir.mkdir(parents=True, exist_ok=True)
            dl_tar.unlink(missing_ok=True)
            log(f"[V0.2 PREP] Downloading {kernel_url}...")
            req = urllib.request.Request(kernel_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=240) as resp, open(dl_tar, "wb") as fout:
                shutil.copyfileobj(resp, fout, length=1 << 20)
            log(f"[V0.2 PREP] Downloaded {dl_tar.stat().st_size / (1 << 20):.1f} MiB; extracting via tarfile(r:xz)...")
            with tarfile.open(dl_tar, "r:xz") as tf:
                try:
                    tf.extractall(dl_dir, filter="data")
                except TypeError:
                    tf.extractall(dl_dir)
            dl_tar.unlink(missing_ok=True)
            subdirs = [d for d in dl_dir.iterdir() if d.is_dir()]
            src_root = subdirs[0] if len(subdirs) == 1 else dl_dir

        all_files = WL._walk_sorted_source_files(src_root)
        train_files_by_sub: dict[str, list[tuple[Path, str]]] = defaultdict(list)
        eval_files_by_sub: dict[str, list[tuple[Path, str]]] = defaultdict(list)
        macro_counts: Counter[str] = Counter()
        kdoc_counts: Counter[str] = Counter()

        # Pass 1: partition files by top-level subsystem and collect global symbol uniqueness
        valid_train_files: list[tuple[Path, str, str, str]] = []
        valid_eval_files_by_sub: dict[str, list[tuple[Path, str, str]]] = defaultdict(list)
        for p in all_files:
            rel_path = p.relative_to(src_root).as_posix()
            sub = rel_path.split("/", 1)[0] if "/" in rel_path else "root"
            in_tr = sub in TRAIN_SUBSYSTEMS
            in_ev = sub in eval_sub_set
            if not in_tr and not in_ev:
                continue
            try:
                raw = p.read_bytes()
            except OSError:
                continue
            if not raw or b"\x00" in raw[:4096]:
                continue
            content = raw.decode("utf-8", errors="replace")
            for mm in WL.ANY_DEFINE_RE.finditer(content):
                macro_counts[mm.group(1)] += 1
            for km in WL.ANY_KDOC_RE.finditer(content):
                kdoc_counts[km.group(1)] += 1
            if in_tr:
                valid_train_files.append((p, rel_path, sub, content))
                train_files_by_sub[sub].append((p, rel_path))
            else:
                valid_eval_files_by_sub[sub].append((p, rel_path, content))
                eval_files_by_sub[sub].append((p, rel_path))

        log(
            f"[V0.2 PREP] Scanned files in {time.perf_counter() - t0:.1f}s | "
            f"train_files={len(valid_train_files):,} | eval_files={sum(len(v) for v in valid_eval_files_by_sub.values()):,}"
        )

        # Deterministic interleaved selection of training files across drivers/arch/sound
        rng = random.Random(seed)
        tr_by_sub: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for _, rel, sub, content in valid_train_files:
            tr_by_sub[sub].append((rel, sub, content))
        for sub in tr_by_sub:
            rng.shuffle(tr_by_sub[sub])
        tr_ordered: list[tuple[str, str, str]] = []
        max_len_sub = max((len(v) for v in tr_by_sub.values()), default=0)
        for i in range(max_len_sub):
            for sub in sorted(TRAIN_SUBSYSTEMS):
                if i < len(tr_by_sub[sub]):
                    tr_ordered.append(tr_by_sub[sub][i])

        # Build TRAIN blocks & mine code contrastive pools
        train_kdoc: list[dict] = []
        train_macro: list[dict] = []
        train_c_intent: list[dict] = []
        file_to_blocks: dict[str, list[str]] = {}
        train_paths: set[str] = set()
        train_syms: set[str] = set()
        train_blocks_cnt = 0

        # Chunk files in batches for fast Rust tokenization
        def _chunk_file_group(file_items: list[tuple[str, str, str]], max_blks: int, is_eval: bool):
            nonlocal train_blocks_cnt
            blks_out: list[tuple[str, str, list[int], str]] = []  # (rel_path, sub, toks, dec_txt)
            bs_tok = 128
            for s0 in range(0, len(file_items), bs_tok):
                if len(blks_out) >= max_blks:
                    break
                chunk = file_items[s0 : s0 + bs_tok]
                hdr_strs = [f"\n/* === FILE: {rel} === */\n" for rel, _, _ in chunk]
                body_strs = [cnt for _, _, cnt in chunk]
                hdr_enc = _encode_texts_fast(tok, hdr_strs)
                body_enc = _encode_texts_fast(tok, body_strs)
                for (rel, sub, _), h_ids, b_ids in zip(chunk, hdr_enc, body_enc):
                    if not b_ids:
                        continue
                    h_eff = h_ids[: max(4, block_size // 3)]
                    pay_cap = max(8, block_size - len(h_eff))
                    f_blocks: list[list[int]] = []
                    pos = 0
                    while pos < len(b_ids):
                        seg = h_eff + b_ids[pos : pos + pay_cap]
                        if len(seg) >= min(20, block_size // 2) or pos == 0:
                            f_blocks.append(seg[:block_size])
                        pos += pay_cap
                        if len(blks_out) + len(f_blocks) >= max_blks:
                            break
                    for blk_toks in f_blocks:
                        dec = tok.decode(blk_toks, skip_special_tokens=True)
                        blks_out.append((rel, sub, blk_toks, dec))
                        if len(blks_out) >= max_blks:
                            break
            return blks_out

        # For train files, filter first to files likely yielding useful blocks plus extra files for sibling blocks
        tr_chunks = _chunk_file_group(tr_ordered, max_train_blocks, is_eval=False)
        for rel, sub, _, dec in tr_chunks:
            train_blocks_cnt += 1
            train_paths.add(rel)
            blk_idx = len(file_to_blocks.get(rel, ()))
            file_to_blocks.setdefault(rel, []).append(dec)

            for km in WL.KDOC_QA_RE.finditer(dec):
                fn, desc = km.group(1), km.group(2).strip()
                if not desc.isascii() or len(desc.split()) < 4 or desc.endswith("-"):
                    continue
                if any(ch in desc for ch in ("/*", "*/", "@", "\\")):
                    continue
                if fn.lower() in desc.lower():
                    continue
                if any(pt in desc.lower() for pt in fn.lower().split("_") if len(pt) >= 4):
                    continue
                train_syms.add(fn)
                train_kdoc.append({"rel_path": rel, "blk_idx": blk_idx, "symbol": fn, "desc": desc, "doc": dec})

            for mm in WL.MACRO_QA_RE.finditer(dec):
                sym, val = mm.group(1), mm.group(2)
                if mm.end(2) >= len(dec):
                    continue
                train_syms.add(sym)
                train_macro.append({"rel_path": rel, "blk_idx": blk_idx, "symbol": sym, "val": val, "doc": dec})

            for cm in C_BLOCK_COMMENT_RE.finditer(dec):
                desc = _norm_comment(cm.group(1))
                if not desc:
                    continue
                if desc in dec:
                    train_c_intent.append({"rel_path": rel, "blk_idx": blk_idx, "symbol": desc[:24], "desc": desc, "doc": dec})
                    break
            else:
                sm = C_STRUCT_RE.search(dec)
                if sm:
                    sname = sm.group(1).strip()
                    desc = re.sub(r"\s+", " ", f"{sname} fields: {sm.group(2)[:120]}").strip()
                    train_c_intent.append({"rel_path": rel, "blk_idx": blk_idx, "symbol": sname, "desc": desc, "doc": dec})

        # Build strictly unseen EVAL corpus balanced across all 8 EVAL_SUBSYSTEMS
        per_sub_target = max(1, max_eval_blocks // len(EVAL_SUBSYSTEMS))
        ev_blks_all: list[tuple[str, str, list[int], str]] = []
        used_eval_files: set[str] = set()
        leftover_eval_files: list[tuple[str, str, str]] = []
        sub_block_counts: Counter[str] = Counter()

        for sub in EVAL_SUBSYSTEMS:
            sub_items = [(rel, sub, cnt) for _, rel, cnt in valid_eval_files_by_sub.get(sub, [])]
            rng.shuffle(sub_items)
            cap_here = per_sub_target
            got = _chunk_file_group(sub_items, cap_here, is_eval=True)
            for b in got:
                ev_blks_all.append(b)
                used_eval_files.add(b[0])
                sub_block_counts[sub] += 1
            for rel, _, cnt in sub_items:
                if rel not in used_eval_files:
                    leftover_eval_files.append((rel, sub, cnt))

        rem = max_eval_blocks - len(ev_blks_all)
        if rem > 0 and leftover_eval_files:
            rng.shuffle(leftover_eval_files)
            extra_got = _chunk_file_group(leftover_eval_files, rem, is_eval=True)
            for b in extra_got:
                ev_blks_all.append(b)
                sub_block_counts[b[1]] += 1

        N_eval = len(ev_blks_all)
        eval_token_arr = np.zeros((N_eval, block_size), dtype=np.uint32)
        eval_blk_lens = np.zeros((N_eval,), dtype=np.int16)
        eval_dec_texts: list[str] = []
        eval_rel_paths: list[str] = []
        eval_subsystems: list[str] = []

        kdoc_eval_cands: list[dict] = []
        macro_eval_cands: list[dict] = []
        blind_hex_cands: list[dict] = []

        for bid, (rel, sub, toks, dec) in enumerate(ev_blks_all):
            assert sub in eval_sub_set and sub not in TRAIN_SUBSYSTEMS
            assert rel not in train_paths
            eval_token_arr[bid, : len(toks)] = np.asarray(toks, dtype=np.uint32)
            eval_blk_lens[bid] = len(toks)
            eval_dec_texts.append(dec)
            eval_rel_paths.append(rel)
            eval_subsystems.append(sub)

            kdoc_eval_cands.extend(_extract_kdoc_eval_candidates(dec, rel, sub, bid, kdoc_counts, train_syms))
            mc = _extract_macro_eval_candidates(dec, rel, sub, bid, len(toks), macro_counts, train_syms)
            macro_eval_cands.extend(mc)
            for m in mc:
                if m["is_hex"] and len(m["answer"]) >= 5:
                    blind_hex_cands.append(m)

        unseen_kdoc = WL._select_diverse_qa(kdoc_eval_cands, count=min(max_kdoc_eval, len(kdoc_eval_cands)), seed=seed)
        unseen_macro = WL._select_diverse_qa(macro_eval_cands, count=min(max_macro_eval, len(macro_eval_cands)), seed=seed + 1)
        taken_syms = {x["symbol"] for x in unseen_macro} | {x["symbol"] for x in unseen_kdoc} | train_syms
        taken_bids = {int(x["gt_block_id"]) for x in unseen_macro} | {int(x["gt_block_id"]) for x in unseen_kdoc}
        blind_filt = [c for c in blind_hex_cands if c["symbol"] not in taken_syms and int(c["gt_block_id"]) not in taken_bids]
        unseen_blind = WL._select_diverse_qa(blind_filt, count=min(max_blind_eval, len(blind_filt)), seed=seed + 2)

        for idx, it in enumerate(unseen_kdoc):
            it["id"] = idx
        for idx, it in enumerate(unseen_macro):
            it["id"] = idx
        for idx, it in enumerate(unseen_blind):
            it["id"] = idx

        eval_syms = {x["symbol"] for x in (unseen_kdoc + unseen_macro + unseen_blind)}
        assert train_paths.isdisjoint(set(eval_rel_paths))
        assert train_syms.isdisjoint(eval_syms)
        assert {x["symbol"] for x in unseen_blind}.isdisjoint({x["symbol"] for x in unseen_macro})

        prep_s = round(time.perf_counter() - t0, 2)
        log(
            f"[V0.2 PREP DONE] {prep_s}s | train_blocks={train_blocks_cnt:,} "
            f"(kdoc={len(train_kdoc):,}, macro={len(train_macro):,}, intent={len(train_c_intent):,}) | "
            f"eval_blocks={N_eval:,} ({sum(int(x) for x in eval_blk_lens):,} tok across {dict(sub_block_counts)}) | "
            f"eval_qa=(kdoc={len(unseen_kdoc)}, macro={len(unseen_macro)}, blind={len(unseen_blind)})"
        )
        return {
            "prep_s": prep_s,
            "block_size": int(block_size),
            "train_subsystems": sorted(TRAIN_SUBSYSTEMS),
            "eval_subsystems": list(EVAL_SUBSYSTEMS),
            "train_blocks": int(train_blocks_cnt),
            "train_files": len(train_paths),
            "eval_blocks": int(N_eval),
            "eval_unique_tokens": int(eval_blk_lens.sum()),
            "eval_subsystem_blocks": dict(sub_block_counts),
            "code_pools": {
                "train_kdoc": train_kdoc,
                "train_macro": train_macro,
                "train_c_intent": train_c_intent,
            },
            "file_to_blocks": file_to_blocks,
            "eval_token_arr": eval_token_arr,
            "eval_blk_lens": eval_blk_lens,
            "eval_dec_texts": eval_dec_texts,
            "eval_rel_paths": eval_rel_paths,
            "eval_subsystems_per_blk": eval_subsystems,
            "unseen_kdoc": unseen_kdoc,
            "unseen_macro": unseen_macro,
            "unseen_blind": unseen_blind,
            "train_syms_count": len(train_syms),
            "leakage_checks": {
                "subsystems_disjoint": True,
                "file_paths_disjoint": True,
                "symbols_disjoint": True,
                "blind_disjoint_from_macro": True,
            },
        }
    finally:
        if src_dir_override is None:
            dl_tar.unlink(missing_ok=True)
            shutil.rmtree(dl_dir, ignore_errors=True)


def _format_code_query(rng: random.Random, pool_name: str, item: dict) -> str:
    if pool_name == "train_kdoc":
        d = item["desc"]
        dl = d[0].lower() + d[1:] if len(d) > 1 else d.lower()
        return rng.choice(KDOC_TEMPLATES).format(desc=d, desc_l=dl)
    if pool_name == "train_macro":
        return rng.choice(MACRO_TEMPLATES).format(sym=item["symbol"])
    d = item["desc"]
    dl = d[0].lower() + d[1:] if len(d) > 1 else d.lower()
    return rng.choice(INTENT_TEMPLATES).format(desc=d, desc_l=dl)


def _sample_code_hard_negative(
    rng: random.Random,
    item: dict,
    file_to_blocks: dict[str, list[str]],
    all_code_docs: list[str],
) -> str:
    f_blks = file_to_blocks.get(item["rel_path"], ())
    if len(f_blks) > 1:
        bidx = int(item["blk_idx"])
        cand_idxs = [i for i in range(len(f_blks)) if i != bidx]
        if cand_idxs:
            # Prefer immediately adjacent block in the same file when present
            adj = [i for i in (bidx - 1, bidx + 1) if 0 <= i < len(f_blks)]
            pick_i = rng.choice(adj) if (adj and rng.random() < 0.7) else rng.choice(cand_idxs)
            return f_blks[pick_i]
    return all_code_docs[rng.randrange(len(all_code_docs))]


def train_stage2_v4_code_router(
    model,
    tok,
    bos_id: int,
    nope_mask: torch.Tensor,
    v3_ckpt_path: str | Path,
    code_pools: dict[str, list[dict]],
    file_to_blocks: dict[str, list[str]],
    prose_train: dict,
    device: torch.device,
    steps: int = 600,
    batch_size: int = 64,
    micro_batch_size: int = 32,
    max_code_len: int = 512,
    max_q_len: int = 64,
    queue_size: int = 1024,
    ste_1bit_weight: float = 0.35,
    lr: float = 3e-4,
    seed: int = 202612,
) -> tuple[S2.NativeL14MultiVectorRouter, list[dict]]:
    """Warm-start from v3 router and train code-contrastive Router v4 with in-file hard negatives + MoCo FIFO queue."""
    rng = random.Random(seed)
    ckpt = torch.load(v3_ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]

    router = S2.NativeL14MultiVectorRouter(
        hidden_dim=int(cfg["hidden_dim"]),
        nope_dim=int(cfg["nope_dim"]),
        mlp_dim=int(cfg.get("mlp_dim", 512)),
        pool_dim=int(cfg["pool_dim"]),
        embed_dim=int(cfg["embed_dim"]),
        n_doc_slots=int(cfg["n_doc_slots"]),
        n_query_slots=int(cfg["n_query_slots"]),
    ).to(device)
    router.load_state_dict(ckpt["state_dict_fp32"], strict=True)
    rot_emb = TQ.FastRandomOrthogonal(router.embed_dim, seed=2026, device=device)

    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-2)
    warmup = min(40, max(1, steps // 10))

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
            sub_m = b_mask[s0:e0]
            real_max = max(2, int(sub_m.sum(dim=1).max().item()))
            f = S2.extract_batched_l14_features(model, b_ids[s0:e0, :real_max], sub_m[:, :real_max], nope_mask, return_kv=False)
            hs.append(f["h_mid"])
            ks.append(f["k_nope"].to(f["h_mid"].dtype))
            ms.append(f["valid_mask"])
        # Re-pad if micro-batches had different sequence lengths
        mmax = max(x.shape[1] for x in hs)
        out_h = torch.zeros((n, mmax, hs[0].shape[-1]), dtype=hs[0].dtype, device=device)
        out_k = torch.zeros((n, mmax, ks[0].shape[-1]), dtype=ks[0].dtype, device=device)
        out_m = torch.zeros((n, mmax), dtype=ms[0].dtype, device=device)
        cur = 0
        for h_i, k_i, m_i in zip(hs, ks, ms):
            bi, si = h_i.shape[0], h_i.shape[1]
            out_h[cur : cur + bi, :si] = h_i
            out_k[cur : cur + bi, :si] = k_i
            out_m[cur : cur + bi, :si] = m_i
            cur += bi
        return out_h, out_k, out_m

    tr_kdoc = code_pools["train_kdoc"] or code_pools["train_macro"]
    tr_macro = code_pools["train_macro"] or code_pools["train_kdoc"]
    tr_intent = code_pools["train_c_intent"] or tr_kdoc
    all_code_docs = [x["doc"] for x in (tr_kdoc + tr_macro + tr_intent)]

    train_ms = prose_train["train_ms"]
    train_nq = prose_train["train_nq"]
    train_sq = prose_train["train_squad"]
    train_sc = prose_train["train_sciq"]

    # Batch mix scaled cleanly for arbitrary batch_size
    n_kdoc = max(1, int(round(batch_size * 18 / 64)))
    n_macro = max(1, int(round(batch_size * 14 / 64)))
    n_int = max(1, int(round(batch_size * 8 / 64)))
    n_prose = max(1, batch_size - (n_kdoc + n_macro + n_int))
    n_ms = max(1, int(round(n_prose * 10 / 24)))
    n_nq = max(0, int(round(n_prose * 6 / 24)))
    n_sq = max(0, int(round(n_prose * 4 / 24)))
    n_sc = max(0, n_prose - (n_ms + n_nq + n_sq))

    mem_queue: torch.Tensor | None = None
    history: list[dict] = []
    t0 = time.perf_counter()
    router.train()

    for st in range(1, steps + 1):
        queries: list[str] = []
        pos_docs: list[str] = []
        hard_docs: list[str] = []
        code_items_step: list[tuple[str, dict]] = []

        for _ in range(n_kdoc):
            it = tr_kdoc[rng.randrange(len(tr_kdoc))]
            queries.append(_format_code_query(rng, "train_kdoc", it))
            pos_docs.append(it["doc"])
            code_items_step.append(("train_kdoc", it))
        for _ in range(n_macro):
            it = tr_macro[rng.randrange(len(tr_macro))]
            queries.append(_format_code_query(rng, "train_macro", it))
            pos_docs.append(it["doc"])
            code_items_step.append(("train_macro", it))
        for _ in range(n_int):
            it = tr_intent[rng.randrange(len(tr_intent))]
            queries.append(_format_code_query(rng, "train_c_intent", it))
            pos_docs.append(it["doc"])
            code_items_step.append(("train_c_intent", it))

        for _ in range(n_ms):
            q, p, h = train_ms[rng.randrange(len(train_ms))]
            queries.append(q); pos_docs.append(p); hard_docs.append(h)
        for _ in range(n_nq):
            q, a = train_nq[rng.randrange(len(train_nq))]
            queries.append(q); pos_docs.append(a)
        for _ in range(n_sq):
            q, c = train_sq[rng.randrange(len(train_sq))]
            queries.append(q); pos_docs.append(c)
        for _ in range(n_sc):
            q, sup = train_sc[rng.randrange(len(train_sc))]
            queries.append(q); pos_docs.append(sup)

        # In-file / code hard negatives (~25% of batch alongside MS-MARCO BM25 hard negs)
        n_code_hard = max(2, batch_size // 4)
        for ci in range(min(n_code_hard, len(code_items_step))):
            _, it = code_items_step[rng.randrange(len(code_items_step))]
            hard_docs.append(_sample_code_hard_negative(rng, it, file_to_blocks, all_code_docs))

        q_ids, q_mask = W.tokenize_batch(tok, queries, bos_id=bos_id, max_len=max_q_len, device=device)
        d_ids, d_mask = W.tokenize_batch(tok, pos_docs, bos_id=bos_id, max_len=max_code_len, device=device)
        h_ids, h_mask = W.tokenize_batch(tok, hard_docs, bos_id=bos_id, max_len=max_code_len, device=device)

        with torch.no_grad():
            qh, qk, qvm = _extract_micro(q_ids, q_mask)
            dh, dk, dvm = _extract_micro(d_ids, d_mask)
            hh, hk, hvm = _extract_micro(h_ids, h_mask)

        opt.zero_grad()
        q_vecs = router.encode_query(qh, qk, qvm)
        d_pos = router.encode_doc(dh, dk, dvm)
        d_hard = router.encode_doc(hh, hk, hvm)

        loss, info = router.compute_contrastive_loss(
            q_vecs,
            d_pos,
            d_hard=d_hard,
            mem_queue=mem_queue,
            div_weight=0.05,
            rot_emb=rot_emb,
            ste_1bit_weight=ste_1bit_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            new_mem = d_pos.detach()
            mem_queue = new_mem if mem_queue is None else torch.cat([new_mem, mem_queue], dim=0)[:queue_size]

        if st == 1 or st % 50 == 0 or st == steps:
            el = time.perf_counter() - t0
            row = {
                "step": st,
                "elapsed_s": round(el, 1),
                "queue_len": int(mem_queue.shape[0]),
                **{k: round(v, 4) for k, v in info.items()},
            }
            history.append(row)
            log(
                f"  [V4 TRAIN {st:4d}/{steps}] nce={info['loss_nce']:.3f} (1bit={info['loss_nce_1bit']:.3f}) | "
                f"div={info['loss_div']:.4f} | acc={info['inbatch_acc']*100:5.1f}% | scale={info['logit_scale']:.1f} | {el:.1f}s"
            )

    router.eval()
    return router, history


@torch.no_grad()
def run_prose_non_regression_ab(
    model,
    tok,
    bos_id: int,
    nope_mask: torch.Tensor,
    router_v3: S2.NativeL14MultiVectorRouter,
    router_v4: S2.NativeL14MultiVectorRouter,
    data: dict,
    device: torch.device,
) -> dict:
    """Head-to-head v3 vs v4 prose non-regression on disjoint NQ-10K, 0-KW Para 40, and SciFact OOD."""
    log("Running Prose Non-Regression A/B (v3 vs v4 on NQ-10K, 0-KW Para, SciFact OOD)...")
    out: dict = {}

    nq_pack_v3 = W.encode_corpus_features_and_router(
        model, router_v3, tok, data["eval_nq_docs"], bos_id, nope_mask,
        max_len=256, batch_size=64, device=device, keep_token_ids=True,
    )
    nq_tlb = W._build_native_bm25(nq_pack_v3["token_rows"], block_len=256)
    nq_q_v3 = W.encode_queries_features(model, router_v3, tok, data["nq_queries"], bos_id, nope_mask, 64, 64, device)
    para_q_v3 = W.encode_queries_features(model, router_v3, tok, data["para_queries"], bos_id, nope_mask, 64, 40, device)
    out["nq10k_v3"] = W25.evaluate_v3_all_modes("nq_unseen_10k", nq_pack_v3, nq_q_v3, data["nq_gts"], nq_tlb, device)["retrievers"]
    out["para40_v3"] = W25.evaluate_v3_all_modes("0kw_para_40", nq_pack_v3, para_q_v3, data["para_gts"], nq_tlb, device)["retrievers"]
    del nq_pack_v3, nq_q_v3, para_q_v3
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    nq_pack_v4 = W.encode_corpus_features_and_router(
        model, router_v4, tok, data["eval_nq_docs"], bos_id, nope_mask,
        max_len=256, batch_size=64, device=device, keep_token_ids=False,
    )
    nq_q_v4 = W.encode_queries_features(model, router_v4, tok, data["nq_queries"], bos_id, nope_mask, 64, 64, device)
    para_q_v4 = W.encode_queries_features(model, router_v4, tok, data["para_queries"], bos_id, nope_mask, 64, 40, device)
    out["nq10k_v4"] = W25.evaluate_v3_all_modes("nq_unseen_10k", nq_pack_v4, nq_q_v4, data["nq_gts"], nq_tlb, device)["retrievers"]
    out["para40_v4"] = W25.evaluate_v3_all_modes("0kw_para_40", nq_pack_v4, para_q_v4, data["para_gts"], nq_tlb, device)["retrievers"]
    del nq_pack_v4, nq_q_v4, para_q_v4, nq_tlb
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sf_pack_v3 = W.encode_corpus_features_and_router(
        model, router_v3, tok, data["sf_docs"], bos_id, nope_mask,
        max_len=384, batch_size=32, device=device, keep_token_ids=True,
    )
    sf_tlb = W._build_native_bm25(sf_pack_v3["token_rows"], block_len=384)
    sf_q_v3 = W.encode_queries_features(model, router_v3, tok, data["sf_queries"], bos_id, nope_mask, 64, 64, device)
    out["scifact_v3"] = W25.evaluate_v3_all_modes("mteb_scifact_ood", sf_pack_v3, sf_q_v3, data["sf_gts"], sf_tlb, device)["retrievers"]
    del sf_pack_v3, sf_q_v3
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sf_pack_v4 = W.encode_corpus_features_and_router(
        model, router_v4, tok, data["sf_docs"], bos_id, nope_mask,
        max_len=384, batch_size=32, device=device, keep_token_ids=False,
    )
    sf_q_v4 = W.encode_queries_features(model, router_v4, tok, data["sf_queries"], bos_id, nope_mask, 64, 64, device)
    out["scifact_v4"] = W25.evaluate_v3_all_modes("mteb_scifact_ood", sf_pack_v4, sf_q_v4, data["sf_gts"], sf_tlb, device)["retrievers"]
    del sf_pack_v4, sf_q_v4, sf_tlb
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _drop_os_page_cache(store: S25.FlatNVMeKVShardStore, block_ids: list[int]):
    """Drop page cache pages for block slices so local os.pread exercises real physical NVMe."""
    adv = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if adv is None or dontneed is None:
        return
    for bid in block_ids:
        sidx, off, _, _, blen = store.meta[int(bid)]
        rfd = store._get_rfd(sidx)
        try:
            adv(rfd, int(off), int(blen), dontneed)
        except OSError:
            pass


def _make_linux_shell(tok, bos_id: int, device: torch.device, model, nope_mask, store: S25.FlatNVMeKVShardStore):
    sentinel = "<<<LINUX_SLOT>>>"
    shell = f"Answer using ONLY the exact code identifier or numeric/hex value from the Linux 6.12 kernel archive below.\n--- ARCHIVE ---\n{sentinel}"
    try:
        shell_txt = tok.apply_chat_template([{"role": "user", "content": shell}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    except TypeError:
        shell_txt = tok.apply_chat_template([{"role": "user", "content": shell}], tokenize=False, add_generation_prompt=False)
    except Exception:
        shell_txt = f"<start_of_turn>user\n{shell}"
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
    except Exception:
        close_txt = "<start_of_turn>user\nQ_HERE<end_of_turn>\n<start_of_turn>model\n"
    c_pre, c_post = close_txt.split("Q_HERE", 1)
    return hdr_ids, c_pre, c_post


@torch.no_grad()
def run_local_nvme_ttft_crossover(
    model,
    tok,
    store: S25.FlatNVMeKVShardStore,
    eval_token_arr: np.ndarray,
    eval_blk_lens: np.ndarray,
    hdr_ids: list[int],
    c_post: str,
    eos_ids: set[int],
    device: torch.device,
    block_counts: tuple[int, ...] = (4, 16, 32, 64, 128),
    n_trials: int = 5,
    seed: int = 202612,
) -> dict:
    """Compare real cold/warm NVMe KVHawk page-in TTFT vs fair Native HF PyTorch BF16 SDPA prefill (`logits_last_token_only`)."""
    N_tot = int(eval_token_arr.shape[0])
    rng = random.Random(seed)
    q_suf = f"\n--- END ARCHIVE ---\n\nQuestion: Which constant or helper is defined in the first block?\nExact answer only:{c_post}"
    q_suf_ids = torch.tensor([tok.encode(q_suf, add_special_tokens=False)], dtype=torch.long, device=device)

    max_need_tok = max(block_counts) * int(eval_token_arr.shape[1]) + len(hdr_ids) + int(q_suf_ids.shape[1]) + 128
    xo_cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=max_need_tok)

    def _run_native_bf16_ttft(full_ids: torch.LongTensor) -> tuple[float, float, str]:
        mode_used = "native_bf16_sdpa_single_shot"
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            out = model(input_ids=full_ids, use_cache=True, logits_to_keep=1)
            _tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
            del out
        except torch.cuda.OutOfMemoryError:
            mode_used = "native_bf16_sdpa_chunked_4096"
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pkv = None
            last_logits = None
            T_f = int(full_ids.shape[1])
            for s in range(0, T_f, 4096):
                e = min(T_f, s + 4096)
                out_c = model(input_ids=full_ids[:, s:e], past_key_values=pkv, use_cache=True, logits_to_keep=1)
                pkv = out_c.past_key_values
                if e >= T_f:
                    last_logits = out_c.logits[:, -1, :]
                del out_c
            _tok = int(last_logits.argmax(dim=-1).item())
            del pkv, last_logits
        if device.type == "cuda":
            torch.cuda.synchronize()
            pk_mib = round(torch.cuda.max_memory_allocated(device) / float(1 << 20), 2)
            torch.cuda.empty_cache()
        else:
            pk_mib = 0.0
        _ = _tok
        return (time.perf_counter() - t0) * 1000.0, pk_mib, mode_used

    def _run_kvhawk_ttft(bids: list[int], cold: bool) -> tuple[float, float, float, float, float]:
        if cold:
            _drop_os_page_cache(store, [-1] + bids)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        p_info = store.page_in_blocks_to_triton_cache(model, [-1] + bids, xo_cache)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_q0 = time.perf_counter()
        _ = TTQ.generate_from_cache_triton(
            model, xo_cache, q_suf_ids, max_new_tokens=1, eos_ids=eos_ids, chunk_size=4096, use_bf16_dot=True,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
            pk_mib = round(torch.cuda.max_memory_allocated(device) / float(1 << 20), 2)
        else:
            pk_mib = 0.0
        q_suf_ms = (time.perf_counter() - t_q0) * 1000.0
        tot_ms = p_info["disk_read_ms"] + p_info["page_in_ms"] + q_suf_ms
        return p_info["disk_read_ms"], p_info["page_in_ms"], q_suf_ms, tot_ms, pk_mib

    all_bids_pool = list(range(N_tot))
    rows: list[dict] = []
    for nb in block_counts:
        if nb > N_tot:
            continue
        cold_reads, cold_pages, cold_qsufs, cold_tots, cold_vrams = [], [], [], [], []
        warm_reads, warm_tots = [], []
        nat_tots, nat_vrams = [], []
        tok_lens = []
        mode_labels = set()

        for tr in range(n_trials + 1):  # trial 0 = warmup (unmeasured)
            picks = rng.sample(all_bids_pool, nb)
            seq = list(hdr_ids)
            for b in picks:
                seq.extend(eval_token_arr[b, : int(eval_blk_lens[b])].tolist())
            seq.extend(q_suf_ids[0].tolist())
            full_ids = torch.tensor([seq], dtype=torch.long, device=device)

            cr, cp, cq, ct, cv = _run_kvhawk_ttft(picks, cold=True)
            wr, _, _, wt, _ = _run_kvhawk_ttft(picks, cold=False)
            nt, nv, nmode = _run_native_bf16_ttft(full_ids)
            del full_ids

            if tr == 0:
                continue
            cold_reads.append(cr); cold_pages.append(cp); cold_qsufs.append(cq); cold_tots.append(ct); cold_vrams.append(cv)
            warm_reads.append(wr); warm_tots.append(wt)
            nat_tots.append(nt); nat_vrams.append(nv)
            tok_lens.append(len(seq))
            mode_labels.add(nmode)

        c_med = statistics.median(cold_tots)
        w_med = statistics.median(warm_tots)
        n_med = statistics.median(nat_tots)
        kv_vram = max(cold_vrams)
        nat_vram = max(nat_vrams)
        row = {
            "n_blocks": int(nb),
            "median_prompt_tokens": int(statistics.median(tok_lens)),
            "cold_nvme_pread_ms": round(statistics.median(cold_reads), 2),
            "warm_oscache_pread_ms": round(statistics.median(warm_reads), 2),
            "page_in_ms": round(statistics.median(cold_pages), 2),
            "q_suffix_first_tok_ms": round(statistics.median(cold_qsufs), 2),
            "kvhawk_cold_ttft_ms": round(c_med, 2),
            "kvhawk_warm_ttft_ms": round(w_med, 2),
            "native_bf16_ttft_ms": round(n_med, 2),
            "native_baseline_mode": ",".join(sorted(mode_labels)),
            "ttft_speedup_cold_x": round(n_med / max(1e-3, c_med), 2),
            "ttft_speedup_warm_x": round(n_med / max(1e-3, w_med), 2),
            "kvhawk_peak_vram_mib": kv_vram,
            "native_peak_vram_mib": nat_vram,
        }
        rows.append(row)
        log(
            f"  [XO nb={nb:3d} ~{row['median_prompt_tokens']:6d} tok] "
            f"KVHawk cold={row['kvhawk_cold_ttft_ms']:7.2f}ms (pread={row['cold_nvme_pread_ms']:5.2f}ms, page={row['page_in_ms']:5.2f}ms) | "
            f"warm={row['kvhawk_warm_ttft_ms']:7.2f}ms | NativeBF16={row['native_bf16_ttft_ms']:8.2f}ms | "
            f"speedup=(cold={row['ttft_speedup_cold_x']}x, warm={row['ttft_speedup_warm_x']}x) [{row['native_baseline_mode']}]"
        )

    del xo_cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "n_trials_per_point": int(n_trials),
        "cold_cache_drop": "os.posix_fadvise(POSIX_FADV_DONTNEED)" if hasattr(os, "POSIX_FADV_DONTNEED") else "unavailable",
        "native_logits_last_token_only": True,
        "points": rows,
    }


@torch.no_grad()
def run_full511_warmed_git_patch_demo(
    model,
    router_v4: S2.NativeL14MultiVectorRouter,
    tok,
    bos_id: int,
    eos_ids: set[int],
    nope_mask: torch.Tensor,
    cascade_v4: S25.TwoStageCascadeRouter,
    store: S25.FlatNVMeKVShardStore,
    cache: TTQ.PreallocTurboQuantKVCache,
    eval_token_arr: np.ndarray,
    eval_blk_lens: np.ndarray,
    macro_items: list[dict],
    qa_traces_macro: list[dict],
    hdr_ids: list[int],
    c_post: str,
    device: torch.device,
) -> dict:
    """In-place full-511-token block replacement git-patch tombstone demo with warmed Triton shape."""
    N_tot = int(eval_token_arr.shape[0])
    block_size = int(eval_token_arr.shape[1])
    overlay = S25.DynamicKVRepoOverlay(cascade_v4, store, next_block_id=N_tot)

    # Prefer full-length block where pre-patch already succeeded
    score_by_id = {int(t["id"]): t for t in qa_traces_macro}
    pick_cand = sorted(
        macro_items,
        key=lambda it: (
            int(int(eval_blk_lens[int(it["gt_block_id"])]) == block_size),
            int(score_by_id.get(int(it["id"]), {}).get("nvme_em", False)),
            int(score_by_id.get(int(it["id"]), {}).get("is_hit", False)),
            int(it.get("is_hex", False)),
            int(eval_blk_lens[int(it["gt_block_id"])]),
        ),
        reverse=True,
    )[0]

    old_bid = int(pick_cand["gt_block_id"])
    old_val = str(pick_cand["answer"])
    sym = pick_cand["symbol"]
    rel = pick_cand["rel_path"]
    qtxt = pick_cand["question"]
    new_val = "0x9f4a7c21d83b" if old_val.lower() != "0x9f4a7c21d83b" else "0x9f4b7c22e94c"
    sentinel_tag = "HAWK_UNMEMORIZABLE_SENTINEL_K9X4M2"

    old_dec = tok.decode(eval_token_arr[old_bid, : int(eval_blk_lens[old_bid])].tolist(), skip_special_tokens=True)
    assert old_val in old_dec and new_val.lower() not in old_dec.lower()
    # Replace ONLY the constant in place on the full 511-token block text (keep exact surrounding lines & length)
    new_dec = old_dec.replace(old_val, new_val, 1)
    new_dec = new_dec.replace(f"/* === FILE: {rel} === */", f"/* === FILE: {rel} | {sentinel_tag} === */", 1)
    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)

    def _encode_ov(tx: str):
        cids = tok.encode(tx, add_special_tokens=False)[:block_size]
        seq = [bos_id] + cids
        b_ids = torch.tensor([seq], dtype=torch.long, device=device)
        b_mask = torch.ones_like(b_ids)
        fv = S2.extract_batched_l14_features(model, b_ids, b_mask, nope_mask, return_kv=True)
        dv = router_v4.encode_doc(fv["h_mid"], fv["k_nope"], fv["valid_mask"])
        return fv["kv_global_pre"], dv, [len(seq)], [cids], [1]

    q_pack = W.encode_queries_features(model, router_v4, tok, [qtxt], bos_id, nope_mask, 64, 1, device)
    q_suf = f"\n--- END ARCHIVE ---\n\nQuestion: {qtxt}\nExact answer only:{c_post}"
    q_suf_ids = torch.tensor([tok.encode(q_suf, add_special_tokens=False)], dtype=torch.long, device=device)

    # Warm Triton decode once on top4 shape before timing pre/post queries so JIT compilation doesn't skew post-patch!
    t4_pre, _ = overlay.search(q_pack["q_vecs"][0], q_tok_ids=q_pack["q_tok_lists"][0], k_coarse=256, top_k=4, use_rrf=True)
    _ = store.page_in_blocks_to_triton_cache(model, [-1] + t4_pre, cache)
    _ = TTQ.generate_from_cache_triton(model, cache, q_suf_ids, max_new_tokens=20, eos_ids=eos_ids, chunk_size=512, use_bf16_dot=True)

    # 1) Timed Pre-Patch Cold NVMe Query
    t4_1, st_1 = overlay.search(q_pack["q_vecs"][0], q_tok_ids=q_pack["q_tok_lists"][0], k_coarse=256, top_k=4, use_rrf=True)
    _drop_os_page_cache(store, [-1] + t4_1)
    p_1 = store.page_in_blocks_to_triton_cache(model, [-1] + t4_1, cache)
    if device.type == "cuda":
        torch.cuda.synchronize()
    tg1 = time.perf_counter()
    res_1 = TTQ.generate_from_cache_triton(model, cache, q_suf_ids, max_new_tokens=20, eos_ids=eos_ids, chunk_size=512, use_bf16_dot=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gen1_ms = round((time.perf_counter() - tg1) * 1000.0, 2)
    v1_pred = tok.decode(res_1["generated_ids"], skip_special_tokens=True).strip()
    v1_em, v1_sub, _ = WL._score_code_pred(v1_pred, old_val)

    # 2) Live In-Place Git-Patch Commit
    if device.type == "cuda":
        torch.cuda.synchronize()
    tc0 = time.perf_counter()
    tomb_ms = overlay.tombstone([old_bid])
    te0 = time.perf_counter()
    pkv, pdv, plens, ptoks, psidx = _encode_ov(new_dec)
    if device.type == "cuda":
        torch.cuda.synchronize()
    enc_ms = round((time.perf_counter() - te0) * 1000.0, 2)
    new_bids, app_ms = overlay.append_blocks("live_v02_git_demo", pkv, pdv, plens, ptoks, start_indices=psidx)
    new_bid = int(new_bids[0])
    if device.type == "cuda":
        torch.cuda.synchronize()
    tot_commit_ms = round((time.perf_counter() - tc0) * 1000.0, 2)

    # 3) Cold Post-Patch Query + Cold NVMe Delta Pread
    t4_2, st_2 = overlay.search(q_pack["q_vecs"][0], q_tok_ids=q_pack["q_tok_lists"][0], k_coarse=256, top_k=4, use_rrf=True)
    assert old_bid not in t4_2, f"Tombstoned block {old_bid} leaked into {t4_2}"
    d_sidx, d_off, _, _, d_blen = store.meta[new_bid]
    d_rfd = store._get_rfd(d_sidx)
    _drop_os_page_cache(store, [new_bid])
    tpr0 = time.perf_counter()
    _raw_d = os.pread(d_rfd, d_blen, d_off)
    delta_pread_ms = round((time.perf_counter() - tpr0) * 1000.0, 3)
    del _raw_d

    _drop_os_page_cache(store, [-1] + t4_2)
    p_2 = store.page_in_blocks_to_triton_cache(model, [-1] + t4_2, cache)
    if device.type == "cuda":
        torch.cuda.synchronize()
    tg2 = time.perf_counter()
    res_2 = TTQ.generate_from_cache_triton(model, cache, q_suf_ids, max_new_tokens=20, eos_ids=eos_ids, chunk_size=512, use_bf16_dot=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gen2_ms = round((time.perf_counter() - tg2) * 1000.0, 2)
    v2_pred = tok.decode(res_2["generated_ids"], skip_special_tokens=True).strip()
    v2_em, v2_sub, _ = WL._score_code_pred(v2_pred, new_val)
    _, stale_leak, _ = WL._score_code_pred(v2_pred, old_val)

    new_blk_toks = len(ptoks[0])
    transcript = "\n".join([
        "==========================================================================",
        f"WARMED FULL-BLOCK IN-PLACE GIT-PATCH DEMO ({N_tot:,} unseen Linux blks, Router v4, local NVMe)",
        "==========================================================================",
        f"File       : {rel}",
        f"Symbol     : {sym}",
        f"Sentinel   : {sentinel_tag}",
        f"Block Len  : base={int(eval_blk_lens[old_bid])} tok -> patched={new_blk_toks} tok (in-place edit)",
        f"--- a/{rel}",
        f"+++ b/{rel}",
        f"-#define {sym} {old_val}   [base_blk={old_bid}]",
        f"+#define {sym} {new_val}   [patch_blk={new_bid}]",
        "",
        f"[1] PRE-PATCH QUERY  | search={st_1['total_ms']}ms | top4={t4_1} | cold_disk={p_1['disk_read_ms']}ms page_in={p_1['page_in_ms']}ms gen={gen1_ms}ms",
        f"    -> pred={v1_pred!r} (expected={old_val!r} | em={v1_em} sub={v1_sub})",
        f"[2] GIT-PATCH COMMIT | tombstone_ms={tomb_ms} | l0_l14_encode_ms={enc_ms} | append_ms={app_ms} | cold_pread_ms={delta_pread_ms} | total_patch_commit_ms={tot_commit_ms}",
        f"[3] POST-PATCH QUERY | search={st_2['total_ms']}ms | top4={t4_2} | ASSERT tombstoned_old_bid_absent_from_top4=PASS ({old_bid} not in {t4_2}) | patch_blk_hit={new_bid in t4_2}",
        f"    -> cold_pread_ms={delta_pread_ms} ({d_blen}B delta) | full_top4_cold_disk={p_2['disk_read_ms']}ms page_in={p_2['page_in_ms']}ms gen={gen2_ms}ms",
        f"    -> pred={v2_pred!r} (expected={new_val!r} | em={v2_em} sub={v2_sub} stale_v1_leak={stale_leak})",
        "==========================================================================",
    ])
    overlay.untombstone([old_bid])
    return {
        "symbol": sym,
        "rel_path": rel,
        "old_val": old_val,
        "new_val": new_val,
        "old_bid": old_bid,
        "new_bid": new_bid,
        "base_blk_tokens": int(eval_blk_lens[old_bid]),
        "patched_blk_tokens": int(new_blk_toks),
        "tombstone_ms": tomb_ms,
        "l0_l14_encode_ms": enc_ms,
        "append_ms": app_ms,
        "cold_pread_ms": delta_pread_ms,
        "total_patch_commit_ms": tot_commit_ms,
        "pre_patch": {"search_ms": st_1["total_ms"], "top4": t4_1, "disk_ms": p_1["disk_read_ms"], "page_in_ms": p_1["page_in_ms"], "gen_ms": gen1_ms, "pred": v1_pred, "em": v1_em, "sub": v1_sub},
        "post_patch": {"search_ms": st_2["total_ms"], "top4": t4_2, "old_blk_suppressed": old_bid not in t4_2, "new_blk_retrieved": new_bid in t4_2, "disk_ms": p_2["disk_read_ms"], "page_in_ms": p_2["page_in_ms"], "gen_ms": gen2_ms, "pred": v2_pred, "em": v2_em, "sub": v2_sub, "stale_v1_leak": stale_leak},
        "transcript": transcript,
    }


@torch.no_grad()
def run_v02_full_pipeline(
    out_dir: str | Path,
    v3_ckpt_path: str | Path,
    steps: int = 600,
    batch_size: int = 64,
    max_train_blocks: int = 80000,
    max_eval_blocks: int = 24000,
    shard_dir: str | Path = "/tmp/kvhawk_v02_nvme_shards",
    skip_download_dir: str | Path | None = None,
) -> dict:
    t_wall0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    shard_p = Path(shard_dir)
    shutil.rmtree(shard_p, ignore_errors=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    W.verify_zero_overlap_pairs()
    data = W.load_real_datasets()
    extra_tr = W25.load_v3_multidomain_train()
    prose_train = {
        "train_ms": data["train_ms"],
        "train_nq": data["train_nq"],
        "train_squad": extra_tr["train_squad"],
        "train_sciq": extra_tr["train_sciq"],
    }

    model, tok, bos_id, eos_ids, nope_mask = W.load_frozen_e2b(device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    log(f"[V0.2 START] gpu={gpu_name} | nope_dim={int(nope_mask.sum().item())} | steps={steps} | bs={batch_size}")

    prep = prepare_subsystem_disjoint_linux(
        tok,
        max_train_blocks=max_train_blocks,
        max_eval_blocks=max_eval_blocks,
        src_dir_override=skip_download_dir,
    )

    with torch.enable_grad():
        router_v4, v4_hist = train_stage2_v4_code_router(
            model, tok, bos_id, nope_mask,
            v3_ckpt_path=v3_ckpt_path,
            code_pools=prep["code_pools"],
            file_to_blocks=prep["file_to_blocks"],
            prose_train=prose_train,
            device=device,
            steps=steps,
            batch_size=batch_size,
        )

    q_state_v4, int8_mib_v4 = router_v4.export_int8_state()
    ckpt_v4_p = out_p / "stage2_v4_code_router_e2b.pt"
    torch.save({
        "state_dict_fp32": {k: v.cpu() for k, v in router_v4.state_dict().items()},
        "state_dict_int8": q_state_v4,
        "int8_mib": int8_mib_v4,
        "config": {
            "hidden_dim": router_v4.hidden_dim,
            "nope_dim": router_v4.nope_dim,
            "mlp_dim": 512,
            "pool_dim": router_v4.pool_dim,
            "embed_dim": router_v4.embed_dim,
            "n_doc_slots": router_v4.n_doc_slots,
            "n_query_slots": router_v4.n_query_slots,
        },
        "train_meta": {
            "warm_start": str(v3_ckpt_path),
            "steps": steps,
            "batch_size": batch_size,
            "train_subsystems": sorted(TRAIN_SUBSYSTEMS),
            "eval_subsystems": list(EVAL_SUBSYSTEMS),
            "train_blocks": prep["train_blocks"],
        },
    }, ckpt_v4_p)
    log(f"[V4 CHECKPOINT SAVED] {ckpt_v4_p} (INT8={int8_mib_v4} MiB)")

    # Load frozen v3 for exact head-to-head A/B
    ckpt_v3 = torch.load(v3_ckpt_path, map_location="cpu", weights_only=True)
    cfg3 = ckpt_v3["config"]
    router_v3 = S2.NativeL14MultiVectorRouter(
        hidden_dim=int(cfg3["hidden_dim"]),
        nope_dim=int(cfg3["nope_dim"]),
        mlp_dim=int(cfg3.get("mlp_dim", 512)),
        pool_dim=int(cfg3["pool_dim"]),
        embed_dim=int(cfg3["embed_dim"]),
        n_doc_slots=int(cfg3["n_doc_slots"]),
        n_query_slots=int(cfg3["n_query_slots"]),
    ).to(device)
    router_v3.load_state_dict(ckpt_v3["state_dict_fp32"], strict=True)
    router_v3.eval()

    # Phase 2: Prose Non-Regression A/B
    prose_ab = run_prose_non_regression_ab(model, tok, bos_id, nope_mask, router_v3, router_v4, data, device)
    log(
        f"[PROSE NON-REGRESSION] NQ10K RRF: v3={prose_ab['nq10k_v3']['stage2_hybrid_rrf']['r16_pct']}% -> v4={prose_ab['nq10k_v4']['stage2_hybrid_rrf']['r16_pct']}% | "
        f"0KW INT8: v3={prose_ab['para40_v3']['stage2_router_int8']['r16_pct']}% -> v4={prose_ab['para40_v4']['stage2_router_int8']['r16_pct']}%"
    )

    # Free training text pools before heavy shard ingestion
    del prep["code_pools"], prep["file_to_blocks"], extra_tr, data, prose_train
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Phase 3: Single-pass Unseen Linux Ingestion (`L0..L14` once, project both v3 and v4, write local NVMe 3-bit KV)
    eval_toks = prep["eval_token_arr"]
    eval_lens = prep["eval_blk_lens"]
    N_eval = int(eval_toks.shape[0])
    rot_emb = TQ.FastRandomOrthogonal(router_v4.embed_dim, seed=2026, device=device)

    tmp_cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=64)
    ingest_codecs = tmp_cache.codecs
    del tmp_cache

    shard_p.mkdir(parents=True, exist_ok=True)
    store = S25.FlatNVMeKVShardStore(shard_p, ingest_codecs, shard_max_bytes=(1 << 30), k_archive_bits=3)

    d_u8_v3 = np.empty((N_eval, router_v3.n_doc_slots, router_v3.embed_dim // 8), dtype=np.uint8)
    d_means_v3 = np.empty((N_eval, router_v3.embed_dim), dtype=np.float16)
    d_i8_v3 = np.empty((N_eval, router_v3.n_doc_slots, router_v3.embed_dim), dtype=np.int8)
    d_sc_v3 = np.empty((N_eval, router_v3.n_doc_slots), dtype=np.float16)

    d_u8_v4 = np.empty((N_eval, router_v4.n_doc_slots, router_v4.embed_dim // 8), dtype=np.uint8)
    d_means_v4 = np.empty((N_eval, router_v4.embed_dim), dtype=np.float16)
    d_i8_v4 = np.empty((N_eval, router_v4.n_doc_slots, router_v4.embed_dim), dtype=np.int8)
    d_sc_v4 = np.empty((N_eval, router_v4.n_doc_slots), dtype=np.float16)

    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)
    bs_ing = 32
    t_ing0 = time.perf_counter()
    try:
        for s0 in range(0, N_eval, bs_ing):
            e0 = min(N_eval, s0 + bs_ing)
            cur_b = e0 - s0
            lens_b = [1 + int(eval_lens[bi]) for bi in range(s0, e0)]
            s_max = max(lens_b)
            b_ids = torch.full((cur_b, s_max), pad_id, dtype=torch.long)
            b_mask = torch.zeros((cur_b, s_max), dtype=torch.long)
            bids_b = list(range(s0, e0))
            for r_i, bi in enumerate(bids_b):
                cl = int(eval_lens[bi])
                b_ids[r_i, 0] = bos_id
                if cl > 0:
                    b_ids[r_i, 1 : 1 + cl] = torch.from_numpy(eval_toks[bi, :cl].astype(np.int64))
                b_mask[r_i, : 1 + cl] = 1

            feats = S2.extract_batched_l14_features(model, b_ids.to(device), b_mask.to(device), nope_mask, return_kv=True)
            for router_x, u8_a, mn_a, i8_a, sc_a in (
                (router_v3, d_u8_v3, d_means_v3, d_i8_v3, d_sc_v3),
                (router_v4, d_u8_v4, d_means_v4, d_i8_v4, d_sc_v4),
            ):
                dv = router_x.encode_doc(feats["h_mid"], feats["k_nope"], feats["valid_mask"])
                u8_a[s0:e0] = S2.quantize_router_1bit(dv, rot_emb).cpu().numpy()
                mn_a[s0:e0] = rot_emb.forward(dv).mean(dim=1).to(torch.float16).cpu().numpy()
                bi8, bsc = S2.quantize_router_int8(dv)
                i8_a[s0:e0] = bi8.cpu().numpy()
                sc_a[s0:e0] = bsc.cpu().numpy()
            store.archive_batch(bids_b, feats["kv_global_pre"], lens_b, start_indices=[1 if l > 1 else 0 for l in lens_b])
            del feats
            if (s0 // bs_ing) % 100 == 0 and e0 > bs_ing:
                el = time.perf_counter() - t_ing0
                tok_done = int(eval_lens[:e0].sum())
                log(f"  [UNSEEN LINUX INGEST] {e0:,}/{N_eval:,} blks | {tok_done:,} tok | {tok_done/max(1e-3,el):,.0f} tok/s | {store.total_bytes_written/float(1<<30):.2f} GiB")

        ingest_s = round(time.perf_counter() - t_ing0, 2)
        store_stats = store.stats()

        tlb = H1B.NativeGemmaTokenTLB(eval_toks, top_rare_per_block=64)
        n_lists_eff = min(256, max(1, N_eval // 4))
        n_probe_eff = min(32, n_lists_eff)

        def _build_cascade(u8_np, mn_np, i8_np, sc_np):
            u8_g = torch.from_numpy(u8_np).to(device)
            mn_g = torch.from_numpy(mn_np).to(device)
            ivf = S2.TwoLevelIVFRouterIndex.from_1bit_and_means(u8_g, mn_g, n_lists=n_lists_eff, n_iters=6, sample_n=min(65536, N_eval))
            del mn_g
            return S25.TwoStageCascadeRouter(u8_g, torch.from_numpy(i8_np), torch.from_numpy(sc_np), rot_emb, bm25_tlb=tlb, ivf_index=ivf, n_probe=n_probe_eff)

        cascade_v3 = _build_cascade(d_u8_v3, d_means_v3, d_i8_v3, d_sc_v3)
        cascade_v4 = _build_cascade(d_u8_v4, d_means_v4, d_i8_v4, d_sc_v4)

        kdoc_eval = prep["unseen_kdoc"]
        macro_eval = prep["unseen_macro"]
        blind_eval = prep["unseen_blind"]

        retrieval_ab = {}
        top4_v4_by_suite = {}
        for sname, items in (("unseen_kdoc", kdoc_eval), ("unseen_macro", macro_eval), ("unseen_blind30", blind_eval)):
            qs = [x["question"] for x in items]
            gts = [{int(x["gt_block_id"])} for x in items]
            qp_v3 = W.encode_queries_features(model, router_v3, tok, qs, bos_id, nope_mask, 64, min(32, len(qs)), device)
            res_v3 = cascade_v3.evaluate_modes(qp_v3["q_vecs"], qp_v3["q_tok_lists"], gts, k_coarse=min(512, N_eval), top_k=16)

            qp_v4 = W.encode_queries_features(model, router_v4, tok, qs, bos_id, nope_mask, 64, min(32, len(qs)), device)
            res_v4 = cascade_v4.evaluate_modes(qp_v4["q_vecs"], qp_v4["q_tok_lists"], gts, k_coarse=min(512, N_eval), top_k=16)

            retrieval_ab[sname] = {
                "n_queries": len(items),
                "v3_modes": res_v3["modes"],
                "v4_modes": res_v4["modes"],
            }
            top4_v4_by_suite[sname] = [list(r) for r in res_v4["top4_cascade_hybrid_rrf"]]
            log(
                f"  [UNSEEN {sname.upper()}] v3_i8={res_v3['modes']['v3_int8_exact']['r16_pct']}% -> v4_i8={res_v4['modes']['v3_int8_exact']['r16_pct']}% | "
                f"bm25={res_v4['modes']['native_bm25']['r16_pct']}% | "
                f"v3_rrf={res_v3['modes']['v3_cascade_hybrid_rrf']['r16_pct']}% -> v4_rrf={res_v4['modes']['v3_cascade_hybrid_rrf']['r16_pct']}%"
            )

        # Free v3 GPU router before QA & TTFT VRAM measurements
        del cascade_v3, d_u8_v3, d_means_v3, d_i8_v3, d_sc_v3, router_v3
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=2560)
        hdr_ids, c_pre, c_post = _make_linux_shell(tok, bos_id, device, model, nope_mask, store)

        # Live Local NVMe QA on Unseen-Blind-30 + Unseen-KDoc-20 + top4 Macro for full-511 patch selection
        qa_kdoc20 = kdoc_eval[: min(20, len(kdoc_eval))]
        qa_blind_summary, qa_blind_traces, _ = WL._run_linux_qa_suite(
            items=blind_eval, top4_list=top4_v4_by_suite["unseen_blind30"],
            model=model, tok=tok, store=store, cache=cache,
            token_arr=eval_toks, blk_lens=eval_lens,
            hdr_ids=hdr_ids, c_pre=c_pre, c_post=c_post,
            bos_id=bos_id, eos_ids=eos_ids, device=device, log_label="V4 UNSEEN BLIND30",
        )
        qa_kdoc_summary, qa_kdoc_traces, _ = WL._run_linux_qa_suite(
            items=qa_kdoc20, top4_list=top4_v4_by_suite["unseen_kdoc"][: len(qa_kdoc20)],
            model=model, tok=tok, store=store, cache=cache,
            token_arr=eval_toks, blk_lens=eval_lens,
            hdr_ids=hdr_ids, c_pre=c_pre, c_post=c_post,
            bos_id=bos_id, eos_ids=eos_ids, device=device, log_label="V4 UNSEEN KDOC20",
        )
        qa_macro20 = macro_eval[: min(20, len(macro_eval))]
        qa_macro_summary, qa_macro_traces, _ = WL._run_linux_qa_suite(
            items=qa_macro20, top4_list=top4_v4_by_suite["unseen_macro"][: len(qa_macro20)],
            model=model, tok=tok, store=store, cache=cache,
            token_arr=eval_toks, blk_lens=eval_lens,
            hdr_ids=hdr_ids, c_pre=c_pre, c_post=c_post,
            bos_id=bos_id, eos_ids=eos_ids, device=device, log_label="V4 UNSEEN MACRO20",
        )

        # Clean warmed full-511 live git-patch demo
        git_patch_demo = run_full511_warmed_git_patch_demo(
            model=model, router_v4=router_v4, tok=tok, bos_id=bos_id, eos_ids=eos_ids, nope_mask=nope_mask,
            cascade_v4=cascade_v4, store=store, cache=cache,
            eval_token_arr=eval_toks, eval_blk_lens=eval_lens,
            macro_items=qa_macro20, qa_traces_macro=qa_macro_traces,
            hdr_ids=hdr_ids, c_post=c_post, device=device,
        )
        (out_p / "linux_v02_full511_live_git_patch_demo.txt").write_text(git_patch_demo["transcript"] + "\n")
        del cache
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Fair Local NVMe TTFT Crossover (2K -> 64K tokens) vs Native HF BF16 SDPA
        ttft_crossover = run_local_nvme_ttft_crossover(
            model=model, tok=tok, store=store,
            eval_token_arr=eval_toks, eval_blk_lens=eval_lens,
            hdr_ids=hdr_ids, c_post=c_post, eos_ids=eos_ids, device=device,
        )

        all_traces = (
            [{"suite": "unseen_blind30", **t} for t in qa_blind_traces]
            + [{"suite": "unseen_kdoc20", **t} for t in qa_kdoc_traces]
            + [{"suite": "unseen_macro20", **t} for t in qa_macro_traces]
        )
        with open(out_p / "stage25_v4_unseen_linux_qa_traces.jsonl", "w") as fout:
            for tr in all_traces:
                fout.write(json.dumps(tr) + "\n")

        results = {
            "stage": "kvhawk_v02_code_router_and_nvme_crossover",
            "gpu": gpu_name,
            "v3_ckpt": str(v3_ckpt_path),
            "v4_ckpt": str(ckpt_v4_p),
            "v4_int8_mib": int8_mib_v4,
            "v4_train_history": v4_hist,
            "corpus_split": {
                "train_subsystems": prep["train_subsystems"],
                "eval_subsystems": prep["eval_subsystems"],
                "train_blocks": prep["train_blocks"],
                "eval_blocks": prep["eval_blocks"],
                "eval_unique_tokens": prep["eval_unique_tokens"],
                "eval_subsystem_blocks": prep["eval_subsystem_blocks"],
                "leakage_checks": prep["leakage_checks"],
            },
            "prose_non_regression_ab": prose_ab,
            "unseen_linux_ingest": {
                "ingest_s": ingest_s,
                "tok_per_s": round(prep["eval_unique_tokens"] / max(1.0, ingest_s), 1),
                "store_stats": store_stats,
                "tlb_mib": tlb.index_mib,
            },
            "unseen_linux_retrieval_ab": retrieval_ab,
            "unseen_linux_qa_v4": {
                "blind30": qa_blind_summary,
                "kdoc20": qa_kdoc_summary,
                "macro20": qa_macro_summary,
            },
            "live_git_patch_demo_full511": {k: v for k, v in git_patch_demo.items() if k != "transcript"},
            "local_nvme_ttft_crossover": ttft_crossover,
            "wall_s": round(time.time() - t_wall0, 1),
        }
        (out_p / "v02_code_router_and_nvme_crossover_results.json").write_text(json.dumps(results, indent=2))
        log(f"[V0.2 COMPLETE] wall={results['wall_s']}s -> {out_p}")
        return results
    finally:
        store.close()
        shutil.rmtree(shard_p, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--v3-ckpt", type=str, required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-train-blocks", type=int, default=80000)
    ap.add_argument("--max-eval-blocks", type=int, default=24000)
    ap.add_argument("--shard-dir", type=str, default="/tmp/kvhawk_v02_nvme_shards")
    ap.add_argument("--skip-download-dir", type=str, default=None)
    args = ap.parse_args()
    run_v02_full_pipeline(
        out_dir=args.out_dir,
        v3_ckpt_path=args.v3_ckpt,
        steps=args.steps,
        batch_size=args.batch_size,
        max_train_blocks=args.max_train_blocks,
        max_eval_blocks=args.max_eval_blocks,
        shard_dir=args.shard_dir,
        skip_download_dir=args.skip_download_dir,
    )


if __name__ == "__main__":
    main()
