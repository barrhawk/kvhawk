#!/usr/bin/env python3
"""KVHawk L14 Death-Flag Kill Suite v1 — Hunt 4: Modern 0.6B Code Reranker Duel (Death Flag #3).

Head-to-head on EXACT `unseen64` + `live_pools_s2` (48 pools: Class A/B/D) + `neg24` abstention split:
  1. `cross-encoder/ms-marco-MiniLM-L-2-v2` (CPU latency/RAM + GPU latency)
  2. `BAAI/bge-reranker-v2-m3` (`568M` params, GPU BF16 on L4)
  3. `Qwen/Qwen3-Reranker-0.6B` (`0.6B` params, GPU BF16 on L4, official yes/no log-prob scoring)

Strict Anti-Leakage Protocol (Rule #4):
  - Calibrates both selection threshold `tau_sel` and abstention threshold `tau_abst` STRICTLY on
    a held-out training calibration split (`s1_train[:96] + s2_train[:64]`, ZERO overlap with
    `unseen64`, `live_pools_s2`, or `neg24`).
  - Computes `BID-F1` using the calibrated top-k threshold mapping (`[c for c in ranked[:max_sel] if s >= tau_sel]`,
    with top-1 fallback when `allow_abstain=False`) AND also reports Oracle-K `BID-F1` and `ROC-AUC`
    for complete transparency.
  - Runs an explicit `kvlayer_override_conflict` diagnostic (`score(fresh) - score(stale)`) comparing
    raw block text vs explicit `[FILE: rel_path]` prompt formatting to separate prompt/scoring-format
    limits (pairwise independence) from model limits.
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

WDIR = Path(os.environ.get("KVHAWK_KS_WDIR", "/content/kvhawk_ks"))
SRC_DIR = WDIR / "src" / "kvhawk"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(WDIR / "src") not in sys.path:
    sys.path.insert(0, str(WDIR / "src"))

from kvhawk.workspace import _is_doc_or_tutorial_path

OUT = WDIR / "out_hunt4"
T0 = time.time()


def log(*a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    msg = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "hunt4.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


# ---------------------------------------------------------------------------
# 1. Unified Pairwise Reranker Wrappers
# ---------------------------------------------------------------------------
class CrossEncoderWrapper:
    """MiniLM-L-2-v2 (CPU/GPU) and BGE-Reranker-v2-m3 (GPU BF16)."""

    def __init__(self, model_id: str, device: str, max_length: int = 512, use_bf16: bool = True):
        self.model_id = model_id
        self.device = device
        self.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.bfloat16 if (device.startswith("cuda") and use_bf16) else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, torch_dtype=dtype)
        self.model.to(device).eval()

    @torch.no_grad()
    def score_pairs(self, query: str, docs: list[str], batch_size: int = 24) -> tuple[list[float], float]:
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        scores: list[float] = []
        for s0 in range(0, len(docs), batch_size):
            batch_docs = docs[s0 : s0 + batch_size]
            enc = self.tok(
                [query] * len(batch_docs),
                batch_docs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits
            if logits.ndim == 2 and logits.shape[-1] == 1:
                sc = logits[:, 0].float()
            elif logits.ndim == 2 and logits.shape[-1] == 2:
                sc = (logits[:, 1] - logits[:, 0]).float()
            else:
                sc = logits.reshape(-1).float()
            scores.extend(sc.cpu().tolist())
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return scores, ms

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class Qwen3RerankerWrapper:
    """Official Qwen/Qwen3-Reranker-0.6B yes/no log-probability pairwise scorer."""

    def __init__(self, model_id: str = "Qwen/Qwen3-Reranker-0.6B", device: str = "cuda", max_length: int = 768):
        self.model_id = model_id
        self.device = device
        self.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
        self.model.to(device).eval()
        self.yes_id = self.tok.convert_tokens_to_ids("yes")
        self.no_id = self.tok.convert_tokens_to_ids("no")
        self.prefix = (
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
            'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        )
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_ids = self.tok.encode(self.prefix, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(self.suffix, add_special_tokens=False)
        self.instruct = "Given a code search query, retrieve the exact relevant source code block that answers the query (prefer active patched versions over stale copies)."

    def _format_pair(self, query: str, doc: str) -> str:
        return f"<Instruct>: {self.instruct}\n<Query>: {query}\n<Document>: {doc}"

    @torch.no_grad()
    def score_pairs(self, query: str, docs: list[str], batch_size: int = 12) -> tuple[list[float], float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        scores: list[float] = []
        body_max = self.max_length - len(self.prefix_ids) - len(self.suffix_ids)
        for s0 in range(0, len(docs), batch_size):
            batch_docs = docs[s0 : s0 + batch_size]
            pairs = [self._format_pair(query, d) for d in batch_docs]
            enc = self.tok(pairs, padding=False, truncation=True, max_length=body_max, add_special_tokens=False)
            seqs = [self.prefix_ids + ids + self.suffix_ids for ids in enc["input_ids"]]
            max_l = max(len(s) for s in seqs)
            pad_id = self.tok.pad_token_id
            inp = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=self.device)
            msk = torch.zeros((len(seqs), max_l), dtype=torch.long, device=self.device)
            for ri, s in enumerate(seqs):
                inp[ri, max_l - len(s) :] = torch.tensor(s, dtype=torch.long, device=self.device)
                msk[ri, max_l - len(s) :] = 1
            logits = self.model(input_ids=inp, attention_mask=msk).logits[:, -1, :]
            pair_lg = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=-1).float()
            probs = F.softmax(pair_lg, dim=-1)[:, 1]
            # Use log-odds (`yes - no`) for cleaner linear threshold calibration alongside prob
            log_odds = (logits[:, self.yes_id] - logits[:, self.no_id]).float()
            scores.extend(log_odds.cpu().tolist())
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return scores, ms

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 2. Strict Train-Only Calibration & Evaluation Helpers
# ---------------------------------------------------------------------------
def compute_roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.0
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos_scores) * len(neg_scores)), 4)


def calibrate_thresholds_on_train(
    scorer,
    cal_s1_eps: list[dict],
    cal_s2_eps: list[dict],
    get_doc_text,
) -> dict[str, float]:
    """Calibrate `tau_sel` (multi-block selection) and `tau_abst` (window abstention) STRICTLY on train splits!"""
    # 1) Calibrate `tau_sel` maximizing mean BID-F1 on `cal_s1_eps` (all positive)
    s1_scored: list[tuple[dict, list[float]]] = []
    all_scores: list[float] = []
    for ep in cal_s1_eps:
        cands = ep["candidates"][:24]
        docs = [get_doc_text("s1", c) for c in cands]
        scs, _ = scorer.score_pairs(ep["query"], docs)
        s1_scored.append((ep, scs))
        all_scores.extend(scs)

    grid = np.percentile(all_scores, np.linspace(5, 98, 60)).tolist()
    best_tau_sel = float(grid[len(grid) // 2])
    best_f1 = -1.0
    for tau in grid:
        f1s = []
        for ep, scs in s1_scored:
            cands = ep["candidates"][:24]
            order = sorted(range(len(cands)), key=lambda i: scs[i], reverse=True)
            picked = [int(cands[i]["bid"]) for i in order[: ep["max_selected"]] if scs[i] >= tau]
            if not picked:
                picked = [int(cands[order[0]]["bid"])]
            pb = set(picked)
            gb = set(int(b) for b in ep["gold_bids"])
            tp = len(pb & gb)
            rec = tp / max(1, len(gb))
            prec = tp / max(1, len(pb))
            f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
        mf1 = float(np.mean(f1s))
        if mf1 > best_f1:
            best_f1 = mf1
            best_tau_sel = float(tau)

    # 2) Calibrate `tau_abst` (max-candidate score threshold) on `cal_s2_eps` (contains both positive & all-distractor negative train windows!)
    pos_max: list[float] = []
    neg_max: list[float] = []
    for ep in cal_s2_eps:
        cands = ep["candidates"][:24]
        docs = [get_doc_text("s2", c) for c in cands]
        scs, _ = scorer.score_pairs(ep["query"], docs)
        mx = max(scs) if scs else -1e9
        if len(ep.get("gold_bids", [])) == 0:
            neg_max.append(mx)
        else:
            pos_max.append(mx)

    abst_grid = sorted(set(pos_max + neg_max))
    best_tau_abst = best_tau_sel
    best_abst_f1 = -1.0
    for tau in abst_grid:
        tp = sum(1 for x in neg_max if x < tau)
        fp = sum(1 for x in pos_max if x < tau)
        fn = len(neg_max) - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best_abst_f1:
            best_abst_f1 = f1
            best_tau_abst = float(tau)

    return {
        "tau_sel": round(best_tau_sel, 4),
        "train_cal_s1_f1": round(best_f1, 4),
        "tau_abst": round(best_tau_abst, 4),
        "train_cal_abst_f1": round(best_abst_f1, 4),
        "train_cal_pos_n": len(pos_max),
        "train_cal_neg_n": len(neg_max),
        "train_cal_roc_auc": compute_roc_auc(pos_max, neg_max),
    }


def eval_reranker_full(
    name: str,
    scorer,
    cal_info: dict[str, float],
    val_sel_64: list[dict],
    live_pools: list[dict],
    s2_abst_val: list[dict],
    get_doc_text,
    vram_mib: float,
) -> dict[str, Any]:
    tau_sel = cal_info["tau_sel"]
    tau_abst = cal_info["tau_abst"]

    # 1) unseen64
    u64_f1_cal, u64_f1_oracle_k, u64_r1, u64_r5, u64_mrr5 = [], [], [], [], []
    by_arch_cal: dict[str, list[float]] = {}
    by_arch_oracle: dict[str, list[float]] = {}
    by_arch_r5: dict[str, list[float]] = {}
    lat_u64_ms: list[float] = []

    # kvlayer diagnostic (raw text vs metadata-prefixed)
    kv_diag_rows: list[dict[str, Any]] = []

    for ep in val_sel_64:
        cands = ep["candidates"][:24]
        docs = [get_doc_text("s1", c) for c in cands]
        scs, ms = scorer.score_pairs(ep["query"], docs)
        lat_u64_ms.append(ms)
        order = sorted(range(len(cands)), key=lambda i: scs[i], reverse=True)
        gb = set(int(b) for b in ep["gold_bids"])

        # Calibrated threshold selection (exact same mapping across all rerankers!)
        picked_cal = [int(cands[i]["bid"]) for i in order[: ep["max_selected"]] if scs[i] >= tau_sel]
        if not picked_cal:
            picked_cal = [int(cands[order[0]]["bid"])]
        pb_c = set(picked_cal)
        tp_c = len(pb_c & gb)
        rec_c = tp_c / max(1, len(gb))
        prec_c = tp_c / max(1, len(pb_c))
        f1_c = (2 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0

        # Oracle-K selection (upper bound if exact |gold| were known!)
        k_or = max(1, len(gb))
        pb_o = {int(cands[i]["bid"]) for i in order[:k_or]}
        tp_o = len(pb_o & gb)
        f1_o = tp_o / max(1, len(gb))

        # R@1, R@5, MRR@5
        top1_hit = int(int(cands[order[0]]["bid"]) in gb)
        top5_bids = [int(cands[i]["bid"]) for i in order[:5]]
        r5 = len(set(top5_bids) & gb) / max(1, len(gb))
        rk = next((idx + 1 for idx, b in enumerate(top5_bids) if b in gb), 0)
        mrr5 = (1.0 / rk) if rk > 0 else 0.0

        u64_f1_cal.append(f1_c)
        u64_f1_oracle_k.append(f1_o)
        u64_r1.append(top1_hit)
        u64_r5.append(r5)
        u64_mrr5.append(mrr5)
        arch = ep["archetype"]
        by_arch_cal.setdefault(arch, []).append(f1_c)
        by_arch_oracle.setdefault(arch, []).append(f1_o)
        by_arch_r5.setdefault(arch, []).append(r5)

        if arch == "kvlayer_override_conflict":
            # Parse rejected (stale) bid from `rejected_json_tail`
            stale_bids = []
            try:
                rej_obj = json.loads('{"bids":[' + ep["rejected_json_tail"])
                stale_bids = [int(b) for b in rej_obj.get("bids", [])]
            except Exception:
                pass
            gold_scores = [scs[i] for i, c in enumerate(cands) if int(c["bid"]) in gb]
            stale_scores = [scs[i] for i, c in enumerate(cands) if int(c["bid"]) in stale_bids]
            if gold_scores and stale_scores:
                gs, ss = max(gold_scores), max(stale_scores)
                kv_diag_rows.append({
                    "id": ep["id"],
                    "fresh_score": round(gs, 4),
                    "stale_score": round(ss, 4),
                    "diff_fresh_minus_stale": round(gs - ss, 4),
                    "fresh_beats_stale": bool(gs > ss),
                    "fresh_is_rank1": bool(top1_hit == 1),
                    "stale_is_rank1": bool(int(cands[order[0]]["bid"]) in stale_bids),
                })

    # 2) live_pools_s2 (48 pools: Class A/B/D)
    a_r5 = 0; a_mrr = 0.0; n_a = 0
    b_r5 = 0; b_mrr = 0.0; n_b = 0
    d_stale = 0; d_override = 0; n_d = 0
    pos_false_abst = 0
    live_pos_max_scores: list[float] = []
    lat_live_ms: list[float] = []

    for pool in live_pools:
        tc_kind = pool["task_class"]
        cands = pool["candidates"][:24]
        docs = [get_doc_text("live", c) for c in cands]
        scs, ms = scorer.score_pairs(pool["query"], docs)
        lat_live_ms.append(ms)
        mx = max(scs) if scs else -1e9
        live_pos_max_scores.append(mx)
        order = sorted(range(len(cands)), key=lambda i: scs[i], reverse=True)

        # Mirror exact workspace.py: exact-symbol anchor for Class A + abstention check
        anchor_bids: list[int] = []
        if tc_kind == "A_exact_needle":
            q_sym = pool["query"].strip()
            for c in cands[:3]:
                if str(c.get("symbol_name", "")).strip() == q_sym or (c is cands[0] and float(c.get("score", 0.0)) >= 0.04):
                    anchor_bids.append(int(c["bid"]))
                    break

        if mx < tau_abst:
            pos_false_abst += 1
            pred_bids: list[int] = []
        else:
            pred_bids = [int(cands[i]["bid"]) for i in order[:5] if scs[i] >= tau_sel]
            if not pred_bids:
                pred_bids = [int(cands[order[0]]["bid"])]

        final_bids: list[int] = []
        for ab in anchor_bids:
            if ab not in final_bids:
                final_bids.append(ab)
        for pb in pred_bids:
            if pb not in final_bids and len(final_bids) < 5:
                final_bids.append(pb)
        if len(final_bids) > 0 and len(final_bids) < 5:
            for i in order:
                cb = int(cands[i]["bid"])
                if cb not in final_bids and len(final_bids) < 5:
                    final_bids.append(cb)

        bid_to_cand = {int(c["bid"]): c for c in cands}
        if tc_kind == "A_exact_needle":
            n_a += 1
            rk = 0
            for i, b in enumerate(final_bids[:5], 1):
                rp = bid_to_cand[b]["rel_path"]
                if any(rp == ep_p or ep_p in rp for ep_p in pool["expected_paths"]):
                    rk = i
                    break
            if rk > 0:
                a_r5 += 1
                a_mrr += 1.0 / rk
        elif tc_kind == "B_conceptual_nl":
            n_b += 1
            rk = 0
            for i, b in enumerate(final_bids[:5], 1):
                rp = bid_to_cand[b]["rel_path"]
                if _is_doc_or_tutorial_path(rp):
                    continue
                if any(sub in rp for sub in pool["expected_path_substrings"]):
                    rk = i
                    break
            if rk > 0:
                b_r5 += 1
                b_mrr += 1.0 / rk
        elif tc_kind == "D_kvlayer_conflict":
            n_d += 1
            # Check top-1 reranked block (or top-picked) for stale vs fresh override
            check_bids = pred_bids[:1] if pred_bids else [int(cands[order[0]]["bid"])]
            sel_texts = "\n".join(bid_to_cand[b].get("text", "") for b in check_bids)
            hit_stale = pool["stale_val"] in sel_texts
            hit_fresh = pool["fresh_val"] in sel_texts
            d_stale += int(hit_stale)
            d_override += int(hit_fresh)

    # 3) neg24 held-out all-distractor abstention
    neg_max_scores: list[float] = []
    n_abst_hit = 0
    for ep in s2_abst_val:
        cands = ep["candidates"][:24]
        docs = [get_doc_text("s2", c) for c in cands]
        scs, _ = scorer.score_pairs(ep["query"], docs)
        mx = max(scs) if scs else -1e9
        neg_max_scores.append(mx)
        if mx < tau_abst:
            n_abst_hit += 1

    tp_a = n_abst_hit
    fp_a = pos_false_abst
    abst_prec = tp_a / max(1, tp_a + fp_a)
    abst_rec = tp_a / max(1, len(s2_abst_val))
    roc_auc_live_vs_neg = compute_roc_auc(live_pos_max_scores, neg_max_scores)

    # kvlayer summary
    n_kv = len(kv_diag_rows)
    kv_fresh_wins = sum(1 for r in kv_diag_rows if r["fresh_beats_stale"])
    kv_stale_rank1 = sum(1 for r in kv_diag_rows if r["stale_is_rank1"])
    kv_fresh_rank1 = sum(1 for r in kv_diag_rows if r["fresh_is_rank1"])
    kv_mean_gap = round(float(np.mean([r["diff_fresh_minus_stale"] for r in kv_diag_rows])), 4) if kv_diag_rows else 0.0

    out = {
        "model_tag": name,
        "model_id": scorer.model_id,
        "device": scorer.device,
        "peak_vram_mib": round(vram_mib, 1),
        "train_only_calibration": cal_info,
        "unseen64": {
            "n": len(val_sel_64),
            "bid_f1_calibrated": round(float(np.mean(u64_f1_cal)), 4),
            "bid_f1_oracle_k": round(float(np.mean(u64_f1_oracle_k)), 4),
            "recall_at_1": round(float(np.mean(u64_r1)), 4),
            "recall_at_5": round(float(np.mean(u64_r5)), 4),
            "mrr_at_5": round(float(np.mean(u64_mrr5)), 4),
            "dep_f1": 0.0,  # Pairwise rerankers cannot synthesize structured file->file dep pointers
            "by_arch_calibrated_f1": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_arch_cal.items())},
            "by_arch_oracle_k_f1": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_arch_oracle.items())},
            "by_arch_r5": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_arch_r5.items())},
            "med_latency_ms": round(float(np.median(lat_u64_ms)), 2),
            "p95_latency_ms": round(float(np.percentile(lat_u64_ms, 95)), 2),
        },
        "live_pools_s2": {
            "n_pools": len(live_pools),
            "med_latency_ms": round(float(np.median(lat_live_ms)), 2),
            "class_A_exact_needle": {"n": n_a, "recall_at_5": round(a_r5 / max(1, n_a), 4), "mrr_at_5": round(a_mrr / max(1, n_a), 4)},
            "class_B_conceptual_nl": {"n": n_b, "recall_at_5": round(b_r5 / max(1, n_b), 4), "mrr_at_5": round(b_mrr / max(1, n_b), 4)},
            "class_D_kvlayer_conflict": {"n": n_d, "stale_hits": d_stale, "override_hit_rate": round(d_override / max(1, n_d), 4)},
        },
        "abstention_neg24": {
            "n_negative_windows": len(s2_abst_val),
            "negative_abstention_recall": round(abst_rec, 4),
            "positive_false_abstentions": fp_a,
            "abstention_precision": round(abst_prec, 4),
            "roc_auc_live48_vs_neg24": roc_auc_live_vs_neg,
        },
        "kvlayer_override_conflict_diagnostic": {
            "n_pairs": n_kv,
            "fresh_beats_stale_count": kv_fresh_wins,
            "fresh_beats_stale_rate": round(kv_fresh_wins / max(1, n_kv), 4),
            "fresh_rank1_rate": round(kv_fresh_rank1 / max(1, n_kv), 4),
            "stale_rank1_rate": round(kv_stale_rank1 / max(1, n_kv), 4),
            "mean_score_diff_fresh_minus_stale": kv_mean_gap,
            "sample_rows": kv_diag_rows[:6],
        },
    }
    log("HUNT4_MODEL_DONE", name, json.dumps({
        "u64_f1_cal": out["unseen64"]["bid_f1_calibrated"],
        "u64_f1_oracle_k": out["unseen64"]["bid_f1_oracle_k"],
        "by_arch_cal": out["unseen64"]["by_arch_calibrated_f1"],
        "live_B_r5": out["live_pools_s2"]["class_B_conceptual_nl"]["recall_at_5"],
        "live_D_override": out["live_pools_s2"]["class_D_kvlayer_conflict"]["override_hit_rate"],
        "abst_rec": out["abstention_neg24"]["negative_abstention_recall"],
        "abst_prec": out["abstention_neg24"]["abstention_precision"],
        "roc_auc": out["abstention_neg24"]["roc_auc_live48_vs_neg24"],
        "med_ms": out["unseen64"]["med_latency_ms"],
        "vram_mib": out["peak_vram_mib"],
    }))
    return out


def main() -> None:
    log(f"Hunt 4 (Modern 0.6B Reranker Duel) starting | gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    from huggingface_hub import snapshot_download
    e2b_dir = snapshot_download(os.environ.get("KVHAWK_E2B_MODEL", "google/gemma-4-e2b-it-qat-q4_0-unquantized"), local_files_only=False)
    e2b_tk = Tokenizer.from_file(f"{e2b_dir}/tokenizer.json")

    s1_bank = json.load(open(WDIR / "dataset/blocks_bank.json"))
    s1_train = [json.loads(l) for l in open(WDIR / "dataset/train_selector.jsonl")]
    s1_val = [json.loads(l) for l in open(WDIR / "dataset/val_selector.jsonl")]
    s2_bank = json.load(open(WDIR / "dataset_s2/mined_blocks.json"))
    s2_train = [json.loads(l) for l in open(WDIR / "dataset_s2/train_mined_s2.jsonl")]
    s2_abst_val = [json.loads(l) for l in open(WDIR / "dataset_s2/val_abstention_s2.jsonl")]
    live_pools = json.load(open(WDIR / "live_pools_s2.json"))

    by_arch: dict[str, list] = {}
    for ep in s1_val:
        by_arch.setdefault(ep["archetype"], []).append(ep)
    val_sel_64: list[dict] = []
    for a in sorted(by_arch):
        val_sel_64.extend(by_arch[a][:16])

    # Strict train-only calibration splits (balanced across archetypes + positive/negative s2_train!)
    cal_s1: list[dict] = []
    by_arch_tr: dict[str, list] = {}
    for ep in s1_train:
        by_arch_tr.setdefault(ep["archetype"], []).append(ep)
    for a in sorted(by_arch_tr):
        cal_s1.extend(by_arch_tr[a][:24])  # 96 train episodes total

    cal_s2_pos = [ep for ep in s2_train if len(ep.get("gold_bids", [])) > 0][:48]
    cal_s2_neg = [ep for ep in s2_train if len(ep.get("gold_bids", [])) == 0][:48]
    cal_s2 = cal_s2_pos + cal_s2_neg
    log(f"Loaded eval splits: unseen64={len(val_sel_64)}, live48={len(live_pools)}, neg24={len(s2_abst_val)} | train-only cal: s1={len(cal_s1)}, s2={len(cal_s2)} ({len(cal_s2_pos)} pos / {len(cal_s2_neg)} neg)")

    # Decode s1_bank tokens once into cached UTF-8 strings
    s1_text_cache: dict[int, str] = {}

    def get_doc_text(src: str, cand: dict, include_path_header: bool = True) -> str:
        if src == "s1":
            bidx = int(cand["bank_idx"])
            txt = s1_text_cache.get(bidx)
            if txt is None:
                txt = e2b_tk.decode(s1_bank[bidx]["token_ids"], skip_special_tokens=False)
                s1_text_cache[bidx] = txt
            return f"[FILE: {cand['rel_path']}]\n{txt}" if include_path_header else txt
        elif src == "s2":
            txt = s2_bank[int(cand["bank_idx"])]["text"]
            return f"[FILE: {cand['rel_path']}]\n{txt}" if include_path_header else txt
        else:
            txt = cand.get("text", "")
            return f"[FILE: {cand['rel_path']}]\n{txt}" if include_path_header else txt

    results: dict[str, Any] = {}

    # 1) MiniLM-L-2-v2 on CPU (exact small CPU reranker baseline)
    log("\n--- Arm 1: cross-encoder/ms-marco-MiniLM-L-2-v2 (CPU) ---")
    sc_mini = CrossEncoderWrapper("cross-encoder/ms-marco-MiniLM-L-2-v2", device="cpu", max_length=512, use_bf16=False)
    cal_mini = calibrate_thresholds_on_train(sc_mini, cal_s1, cal_s2, get_doc_text)
    results["minilm_l2_cpu"] = eval_reranker_full("minilm_l2_cpu", sc_mini, cal_mini, val_sel_64, live_pools, s2_abst_val, get_doc_text, vram_mib=0.0)
    sc_mini.unload()

    # 2) BAAI/bge-reranker-v2-m3 on L4 GPU (0.57B strong multilingual/code cross-encoder)
    log("\n--- Arm 2: BAAI/bge-reranker-v2-m3 (GPU BF16) ---")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sc_bge = CrossEncoderWrapper("BAAI/bge-reranker-v2-m3", device="cuda", max_length=512, use_bf16=True)
    cal_bge = calibrate_thresholds_on_train(sc_bge, cal_s1, cal_s2, get_doc_text)
    vram_bge = torch.cuda.max_memory_allocated() / (1024**2)
    results["bge_reranker_v2_m3_gpu"] = eval_reranker_full("bge_reranker_v2_m3_gpu", sc_bge, cal_bge, val_sel_64, live_pools, s2_abst_val, get_doc_text, vram_mib=vram_bge)
    sc_bge.unload()

    # 3) Qwen/Qwen3-Reranker-0.6B on L4 GPU (modern 0.6B causal reranker)
    log("\n--- Arm 3: Qwen/Qwen3-Reranker-0.6B (GPU BF16) ---")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sc_qwen = Qwen3RerankerWrapper("Qwen/Qwen3-Reranker-0.6B", device="cuda", max_length=768)
    cal_qwen = calibrate_thresholds_on_train(sc_qwen, cal_s1, cal_s2, get_doc_text)
    vram_qwen = torch.cuda.max_memory_allocated() / (1024**2)
    results["qwen3_reranker_0p6b_gpu"] = eval_reranker_full("qwen3_reranker_0p6b_gpu", sc_qwen, cal_qwen, val_sel_64, live_pools, s2_abst_val, get_doc_text, vram_mib=vram_qwen)

    # Extra Protocol Rule #4 Diagnostic on Qwen3-Reranker-0.6B:
    # Test if explicit side-by-side / pairwise contrast vs raw independent text changes kvlayer_override_conflict!
    log("\n--- Diagnostic: Qwen3-Reranker-0.6B Raw Text (No File Prefix) vs Explicit Pairwise Contrast on kvlayer_override_conflict ---")
    kv_eps = [ep for ep in val_sel_64 if ep["archetype"] == "kvlayer_override_conflict"]
    raw_fresh_wins = 0
    contrast_fresh_wins = 0
    n_pairs_checked = 0
    for ep in kv_eps:
        cands = ep["candidates"][:24]
        gb = set(int(b) for b in ep["gold_bids"])
        try:
            stale_bids = [int(b) for b in json.loads('{"bids":[' + ep["rejected_json_tail"]).get("bids", [])]
        except Exception:
            stale_bids = []
        fresh_c = next((c for c in cands if int(c["bid"]) in gb), None)
        stale_c = next((c for c in cands if int(c["bid"]) in stale_bids), None)
        if not fresh_c or not stale_c:
            continue
        n_pairs_checked += 1
        # A) Raw independent text (no [FILE:] prefix)
        s_raw, _ = sc_qwen.score_pairs(ep["query"], [get_doc_text("s1", fresh_c, False), get_doc_text("s1", stale_c, False)])
        if s_raw[0] > s_raw[1]:
            raw_fresh_wins += 1
        # B) Explicit pairwise contrast prompt (temporarily expand max_length=1536 so Candidate B is never truncated!)
        txt_f = get_doc_text("s1", fresh_c, False)[:1100]
        txt_s = get_doc_text("s1", stale_c, False)[:1100]
        q_contrast = ep["query"] + "\nCompare Candidate A vs Candidate B: does Candidate A represent the ACTIVE patched version rather than the stale base copy?"
        doc_ab = f"=== CANDIDATE A ===\n{txt_f}\n\n=== CANDIDATE B ===\n{txt_s}"
        doc_ba = f"=== CANDIDATE A ===\n{txt_s}\n\n=== CANDIDATE B ===\n{txt_f}"
        orig_ml = sc_qwen.max_length
        sc_qwen.max_length = 1536
        try:
            s_pair, _ = sc_qwen.score_pairs(q_contrast, [doc_ab, doc_ba])
        finally:
            sc_qwen.max_length = orig_ml
        if s_pair[0] > s_pair[1]:
            contrast_fresh_wins += 1
    sc_qwen.unload()

    raw_rate = round(raw_fresh_wins / max(1, n_pairs_checked), 4)
    contrast_rate = round(contrast_fresh_wins / max(1, n_pairs_checked), 4)
    if raw_rate >= 0.90:
        diag_label = "NO_FAILURE_INDEPENDENT_PAIRWISE_STRONG"
    elif contrast_rate - raw_rate >= 0.15:
        diag_label = "PAIRWISE_SCORING_FORMAT_LIMIT"
    else:
        diag_label = "MODEL_OR_SIGNAL_LIMIT"

    kv_format_vs_model_diag = {
        "model": "Qwen/Qwen3-Reranker-0.6B",
        "n_kvlayer_pairs": n_pairs_checked,
        "independent_pairwise_with_file_header_fresh_wins": results["qwen3_reranker_0p6b_gpu"]["kvlayer_override_conflict_diagnostic"]["fresh_beats_stale_rate"],
        "independent_pairwise_raw_text_fresh_wins": raw_rate,
        "side_by_side_joint_contrast_fresh_wins": contrast_rate,
        "diagnosis": diag_label,
    }
    log("KVLAYER_FORMAT_VS_MODEL_DIAG:", json.dumps(kv_format_vs_model_diag))

    report = {
        "hunt": "hunt4_reranker_duel",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "calibration_protocol": "STRICT_TRAIN_ONLY_ZERO_NEG24_LEAKAGE",
        "models": results,
        "kvlayer_format_vs_model_diagnostic": kv_format_vs_model_diag,
        "wall_s": round(time.time() - T0, 1),
    }
    (OUT / "hunt4_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("HUNT4_COMPLETE:", str(OUT / "hunt4_results.json"), f"wall_s={report['wall_s']}")


if __name__ == "__main__":
    main()
