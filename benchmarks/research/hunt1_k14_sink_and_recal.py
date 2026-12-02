#!/usr/bin/env python3
"""KVHawk L14 Death-Flag Kill Suite v1 — Hunt 1: K14 Attention-Sink & Header-Recalibration Test (Death Flag #2A).

Scientifically isolates WHY `cos_sim(K14_paged, K14_contiguous) ~ 0.6041` on tokens 1..20 (0.6465 mean)
and whether frozen-weight `L0..L14` KV (`1,164 B/tok` archive unchanged) can recover contiguous prefill quality:

  - Baseline A: Raw contiguous prefill (BF16 upper bound, verified bit-close against HF forward).
  - Baseline B1/B2: Standard independent-block `[bos] + blk` (BF16 unquantized & 3-bit TurboQuant paged).
  - Mechanism C1: No-BOS independent encoding (raw `blk` without local `<bos>`).
  - Mechanism C2: Shared canonical `[<bos> + hdr]` prefix-conditioned independent block encoding (0 extra storage).
  - Mechanism C3a: Mask `<bos>` position-0 attention sink in full_attention during query/decode.
  - Mechanism C3b: Retain per-block `<bos>` tokens inside the paged sequence instead of stripping pos 0.
  - Mechanism D (H in {12, 18, 24}): Lightweight Cross-Block Header Recalibration — jointly run ONLY
    `[hdr] + blk_0[:H] + ... + blk_{N-1}[:H]` (`288-576` tokens) through `L0..L14`, patching Pre-RoPE K/V
    for tokens `0..H-1` of every block while keeping block bodies (`H:`) 100% frozen 3-bit Pre-RoPE paged.
  - Causal Oracle Controls O1 & O2:
      * O1: True contiguous `[L4, L9, L14]` global KV with EMPTY sliding cache (isolates sliding-window absence).
      * O2: True contiguous `L14` KV with independent-block `L4, L9` KV (isolates L14 vs L4/L9 drift).

Runs on EXACT `unseen64` (64 unseen episodes across all 4 archetypes, reporting `zero_stem_semantic` first-8
and full-16 alongside all 64) for BOTH Base Untrained E2B AND Strike-2 `L15..L34` LoRA (`strike2_r16_0p8x`).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import UserDict
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

WDIR = Path(os.environ.get("KVHAWK_KS_WDIR", "/content/kvhawk_ks"))
SRC_DIR = WDIR / "src" / "kvhawk"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(WDIR / "src") not in sys.path:
    sys.path.insert(0, str(WDIR / "src"))

import gemma4_1m_yarn_delta_pt as YD
import hawk1b_engine as H1B
import selector_grammar_spec as SGS
import stage2_nope_kv_router as S2
import triton_turboquant_attn as TTQ

OUT = WDIR / "out_hunt1"
T0 = time.time()


def log(*a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    msg = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "hunt1.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


C_PRE = "<|turn>user\n"
C_POST = "<turn|>\n<|turn>model\n"


def build_selector_prompt(ep: dict, allow_abstain: bool = False) -> str:
    cmap = "\n".join(f"{c['bid']}:{c['rel_path']}" for c in ep["candidates"][:24])
    abstain_hint = ' If NO block in the map answers the task, reply {"bids":[],"deps":[]}.' if allow_abstain else ""
    return (
        f"\n--- END ARCHIVE ---\n"
        f"Candidate block map (block_id:path):\n{cmap}\n\n"
        f"Task: {ep['query']}\n"
        f"Select up to {ep['max_selected']} relevant block_ids from the map above and optional short file->file dependency pointers.{abstain_hint}\n"
        f"Reply ONLY with valid JSON: {{\"bids\":[...],\"deps\":[\"a->b\"]}}{C_POST}"
        f"{{\"bids\":["
    )


def score_json_output(raw_gen_str: str, ep: dict) -> dict:
    cand_bid_set = {int(c["bid"]) for c in ep["candidates"][:24]}
    gold_bids = set(int(b) for b in ep["gold_bids"])
    gold_deps = set(ep.get("gold_deps", []))
    raw_json = '{"bids":[' + raw_gen_str
    valid_json = False
    pred_bids: list[int] = []
    pred_deps: list[str] = []
    hallucinated = 0
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw_json)
        if isinstance(obj, dict) and isinstance(obj.get("bids"), list):
            valid_json = True
            for x in obj.get("bids", []):
                if isinstance(x, int):
                    if x in cand_bid_set:
                        if x not in pred_bids:
                            pred_bids.append(x)
                    else:
                        hallucinated += 1
            for d in obj.get("deps", []) or []:
                if isinstance(d, str) and "->" in d:
                    pred_deps.append(d.strip())
    except Exception:
        pass
    pb = set(pred_bids)
    tp = len(pb & gold_bids)
    rec = tp / max(1, len(gold_bids))
    prec = tp / max(1, len(pb)) if pb else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    dep_f1 = None
    if gold_deps:
        pd = set(pred_deps)
        dtp = len(pd & gold_deps)
        dr = dtp / len(gold_deps)
        dp = dtp / len(pd) if pd else 0.0
        dep_f1 = (2 * dp * dr / (dp + dr)) if (dp + dr) > 0 else 0.0
    return {
        "valid_json": int(valid_json),
        "recall": rec,
        "precision": prec,
        "f1": f1,
        "exact_bids": int(pb == gold_bids),
        "hallucinated": int(hallucinated > 0),
        "dep_f1": dep_f1,
        "pred_bids": pred_bids,
        "raw": raw_gen_str,
    }


def agg_scores(lst: list[dict]) -> dict:
    deps = [x["dep_f1"] for x in lst if x["dep_f1"] is not None]
    n = max(1, len(lst))
    return {
        "n": len(lst),
        "valid_json": round(sum(x["valid_json"] for x in lst) / n, 4),
        "bid_recall": round(sum(x["recall"] for x in lst) / n, 4),
        "bid_precision": round(sum(x["precision"] for x in lst) / n, 4),
        "bid_f1": round(sum(x["f1"] for x in lst) / n, 4),
        "exact_bids": round(sum(x["exact_bids"] for x in lst) / n, 4),
        "hallucinated_bid_rate": round(sum(x["hallucinated"] for x in lst) / n, 4),
        "dep_f1": round(sum(deps) / len(deps), 4) if deps else None,
    }


# ---------------------------------------------------------------------------
# 1. Exact Unquantized BF16 KV Cache + Grammar Decoder (for Baselines A, B1, C, O1, O2)
# ---------------------------------------------------------------------------
class ExactBF16KVCache:
    """Zero-quantization BF16 KV cache matching Gemma-4 E2B's exact 5:1 sliding/global + upper-KV-sharing."""

    def __init__(self, model: nn.Module, mask_pos0_global: bool = False):
        tm = YD.get_text_model(model)
        tc = tm.config
        self.kv_split = YD.get_kv_split_index(model)
        self.layer_types = list(tc.layer_types)
        self.sliding_window = int(tc.sliding_window)
        self.device = next(tm.parameters()).device
        self.seq_len = 0
        self.mask_pos0_global = bool(mask_pos0_global)
        self.slide_k: dict[int, torch.Tensor] = {}
        self.slide_v: dict[int, torch.Tensor] = {}
        self.glob_k: dict[int, torch.Tensor] = {}
        self.glob_v: dict[int, torch.Tensor] = {}

    def update(self, li: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.layer_types[li] == "sliding_attention":
            if li not in self.slide_k:
                ka, va = k, v
            else:
                ka = torch.cat([self.slide_k[li], k], dim=2)
                va = torch.cat([self.slide_v[li], v], dim=2)
            sw = self.sliding_window
            self.slide_k[li] = ka[:, :, -sw:, :].contiguous()
            self.slide_v[li] = va[:, :, -sw:, :].contiguous()
            return ka, va
        else:
            if li not in self.glob_k:
                self.glob_k[li] = k.contiguous()
                self.glob_v[li] = v.contiguous()
            else:
                self.glob_k[li] = torch.cat([self.glob_k[li], k], dim=2).contiguous()
                self.glob_v[li] = torch.cat([self.glob_v[li], v], dim=2).contiguous()
            return self.glob_k[li], self.glob_v[li]

    def snapshot_state(self) -> dict:
        return {
            "seq_len": int(self.seq_len),
            "slide_k": {k: v.clone() for k, v in self.slide_k.items()},
            "slide_v": {k: v.clone() for k, v in self.slide_v.items()},
            "glob_len": {k: int(v.shape[2]) for k, v in self.glob_k.items()},
        }

    def restore_state(self, snap: dict) -> None:
        self.seq_len = int(snap["seq_len"])
        self.slide_k = {k: v.clone() for k, v in snap["slide_k"].items()}
        self.slide_v = {k: v.clone() for k, v in snap["slide_v"].items()}
        for k, ln in snap["glob_len"].items():
            self.glob_k[k] = self.glob_k[k][:, :, :ln, :].contiguous()
            self.glob_v[k] = self.glob_v[k][:, :, :ln, :].contiguous()


def _sdpa_exact(
    q: torch.Tensor,  # (1, H_q, C, D)
    k: torch.Tensor,  # (1, H_kv, K, D)
    v: torch.Tensor,  # (1, H_kv, K, D)
    scale: float,
    causal_from_end: bool,
    sliding_window: int | None = None,
    mask_pos0: bool = False,
) -> torch.Tensor:
    H_q, C = q.shape[1], q.shape[2]
    H_kv, K = k.shape[1], k.shape[2]
    n_rep = H_q // H_kv
    ke = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
    ve = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v

    if C == 1 and not mask_pos0:
        return F.scaled_dot_product_attention(q, ke, ve, is_causal=False, scale=scale)

    q_pos = torch.arange(K - C, K, device=q.device)[:, None]
    k_pos = torch.arange(0, K, device=q.device)[None, :]
    if causal_from_end:
        am = k_pos <= q_pos
        if sliding_window is not None:
            am = am & (k_pos > q_pos - sliding_window)
    else:
        am = torch.ones((C, K), dtype=torch.bool, device=q.device)
    if mask_pos0 and K > 1:
        am = am.clone()
        am[:, 0] = False
        # Avoid all-False row if C==K and row 0 only sees pos 0
        if causal_from_end and K == C:
            am[0, 0] = True
    return F.scaled_dot_product_attention(q, ke, ve, attn_mask=am, scale=scale)


@torch.no_grad()
def run_chunk_lower_bf16(
    tm: nn.Module,
    tc,
    kv_split: int,
    cache: ExactBF16KVCache,
    chunk_ids: torch.LongTensor,
    start_pos: int,
    need_shared_kv: bool = True,
    return_pre_rope_global: bool = False,
):
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    C = int(chunk_ids.shape[1])
    device = chunk_ids.device
    pos_ids = torch.arange(start_pos, start_pos + C, dtype=torch.long, device=device).unsqueeze(0)
    h = tm.embed_tokens(chunk_ids)
    pli_all = None
    if getattr(tm, "hidden_size_per_layer_input", 0):
        pli_raw = tm.get_per_layer_inputs(chunk_ids, h)
        pli_all = tm.project_per_layer_inputs(h, pli_raw)
    pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}
    shared_kv = UserDict()
    pre_rope_global: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for li in range(kv_split):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pos_embs[ltype]
        residual = h
        h_norm = layer.input_layernorm(h)

        q = attn.q_proj(h_norm).view(1, C, -1, attn.head_dim)
        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)

        k_raw = attn.k_proj(h_norm).view(1, C, -1, attn.head_dim)
        v_raw = attn.v_proj(h_norm).view(1, C, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else k_raw
        k_pre = attn.k_norm(k_raw)
        k = apply_rotary_pos_emb(k_pre, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        v = attn.v_norm(v_raw).transpose(1, 2)

        if ltype == "full_attention" and return_pre_rope_global:
            pre_rope_global[li] = (k_pre.transpose(1, 2).contiguous(), v.contiguous())

        ka, va = cache.update(li, k, v)
        if ltype == "sliding_attention":
            sw = int(tc.sliding_window)
            if need_shared_kv and attn.store_full_length_kv:
                win_len = sw if C == 1 else (sw + C - 1)
                shared_kv[ltype] = (ka[:, :, -win_len:, :], va[:, :, -win_len:, :])
            ku, vu = (ka[:, :, -sw:, :], va[:, :, -sw:, :]) if C == 1 else (ka, va)
            attn_out = _sdpa_exact(q, ku, vu, scale=float(attn.scaling), causal_from_end=(C > 1), sliding_window=(sw if C > 1 else None))
        else:
            if need_shared_kv and attn.store_full_length_kv:
                shared_kv[ltype] = (ka, va)
            attn_out = _sdpa_exact(
                q, ka, va, scale=float(attn.scaling), causal_from_end=(C > 1), mask_pos0=cache.mask_pos0_global
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(1, C, -1)
        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
        residual = h
        h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
        if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar

    cache.seq_len = start_pos + C
    if return_pre_rope_global:
        return h, shared_kv, pli_all, pos_embs, pre_rope_global
    return h, shared_kv, pli_all, pos_embs


@torch.no_grad()
def run_upper_bf16(
    tm: nn.Module,
    tc,
    kv_split: int,
    n_layers: int,
    h_batch: torch.Tensor,
    shared_kv,
    pli_batch,
    pe_batch: dict,
    mask_pos0_global: bool = False,
) -> torch.Tensor:
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    C = int(h_batch.shape[1])
    sw = int(tc.sliding_window)
    h = h_batch
    for li in range(kv_split, n_layers):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pe_batch[ltype]
        residual = h
        q = attn.q_proj(layer.input_layernorm(h)).view(1, C, -1, attn.head_dim)
        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        if ltype == "sliding_attention":
            ka, va = shared_kv[ltype]
            win_len = sw if C == 1 else (sw + C - 1)
            if ka.shape[2] > win_len:
                ka, va = ka[:, :, -win_len:, :], va[:, :, -win_len:, :]
            attn_out = _sdpa_exact(q, ka, va, scale=float(attn.scaling), causal_from_end=(C > 1), sliding_window=(sw if C > 1 else None))
        else:
            ka, va = shared_kv[ltype]
            attn_out = _sdpa_exact(q, ka, va, scale=float(attn.scaling), causal_from_end=(C > 1), mask_pos0=mask_pos0_global)
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, C, -1)
        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
        residual = h
        h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
        if pli_batch is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_batch[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar
    return tm.norm(h)


@torch.no_grad()
def bf16_speculative_grammar_decode(
    model: nn.Module,
    cache: ExactBF16KVCache,
    prompt_ids: list[int],
    grammar,
    max_new_tokens: int = 64,
    max_draft_k: int = 8,
    chunk_size: int = 2048,
) -> dict:
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)
    softcap = getattr(tc, "final_logit_softcapping", None)
    device = cache.device

    t_pref0 = time.perf_counter()
    if len(prompt_ids) > 1:
        p_t = torch.tensor([prompt_ids[:-1]], dtype=torch.long, device=device)
        for s in range(0, p_t.shape[1], chunk_size):
            run_chunk_lower_bf16(tm, tc, kv_split, cache, p_t[:, s : s + chunk_size], start_pos=cache.seq_len, need_shared_kv=False)
    pending_tok = int(prompt_ids[-1])
    torch.cuda.synchronize()
    q_pref_ms = (time.perf_counter() - t_pref0) * 1000.0

    t_dec0 = time.perf_counter()
    eos_ids = set(getattr(grammar.vidx, "eos_ids", ()))
    gen: list[int] = []
    first_tok_ms = 0.0
    passes = 0

    while len(gen) < max_new_tokens:
        rem = max_new_tokens - len(gen)
        draft = grammar.draft_speculative_tokens(max_k=min(max_draft_k, max(0, rem - 1)), speculate_close=True, rem_tokens=rem)
        if draft and draft[-1] in eos_ids:
            draft = draft[:-1]
        snap = cache.snapshot_state()
        chunk = [pending_tok] + list(draft)
        inp = torch.tensor([chunk], dtype=torch.long, device=device)
        h_c, shared_kv, pli_c, pe_c = run_chunk_lower_bf16(tm, tc, kv_split, cache, inp, start_pos=cache.seq_len, need_shared_kv=True)
        h_top = run_upper_bf16(tm, tc, kv_split, n_layers, h_c, shared_kv, pli_c, pe_c, mask_pos0_global=cache.mask_pos0_global)
        lg_batch = TTQ._compute_lm_logits(model, h_top, softcap)[0]
        if passes == 0:
            torch.cuda.synchronize()
            first_tok_ms = (time.perf_counter() - t_dec0) * 1000.0
        passes += 1

        all_ok = True
        n_matched = 0
        for j, d_tok in enumerate(draft):
            rem_j = max_new_tokens - len(gen)
            masked_j = grammar.mask_logits_torch(lg_batch[j], rem_tokens=rem_j)
            pred = int(torch.argmax(masked_j).item())
            gen.append(pred)
            grammar.advance_token(pred)
            if pred == d_tok:
                n_matched += 1
                if pred in eos_ids or grammar.is_done() or len(gen) >= max_new_tokens:
                    all_ok = False
                    break
            else:
                all_ok = False
                break

        if all_ok and len(gen) < max_new_tokens and not grammar.is_done():
            rem_b = max_new_tokens - len(gen)
            masked_b = grammar.mask_logits_torch(lg_batch[len(draft)], rem_tokens=rem_b)
            bonus = int(torch.argmax(masked_b).item())
            gen.append(bonus)
            grammar.advance_token(bonus)

        if not gen or gen[-1] in eos_ids or grammar.is_done() or len(gen) >= max_new_tokens:
            break

        if len(draft) - n_matched > 0:
            cache.restore_state(snap)
            keep_chunk = torch.tensor([chunk[: 1 + n_matched]], dtype=torch.long, device=device)
            run_chunk_lower_bf16(tm, tc, kv_split, cache, keep_chunk, start_pos=cache.seq_len, need_shared_kv=False)
        pending_tok = gen[-1]

    torch.cuda.synchronize()
    dec_ms = (time.perf_counter() - t_dec0) * 1000.0
    return {
        "text": getattr(grammar, "emitted_text", ""),
        "query_prefill_ms": round(q_pref_ms, 2),
        "first_tok_ms": round(first_tok_ms, 2),
        "decode_ms": round(dec_ms, 2),
    }


# ---------------------------------------------------------------------------
# 2. Pre-RoPE Block Encoders (Standard, No-BOS, Shared-Canonical-Prefix, Keep-BOS)
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_blocks_batched(
    model: nn.Module,
    seqs_by_key: dict[str, list[int]],
    bos_id: int | None,
    drop_first: bool,
    batch_size: int = 16,
) -> dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    device = next(tm.parameters()).device
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]
    hd_f = int(tm.layers[global_lis[0]].self_attn.head_dim)
    nope_mask = torch.ones((hd_f,), dtype=torch.bool, device=device)

    keys = sorted(seqs_by_key.keys(), key=lambda k: len(seqs_by_key[k]))
    blk_kv: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    for s0 in range(0, len(keys), batch_size):
        grp = keys[s0 : s0 + batch_size]
        seqs = [([bos_id] + list(seqs_by_key[k][:511])) if bos_id is not None else list(seqs_by_key[k][:511]) for k in grp]
        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(grp), max_l), dtype=torch.long, device=device)
        msk = torch.zeros((len(grp), max_l), dtype=torch.long, device=device)
        for ri, s in enumerate(seqs):
            inp[ri, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            msk[ri, : len(s)] = 1
        res = S2.extract_batched_l14_features(model, inp, msk, nope_mask, return_kv=True)
        st_idx = 1 if drop_first else 0
        for ri, k in enumerate(grp):
            ln = len(seqs[ri])
            blk_kv[k] = {
                li: (
                    res["kv_global_pre"][li][0][ri, :, st_idx:ln, :].cpu().contiguous(),
                    res["kv_global_pre"][li][1][ri, :, st_idx:ln, :].cpu().contiguous(),
                )
                for li in global_lis
            }
    return blk_kv


@torch.no_grad()
def encode_blocks_with_shared_prefix(
    model: nn.Module,
    hdr_ids: list[int],
    seqs_by_key: dict[str, list[int]],
    batch_size: int = 16,
) -> dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """Mechanism C2: Encode every block conditioned on the canonical `[<bos> + hdr]` prefix KV (all L0..L14 layers!).

    Tokens 1..20 of each block now attend to the exact canonical `<bos> + hdr` prefix instead of a bare `<bos>`
    at distance 1, while storing ONLY the block's own Pre-RoPE `[L4, L9, L14]` KV (zero extra NVMe bytes!).
    """
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    device = next(tm.parameters()).device
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]
    hd_f = int(tm.layers[global_lis[0]].self_attn.head_dim)
    nope_mask = torch.ones((hd_f,), dtype=torch.bool, device=device)
    sw = int(tc.sliding_window)
    h_len = len(hdr_ids)
    max_blk = sw - h_len  # ensure h_len + len(blk) <= 512 so S2 extractor matches exact causal window

    keys = sorted(seqs_by_key.keys(), key=lambda k: len(seqs_by_key[k]))
    blk_kv: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    for s0 in range(0, len(keys), batch_size):
        grp = keys[s0 : s0 + batch_size]
        seqs = [list(hdr_ids) + list(seqs_by_key[k][:max_blk]) for k in grp]
        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(grp), max_l), dtype=torch.long, device=device)
        msk = torch.zeros((len(grp), max_l), dtype=torch.long, device=device)
        for ri, s in enumerate(seqs):
            inp[ri, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            msk[ri, : len(s)] = 1
        res = S2.extract_batched_l14_features(model, inp, msk, nope_mask, return_kv=True)
        for ri, k in enumerate(grp):
            orig_len = len(seqs_by_key[k][:511])
            ln = len(seqs[ri])
            if orig_len <= max_blk:
                blk_kv[k] = {
                    li: (
                        res["kv_global_pre"][li][0][ri, :, h_len:ln, :].cpu().contiguous(),
                        res["kv_global_pre"][li][1][ri, :, h_len:ln, :].cpu().contiguous(),
                    )
                    for li in global_lis
                }
            else:
                # For rare blocks > (512 - len(hdr)), run single-seq ExactBF16KVCache with sliding_window=512
                c_tmp = ExactBF16KVCache(model)
                full_s = list(hdr_ids) + list(seqs_by_key[k][:511])
                _, _, _, _, pre_g = run_chunk_lower_bf16(
                    tm, tc, kv_split, c_tmp, torch.tensor([full_s], dtype=torch.long, device=device),
                    start_pos=0, need_shared_kv=False, return_pre_rope_global=True,
                )
                blk_kv[k] = {
                    li: (
                        pre_g[li][0][0, :, h_len:, :].cpu().contiguous(),
                        pre_g[li][1][0, :, h_len:, :].cpu().contiguous(),
                    )
                    for li in global_lis
                }
    return blk_kv


@torch.no_grad()
def recalibrate_headers_joint(
    model: nn.Module,
    hdr_ids: list[int],
    cand_tok_seqs: list[list[int]],
    H: int,
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], list[dict[int, tuple[torch.Tensor, torch.Tensor]]], float]:
    """Mechanism D: Run ONLY `[hdr] + blk_0[:H] + blk_1[:H] + ... + blk_{N-1}[:H]` jointly through L0..L14.

    Returns:
      - recal_hdr_kv: `{li: (k_pre, v)}` for `hdr_ids`
      - recal_blk_hdrs: list of `{li: (k_pre, v)}` for `blk_i[:H_i]` (`H_i = min(H, len(blk_i))`)
      - recal_ms: exact wall-clock GPU latency in milliseconds
    """
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    device = next(tm.parameters()).device
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]

    joint_ids = list(hdr_ids)
    spans: list[tuple[int, int]] = []
    cur = len(hdr_ids)
    for seq in cand_tok_seqs:
        sub = seq[:H]
        joint_ids.extend(sub)
        spans.append((cur, cur + len(sub)))
        cur += len(sub)

    inp = torch.tensor([joint_ids], dtype=torch.long, device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c_tmp = ExactBF16KVCache(model)
    _, _, _, _, pre_g = run_chunk_lower_bf16(
        tm, tc, kv_split, c_tmp, inp, start_pos=0, need_shared_kv=False, return_pre_rope_global=True
    )
    torch.cuda.synchronize()
    recal_ms = (time.perf_counter() - t0) * 1000.0

    recal_hdr = {
        li: (pre_g[li][0][0, :, : len(hdr_ids), :].contiguous(), pre_g[li][1][0, :, : len(hdr_ids), :].contiguous())
        for li in global_lis
    }
    recal_blks: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = []
    for a, b in spans:
        recal_blks.append({
            li: (pre_g[li][0][0, :, a:b, :].contiguous(), pre_g[li][1][0, :, a:b, :].contiguous())
            for li in global_lis
        })
    return recal_hdr, recal_blks, recal_ms


@torch.no_grad()
def build_cache_from_pre_rope(
    model: nn.Module,
    hdr_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
    blk_kvs: list[dict[int, tuple[torch.Tensor, torch.Tensor]]],
    use_3bit: bool,
    mask_pos0_global: bool = False,
):
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    device = next(tm.parameters()).device
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]
    tot_len = int(hdr_kv[global_lis[0]][0].shape[1]) + sum(int(b[global_lis[0]][0].shape[1]) for b in blk_kvs)

    pos_ids = torch.arange(0, tot_len, dtype=torch.long, device=device).unsqueeze(0)
    dummy_h = torch.empty((1, tot_len, 1), dtype=torch.bfloat16, device=device)
    cos_f, sin_f = tm.rotary_emb(dummy_h, pos_ids, "full_attention")

    if use_3bit:
        cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=tot_len + 1280)
    else:
        cache = ExactBF16KVCache(model, mask_pos0_global=mask_pos0_global)

    for li in global_lis:
        ks = [hdr_kv[li][0].to(device=device, dtype=torch.bfloat16)] + [b[li][0].to(device=device, dtype=torch.bfloat16) for b in blk_kvs]
        vs = [hdr_kv[li][1].to(device=device, dtype=torch.bfloat16)] + [b[li][1].to(device=device, dtype=torch.bfloat16) for b in blk_kvs]
        k_pre = torch.cat(ks, dim=1).unsqueeze(0)
        v_all = torch.cat(vs, dim=1).unsqueeze(0)
        k_rot = apply_rotary_pos_emb(k_pre.transpose(1, 2), cos_f, sin_f, unsqueeze_dim=2).transpose(1, 2)
        cache.update(li, k_rot, v_all)
    cache.seq_len = tot_len
    return cache


def patch_block_headers_pre_rope(
    base_blks: list[dict[int, tuple[torch.Tensor, torch.Tensor]]],
    recal_blks: list[dict[int, tuple[torch.Tensor, torch.Tensor]]],
    patch_layers: list[int],
) -> list[dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    out: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = []
    for base_b, rec_b in zip(base_blks, recal_blks):
        nb: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li, (kb, vb) in base_b.items():
            if li in patch_layers:
                kr, vr = rec_b[li]
                h_len = int(kr.shape[1])
                k_new = kb.clone()
                v_new = vb.clone()
                k_new[:, :h_len, :] = kr.to(device=k_new.device, dtype=k_new.dtype)
                v_new[:, :h_len, :] = vr.to(device=v_new.device, dtype=v_new.dtype)
                nb[li] = (k_new, v_new)
            else:
                nb[li] = (kb, vb)
        out.append(nb)
    return out


# ---------------------------------------------------------------------------
# 3. Tensor Differential Measurement (`cos_sim` on Tokens 1..20, 21+, Overall)
# ---------------------------------------------------------------------------
def _cos_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    """a, b: (H_kv, L, D) float32/bf16."""
    a_c = a.detach().cpu().float()
    b_c = b.detach().cpu().float()
    af = a_c.reshape(-1, a_c.shape[-1])
    bf = b_c.reshape(-1, b_c.shape[-1])
    # Per-token cosine similarity (mean across heads)
    cs = F.cosine_similarity(a_c, b_c, dim=-1).mean(dim=0)  # (L,)
    L = int(cs.shape[0])
    rel_l2 = float((af - bf).norm() / bf.norm().clamp(min=1e-8))
    return {
        "mean": round(float(cs.mean().item()), 4),
        "tok_1_12": round(float(cs[: min(12, L)].mean().item()), 4),
        "tok_1_20": round(float(cs[: min(20, L)].mean().item()), 4),
        "tok_1_24": round(float(cs[: min(24, L)].mean().item()), 4),
        "tok_21_plus": round(float(cs[20:].mean().item()), 4) if L > 20 else round(float(cs.mean().item()), 4),
        "rel_l2": round(rel_l2, 4),
    }


@torch.no_grad()
def run_contiguous_l0_14(
    model: nn.Module,
    hdr_ids: list[int],
    cand_tok_seqs: list[list[int]],
    chunk_size: int = 2048,
) -> tuple[ExactBF16KVCache, dict[int, tuple[torch.Tensor, torch.Tensor]], list[tuple[int, int]], float]:
    """Run true contiguous prefill of `[hdr] + blk_0 + ... + blk_{N-1}` through L0..L14.

    Returns (bf16_cache, full_pre_rope_global, blk_spans, prefill_ms).
    """
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    device = next(tm.parameters()).device
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]

    full_ids = list(hdr_ids)
    spans: list[tuple[int, int]] = []
    cur = len(hdr_ids)
    for seq in cand_tok_seqs:
        full_ids.extend(seq)
        spans.append((cur, cur + len(seq)))
        cur += len(seq)

    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache = ExactBF16KVCache(model)
    pre_chunks: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {li: [] for li in global_lis}
    for s in range(0, inp.shape[1], chunk_size):
        _, _, _, _, pg = run_chunk_lower_bf16(
            tm, tc, kv_split, cache, inp[:, s : s + chunk_size], start_pos=cache.seq_len, need_shared_kv=False, return_pre_rope_global=True
        )
        for li in global_lis:
            pre_chunks[li].append((pg[li][0][0].cpu(), pg[li][1][0].cpu()))
    torch.cuda.synchronize()
    pref_ms = (time.perf_counter() - t0) * 1000.0
    full_pre = {
        li: (torch.cat([x[0] for x in pre_chunks[li]], dim=1), torch.cat([x[1] for x in pre_chunks[li]], dim=1))
        for li in global_lis
    }
    return cache, full_pre, spans, pref_ms


@torch.no_grad()
def verify_bf16_cache_parity(model: nn.Module, probe_ids: list[int]) -> float:
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)
    softcap = getattr(tc, "final_logit_softcapping", None)
    device = next(tm.parameters()).device

    inp = torch.tensor([probe_ids], dtype=torch.long, device=device)
    hf_logits = model(input_ids=inp).logits[0, -1].float()

    c = ExactBF16KVCache(model)
    run_chunk_lower_bf16(tm, tc, kv_split, c, inp[:, :-1], start_pos=0, need_shared_kv=False)
    h_c, skv, pli_c, pe_c = run_chunk_lower_bf16(tm, tc, kv_split, c, inp[:, -1:], start_pos=c.seq_len, need_shared_kv=True)
    h_top = run_upper_bf16(tm, tc, kv_split, n_layers, h_c, skv, pli_c, pe_c)
    our_logits = TTQ._compute_lm_logits(model, h_top, softcap)[0, 0].float()
    max_diff = float((hf_logits - our_logits).abs().max().item())
    top1_match = bool(int(hf_logits.argmax()) == int(our_logits.argmax()))
    log(f"BF16_CACHE_PARITY_CHECK: max_logit_diff={max_diff:.5f} top1_match={top1_match}")
    return max_diff


# ---------------------------------------------------------------------------
# 4. Main Hunt 1 Runner
# ---------------------------------------------------------------------------
def main() -> None:
    model_id = os.environ.get("KVHAWK_E2B_MODEL", "google/gemma-4-e2b-it-qat-q4_0-unquantized")
    adapter_dir = Path(os.environ.get("KVHAWK_S2_ADAPTER", str(WDIR / "adapter_kvhawk_l15_34_strike2_winner")))
    log(f"Hunt 1 starting | model={model_id} | gpu={torch.cuda.get_device_name(0)}")

    from huggingface_hub import snapshot_download
    model_dir = snapshot_download(model_id, local_files_only=False)
    tk = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    vidx = SGS.VocabPrefixIndex.from_tokenizer(tk)
    bos_id = int(tk.token_to_id("<bos>") or 2)
    hdr_ids = [bos_id] + tk.encode(f"{C_PRE}Answer concisely using the code archive below.\n--- ARCHIVE ---\n", add_special_tokens=False).ids

    s1_bank = json.load(open(WDIR / "dataset/blocks_bank.json"))
    s1_val = [json.loads(l) for l in open(WDIR / "dataset/val_selector.jsonl")]
    by_arch: dict[str, list] = {}
    for ep in s1_val:
        by_arch.setdefault(ep["archetype"], []).append(ep)
    val_sel_64: list[dict] = []
    for a in sorted(by_arch):
        val_sel_64.extend(by_arch[a][:16])
    log(f"Loaded val_sel_64={len(val_sel_64)} | arch counts={ {k: sum(1 for e in val_sel_64 if e['archetype']==k) for k in sorted(by_arch)} }")

    # Collect unique blocks needed for val_sel_64
    token_seqs: dict[str, list[int]] = {}
    for ep in val_sel_64:
        for c in ep["candidates"][:24]:
            k = f"s1:{c['bank_idx']}"
            if k not in token_seqs:
                token_seqs[k] = list(s1_bank[c["bank_idx"]]["token_ids"][:511])
    log(f"Unique blocks in val_sel_64: {len(token_seqs)}")

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]
    hd_f = int(tm.layers[global_lis[0]].self_attn.head_dim)
    nope_mask = torch.ones((hd_f,), dtype=torch.bool, device="cuda")

    parity_diff = verify_bf16_cache_parity(model, hdr_ids + token_seqs[sorted(token_seqs)[0]][:64])

    # Pre-encode hdr_kv once
    h_t = torch.tensor([hdr_ids], dtype=torch.long, device="cuda")
    out_h = S2.extract_batched_l14_features(model, h_t, torch.ones_like(h_t), nope_mask, return_kv=True)
    hdr_kv = {li: (out_h["kv_global_pre"][li][0][0].cpu().contiguous(), out_h["kv_global_pre"][li][1][0].cpu().contiguous()) for li in global_lis}

    # Pre-encode blocks under 4 encoding policies (all frozen L0..L14!)
    log("Pre-encoding unique blocks under 4 policies (B_std_bos, C1_no_bos, C2_shared_prefix, C3b_keep_bos)...")
    t_enc = time.time()
    blk_std = encode_blocks_batched(model, token_seqs, bos_id=bos_id, drop_first=True, batch_size=16)
    blk_no_bos = encode_blocks_batched(model, token_seqs, bos_id=None, drop_first=False, batch_size=16)
    blk_shared_pfx = encode_blocks_with_shared_prefix(model, hdr_ids, token_seqs, batch_size=16)
    blk_keep_bos = encode_blocks_batched(model, token_seqs, bos_id=bos_id, drop_first=False, batch_size=16)
    log(f"All 4 block banks encoded in {time.time() - t_enc:.1f}s")

    # -----------------------------------------------------------------------
    # PHASE 1: Exact Tensor Differential Audit (K4, K9, K14, V14 cos_sim across 16 episodes — 4 per arch)
    # -----------------------------------------------------------------------
    diag_eps = []
    for a in sorted(by_arch):
        diag_eps.extend(by_arch[a][:4])
    log(f"Running Tensor Differential Audit on {len(diag_eps)} episodes (4 per archetype)...")

    cos_accum: dict[str, dict[str, list[dict]]] = {}
    recal_ms_by_H: dict[int, list[float]] = {12: [], 18: [], 24: []}
    contig_pref_ms_list: list[float] = []

    def _rec_cos(mech: str, layer_tag: str, st: dict) -> None:
        cos_accum.setdefault(mech, {}).setdefault(layer_tag, []).append(st)

    for ep in diag_eps:
        cands = ep["candidates"][:24]
        ckeys = [f"s1:{c['bank_idx']}" for c in cands]
        cseqs = [token_seqs[k] for k in ckeys]
        gold_set = set(int(b) for b in ep["gold_bids"])
        gold_indices = [i for i, c in enumerate(cands) if int(c["bid"]) in gold_set]
        if not gold_indices:
            gold_indices = [0]

        _, full_pre, spans, pref_ms = run_contiguous_l0_14(model, hdr_ids, cseqs)
        contig_pref_ms_list.append(pref_ms)

        # Evaluate Mechanisms B, C1, C2, D(12/18/24) against true contiguous Pre-RoPE K/V at L4, L9, L14!
        rec_by_H = {}
        for H in (12, 18, 24):
            _, rblks, rms = recalibrate_headers_joint(model, hdr_ids, cseqs, H=H)
            recal_ms_by_H[H].append(rms)
            rec_by_H[H] = patch_block_headers_pre_rope([blk_std[k] for k in ckeys], rblks, patch_layers=global_lis)

        # Also measure 3-bit quantized B2 K14/V14 dequantized back to Pre-RoPE for exact quantization vs independence decomposition
        codecs = {li: TTQ.TQ.TurboQuantCodec(hd_f, k_mse_bits=2, v_mse_bits=3, seed=1000 + li * 97, device=torch.device("cuda")) for li in global_lis}

        for gi in gold_indices:
            a, b = spans[gi]
            k_key = ckeys[gi]
            for li in global_lis:
                k_ref = full_pre[li][0][:, a:b, :]
                v_ref = full_pre[li][1][:, a:b, :]

                for mname, b_dict in [
                    ("B1_paged_bf16", blk_std[k_key]),
                    ("C1_no_bos", blk_no_bos[k_key]),
                    ("C2_shared_prefix", blk_shared_pfx[k_key]),
                    ("D_recal_H12", rec_by_H[12][gi]),
                    ("D_recal_H18", rec_by_H[18][gi]),
                    ("D_recal_H24", rec_by_H[24][gi]),
                ]:
                    _rec_cos(mname, f"K{li}", _cos_stats(b_dict[li][0], k_ref))
                    _rec_cos(mname, f"V{li}", _cos_stats(b_dict[li][1], v_ref))

                # Quantization-only check on TRUE contiguous K14/V14 vs 3-bit independent B2
                if li == global_lis[-1]:
                    cd = codecs[li]
                    # 1) 3-bit quant of TRUE contiguous
                    k_c_dev = k_ref.unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
                    v_c_dev = v_ref.unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
                    kp_c = cd.quantize_keys(k_c_dev)
                    vp_c = cd.quantize_values(v_c_dev)
                    idx_k = TTQ.TQ.unpack_2bit(kp_c["idx_p"])
                    y_hat = cd.k_centroids[idx_k]
                    z_sgn = TTQ.TQ.unpack_1bit_signs(kp_c["qjl_p"], dtype=torch.float32)
                    k_deq_c = cd.pi_k.inverse((y_hat + cd.s_qjl.inverse(z_sgn) * (cd.qjl_const * kp_c["r_norm"].float())) * kp_c["k_norm"].float())[0].cpu()
                    v_deq_c = cd.pi_v.inverse(cd.dequantize_values_rotated(vp_c, 0, v_ref.shape[1], torch.float32)).cpu()
                    _rec_cos("Q_only_3bit_on_contiguous", f"K{li}", _cos_stats(k_deq_c, k_ref))
                    _rec_cos("Q_only_3bit_on_contiguous", f"V{li}", _cos_stats(v_deq_c, v_ref))

                    # 2) 3-bit quant of independent paged B2
                    k_p_dev = blk_std[k_key][li][0].unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
                    v_p_dev = blk_std[k_key][li][1].unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
                    kp_p = cd.quantize_keys(k_p_dev)
                    vp_p = cd.quantize_values(v_p_dev)
                    idx_kp = TTQ.TQ.unpack_2bit(kp_p["idx_p"])
                    y_hat_p = cd.k_centroids[idx_kp]
                    z_sgn_p = TTQ.TQ.unpack_1bit_signs(kp_p["qjl_p"], dtype=torch.float32)
                    k_deq_p = cd.pi_k.inverse((y_hat_p + cd.s_qjl.inverse(z_sgn_p) * (cd.qjl_const * kp_p["r_norm"].float())) * kp_p["k_norm"].float())[0].cpu()
                    v_deq_p = cd.pi_v.inverse(cd.dequantize_values_rotated(vp_p, 0, v_ref.shape[1], torch.float32)).cpu()
                    _rec_cos("B2_paged_3bit", f"K{li}", _cos_stats(k_deq_p, k_ref))
                    _rec_cos("B2_paged_3bit", f"V{li}", _cos_stats(v_deq_p, v_ref))

    tensor_diff_table: dict[str, Any] = {}
    for mname, layers_d in cos_accum.items():
        tensor_diff_table[mname] = {}
        for ltag, rows in layers_d.items():
            tensor_diff_table[mname][ltag] = {
                k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0].keys()
            }

    # Explicit Pre-RoPE Extraction & Monotonic cos_sim Sanity Check (Protocol Rule #3)
    # Verify on blk_0 of diag_eps[0] that recal_blks[0] (Pre-RoPE) matches contiguous full_pre on blk_0[:24] bit-closely!
    ep0 = diag_eps[0]
    cseqs0 = [token_seqs[f"s1:{c['bank_idx']}"] for c in ep0["candidates"][:24]]
    _, full_pre0, spans0, _ = run_contiguous_l0_14(model, hdr_ids, cseqs0)
    _, rblks0, _ = recalibrate_headers_joint(model, hdr_ids, cseqs0, H=24)
    a0, _ = spans0[0]
    blk0_h24_k14_cos = _cos_stats(rblks0[0][14][0], full_pre0[14][0][:, a0 : a0 + min(24, len(cseqs0[0])), :])["mean"]
    b1_k14_1_20 = tensor_diff_table["B1_paged_bf16"]["K14"]["tok_1_20"]
    d12_k14_1_12 = tensor_diff_table["D_recal_H12"]["K14"]["tok_1_12"]
    d18_k14_1_20 = tensor_diff_table["D_recal_H18"]["K14"]["tok_1_20"]
    d24_k14_1_24 = tensor_diff_table["D_recal_H24"]["K14"]["tok_1_24"]
    b1_k14_mean = tensor_diff_table["B1_paged_bf16"]["K14"]["mean"]
    d12_k14_mean = tensor_diff_table["D_recal_H12"]["K14"]["mean"]
    d18_k14_mean = tensor_diff_table["D_recal_H18"]["K14"]["mean"]
    d24_k14_mean = tensor_diff_table["D_recal_H24"]["K14"]["mean"]
    pre_rope_sanity = {
        "blk0_h24_recal_vs_contiguous_pre_rope_k14_cos": blk0_h24_k14_cos,
        "pre_rope_convention_verified": bool(blk0_h24_k14_cos > 0.99),
        "b1_k14_tok_1_20": b1_k14_1_20,
        "d12_k14_tok_1_12": d12_k14_1_12,
        "d18_k14_tok_1_20": d18_k14_1_20,
        "d24_k14_tok_1_24": d24_k14_1_24,
        "k14_mean_progression": [b1_k14_mean, d12_k14_mean, d18_k14_mean, d24_k14_mean],
        "monotonic_mean_improvement": bool(b1_k14_mean <= d12_k14_mean <= d18_k14_mean <= d24_k14_mean and d24_k14_mean > b1_k14_mean),
    }
    log("PRE_ROPE_RECAL_SANITY_CHECK:", json.dumps(pre_rope_sanity))
    log("TENSOR_DIFF_SUMMARY:", json.dumps({m: {lt: d for lt, d in ld.items() if lt in ("K14", "V14", "K4", "K9")} for m, ld in tensor_diff_table.items()}, indent=2))

    # -----------------------------------------------------------------------
    # PHASE 2: End-to-End Accuracy Eval Helper across ALL Mechanisms
    # -----------------------------------------------------------------------
    def eval_mechanism(
        eval_model: nn.Module,
        eps: list[dict],
        mech_name: str,
        model_tag: str,
    ) -> dict:
        t0_m = time.time()
        scs: list[dict] = []
        by_a: dict[str, list[dict]] = {}
        zs_first8: list[dict] = []
        ttft_ms_list: list[float] = []
        recal_ms_list: list[float] = []
        dec_ms_list: list[float] = []

        for ep in eps:
            cands = ep["candidates"][:24]
            ckeys = [f"s1:{c['bank_idx']}" for c in cands]
            cseqs = [token_seqs[k] for k in ckeys]
            p_ids = tk.encode(build_selector_prompt(ep, allow_abstain=False), add_special_tokens=False).ids
            g = SGS.SelectorJSONGrammar(
                vidx,
                [c["bid"] for c in cands],
                [c["rel_path"] for c in cands],
                ep["max_selected"],
                max_deps=8,
                allow_empty_bids=False,
            )

            extra_ms = 0.0
            if mech_name == "A_contiguous_bf16":
                cache, _, _, pref_ms = run_contiguous_l0_14(eval_model, hdr_ids, cseqs)
                res = bf16_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8)
                ttft_ms = pref_ms + res["query_prefill_ms"] + res["first_tok_ms"]
            elif mech_name == "B1_paged_bf16":
                t_p = time.perf_counter()
                cache = build_cache_from_pre_rope(eval_model, hdr_kv, [blk_std[k] for k in ckeys], use_3bit=False)
                torch.cuda.synchronize()
                page_ms = (time.perf_counter() - t_p) * 1000.0
                res = bf16_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8)
                ttft_ms = page_ms + res["query_prefill_ms"] + res["first_tok_ms"]
            elif mech_name == "B2_paged_3bit":
                t_p = time.perf_counter()
                cache = build_cache_from_pre_rope(eval_model, hdr_kv, [blk_std[k] for k in ckeys], use_3bit=True)
                torch.cuda.synchronize()
                page_ms = (time.perf_counter() - t_p) * 1000.0
                res = TTQ.triton_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8, use_bf16_dot=False)
                ttft_ms = page_ms + res["query_prefill_s"] * 1000.0 + res["first_tok_upper_ms"]
            elif mech_name == "C1_no_bos_bf16":
                t_p = time.perf_counter()
                cache = build_cache_from_pre_rope(eval_model, hdr_kv, [blk_no_bos[k] for k in ckeys], use_3bit=False)
                torch.cuda.synchronize()
                page_ms = (time.perf_counter() - t_p) * 1000.0
                res = bf16_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8)
                ttft_ms = page_ms + res["query_prefill_ms"] + res["first_tok_ms"]
            elif mech_name == "C1_no_bos_3bit":
                t_p = time.perf_counter()
                cache = build_cache_from_pre_rope(eval_model, hdr_kv, [blk_no_bos[k] for k in ckeys], use_3bit=True)
                torch.cuda.synchronize()
                page_ms = (time.perf_counter() - t_p) * 1000.0
                res = TTQ.triton_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8, use_bf16_dot=False)
                ttft_ms = page_ms + res["query_prefill_s"] * 1000.0 + res["first_tok_upper_ms"]
            elif mech_name == "C2_shared_prefix_bf16":
                t_p = time.perf_counter()
                cache = build_cache_from_pre_rope(eval_model, hdr_kv, [blk_shared_pfx[k] for k in ckeys], use_3bit=False)
                torch.cuda.synchronize()
                page_ms = (time.perf_counter() - t_p) * 1000.0
                res = bf16_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8)
                ttft_ms = page_ms + res["query_prefill_ms"] + res["first_tok_ms"]
            elif mech_name == "C2_shared_prefix_3bit":
                t_p = time.perf_counter()
                cache = build_cache_from_pre_rope(eval_model, hdr_kv, [blk_shared_pfx[k] for k in ckeys], use_3bit=True)
                torch.cuda.synchronize()
                page_ms = (time.perf_counter() - t_p) * 1000.0
                res = TTQ.triton_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8, use_bf16_dot=False)
                ttft_ms = page_ms + res["query_prefill_s"] * 1000.0 + res["first_tok_upper_ms"]
            elif mech_name == "C3a_mask_pos0_bf16":
                t_p = time.perf_counter()
                cache = build_cache_from_pre_rope(eval_model, hdr_kv, [blk_std[k] for k in ckeys], use_3bit=False, mask_pos0_global=True)
                torch.cuda.synchronize()
                page_ms = (time.perf_counter() - t_p) * 1000.0
                res = bf16_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8)
                ttft_ms = page_ms + res["query_prefill_ms"] + res["first_tok_ms"]
            elif mech_name == "C3b_keep_block_bos_bf16":
                t_p = time.perf_counter()
                cache = build_cache_from_pre_rope(eval_model, hdr_kv, [blk_keep_bos[k] for k in ckeys], use_3bit=False)
                torch.cuda.synchronize()
                page_ms = (time.perf_counter() - t_p) * 1000.0
                res = bf16_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8)
                ttft_ms = page_ms + res["query_prefill_ms"] + res["first_tok_ms"]
            elif mech_name == "C3b_keep_block_bos_3bit":
                t_p = time.perf_counter()
                cache = build_cache_from_pre_rope(eval_model, hdr_kv, [blk_keep_bos[k] for k in ckeys], use_3bit=True)
                torch.cuda.synchronize()
                page_ms = (time.perf_counter() - t_p) * 1000.0
                res = TTQ.triton_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8, use_bf16_dot=False)
                ttft_ms = page_ms + res["query_prefill_s"] * 1000.0 + res["first_tok_upper_ms"]
            elif mech_name.startswith("D_recal_H"):
                parts = mech_name.split("_")
                H_val = int(parts[2][1:])  # H12 -> 12
                use_3b = (parts[-1] == "3bit")
                recal_hdr, rblks, rms = recalibrate_headers_joint(eval_model, hdr_ids, cseqs, H=H_val)
                extra_ms = rms
                recal_ms_list.append(rms)
                patched = patch_block_headers_pre_rope([blk_std[k] for k in ckeys], rblks, patch_layers=global_lis)
                t_p = time.perf_counter()
                cache = build_cache_from_pre_rope(eval_model, recal_hdr, patched, use_3bit=use_3b)
                torch.cuda.synchronize()
                page_ms = (time.perf_counter() - t_p) * 1000.0
                if use_3b:
                    res = TTQ.triton_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8, use_bf16_dot=False)
                    ttft_ms = rms + page_ms + res["query_prefill_s"] * 1000.0 + res["first_tok_upper_ms"]
                else:
                    res = bf16_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8)
                    ttft_ms = rms + page_ms + res["query_prefill_ms"] + res["first_tok_ms"]
            elif mech_name in ("O1_oracle_contig_global_no_slide", "O2_oracle_contig_L14_only"):
                _, full_pre, spans, pref_ms = run_contiguous_l0_14(eval_model, hdr_ids, cseqs)
                contig_hdr = {li: (full_pre[li][0][:, : len(hdr_ids), :], full_pre[li][1][:, : len(hdr_ids), :]) for li in global_lis}
                contig_blks = []
                for idx_b, (a, b) in enumerate(spans):
                    d_b = {}
                    for li in global_lis:
                        if mech_name == "O1_oracle_contig_global_no_slide" or li == global_lis[-1]:
                            d_b[li] = (full_pre[li][0][:, a:b, :], full_pre[li][1][:, a:b, :])
                        else:
                            d_b[li] = blk_std[ckeys[idx_b]][li]
                    contig_blks.append(d_b)
                use_hdr = contig_hdr if mech_name == "O1_oracle_contig_global_no_slide" else {
                    li: (contig_hdr[li] if li == global_lis[-1] else hdr_kv[li]) for li in global_lis
                }
                cache = build_cache_from_pre_rope(eval_model, use_hdr, contig_blks, use_3bit=False)
                res = bf16_speculative_grammar_decode(eval_model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8)
                ttft_ms = pref_ms + res["query_prefill_ms"] + res["first_tok_ms"]
            else:
                raise ValueError(f"Unknown mechanism {mech_name}")

            sc = score_json_output(g.emitted_text, ep)
            scs.append(sc)
            by_a.setdefault(ep["archetype"], []).append(sc)
            if ep["archetype"] == "zero_stem_semantic" and len(zs_first8) < 8:
                zs_first8.append(sc)
            ttft_ms_list.append(ttft_ms)
            dec_ms_list.append(float(res["decode_ms"]))
            del cache

        agg = agg_scores(scs)
        out = {
            "model": model_tag,
            "mechanism": mech_name,
            **agg,
            "by_arch": {k: agg_scores(v)["bid_f1"] for k, v in sorted(by_a.items())},
            "zero_stem_first8_f1": agg_scores(zs_first8)["bid_f1"] if zs_first8 else None,
            "zero_stem_first8_exact": f"{sum(x['exact_bids'] for x in zs_first8)}/{len(zs_first8)}" if zs_first8 else None,
            "med_ttft_ms": round(float(np.median(ttft_ms_list)), 1),
            "med_recal_ms": round(float(np.median(recal_ms_list)), 2) if recal_ms_list else 0.0,
            "med_decode_ms": round(float(np.median(dec_ms_list)), 1),
            "sec": round(time.time() - t0_m, 1),
        }
        log("HUNT1_EVAL", f"{model_tag}::{mech_name}", json.dumps(out))
        return out

    # Run ALL mechanisms on BASE untrained E2B first!
    # Note: Untrained base E2B generates verbose 64-tok outputs (~6x slower in 3-bit Triton than concise Strike-2 LoRA),
    # and B1_paged_bf16 vs B2_paged_3bit already proved quantization delta is ~0.003; so we run all C/D/O ablations in
    # exact BF16 + B2_paged_3bit & D_recal_H24_3bit on base E2B, then ALL 3-bit mechanisms on Strike-2 L15..L34 LoRA!
    mechs_base = [
        "A_contiguous_bf16",
        "B1_paged_bf16",
        "B2_paged_3bit",
        "C1_no_bos_bf16",
        "C2_shared_prefix_bf16",
        "C3a_mask_pos0_bf16",
        "C3b_keep_block_bos_bf16",
        "D_recal_H12_bf16",
        "D_recal_H18_bf16",
        "D_recal_H24_bf16",
        "O1_oracle_contig_global_no_slide",
        "O2_oracle_contig_L14_only",
    ]
    results_base: dict[str, Any] = {}
    results_lora: dict[str, Any] = {}

    def _save_partial(k14_drift_val: float | None = None) -> None:
        rep = {
            "hunt": "hunt1_k14_sink_and_recal",
            "gpu": torch.cuda.get_device_name(0),
            "model_id": model_id,
            "bf16_cache_hf_parity_max_logit_diff": round(parity_diff, 5),
            "k14_lora_merge_drift": k14_drift_val,
            "recal_latency_ms": {
                f"H{H}": {
                    "med_ms": round(float(np.median(vals)), 2),
                    "p95_ms": round(float(np.percentile(vals, 95)), 2),
                }
                for H, vals in recal_ms_by_H.items()
            },
            "contiguous_l0_14_prefill_med_ms": round(float(np.median(contig_pref_ms_list)), 2),
            "pre_rope_sanity_check": pre_rope_sanity,
            "tensor_diff_table": tensor_diff_table,
            "base_e2b_unseen64": results_base,
            "strike2_l15_34_unseen64": results_lora,
            "wall_s": round(time.time() - T0, 1),
        }
        (OUT / "hunt1_results.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    for m in mechs_base:
        results_base[m] = eval_mechanism(model, val_sel_64, m, model_tag="base_e2b")
        _save_partial()
        torch.cuda.empty_cache()

    # Now merge Strike-2 L15..L34 LoRA winner (`strike2_r16_0p8x`) — zero L0..L14 drift!
    log(f"Merging Strike-2 L15..L34 winner adapter from {adapter_dir}...")
    merge_info = TTQ.load_and_merge_l15_34_selector_adapter(model, adapter_dir)
    # Verify bit-exact 0.0 L0..L14 drift!
    probe_key = sorted(token_seqs)[0]
    probe_ids = torch.tensor([[bos_id] + token_seqs[probe_key][:128]], dtype=torch.long, device="cuda")
    fp_after = S2.extract_batched_l14_features(model, probe_ids, torch.ones_like(probe_ids), nope_mask, return_kv=True)
    k14_after = fp_after["kv_global_pre"][14][0][0, :, 1:, :].cpu()
    k14_drift = float((k14_after - blk_std[probe_key][14][0][:, :128, :]).abs().max().item())
    log(f"STRIKE2_MERGED | n_tensors={merge_info['n_tensors']} | k14_max_abs_diff={k14_drift}")

    mechs_lora = [
        "A_contiguous_bf16",
        "B1_paged_bf16",
        "B2_paged_3bit",
        "C1_no_bos_3bit",
        "C2_shared_prefix_3bit",
        "C3a_mask_pos0_bf16",
        "C3b_keep_block_bos_3bit",
        "D_recal_H12_3bit",
        "D_recal_H18_3bit",
        "D_recal_H24_3bit",
        "D_recal_H24_bf16",
        "O1_oracle_contig_global_no_slide",
        "O2_oracle_contig_L14_only",
    ]
    for m in mechs_lora:
        results_lora[m] = eval_mechanism(model, val_sel_64, m, model_tag="strike2_l15_34_0p8x")
        _save_partial(k14_drift)
        torch.cuda.empty_cache()

    _save_partial(k14_drift)
    log("HUNT1_COMPLETE:", str(OUT / "hunt1_results.json"), f"wall_s={round(time.time() - T0, 1)}")


if __name__ == "__main__":
    main()
