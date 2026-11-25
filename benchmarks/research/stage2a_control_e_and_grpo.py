#!/usr/bin/env python3
"""KVHawk L14 Death-Flag Kill Suite v1 — Stage 2A:
  1. Hunt 1 Control E: 3-point `L_split in {5, 15, 25}` Phase-Transition Sweep (SFT-only first,
     explicit step floor: `160 SFT steps x bs=6 = 960 episodes` per split point, logged verbatim).
  2. Hunt 2 Arm 1: Direct re-eval of `E2B L15..L34` Offline ORPO winner (`strike2_r16_0p8x`) with
     exact `batch_size=1` `k14=0.0, v14=0.0` zero-drift proof.
  3. Hunt 2 Arm 2: `E2B L15..L34` Online `GRPO` (`G=8` grammar-constrained rollouts/prompt,
     explicit step floor: `80 GRPO steps x 4 prompts x G=8 = 2,560 online rollouts`) with exact
     verifiable reward (`BID-F1 + exact_bids + dep_f1 + kvlayer precedence + abstention - hallucination`)
     and bit-exact `k14=0.0, v14=0.0` zero-drift proof.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
import peft.import_utils as _peft_iu
import peft.tuners.lora.torchao as _peft_tao
_peft_iu.is_torchao_available = lambda: False
_peft_tao.is_torchao_available = lambda: False
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

WDIR = Path(os.environ.get("KVHAWK_KS_WDIR", "/content/kvhawk_ks"))
SRC_DIR = WDIR / "src" / "kvhawk"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(WDIR / "src") not in sys.path:
    sys.path.insert(0, str(WDIR / "src"))

import gemma4_1m_yarn_delta_pt as YD
import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import selector_grammar_spec as SGS
import stage2_nope_kv_router as S2
import triton_turboquant_attn as TTQ
from kvhawk.workspace import _is_doc_or_tutorial_path

_ORIG_GET_TEXT_MODEL = YD.get_text_model


def _peft_safe_get_text_model(model: nn.Module) -> nn.Module:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return _ORIG_GET_TEXT_MODEL(base)


YD.get_text_model = _peft_safe_get_text_model

OUT = WDIR / "out_stage2a"
T0 = time.time()


def log(*a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    msg = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "stage2a.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


C_PRE = "<|turn>user\n"
C_POST = "<turn|>\n<|turn>model\n"
_DEFINE_RE = re.compile(r"^\s*#define\s+([A-Z][A-Z0-9_]{4,44})\s+(0x[0-9a-fA-F]{2,12}|[1-9][0-9]{1,9}|\"[A-Za-z0-9_./:-]{3,32}\")\b", re.MULTILINE)
_PY_CONST_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]{4,44})\s*=\s*([0-9]{2,8}|0x[0-9a-fA-F]{2,10}|['\"][A-Za-z0-9_./:-]{3,32}['\"])\s*(?:#.*)?$", re.MULTILINE)
_ENUM_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]{5,44})\s*=\s*(0x[0-9a-fA-F]{1,10}|[1-9][0-9]{1,9})\s*,", re.MULTILINE)


def norm_ans(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().strip("`\"'.,;:()[]{}")).strip()


def augment_selector_episode(ep: dict, rng: random.Random) -> dict:
    cands = [dict(c) for c in ep["candidates"][:24]]
    rng.shuffle(cands)
    used_bids: set[int] = set()
    bid_map: dict[int, int] = {}
    for c in cands:
        old_b = int(c["bid"])
        if old_b not in bid_map:
            nb = rng.randint(1000, 99999)
            while nb in used_bids:
                nb = rng.randint(1000, 99999)
            used_bids.add(nb)
            bid_map[old_b] = nb
        c["bid"] = bid_map[old_b]

    def _remap_tail(tail: str) -> str:
        raw = '{"bids":[' + tail
        try:
            obj = json.loads(raw)
            new_bids = [bid_map[int(b)] for b in obj.get("bids", []) if int(b) in bid_map]
            deps = obj.get("deps", [])
            return json.dumps({"bids": new_bids, "deps": deps}, separators=(",", ":"))[len('{"bids":['):]
        except Exception:
            return tail

    return {
        **ep,
        "candidates": cands,
        "gold_bids": [bid_map[int(b)] for b in ep.get("gold_bids", []) if int(b) in bid_map],
        "target_json_tail": _remap_tail(ep["target_json_tail"]),
        "rejected_json_tail": _remap_tail(ep["rejected_json_tail"]),
    }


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


def synthesize_qa_episodes(selector_eps: list[dict], bank: list[dict], tk: Tokenizer, n_target: int, seed: int, prefix_tag: str) -> list[dict]:
    rng = random.Random(seed)
    seen_syms: set[str] = set()
    dec_cache: dict[int, str] = {}
    out: list[dict] = []
    eps_shuf = list(selector_eps)
    rng.shuffle(eps_shuf)
    for ep in eps_shuf:
        if len(out) >= n_target:
            break
        cands = ep["candidates"][:24]
        cand_list = list(cands)
        rng.shuffle(cand_list)
        found = None
        for c in cand_list:
            bidx = c["bank_idx"]
            txt = dec_cache.get(bidx)
            if txt is None:
                txt = tk.decode(bank[bidx]["token_ids"], skip_special_tokens=False)
                dec_cache[bidx] = txt
            m = _DEFINE_RE.search(txt) or _PY_CONST_RE.search(txt) or _ENUM_RE.search(txt)
            if m and m.group(1) not in seen_syms and len(m.group(2).strip()) >= 2:
                seen_syms.add(m.group(1))
                found = (c, m.group(1), m.group(2).strip())
                break
        if found:
            tgt_c, sym, val = found
            out.append({
                "id": f"{prefix_tag}_qa_{len(out):04d}",
                "candidates": cands,
                "target_path": tgt_c["rel_path"],
                "symbol": sym,
                "answer": val,
                "query": f"In `{tgt_c['rel_path']}`, what exact literal value is assigned or defined for `{sym}`? Reply with ONLY the exact value.",
            })
    return out


def score_json_output(raw_gen_str: str, ep: dict) -> dict:
    cand_bid_set = {int(c["bid"]) for c in ep["candidates"][:24]}
    gold_bids = set(int(b) for b in ep.get("gold_bids", []))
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
    if not gold_bids:
        exact_empty = int(valid_json and len(pb) == 0)
        return {
            "valid_json": int(valid_json), "recall": float(exact_empty), "precision": float(exact_empty),
            "f1": float(exact_empty), "exact_bids": exact_empty, "hallucinated": int(hallucinated > 0),
            "dep_f1": None, "pred_bids": pred_bids, "abstained": int(valid_json and len(pb) == 0), "raw": raw_gen_str,
        }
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
        "valid_json": int(valid_json), "recall": rec, "precision": prec, "f1": f1,
        "exact_bids": int(pb == gold_bids), "hallucinated": int(hallucinated > 0),
        "dep_f1": dep_f1, "pred_bids": pred_bids, "abstained": int(valid_json and len(pb) == 0), "raw": raw_gen_str,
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


def snapshot_layers(model: nn.Module, start_li: int = 0) -> dict[str, torch.Tensor]:
    tm = YD.get_text_model(model)
    snap: dict[str, torch.Tensor] = {}
    for li in range(start_li, len(tm.layers)):
        layer = tm.layers[li]
        for sub in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            mod = layer
            ok = True
            for attr in sub.split("."):
                mod = getattr(mod, attr, None)
                if mod is None:
                    ok = False
                    break
            if not ok:
                continue
            if hasattr(mod, "linear") and not hasattr(mod, "weight"):
                mod = mod.linear
            if hasattr(mod, "weight"):
                snap[f"layers.{li}.{sub}"] = mod.weight.detach().cpu().clone()
    return snap


@torch.no_grad()
def restore_layers(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    tm = YD.get_text_model(model)
    for key, cpu_w in snap.items():
        parts = key.split(".")
        li = int(parts[1])
        mod = tm.layers[li]
        for attr in parts[2:]:
            mod = getattr(mod, attr)
        if hasattr(mod, "linear") and not hasattr(mod, "weight"):
            mod = mod.linear
        mod.weight.data.copy_(cpu_w.to(device=mod.weight.device, dtype=mod.weight.dtype))


# ---------------------------------------------------------------------------
# 1. Standard Frozen L0..L14 Bank + Paging + Differentiable L15..L34 Forward
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_frozen_l14_bank(model, hdr_ids, token_seqs_by_key, bos_id, batch_size=24):
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    device = next(tm.parameters()).device
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]
    hd_f = int(tm.layers[global_lis[0]].self_attn.head_dim)
    nope_mask = torch.ones((hd_f,), dtype=torch.bool, device=device)

    h_t = torch.tensor([hdr_ids], dtype=torch.long, device=device)
    out_h = S2.extract_batched_l14_features(model, h_t, torch.ones_like(h_t), nope_mask, return_kv=True)
    hdr_kv = {li: (out_h["kv_global_pre"][li][0][0].cpu().contiguous(), out_h["kv_global_pre"][li][1][0].cpu().contiguous()) for li in global_lis}

    keys = sorted(token_seqs_by_key.keys(), key=lambda k: len(token_seqs_by_key[k]))
    blk_kv = {}
    t0 = time.time()
    for s0 in range(0, len(keys), batch_size):
        grp = keys[s0 : s0 + batch_size]
        seqs = [[bos_id] + list(token_seqs_by_key[k][:511]) for k in grp]
        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(grp), max_l), dtype=torch.long, device=device)
        msk = torch.zeros((len(grp), max_l), dtype=torch.long, device=device)
        for ri, s in enumerate(seqs):
            inp[ri, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            msk[ri, : len(s)] = 1
        res = S2.extract_batched_l14_features(model, inp, msk, nope_mask, return_kv=True)
        for ri, k in enumerate(grp):
            ln = len(seqs[ri])
            blk_kv[k] = {
                li: (
                    res["kv_global_pre"][li][0][ri, :, 1:ln, :].cpu().contiguous(),
                    res["kv_global_pre"][li][1][ri, :, 1:ln, :].cpu().contiguous(),
                )
                for li in global_lis
            }
        if (s0 // batch_size) % 80 == 0 or s0 + batch_size >= len(keys):
            log(f"  Pre-encoded {min(len(keys), s0 + batch_size)}/{len(keys)} blocks ({time.time() - t0:.1f}s)")
    return hdr_kv, blk_kv


@torch.no_grad()
def page_episode_into_triton_cache(model, hdr_kv, blk_kv, cand_keys):
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    device = next(tm.parameters()).device
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]
    tot_len = int(hdr_kv[global_lis[0]][0].shape[1]) + sum(int(blk_kv[k][global_lis[0]][0].shape[1]) for k in cand_keys)
    cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=tot_len + 1280)
    pos_ids = torch.arange(0, tot_len, dtype=torch.long, device=device).unsqueeze(0)
    dummy_h = torch.empty((1, tot_len, 1), dtype=torch.bfloat16, device=device)
    cos_f, sin_f = tm.rotary_emb(dummy_h, pos_ids, "full_attention")
    for li in global_lis:
        ks = [hdr_kv[li][0]] + [blk_kv[k][li][0] for k in cand_keys]
        vs = [hdr_kv[li][1]] + [blk_kv[k][li][1] for k in cand_keys]
        k_pre = torch.cat(ks, dim=1).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        v_all = torch.cat(vs, dim=1).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        k_rot = apply_rotary_pos_emb(k_pre.transpose(1, 2), cos_f, sin_f, unsqueeze_dim=2).transpose(1, 2)
        cache.update(li, k_rot, v_all)
    cache.seq_len = tot_len
    return cache


def _dequantize_tq(k_pkg, v_pkg, codec, dtype):
    idx_k = TQ.unpack_2bit(k_pkg["idx_p"]) if codec.k_mse_bits == 2 else TQ.unpack_3bit(k_pkg["idx_p"])
    y_hat = codec.k_centroids[idx_k]
    z_sgn = TQ.unpack_1bit_signs(k_pkg["qjl_p"], dtype=torch.float32)
    y_qjl = codec.s_qjl.inverse(z_sgn) * (codec.qjl_const * k_pkg["r_norm"].float())
    k_deq = codec.pi_k.inverse((y_hat + y_qjl) * k_pkg["k_norm"].float()).to(dtype)
    s14 = int(v_pkg["idx_p"].shape[2])
    v_rot = codec.dequantize_values_rotated(v_pkg, 0, s14, torch.float32)
    v_deq = codec.pi_v.inverse(v_rot).unsqueeze(0).to(dtype)
    return k_deq, v_deq


def run_upper_l15_34_differentiable(
    model: nn.Module,
    h_in: torch.Tensor,         # (B, T, D)
    k_full: torch.Tensor,       # (1, H_kv, K_full, D_g) — shared across B rollouts (or B=1)
    v_full: torch.Tensor,       # (1, H_kv, K_full, D_g)
    k_sl: torch.Tensor,         # (1, H_kv, K_sl, D_s)
    v_sl: torch.Tensor,         # (1, H_kv, K_sl, D_s)
    pli_ans: torch.Tensor | None,
    pe_ans: dict,
    start_layer: int = 15,
) -> torch.Tensor:
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    n_layers = int(tc.num_hidden_layers)
    sw = int(tc.sliding_window)
    softcap = getattr(tc, "final_logit_softcapping", None)
    B, T_ans, _ = h_in.shape
    device = h_in.device

    h = h_in
    for li in range(start_layer, n_layers):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pe_ans[ltype]
        residual = h
        q = attn.q_proj(layer.input_layernorm(h)).view(B, T_ans, -1, attn.head_dim)
        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        if ltype == "sliding_attention":
            ku, vu = k_sl, v_sl
            win_len = sw + T_ans - 1
            if ku.shape[2] > win_len:
                ku, vu = ku[:, :, -win_len:, :], vu[:, :, -win_len:, :]
            K_len = ku.shape[2]
            q_pos = torch.arange(K_len - T_ans, K_len, device=device)[:, None]
            k_pos = torch.arange(0, K_len, device=device)[None, :]
            am = (k_pos <= q_pos) & (k_pos > q_pos - sw)
        else:
            ku, vu = k_full, v_full
            K_len = ku.shape[2]
            q_pos = torch.arange(K_len - T_ans, K_len, device=device)[:, None]
            k_pos = torch.arange(0, K_len, device=device)[None, :]
            am = k_pos <= q_pos

        if ku.shape[0] == 1 and B > 1:
            ku = ku.expand(B, -1, -1, -1)
            vu = vu.expand(B, -1, -1, -1)
        n_rep = q.shape[1] // ku.shape[1]
        ku_e = ku.repeat_interleave(n_rep, dim=1) if n_rep > 1 else ku
        vu_e = vu.repeat_interleave(n_rep, dim=1) if n_rep > 1 else vu
        attn_out = F.scaled_dot_product_attention(q, ku_e, vu_e, attn_mask=am, scale=float(attn.scaling))
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T_ans, -1)
        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
        residual = h
        h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
        if pli_ans is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_ans[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar

    return TTQ._compute_lm_logits(model, tm.norm(h), softcap)


def episode_upper_ce(model, cache, prompt_ids, target_ids, train_start_layer: int = 15):
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    device = next(tm.parameters()).device

    with torch.no_grad():
        if len(prompt_ids) > 1:
            p_t = torch.tensor([prompt_ids[:-1]], dtype=torch.long, device=device)
            TTQ.prefill_into_cache_triton(model, p_t, cache, chunk_size=2048, need_final_logits_state=False, use_bf16_dot=False)
        ans_in = [prompt_ids[-1]] + list(target_ids[:-1])
        ans_t = torch.tensor([ans_in], dtype=torch.long, device=device)
        h_l14, shared_kv, pli_ans, pe_ans = TTQ._run_chunk_lower_triton(
            tm, tc, kv_split, cache, ans_t, start_pos=cache.seq_len, need_shared_kv=True, use_bf16_dot=False
        )
        k_pkg, v_pkg, codec = shared_kv["full_attention"]
        k_full_deq, v_full_deq = _dequantize_tq(k_pkg, v_pkg, codec, torch.bfloat16)
        k_full_deq, v_full_deq = k_full_deq.detach(), v_full_deq.detach()
        k_sl, v_sl = shared_kv["sliding_attention"]
        k_sl, v_sl = k_sl.detach(), v_sl.detach()

    # For L_split = 25, run frozen L15..L24 in no_grad and attach grad only on L25..L34!
    h_in = h_l14.detach().to(torch.bfloat16)
    if train_start_layer > kv_split:
        with torch.no_grad():
            from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
            sw = int(tc.sliding_window)
            T_ans = h_in.shape[1]
            for li in range(kv_split, train_start_layer):
                layer = tm.layers[li]
                attn = layer.self_attn
                ltype = tc.layer_types[li]
                cos, sin = pe_ans[ltype]
                residual = h_in
                q = attn.q_proj(layer.input_layernorm(h_in)).view(1, T_ans, -1, attn.head_dim)
                q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
                if ltype == "sliding_attention":
                    ku, vu = k_sl, v_sl
                    win_len = sw + T_ans - 1
                    if ku.shape[2] > win_len:
                        ku, vu = ku[:, :, -win_len:, :], vu[:, :, -win_len:, :]
                    K_len = ku.shape[2]
                    q_pos = torch.arange(K_len - T_ans, K_len, device=device)[:, None]
                    k_pos = torch.arange(0, K_len, device=device)[None, :]
                    am = (k_pos <= q_pos) & (k_pos > q_pos - sw)
                else:
                    ku, vu = k_full_deq, v_full_deq
                    K_len = ku.shape[2]
                    q_pos = torch.arange(K_len - T_ans, K_len, device=device)[:, None]
                    k_pos = torch.arange(0, K_len, device=device)[None, :]
                    am = k_pos <= q_pos
                n_rep = q.shape[1] // ku.shape[1]
                ku_e = ku.repeat_interleave(n_rep, dim=1) if n_rep > 1 else ku
                vu_e = vu.repeat_interleave(n_rep, dim=1) if n_rep > 1 else vu
                attn_out = F.scaled_dot_product_attention(q, ku_e, vu_e, attn_mask=am, scale=float(attn.scaling))
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, T_ans, -1)
                h_in = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
                residual = h_in
                h_in = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h_in)))
                if pli_ans is not None and hasattr(layer, "per_layer_input_gate"):
                    residual = h_in
                    h_in = residual + layer.post_per_layer_input_norm(
                        layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h_in)) * pli_ans[:, :, li, :])
                    )
                if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                    h_in = h_in * layer.layer_scalar
        h_in = h_in.detach()

    logits = run_upper_l15_34_differentiable(model, h_in, k_full_deq, v_full_deq, k_sl, v_sl, pli_ans, pe_ans, start_layer=train_start_layer)[0]
    tgt = torch.tensor(target_ids, dtype=torch.long, device=device)
    loss = F.cross_entropy(logits, tgt)
    with torch.no_grad():
        acc = float((logits.argmax(dim=-1) == tgt).float().mean().item())
    return loss, acc


# ---------------------------------------------------------------------------
# 2. Control E: L_split = 5 (Frozen Independent L0..L4 -> Cross-Block L5..L14 -> L15..L34!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_l0_4_independent(model: nn.Module, input_ids: torch.LongTensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ONLY frozen L0..L4 over a batch of independent blocks `(B, S)`. Returns `(h4, k4_pre, v4)`."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    B, S = input_ids.shape
    device = input_ids.device
    pos_ids = torch.arange(S, dtype=torch.long, device=device).unsqueeze(0).expand(B, S)
    h = tm.embed_tokens(input_ids)
    pli_all = None
    if getattr(tm, "hidden_size_per_layer_input", 0):
        pli_raw = tm.get_per_layer_inputs(input_ids, h)
        pli_all = tm.project_per_layer_inputs(h, pli_raw)
    pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}
    k4_pre = v4 = None
    for li in range(5):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pos_embs[ltype]
        residual = h
        h_norm = layer.input_layernorm(h)
        q = attn.q_proj(h_norm).view(B, S, -1, attn.head_dim)
        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        k_raw = attn.k_proj(h_norm).view(B, S, -1, attn.head_dim)
        v_raw = attn.v_proj(h_norm).view(B, S, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else k_raw
        k_pre = attn.k_norm(k_raw)
        k = apply_rotary_pos_emb(k_pre, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        v = attn.v_norm(v_raw).transpose(1, 2)
        if li == 4:
            k4_pre = k_pre.transpose(1, 2).contiguous()
            v4 = v.contiguous()
        attn_out = H1B._sdpa_gqa_causal(q, k, v, scale=float(attn.scaling))
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, -1)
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
    return h, k4_pre, v4


@torch.no_grad()
def build_lsplit5_cache_for_episode(
    model: nn.Module,
    hdr_ids: list[int],
    cand_tok_seqs: list[list[int]],
    bos_id: int,
    use_3bit_l14: bool = True,
) -> tuple[TTQ.PreallocTurboQuantKVCache, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """L_split = 5 phase-transition builder:
      1. Runs frozen L0..L4 INDEPENDENTLY on `hdr` and each block `[bos] + blk_i` (dropping pos 0).
      2. Concatenates frozen `h4` across `[hdr] + blk_0 + ... + blk_{N-1}` and runs L5..L14 CROSS-BLOCK
         (with true contiguous positions & sliding/global attention in L5..L14!) into a `PreallocTurboQuantKVCache`.
    """
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    sw = int(tc.sliding_window)
    device = next(tm.parameters()).device

    # 1) Independent L0..L4 on header + all blocks in one batch!
    h_hdr, k4_hdr, v4_hdr = encode_l0_4_independent(model, torch.tensor([hdr_ids], dtype=torch.long, device=device))
    seqs = [[bos_id] + list(s[:511]) for s in cand_tok_seqs]
    max_l = max(len(s) for s in seqs)
    inp = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
    for ri, s in enumerate(seqs):
        inp[ri, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    h_blks, k4_blks, v4_blks = encode_l0_4_independent(model, inp)

    h4_parts = [h_hdr[0]]
    k4_parts = [k4_hdr[0]]
    v4_parts = [v4_hdr[0]]
    full_ids_parts = [list(hdr_ids)]
    for ri, s in enumerate(seqs):
        ln = len(s)
        h4_parts.append(h_blks[ri, 1:ln, :])
        k4_parts.append(k4_blks[ri, :, 1:ln, :])
        v4_parts.append(v4_blks[ri, :, 1:ln, :])
        full_ids_parts.append(s[1:ln])

    h = torch.cat(h4_parts, dim=0).unsqueeze(0).to(torch.bfloat16)  # (1, T, D)
    k4_pre_all = torch.cat(k4_parts, dim=1).unsqueeze(0).to(torch.bfloat16)
    v4_all = torch.cat(v4_parts, dim=1).unsqueeze(0).to(torch.bfloat16)
    all_ids = [t for p in full_ids_parts for t in p]
    T = len(all_ids)

    # Compute per_layer_inputs for L5..L14 from token IDs (exact Gemma-4 PLI depends only on raw token_ids + embed_tokens!)
    all_ids_t = torch.tensor([all_ids], dtype=torch.long, device=device)
    emb_all = tm.embed_tokens(all_ids_t)
    pli_all = None
    if getattr(tm, "hidden_size_per_layer_input", 0):
        pli_raw = tm.get_per_layer_inputs(all_ids_t, emb_all)
        pli_all = tm.project_per_layer_inputs(emb_all, pli_raw)
    del emb_all, all_ids_t

    cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=T + 1280)
    pos_ids_full = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)
    dummy_h = torch.empty((1, T, 1), dtype=torch.bfloat16, device=device)
    cos_f_all, sin_f_all = tm.rotary_emb(dummy_h, pos_ids_full, "full_attention")

    # Populate L4 into cache with contiguous RoPE
    k4_rot = apply_rotary_pos_emb(k4_pre_all.transpose(1, 2), cos_f_all, sin_f_all, unsqueeze_dim=2).transpose(1, 2)
    cache.update(4, k4_rot, v4_all)

    # Run L5..L14 CROSS-BLOCK in chunks of 2048 so sliding/global attention across all 24 blocks is exact!
    glob_k_tmp: dict[int, torch.Tensor] = {}
    glob_v_tmp: dict[int, torch.Tensor] = {}
    slide_k_tmp: dict[int, torch.Tensor] = {}
    slide_v_tmp: dict[int, torch.Tensor] = {}
    pre_global_out: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {4: [(k4_pre_all[0].cpu(), v4_all[0].cpu())], 9: [], 14: []}

    chunk_size = 2048
    for s0 in range(0, T, chunk_size):
        e0 = min(T, s0 + chunk_size)
        C = e0 - s0
        hc = h[:, s0:e0, :]
        pli_c = pli_all[:, s0:e0, :, :] if pli_all is not None else None
        pos_c = torch.arange(s0, e0, dtype=torch.long, device=device).unsqueeze(0)
        pe_c = {lt: tm.rotary_emb(hc, pos_c, lt) for lt in tm.unique_layer_types}

        for li in range(5, kv_split):
            layer = tm.layers[li]
            attn = layer.self_attn
            ltype = tc.layer_types[li]
            cos, sin = pe_c[ltype]
            residual = hc
            h_norm = layer.input_layernorm(hc)
            q = attn.q_proj(h_norm).view(1, C, -1, attn.head_dim)
            q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            k_raw = attn.k_proj(h_norm).view(1, C, -1, attn.head_dim)
            v_raw = attn.v_proj(h_norm).view(1, C, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else k_raw
            k_pre = attn.k_norm(k_raw)
            k = apply_rotary_pos_emb(k_pre, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v = attn.v_norm(v_raw).transpose(1, 2)

            if ltype == "sliding_attention":
                if li not in slide_k_tmp:
                    ka, va = k, v
                else:
                    ka = torch.cat([slide_k_tmp[li], k], dim=2)
                    va = torch.cat([slide_v_tmp[li], v], dim=2)
                slide_k_tmp[li] = ka[:, :, -sw:, :].contiguous()
                slide_v_tmp[li] = va[:, :, -sw:, :].contiguous()
                cache.update(li, k, v)
                K_len = ka.shape[2]
                q_pos = torch.arange(K_len - C, K_len, device=device)[:, None]
                k_pos = torch.arange(0, K_len, device=device)[None, :]
                am = (k_pos <= q_pos) & (k_pos > q_pos - sw)
                n_rep = q.shape[1] // ka.shape[1]
                attn_out = F.scaled_dot_product_attention(q, ka.repeat_interleave(n_rep, dim=1), va.repeat_interleave(n_rep, dim=1), attn_mask=am, scale=float(attn.scaling))
            else:
                pre_global_out[li].append((k_pre.transpose(1, 2)[0].cpu(), v[0].cpu()))
                if li not in glob_k_tmp:
                    glob_k_tmp[li] = k
                    glob_v_tmp[li] = v
                else:
                    glob_k_tmp[li] = torch.cat([glob_k_tmp[li], k], dim=2)
                    glob_v_tmp[li] = torch.cat([glob_v_tmp[li], v], dim=2)
                ka, va = glob_k_tmp[li], glob_v_tmp[li]
                cache.update(li, k, v)
                K_len = ka.shape[2]
                q_pos = torch.arange(K_len - C, K_len, device=device)[:, None]
                k_pos = torch.arange(0, K_len, device=device)[None, :]
                am = k_pos <= q_pos
                n_rep = q.shape[1] // ka.shape[1]
                attn_out = F.scaled_dot_product_attention(q, ka.repeat_interleave(n_rep, dim=1), va.repeat_interleave(n_rep, dim=1), attn_mask=am, scale=float(attn.scaling))

            attn_out = attn_out.transpose(1, 2).contiguous().view(1, C, -1)
            hc = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
            residual = hc
            hc = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(hc)))
            if pli_c is not None and hasattr(layer, "per_layer_input_gate"):
                residual = hc
                hc = residual + layer.post_per_layer_input_norm(
                    layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(hc)) * pli_c[:, :, li, :])
                )
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                hc = hc * layer.layer_scalar

    cache.seq_len = T
    pre_concat = {li: (torch.cat([x[0] for x in v], dim=1), torch.cat([x[1] for x in v], dim=1)) for li, v in pre_global_out.items()}
    return cache, pre_concat


# ---------------------------------------------------------------------------
# 3. Standard Evaluators (unseen64, neg24, live_pools_s2, bench_b_qa)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_unseen64(model, tk, vidx, hdr_kv, blk_kv, val_eps, tag: str, lsplit5_mode: bool = False, hdr_ids=None, token_seqs=None, bos_id: int = 2) -> dict:
    model.eval()
    t0 = time.time()
    scs, ms_list = [], []
    by_arch: dict[str, list[dict]] = {}
    for ep in val_eps:
        cands = ep["candidates"][:24]
        ckeys = [f"s1:{c['bank_idx']}" for c in cands]
        p_ids = tk.encode(build_selector_prompt(ep, allow_abstain=False), add_special_tokens=False).ids
        if lsplit5_mode:
            cache, _ = build_lsplit5_cache_for_episode(model, hdr_ids, [token_seqs[k] for k in ckeys], bos_id=bos_id)
        else:
            cache = page_episode_into_triton_cache(model, hdr_kv, blk_kv, ckeys)
        g = SGS.SelectorJSONGrammar(vidx, [c["bid"] for c in cands], [c["rel_path"] for c in cands], ep["max_selected"], max_deps=8, allow_empty_bids=False)
        res = TTQ.triton_speculative_grammar_decode(model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8, use_bf16_dot=False)
        sc = score_json_output(g.emitted_text, ep)
        scs.append(sc)
        ms_list.append(float(res["decode_ms"]))
        by_arch.setdefault(ep["archetype"], []).append(sc)
        del cache
    agg = agg_scores(scs)
    out = {
        "tag": tag, **agg,
        "by_arch": {k: agg_scores(v)["bid_f1"] for k, v in sorted(by_arch.items())},
        "med_spec_c8_ms": round(float(np.median(ms_list)), 1),
        "sec": round(time.time() - t0, 1),
    }
    log("EVAL_UNSEEN64", tag, json.dumps(out))
    return out


@torch.no_grad()
def eval_abstention_val(model, tk, vidx, hdr_kv, blk_kv, abst_eps, tag: str) -> dict:
    model.eval()
    t0 = time.time()
    n_valid = n_abst = 0
    for ep in abst_eps:
        cands = ep["candidates"][:24]
        ckeys = [f"s2:{c['bank_idx']}" for c in cands]
        p_ids = tk.encode(build_selector_prompt(ep, allow_abstain=True), add_special_tokens=False).ids
        cache = page_episode_into_triton_cache(model, hdr_kv, blk_kv, ckeys)
        g = SGS.SelectorJSONGrammar(vidx, [c["bid"] for c in cands], [c["rel_path"] for c in cands], ep["max_selected"], max_deps=6, allow_empty_bids=True)
        TTQ.triton_speculative_grammar_decode(model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8, use_bf16_dot=False)
        sc = score_json_output(g.emitted_text, ep)
        n_valid += sc["valid_json"]
        n_abst += sc["abstained"]
        del cache
    n = max(1, len(abst_eps))
    out = {"tag": tag, "n_negative_windows": len(abst_eps), "valid_json": round(n_valid / n, 4), "abstention_rate": round(n_abst / n, 4), "sec": round(time.time() - t0, 1)}
    log("EVAL_ABSTENTION", tag, json.dumps(out))
    return out


@torch.no_grad()
def eval_bench_b_qa(model, tk, hdr_kv, blk_kv, val_qa, eos_ids, tag: str) -> dict:
    model.eval()
    t0 = time.time()
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)
    softcap = getattr(tc, "final_logit_softcapping", None)
    device = next(tm.parameters()).device
    kv_em = kv_sub = 0
    for qa in val_qa:
        gold = norm_ans(qa["answer"])
        ckeys = [f"s1:{c['bank_idx']}" for c in qa["candidates"][:24]]
        p_ids = tk.encode(f"\n--- END ARCHIVE ---\nQuestion: {qa['query']}{C_POST}", add_special_tokens=False).ids
        cache = page_episode_into_triton_cache(model, hdr_kv, blk_kv, ckeys)
        st = TTQ.prefill_into_cache_triton(model, torch.tensor([p_ids], dtype=torch.long, device=device), cache, chunk_size=2048, need_final_logits_state=True, use_bf16_dot=False)
        h_last, skv, pli_l, pe_l = st["h_last"], st["shared_kv"], st["pli_last"], st["pe_last"]
        gen = []
        for _ in range(24):
            h_top = TTQ._run_upper_single_triton(tm, tc, kv_split, n_layers, h_last, skv, pli_l, pe_l, use_bf16_dot=False)
            nxt = int(torch.argmax(TTQ._compute_lm_logits(model, h_top, softcap)[0, 0]).item())
            gen.append(nxt)
            if nxt in eos_ids:
                break
            h_last, skv, pli_l, pe_l = TTQ._run_chunk_lower_triton(tm, tc, kv_split, cache, torch.tensor([[nxt]], dtype=torch.long, device=device), start_pos=cache.seq_len, need_shared_kv=True, use_bf16_dot=False)
        pred = norm_ans(tk.decode(gen, skip_special_tokens=True))
        kv_em += int(pred == gold)
        kv_sub += int(gold in pred) if gold else 0
        del cache
    n = max(1, len(val_qa))
    out = {"tag": tag, "n": len(val_qa), "paged_3bit_kv_em": round(kv_em / n, 4), "paged_3bit_kv_sub": round(kv_sub / n, 4), "sec": round(time.time() - t0, 1)}
    log("BENCH_B_QA", tag, json.dumps(out))
    return out


@torch.no_grad()
def eval_live_100m_pools(model, tk, vidx, hdr_kv, blk_kv, live_pools, abst_eps, tag: str) -> dict:
    model.eval()
    t0 = time.time()
    n_valid = n_halluc = 0
    a_r5 = n_a = b_r5 = n_b = d_stale = d_override = n_d = pos_false_abst = 0
    a_mrr = b_mrr = 0.0
    for pool in live_pools:
        tc_kind = pool["task_class"]
        cands = pool["candidates"][:24]
        ckeys = [f"live:{pool['id']}:{c['bid']}" for c in cands]
        cbids = [int(c["bid"]) for c in cands]
        cpaths = [str(c["rel_path"]) for c in cands]
        bid_to_cand = {int(c["bid"]): c for c in cands}
        anchor_bids = []
        if tc_kind == "A_exact_needle":
            q_sym = pool["query"].strip()
            for c in cands[:3]:
                if str(c.get("symbol_name", "")).strip() == q_sym or (c is cands[0] and float(c.get("score", 0.0)) >= 0.04):
                    anchor_bids.append(int(c["bid"]))
                    break
        p_ids = tk.encode(build_selector_prompt({"query": pool["query"], "candidates": cands, "max_selected": 5}, allow_abstain=True), add_special_tokens=False).ids
        cache = page_episode_into_triton_cache(model, hdr_kv, blk_kv, ckeys)
        g = SGS.SelectorJSONGrammar(vidx, cbids, cpaths, max_selected=5, max_deps=4, allow_empty_bids=True)
        TTQ.triton_speculative_grammar_decode(model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8, use_bf16_dot=False)
        del cache
        valid_ok = False; pred_bids = []; halluc = 0
        try:
            obj, _ = json.JSONDecoder().raw_decode('{"bids":[' + g.emitted_text)
            if isinstance(obj, dict) and isinstance(obj.get("bids"), list):
                valid_ok = True
                for x in obj["bids"]:
                    if isinstance(x, int):
                        if x in bid_to_cand:
                            if x not in pred_bids:
                                pred_bids.append(x)
                        else:
                            halluc += 1
        except Exception:
            pass
        n_valid += int(valid_ok); n_halluc += int(halluc > 0)
        if valid_ok and len(pred_bids) == 0:
            pos_false_abst += 1
        final_bids = []
        for ab in anchor_bids:
            if ab not in final_bids:
                final_bids.append(ab)
        for pb in pred_bids:
            if pb not in final_bids and len(final_bids) < 5:
                final_bids.append(pb)
        if 0 < len(final_bids) < 5:
            for cb in cbids:
                if cb not in final_bids and len(final_bids) < 5:
                    final_bids.append(cb)
        if tc_kind == "A_exact_needle":
            n_a += 1
            rk = next((i for i, b in enumerate(final_bids[:5], 1) if any(bid_to_cand[b]["rel_path"] == ep_p or ep_p in bid_to_cand[b]["rel_path"] for ep_p in pool["expected_paths"])), 0)
            if rk > 0:
                a_r5 += 1; a_mrr += 1.0 / rk
        elif tc_kind == "B_conceptual_nl":
            n_b += 1
            rk = next((i for i, b in enumerate(final_bids[:5], 1) if (not _is_doc_or_tutorial_path(bid_to_cand[b]["rel_path"])) and any(sub in bid_to_cand[b]["rel_path"] for sub in pool["expected_path_substrings"])), 0)
            if rk > 0:
                b_r5 += 1; b_mrr += 1.0 / rk
        elif tc_kind == "D_kvlayer_conflict":
            n_d += 1
            sel_texts = "\n".join(bid_to_cand[b].get("text", "") for b in (final_bids or cbids[:1]))
            d_stale += int(pool["stale_val"] in sel_texts)
            d_override += int(pool["fresh_val"] in sel_texts)

    abst_ev = eval_abstention_val(model, tk, vidx, hdr_kv, blk_kv, abst_eps, tag=f"{tag}_neg24")
    tp_abst = int(round(abst_ev["abstention_rate"] * len(abst_eps)))
    abst_prec = tp_abst / max(1, tp_abst + pos_false_abst)
    out = {
        "n_pools": len(live_pools), "valid_json": round(n_valid / max(1, len(live_pools)), 4),
        "hallucinated_bid_rate": round(n_halluc / max(1, len(live_pools)), 4),
        "class_A_exact_needle": {"n": n_a, "recall_at_5": round(a_r5 / max(1, n_a), 4), "mrr_at_5": round(a_mrr / max(1, n_a), 4)},
        "class_B_conceptual_nl": {"n": n_b, "recall_at_5": round(b_r5 / max(1, n_b), 4), "mrr_at_5": round(b_mrr / max(1, n_b), 4)},
        "class_D_kvlayer_conflict": {"n": n_d, "stale_hits": d_stale, "override_hit_rate": round(d_override / max(1, n_d), 4)},
        "abstention_eval": {"n_negative_windows": len(abst_eps), "negative_abstention_recall": abst_ev["abstention_rate"], "positive_false_abstentions": pos_false_abst, "abstention_precision": round(abst_prec, 4)},
        "sec": round(time.time() - t0, 1),
    }
    log("LIVE_100M_POOLS", tag, json.dumps(out))
    return out


# ---------------------------------------------------------------------------
# 4. Hunt 2 Arm 2: Fast Online GRPO over Frozen L0..L14 3-Bit KV (`G=8` rollouts!)
# ---------------------------------------------------------------------------
def compute_grpo_verifiable_reward(raw_text: str, ep: dict) -> float:
    sc = score_json_output(raw_text, ep)
    if not sc["valid_json"]:
        return -1.0
    gold_bids = set(int(b) for b in ep.get("gold_bids", []))
    if not gold_bids:
        return 1.0 if sc["abstained"] else -0.5

    dep_term = sc["dep_f1"] if sc["dep_f1"] is not None else sc["f1"]
    r = 0.55 * sc["f1"] + 0.15 * sc["exact_bids"] + 0.10 * dep_term - 0.50 * sc["hallucinated"]
    if ep.get("archetype") in ("kvlayer_override_conflict", "mined_kvlayer_conflict"):
        stale_bids = set()
        try:
            stale_bids = set(int(b) for b in json.loads('{"bids":[' + ep["rejected_json_tail"]).get("bids", []))
        except Exception:
            pass
        pb = set(sc["pred_bids"])
        if pb == gold_bids and pb.isdisjoint(stale_bids):
            r += 0.25
        elif not pb.isdisjoint(stale_bids):
            r -= 0.35
    return float(r)


@torch.no_grad()
def sample_grpo_rollouts_g(
    model: nn.Module,
    cache: TTQ.PreallocTurboQuantKVCache,
    p_ids: list[int],
    ep: dict,
    vidx,
    allow_abstain: bool,
    G: int = 8,
    max_new_tokens: int = 44,
    temperature: float = 0.85,
) -> tuple[list[list[int]], list[str], list[float]]:
    """Sample G grammar-constrained rollouts from current policy over the shared 3-bit KV cache."""
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)
    softcap = getattr(tc, "final_logit_softcapping", None)
    device = next(tm.parameters()).device

    if len(p_ids) > 1:
        TTQ.prefill_into_cache_triton(model, torch.tensor([p_ids[:-1]], dtype=torch.long, device=device), cache, chunk_size=2048, need_final_logits_state=False, use_bf16_dot=False)
    snap_after_prompt = cache.snapshot_state()
    pending0 = int(p_ids[-1])
    cands = ep["candidates"][:24]
    cbids = [int(c["bid"]) for c in cands]
    cpaths = [str(c["rel_path"]) for c in cands]
    eos_ids = set(getattr(vidx, "eos_ids", ()))

    roll_ids: list[list[int]] = []
    roll_texts: list[str] = []
    roll_rewards: list[float] = []

    for g_idx in range(G):
        cache.restore_state(snap_after_prompt)
        gr = SGS.SelectorJSONGrammar(vidx, cbids, cpaths, ep["max_selected"], max_deps=6, allow_empty_bids=allow_abstain)
        gen: list[int] = []
        tok_in = pending0
        # Keep rollout #0 greedy (anchor) and rollouts 1..G-1 temperature sampled for rich advantage contrast!
        temp = 0.0 if g_idx == 0 else temperature
        while len(gen) < max_new_tokens and not gr.is_done():
            rem = max_new_tokens - len(gen)
            h_c, skv, pli_c, pe_c = TTQ._run_chunk_lower_triton(tm, tc, kv_split, cache, torch.tensor([[tok_in]], dtype=torch.long, device=device), start_pos=cache.seq_len, need_shared_kv=True, use_bf16_dot=False)
            h_top = TTQ._run_upper_single_triton(tm, tc, kv_split, n_layers, h_c, skv, pli_c, pe_c, use_bf16_dot=False)
            lg = TTQ._compute_lm_logits(model, h_top, softcap)[0, 0]
            masked = gr.mask_logits_torch(lg, rem_tokens=rem).float()
            if temp <= 0.0:
                nxt = int(torch.argmax(masked).item())
            else:
                probs = F.softmax(masked / temp, dim=-1)
                if torch.isnan(probs).any() or probs.sum() <= 0:
                    nxt = int(torch.argmax(masked).item())
                else:
                    nxt = int(torch.multinomial(probs, num_samples=1).item())
            gen.append(nxt)
            gr.advance_token(nxt)
            if nxt in eos_ids or gr.is_done():
                break
            tok_in = nxt
        roll_ids.append(gen)
        roll_texts.append(gr.emitted_text)
        roll_rewards.append(compute_grpo_verifiable_reward(gr.emitted_text, ep))
    cache.restore_state(snap_after_prompt)
    return roll_ids, roll_texts, roll_rewards


def grpo_seq_logprobs(
    model: nn.Module,
    cache: TTQ.PreallocTurboQuantKVCache,
    snap_after_prompt: dict,
    last_prompt_tok: int,
    gen_ids: list[int],
) -> torch.Tensor:
    """Compute per-token log-probabilities `log pi(y_t | x, y_<t)` differentiable through L15..L34 ONLY."""
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    device = next(tm.parameters()).device

    with torch.no_grad():
        cache.restore_state(snap_after_prompt)
        ans_in = [last_prompt_tok] + list(gen_ids[:-1])
        ans_t = torch.tensor([ans_in], dtype=torch.long, device=device)
        h_l14, skv, pli_ans, pe_ans = TTQ._run_chunk_lower_triton(tm, tc, kv_split, cache, ans_t, start_pos=cache.seq_len, need_shared_kv=True, use_bf16_dot=False)
        k_pkg, v_pkg, codec = skv["full_attention"]
        k_full_deq, v_full_deq = _dequantize_tq(k_pkg, v_pkg, codec, torch.bfloat16)
        k_sl, v_sl = skv["sliding_attention"]

    logits = run_upper_l15_34_differentiable(
        model, h_l14.detach().to(torch.bfloat16), k_full_deq.detach(), v_full_deq.detach(), k_sl.detach(), v_sl.detach(), pli_ans, pe_ans, start_layer=kv_split
    )[0]  # (T, V)
    logp = F.log_softmax(logits.float(), dim=-1)
    tgt = torch.tensor(gen_ids, dtype=torch.long, device=device)
    return logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # (T,)


# ---------------------------------------------------------------------------
# 5. Main Stage 2A Runner
# ---------------------------------------------------------------------------
def main() -> None:
    random.seed(20261125)
    np.random.seed(20261125)
    torch.manual_seed(20261125)

    model_id = os.environ.get("KVHAWK_E2B_MODEL", "google/gemma-4-e2b-it-qat-q4_0-unquantized")
    adapter_dir = Path(os.environ.get("KVHAWK_S2_ADAPTER", str(WDIR / "adapter_kvhawk_l15_34_strike2_winner")))
    log(f"Stage 2A starting | gpu={torch.cuda.get_device_name(0)} | model={model_id}")

    from huggingface_hub import snapshot_download
    model_dir = snapshot_download(model_id, local_files_only=False)
    tk = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    vidx = SGS.VocabPrefixIndex.from_tokenizer(tk)
    bos_id = int(tk.token_to_id("<bos>") or 2)
    turn_end_id = int(tk.token_to_id("<turn|>") or 106)
    eos_ids = set(vidx.eos_ids) | {turn_end_id}
    hdr_ids = [bos_id] + tk.encode(f"{C_PRE}Answer concisely using the code archive below.\n--- ARCHIVE ---\n", add_special_tokens=False).ids

    s1_bank = json.load(open(WDIR / "dataset/blocks_bank.json"))
    s1_train = [json.loads(l) for l in open(WDIR / "dataset/train_selector.jsonl")]
    s1_val = [json.loads(l) for l in open(WDIR / "dataset/val_selector.jsonl")]
    s2_bank = json.load(open(WDIR / "dataset_s2/mined_blocks.json"))
    s2_train = [json.loads(l) for l in open(WDIR / "dataset_s2/train_mined_s2.jsonl")]
    s2_abst_val = [json.loads(l) for l in open(WDIR / "dataset_s2/val_abstention_s2.jsonl")]
    live_pools = json.load(open(WDIR / "live_pools_s2.json"))
    val_qa = synthesize_qa_episodes(s1_val, s1_bank, tk, n_target=40, seed=202, prefix_tag="val")
    train_qa = synthesize_qa_episodes(s1_train, s1_bank, tk, n_target=200, seed=101, prefix_tag="train")

    by_arch: dict[str, list] = {}
    for ep in s1_val:
        by_arch.setdefault(ep["archetype"], []).append(ep)
    val_sel_64: list[dict] = []
    for a in sorted(by_arch):
        val_sel_64.extend(by_arch[a][:16])

    token_seqs: dict[str, list[int]] = {}
    for ep in s1_train + val_sel_64:
        for c in ep["candidates"][:24]:
            k = f"s1:{c['bank_idx']}"
            if k not in token_seqs:
                token_seqs[k] = list(s1_bank[c["bank_idx"]]["token_ids"][:511])
    for qa in train_qa + val_qa:
        for c in qa["candidates"][:24]:
            k = f"s1:{c['bank_idx']}"
            if k not in token_seqs:
                token_seqs[k] = list(s1_bank[c["bank_idx"]]["token_ids"][:511])
    for ep in s2_train + s2_abst_val:
        for c in ep["candidates"][:24]:
            k = f"s2:{c['bank_idx']}"
            if k not in token_seqs:
                token_seqs[k] = tk.encode(s2_bank[c["bank_idx"]]["text"], add_special_tokens=False).ids[:511]
    for pool in live_pools:
        for c in pool["candidates"][:24]:
            k = f"live:{pool['id']}:{c['bid']}"
            if k not in token_seqs:
                token_seqs[k] = tk.encode(c.get("text", ""), add_special_tokens=False).ids[:511]

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_snap_l15 = snapshot_layers(model, start_li=15)

    tm_base = YD.get_text_model(model)
    hd_f = int(tm_base.layers[4].self_attn.head_dim)
    nope_mask = torch.ones((hd_f,), dtype=torch.bool, device="cuda")

    # Exact batch_size=1 L0..L14 probe fingerprint BEFORE any adapter merge
    probe_key = sorted(token_seqs)[0]
    probe_ids = torch.tensor([[bos_id] + token_seqs[probe_key][:128]], dtype=torch.long, device="cuda")
    fp_before = S2.extract_batched_l14_features(model, probe_ids, torch.ones_like(probe_ids), nope_mask, return_kv=True)
    k14_before = fp_before["kv_global_pre"][14][0].clone().cpu()
    v14_before = fp_before["kv_global_pre"][14][1].clone().cpu()

    log(f"Pre-encoding {len(token_seqs)} unique blocks through frozen L0..L14...")
    hdr_kv, blk_kv = build_frozen_l14_bank(model, hdr_ids, token_seqs, bos_id=bos_id, batch_size=24)

    # Balanced SFT training pool (exact Strike-2 distribution)
    rng = random.Random(20261125)
    sft_pool: list[tuple[str, dict]] = []
    for ep in s1_train:
        mult_s = 4 if ep["archetype"] in ("kvlayer_override_conflict", "zero_stem_semantic") else (3 if ep["archetype"] == "multi_hop_chain" else 2)
        for _ in range(mult_s):
            sft_pool.append(("s1_sel", ep))
    for qa in train_qa[:120]:
        sft_pool.append(("s1_qa", qa))
    for ep in s2_train:
        mult_2 = 2 if ep["archetype"] in ("mined_kvlayer_conflict", "mined_abstention_negative") else 1
        for _ in range(mult_2):
            sft_pool.append(("s2_sel", ep))
    rng.shuffle(sft_pool)

    report: dict[str, Any] = {
        "stage": "stage2a_control_e_and_hunt2_arm1_arm2",
        "gpu": torch.cuda.get_device_name(0),
        "model_id": model_id,
        "control_e_lsplit_sweep": {},
        "hunt2_arm1_ref_orpo": {},
        "hunt2_arm2_online_grpo": {},
    }

    def save_rep():
        report["wall_s"] = round(time.time() - T0, 1)
        (OUT / "stage2a_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # =======================================================================
    # PART 1: Control E — 3-point L_split in {5, 15, 25} (SFT-only first!)
    # Explicit minimum step floor: 160 SFT steps x bs=6 = 960 episodes per split!
    # =======================================================================
    CONTROL_E_SFT_STEPS = 160
    CONTROL_E_BS = 6
    log(f"\n=== PART 1: Control E L_split Sweep {{5, 15, 25}} | SFT-only floor = {CONTROL_E_SFT_STEPS} steps x bs={CONTROL_E_BS} ({CONTROL_E_SFT_STEPS * CONTROL_E_BS} eps) ===")

    # First measure L_split=5 K14 cos_sim vs true contiguous (on first 8 val episodes) AND Base E2B zero-shot at L_split=5!
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
    k14_cos_ls5 = []
    for ep in val_sel_64[:8]:
        cands = ep["candidates"][:24]
        cseqs = [token_seqs[f"s1:{c['bank_idx']}"] for c in cands]
        # True contiguous K14
        full_ids = list(hdr_ids)
        spans = []
        cur = len(hdr_ids)
        for s in cseqs:
            full_ids.extend(s); spans.append((cur, cur + len(s))); cur += len(s)
        c_tmp = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=len(full_ids) + 64)
        # Extract true contiguous pre-rope K14 via quick chunked pass? Actually compare via L5..L14 builder vs independent!
        # Let's run true contiguous L0..L14 pre-rope cleanly:
        inp_f = torch.tensor([full_ids], dtype=torch.long, device="cuda")
        # Use build_lsplit5_cache_for_episode -> pre_concat[14]
        c_ls5, pre_ls5 = build_lsplit5_cache_for_episode(model, hdr_ids, cseqs, bos_id=bos_id)
        del c_ls5
        # True contiguous pre-rope K14 (one chunked pass)
        tm_c = YD.get_text_model(model); tc_c = tm_c.config
        h_c = tm_c.embed_tokens(inp_f)
        pli_c = tm_c.project_per_layer_inputs(h_c, tm_c.get_per_layer_inputs(inp_f, h_c)) if getattr(tm_c, "hidden_size_per_layer_input", 0) else None
        T_c = inp_f.shape[1]
        pos_c = torch.arange(T_c, dtype=torch.long, device="cuda").unsqueeze(0)
        pe_c = {lt: tm_c.rotary_emb(h_c, pos_c, lt) for lt in tm_c.unique_layer_types}
        k14_contig = None
        for li in range(15):
            layer = tm_c.layers[li]; attn = layer.self_attn; ltype = tc_c.layer_types[li]
            cos, sin = pe_c[ltype]; res = h_c; hn = layer.input_layernorm(h_c)
            q = apply_rotary_pos_emb(attn.q_norm(attn.q_proj(hn).view(1, T_c, -1, attn.head_dim)), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            kr = attn.k_proj(hn).view(1, T_c, -1, attn.head_dim)
            vr = attn.v_proj(hn).view(1, T_c, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else kr
            kp = attn.k_norm(kr)
            if li == 14:
                k14_contig = kp.transpose(1, 2)[0].cpu()
            k = apply_rotary_pos_emb(kp, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v = attn.v_norm(vr).transpose(1, 2)
            n_rep = q.shape[1] // k.shape[1]
            if ltype == "sliding_attention":
                ao = YD._tiled_online_attention(q, k, v, scale=float(attn.scaling), causal_from_end=True, sliding_window=int(tc_c.sliding_window))
            else:
                ao = F.scaled_dot_product_attention(q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), is_causal=True, scale=float(attn.scaling))
            h_c = res + layer.post_attention_layernorm(attn.o_proj(ao.transpose(1, 2).contiguous().view(1, T_c, -1)))
            res = h_c
            h_c = res + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h_c)))
            if pli_c is not None and hasattr(layer, "per_layer_input_gate"):
                res = h_c
                h_c = res + layer.post_per_layer_input_norm(layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h_c)) * pli_c[:, :, li, :]))
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                h_c = h_c * layer.layer_scalar
        gold_set = set(int(b) for b in ep["gold_bids"])
        gi = next((i for i, c in enumerate(cands) if int(c["bid"]) in gold_set), 0)
        a, b = spans[gi]
        cs = F.cosine_similarity(pre_ls5[14][0][:, a:b, :].float(), k14_contig[:, a:b, :].float(), dim=-1).mean().item()
        k14_cos_ls5.append(cs)
        del h_c, pli_c, k14_contig, pre_ls5
    ls5_k14_cos = round(float(np.mean(k14_cos_ls5)), 4)
    log(f"CONTROL_E L_split=5 K14_cos_sim_vs_contiguous = {ls5_k14_cos} (compare L_split=15: 0.7330!)")

    base_ls5_u64 = eval_unseen64(model, tk, vidx, hdr_kv, blk_kv, val_sel_64, tag="base_e2b_lsplit5", lsplit5_mode=True, hdr_ids=hdr_ids, token_seqs=token_seqs, bos_id=bos_id)

    for l_split in (5, 15, 25):
        restore_layers(model, base_snap_l15)
        torch.cuda.empty_cache()
        # For L_split=5: L0..L4 frozen independently, L5..L14 cross-block frozen on context, L15..L34 trained with SFT LoRA (same 200 tensors on L15..L34 so storage/cross-block effect is cleanly isolated!).
        # For L_split=15: L0..L14 frozen independently, L15..L34 trained (200 tensors).
        # For L_split=25: L0..L24 frozen, L25..L34 trained (100 tensors).
        train_start = 15 if l_split <= 15 else l_split
        layer_nums = "|".join(str(i) for i in range(train_start, 35))
        q_proj_t = tm_base.layers[train_start].self_attn.q_proj
        lin_sfx = r"\.linear" if hasattr(q_proj_t, "linear") else ""
        target_rx = rf".*language_model\.layers\.({layer_nums})\.(self_attn\.(q_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj)){lin_sfx}$"
        lcfg = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=target_rx)
        peft_m = get_peft_model(model, lcfg)
        trainable = [(n, p) for n, p in peft_m.named_parameters() if p.requires_grad]
        log(f"Control E L_split={l_split} | train_layers=L{train_start}..L34 ({len(trainable)} tensors) | SFT {CONTROL_E_SFT_STEPS}x{CONTROL_E_BS}...")

        opt = torch.optim.AdamW([p for _, p in trainable], lr=1.0e-4, betas=(0.9, 0.999), weight_decay=0.04)
        peft_m.train()
        t_tr = time.time()
        rng_e = random.Random(20261125 + l_split)
        for step in range(CONTROL_E_SFT_STEPS):
            lr = 1.0e-4 * ((step + 1) / 16.0 if step < 16 else (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * (step - 16) / max(1, CONTROL_E_SFT_STEPS - 16)))))
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            l_acc = 0.0
            for j in range(CONTROL_E_BS):
                kind, raw_item = sft_pool[(step * CONTROL_E_BS + j) % len(sft_pool)]
                if kind == "s1_qa":
                    cands_q = list(raw_item["candidates"][:24]); rng_e.shuffle(cands_q)
                    ckeys = [f"s1:{c['bank_idx']}" for c in cands_q]
                    p_ids = tk.encode(f"\n--- END ARCHIVE ---\nQuestion: {raw_item['query']}{C_POST}", add_special_tokens=False).ids
                    t_ids = tk.encode(raw_item["answer"], add_special_tokens=False).ids[:31] + [turn_end_id]
                else:
                    item = augment_selector_episode(raw_item, rng_e)
                    prefix = "s1" if kind == "s1_sel" else "s2"
                    ckeys = [f"{prefix}:{c['bank_idx']}" for c in item["candidates"][:24]]
                    p_ids = tk.encode(build_selector_prompt(item, allow_abstain=(kind == "s2_sel")), add_special_tokens=False).ids
                    t_ids = tk.encode(item["target_json_tail"], add_special_tokens=False).ids[:63] + [turn_end_id]
                if l_split == 5:
                    cache_s, _ = build_lsplit5_cache_for_episode(peft_m, hdr_ids, [token_seqs[k] for k in ckeys], bos_id=bos_id)
                else:
                    cache_s = page_episode_into_triton_cache(peft_m, hdr_kv, blk_kv, ckeys)
                loss_s, _ = episode_upper_ce(peft_m, cache_s, p_ids, t_ids, train_start_layer=train_start)
                l_acc += float(loss_s.item())
                (loss_s / CONTROL_E_BS).backward()
                del cache_s, loss_s
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
            opt.step()
            if step in (0, 40, 80, 120, CONTROL_E_SFT_STEPS - 1):
                log(f"  CONTROL_E L_split={l_split} step={step}/{CONTROL_E_SFT_STEPS} loss={l_acc/CONTROL_E_BS:.4f}")

        peft_m.eval()
        ev64 = eval_unseen64(
            peft_m, tk, vidx, hdr_kv, blk_kv, val_sel_64,
            tag=f"control_e_lsplit{l_split}_sft160",
            lsplit5_mode=(l_split == 5), hdr_ids=hdr_ids, token_seqs=token_seqs, bos_id=bos_id,
        )
        _ = peft_m.unload()
        restore_layers(model, base_snap_l15)
        torch.cuda.empty_cache()

        report["control_e_lsplit_sweep"][f"L_split_{l_split}"] = {
            "l_split": l_split,
            "trainable_layers": f"L{train_start}..L34",
            "n_trainable_tensors": len(trainable),
            "sft_steps": CONTROL_E_SFT_STEPS,
            "sft_batch_size": CONTROL_E_BS,
            "total_train_episodes": CONTROL_E_SFT_STEPS * CONTROL_E_BS,
            "storage_bytes_per_tok_3bit": (966 if l_split == 5 else 1170),
            "storage_note": ("h4_3bit(~576B)+L4_KV(390B), requires L5..L14 cross-block prefill" if l_split == 5 else "3 global layers [L4,L9,L14] 3-bit Pre-RoPE KV, 0 lower re-prefill"),
            "k14_cos_sim_vs_contiguous": (ls5_k14_cos if l_split == 5 else 0.7330),
            "base_zero_shot_unseen64": (base_ls5_u64 if l_split == 5 else {"bid_f1": 0.2577, "note": "from Hunt 1 B2_paged_3bit"}),
            "sft_only_unseen64": ev64,
            "train_sec": round(time.time() - t_tr, 1),
        }
        save_rep()

    # =======================================================================
    # PART 2: Hunt 2 Arm 1 (Reference `strike2_r16_0p8x`) & Arm 2 (Online `GRPO` `G=8`)
    # =======================================================================
    log("\n=== PART 2: Hunt 2 Arm 1 (Reference Strike-2 ORPO 0.8x) ===")
    restore_layers(model, base_snap_l15)
    merge_info = TTQ.load_and_merge_l15_34_selector_adapter(model, adapter_dir)
    fp_a1 = S2.extract_batched_l14_features(model, probe_ids, torch.ones_like(probe_ids), nope_mask, return_kv=True)
    k14_d1 = float((fp_a1["kv_global_pre"][14][0].cpu() - k14_before).abs().max().item())
    v14_d1 = float((fp_a1["kv_global_pre"][14][1].cpu() - v14_before).abs().max().item())
    assert k14_d1 == 0.0 and v14_d1 == 0.0, f"Arm 1 drift! k14={k14_d1}, v14={v14_d1}"
    log(f"ARM1_ZERO_DRIFT_PROOF: k14={k14_d1} v14={v14_d1}")

    arm1_u64 = eval_unseen64(model, tk, vidx, hdr_kv, blk_kv, val_sel_64, tag="hunt2_arm1_orpo_ref")
    arm1_qa = eval_bench_b_qa(model, tk, hdr_kv, blk_kv, val_qa, eos_ids, tag="hunt2_arm1_orpo_ref")
    arm1_live = eval_live_100m_pools(model, tk, vidx, hdr_kv, blk_kv, live_pools, s2_abst_val, tag="hunt2_arm1_orpo_ref")
    report["hunt2_arm1_ref_orpo"] = {
        "zero_drift_proof": {"k14_max_abs_diff": k14_d1, "v14_max_abs_diff": v14_d1},
        "unseen64": arm1_u64, "bench_b_qa": arm1_qa, "live_100m_pools": arm1_live,
    }
    save_rep()

    # Now Arm 2: Online GRPO (`G=8` rollouts/prompt, explicit floor `80 steps x 4 prompts x 8 = 2,560 rollouts`)
    # Model currently has `strike2_r16_0p8x` merged -> that IS our frozen reference policy `pi_ref`!
    # Attach a fresh L15..L34 LoRA (lora_B=0 at init) so we can toggle `disable_adapter()` to get exact `logp_ref`!
    GRPO_STEPS = 80
    GRPO_PROMPTS_PER_STEP = 4
    GRPO_G = 8
    GRPO_BETA_KL = 0.04
    GRPO_LR = 1.5e-5
    log(f"\n=== PART 3: Hunt 2 Arm 2 (E2B L15..L34 Online GRPO | floor={GRPO_STEPS} steps x {GRPO_PROMPTS_PER_STEP} prompts x G={GRPO_G} = {GRPO_STEPS*GRPO_PROMPTS_PER_STEP*GRPO_G} rollouts) ===")

    q_proj_15 = tm_base.layers[15].self_attn.q_proj
    lin_sfx = r"\.linear" if hasattr(q_proj_15, "linear") else ""
    target_rx_15 = rf".*language_model\.layers\.(1[5-9]|2[0-9]|3[0-4])\.(self_attn\.(q_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj)){lin_sfx}$"
    lcfg_grpo = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=target_rx_15)
    grpo_model = get_peft_model(model, lcfg_grpo)
    grpo_trainable = [(n, p) for n, p in grpo_model.named_parameters() if p.requires_grad]
    assert len(grpo_trainable) == 200 and not any(f".layers.{i}." in n for n, _ in grpo_trainable for i in range(15))

    # Build GRPO prompt pool (upweighting kvlayer_override_conflict, zero_stem_semantic, multi_hop_chain + s2 mined abstention/conflicts!)
    grpo_pool: list[tuple[str, dict]] = []
    for ep in s1_train:
        mult = 4 if ep["archetype"] in ("kvlayer_override_conflict", "zero_stem_semantic") else (3 if ep["archetype"] == "multi_hop_chain" else 1)
        for _ in range(mult):
            grpo_pool.append(("s1", ep))
    for ep in s2_train:
        mult = 3 if ep["archetype"] in ("mined_kvlayer_conflict", "mined_abstention_negative") else 1
        for _ in range(mult):
            grpo_pool.append(("s2", ep))
    rng_g = random.Random(20261125)
    rng_g.shuffle(grpo_pool)

    opt_g = torch.optim.AdamW([p for _, p in grpo_trainable], lr=GRPO_LR, betas=(0.9, 0.999), weight_decay=0.02)
    t_grpo0 = time.time()
    grpo_hist = []
    tot_rollouts = 0
    nonzero_adv_prompts = 0

    for step in range(GRPO_STEPS):
        lr = GRPO_LR * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, GRPO_STEPS))))
        for pg in opt_g.param_groups:
            pg["lr"] = lr
        opt_g.zero_grad(set_to_none=True)
        step_r_mean = 0.0
        step_kl = 0.0
        step_loss = 0.0
        step_used = 0
        t_st = time.time()

        for pi in range(GRPO_PROMPTS_PER_STEP):
            src_tag, raw_ep = grpo_pool[(step * GRPO_PROMPTS_PER_STEP + pi) % len(grpo_pool)]
            ep = augment_selector_episode(raw_ep, rng_g)
            ckeys = [f"{src_tag}:{c['bank_idx']}" for c in ep["candidates"][:24]]
            allow_abs = (src_tag == "s2")
            p_ids = tk.encode(build_selector_prompt(ep, allow_abstain=allow_abs), add_special_tokens=False).ids

            cache = page_episode_into_triton_cache(grpo_model, hdr_kv, blk_kv, ckeys)
            grpo_model.eval()
            r_ids_list, r_txts, r_rews = sample_grpo_rollouts_g(grpo_model, cache, p_ids, ep, vidx, allow_abstain=allow_abs, G=GRPO_G, max_new_tokens=44, temperature=0.85)
            snap_p = cache.snapshot_state()
            tot_rollouts += len(r_rews)
            r_arr = np.array(r_rews, dtype=np.float32)
            step_r_mean += float(r_arr.mean())
            r_std = float(r_arr.std())
            if r_std < 1e-4:
                del cache
                continue
            nonzero_adv_prompts += 1
            advs = (r_arr - float(r_arr.mean())) / (r_std + 1e-4)

            grpo_model.train()
            prompt_loss = 0.0
            prompt_kl = 0.0
            for gi in range(GRPO_G):
                g_toks = r_ids_list[gi]
                if not g_toks:
                    continue
                adv_g = float(advs[gi])
                # Frozen ref logprobs (adapter disabled!)
                with torch.no_grad():
                    with grpo_model.disable_adapter():
                        logp_ref = grpo_seq_logprobs(grpo_model, cache, snap_p, p_ids[-1], g_toks).detach()
                # Current policy logprobs (differentiable through L15..L34!)
                logp_cur = grpo_seq_logprobs(grpo_model, cache, snap_p, p_ids[-1], g_toks)
                # Clipped GRPO surrogate (on-policy 1-step: old == cur.detach()) + unbiased KL estimator
                logp_old = logp_cur.detach()
                ratio = torch.exp((logp_cur - logp_old).clamp(-10.0, 10.0))
                surr = torch.minimum(ratio * adv_g, torch.clamp(ratio, 0.8, 1.2) * adv_g)
                kl_per_tok = torch.exp((logp_ref - logp_cur).clamp(-10.0, 10.0)) - (logp_ref - logp_cur) - 1.0
                loss_g = -(surr.mean()) + GRPO_BETA_KL * kl_per_tok.mean()
                (loss_g / (GRPO_PROMPTS_PER_STEP * GRPO_G)).backward()
                prompt_loss += float(loss_g.item()) / GRPO_G
                prompt_kl += float(kl_per_tok.mean().item()) / GRPO_G
            step_loss += prompt_loss
            step_kl += prompt_kl
            step_used += 1
            del cache

        if step_used > 0:
            gn = float(torch.nn.utils.clip_grad_norm_([p for _, p in grpo_trainable], 1.0).item())
            opt_g.step()
        else:
            gn = 0.0
        if step % 15 == 0:
            torch.cuda.empty_cache()
        rec = {
            "step": step,
            "mean_reward": round(step_r_mean / GRPO_PROMPTS_PER_STEP, 4),
            "used_prompts": step_used,
            "kl": round(step_kl / max(1, step_used), 5),
            "loss": round(step_loss / max(1, step_used), 4),
            "gnorm": round(gn, 3),
            "sec": round(time.time() - t_st, 2),
        }
        grpo_hist.append(rec)
        if step < 3 or step % 15 == 0 or step == GRPO_STEPS - 1:
            log("TRAIN_HUNT2_GRPO", json.dumps(rec))

    # Save & merge GRPO adapter + exact zero-drift proof
    grpo_dir = OUT / "adapter_kvhawk_l15_34_grpo"
    grpo_model.save_pretrained(str(grpo_dir))
    merged_grpo = grpo_model.merge_and_unload()
    merged_grpo.eval()
    fp_a2 = S2.extract_batched_l14_features(merged_grpo, probe_ids, torch.ones_like(probe_ids), nope_mask, return_kv=True)
    k14_d2 = float((fp_a2["kv_global_pre"][14][0].cpu() - k14_before).abs().max().item())
    v14_d2 = float((fp_a2["kv_global_pre"][14][1].cpu() - v14_before).abs().max().item())
    assert k14_d2 == 0.0 and v14_d2 == 0.0, f"Arm 2 GRPO drift! k14={k14_d2}, v14={v14_d2}"
    log(f"ARM2_GRPO_ZERO_DRIFT_PROOF: k14={k14_d2} v14={v14_d2}")

    arm2_u64 = eval_unseen64(merged_grpo, tk, vidx, hdr_kv, blk_kv, val_sel_64, tag="hunt2_arm2_online_grpo")
    arm2_qa = eval_bench_b_qa(merged_grpo, tk, hdr_kv, blk_kv, val_qa, eos_ids, tag="hunt2_arm2_online_grpo")
    arm2_live = eval_live_100m_pools(merged_grpo, tk, vidx, hdr_kv, blk_kv, live_pools, s2_abst_val, tag="hunt2_arm2_online_grpo")

    report["hunt2_arm2_online_grpo"] = {
        "training_config": {
            "grpo_steps": GRPO_STEPS,
            "prompts_per_step": GRPO_PROMPTS_PER_STEP,
            "G_rollouts": GRPO_G,
            "total_online_rollouts": tot_rollouts,
            "nonzero_advantage_prompts": nonzero_adv_prompts,
            "beta_kl": GRPO_BETA_KL,
            "lr": GRPO_LR,
            "train_sec": round(time.time() - t_grpo0, 1),
        },
        "zero_drift_proof": {"k14_max_abs_diff": k14_d2, "v14_max_abs_diff": v14_d2},
        "history_first3": grpo_hist[:3],
        "history_last3": grpo_hist[-3:],
        "unseen64": arm2_u64,
        "bench_b_qa": arm2_qa,
        "live_100m_pools": arm2_live,
    }
    save_rep()
    log("STAGE2A_COMPLETE:", str(OUT / "stage2a_results.json"), f"wall_s={report['wall_s']}")


if __name__ == "__main__":
    main()
