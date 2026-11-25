#!/usr/bin/env python3
"""KVHawk L14 Death-Flag Kill Suite v1 — Stage 2B:
  1. Hunt 2 Arm 3a (`E2B L0..L34` Full Unfrozen Control — Independent-Block Paged):
       LoRA r=16 on ALL 35 layers (`L0..L34`), gradients backprop through per-block `L0..L14`
       encoders (gradient-checkpointed per block) into `L15..L34`!
       Explicit step floor: `160 SFT steps x bs=4 (640 eps) + 60 ORPO steps x (2 ORPO + 1 SFT)`.
       Reveals exact cost of FREEZING `L0..L14` while keeping independent blocks!
  2. Hunt 2 Arm 3b (`E2B L0..L34` Full Unfrozen Control — Full Contiguous Prefill):
       Fresh LoRA r=16 on ALL 35 layers (`L0..L34`), trained over FULL contiguous 24-block prefill
       (gradient-checkpointed per layer)! Same explicit step floor: `160 SFT x bs=4 + 60 ORPO x (2+1)`.
       Reveals the TRUE E2B upper bound (neither frozen nor independent-block)!
  3. Hunt 2 Arm 4 (`Gemma-4 E4B` `L24..L41` Only, `0.0` `L0..L23` Drift):
       Loads `google/gemma-4-e4b-it-qat-q4_0-unquantized` (`42` layers, `kv_split=24`, global layers
       `[5, 11, 17, 23]`, `H_kv=2`, `3,120 B/tok` 3-bit KV).
       Measures Base E4B `K23/V23 cos_sim`, Base E4B Contiguous `unseen64`, Base E4B 3-bit Paged `unseen64`.
       Trains STRICTLY `L24..L41` LoRA (`180` tensors, `0` `L0..L23` params) with explicit step floor:
       `180 SFT steps x bs=6 (1,080 eps) + 80 ORPO steps x (4 ORPO + 2 SFT)` over real 3-bit KV.
       Asserts bit-exact `k23_max_abs_diff == 0.0, v23_max_abs_diff == 0.0`!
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
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model
import peft.import_utils as _peft_iu
import peft.tuners.lora.torchao as _peft_tao
_peft_iu.is_torchao_available = lambda: False
_peft_tao.is_torchao_available = lambda: False
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

WDIR = Path(os.environ.get("KVHAWK_KS_WDIR", "/content/kvhawk_ks"))
SRC_DIR = WDIR / "src" / "kvhawk"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(WDIR / "src") not in sys.path:
    sys.path.insert(0, str(WDIR / "src"))
if str(WDIR / "benchmarks" / "research") not in sys.path:
    sys.path.insert(0, str(WDIR / "benchmarks" / "research"))

import gemma4_1m_yarn_delta_pt as YD
import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import selector_grammar_spec as SGS
import stage2_nope_kv_router as S2
import triton_turboquant_attn as TTQ
from kvhawk.workspace import _is_doc_or_tutorial_path
import stage2a_control_e_and_grpo as S2A
import hunt1_k14_sink_and_recal as H1

_ORIG_GET_TEXT_MODEL = YD.get_text_model


def _peft_safe_get_text_model(model: nn.Module) -> nn.Module:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return _ORIG_GET_TEXT_MODEL(base)


YD.get_text_model = _peft_safe_get_text_model

OUT = WDIR / "out_stage2b"
T0 = time.time()


def log(*a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    msg = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "stage2b.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


C_PRE = "<|turn>user\n"
C_POST = "<turn|>\n<|turn>model\n"


# ---------------------------------------------------------------------------
# 1. Differentiable Independent-Block L0..L14 + L15..L34 Forward (Arm 3a)
# ---------------------------------------------------------------------------
def _encode_batched_blocks_l0_14_grad(
    tm: nn.Module,
    tc,
    kv_split: int,
    inp_ids: torch.LongTensor,  # (B, S), right-padded causal
) -> tuple[torch.Tensor, ...]:
    """Differentiable BATCHED L0..L14 forward on `(B, S)` right-padded blocks. Returns Pre-RoPE `(k4,v4,k9,v9,k14,v14)`."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    B, S = inp_ids.shape
    device = inp_ids.device
    pos_ids = torch.arange(S, dtype=torch.long, device=device).unsqueeze(0).expand(B, S)
    h = tm.embed_tokens(inp_ids)
    pli_all = None
    if getattr(tm, "hidden_size_per_layer_input", 0):
        pli_raw = tm.get_per_layer_inputs(inp_ids, h)
        pli_all = tm.project_per_layer_inputs(h, pli_raw)
    pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}
    out_kvs: list[torch.Tensor] = []

    for li in range(kv_split):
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
        if ltype == "full_attention":
            out_kvs.append(k_pre.transpose(1, 2).contiguous())
            out_kvs.append(v.contiguous())
        n_rep = q.shape[1] // k.shape[1]
        attn_out = F.scaled_dot_product_attention(q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), is_causal=True, scale=float(attn.scaling))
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
    return tuple(out_kvs)


def arm3a_independent_unfrozen_ce(
    model: nn.Module,
    hdr_ids: list[int],
    cand_tok_seqs: list[list[int]],
    prompt_ids: list[int],
    target_ids: list[int],
    bos_id: int,
) -> tuple[torch.Tensor, float]:
    """Arm 3a: Gradients flow end-to-end through BATCHED independent-block L0..L14 (checkpointed!) -> L15..L34."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    sw = int(tc.sliding_window)
    device = next(tm.parameters()).device
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]

    def _blk_fn(ids_t):
        return _encode_batched_blocks_l0_14_grad(tm, tc, kv_split, ids_t)

    # Batch header + all candidate blocks in 2 micro-batches of <=13 blocks (fast + fits comfortably in 40GB A100!)
    hdr_t = torch.tensor([hdr_ids], dtype=torch.long, device=device)
    hdr_res = checkpoint(_blk_fn, hdr_t, use_reentrant=False)
    k_parts = {li: [hdr_res[2 * idx]] for idx, li in enumerate(global_lis)}
    v_parts = {li: [hdr_res[2 * idx + 1]] for idx, li in enumerate(global_lis)}

    seqs = [[bos_id] + list(s[:511]) for s in cand_tok_seqs]
    mb = 8
    for s0 in range(0, len(seqs), mb):
        grp = seqs[s0 : s0 + mb]
        max_l = max(len(x) for x in grp)
        bt = torch.zeros((len(grp), max_l), dtype=torch.long, device=device)
        for ri, x in enumerate(grp):
            bt[ri, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
        bres = checkpoint(_blk_fn, bt, use_reentrant=False)
        for ri, x in enumerate(grp):
            ln = len(x)
            for idx, li in enumerate(global_lis):
                k_parts[li].append(bres[2 * idx][ri : ri + 1, :, 1:ln, :])
                v_parts[li].append(bres[2 * idx + 1][ri : ri + 1, :, 1:ln, :])

    ctx_len = sum(int(x.shape[2]) for x in k_parts[global_lis[0]])
    pos_ctx = torch.arange(0, ctx_len, dtype=torch.long, device=device).unsqueeze(0)
    dummy_h = torch.empty((1, ctx_len, 1), dtype=torch.bfloat16, device=device)
    cos_ctx, sin_ctx = tm.rotary_emb(dummy_h, pos_ctx, "full_attention")

    ctx_k_rot: dict[int, torch.Tensor] = {}
    ctx_v: dict[int, torch.Tensor] = {}
    for li in global_lis:
        kp = torch.cat(k_parts[li], dim=2)
        ctx_k_rot[li] = apply_rotary_pos_emb(kp.transpose(1, 2), cos_ctx, sin_ctx, unsqueeze_dim=2).transpose(1, 2)
        ctx_v[li] = torch.cat(v_parts[li], dim=2)

    # 2) Run query + target answer tokens jointly through L0..L34 attending to `ctx_k_rot / ctx_v`!
    qa_in = list(prompt_ids) + list(target_ids[:-1])
    T_qa = len(qa_in)
    T_ans = len(target_ids)
    qa_t = torch.tensor([qa_in], dtype=torch.long, device=device)
    pos_qa = torch.arange(ctx_len, ctx_len + T_qa, dtype=torch.long, device=device).unsqueeze(0)
    h = tm.embed_tokens(qa_t)
    pli_qa = tm.project_per_layer_inputs(h, tm.get_per_layer_inputs(qa_t, h)) if getattr(tm, "hidden_size_per_layer_input", 0) else None
    pe_qa = {lt: tm.rotary_emb(h, pos_qa, lt) for lt in tm.unique_layer_types}

    k_sl_shared = v_sl_shared = k_full_shared = v_full_shared = None
    for li in range(kv_split):
        layer = tm.layers[li]; attn = layer.self_attn; ltype = tc.layer_types[li]
        cos, sin = pe_qa[ltype]; residual = h; h_norm = layer.input_layernorm(h)
        q = apply_rotary_pos_emb(attn.q_norm(attn.q_proj(h_norm).view(1, T_qa, -1, attn.head_dim)), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        kr = attn.k_proj(h_norm).view(1, T_qa, -1, attn.head_dim)
        vr = attn.v_proj(h_norm).view(1, T_qa, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else kr
        k = apply_rotary_pos_emb(attn.k_norm(kr), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        v = attn.v_norm(vr).transpose(1, 2)
        if ltype == "sliding_attention":
            if attn.store_full_length_kv:
                k_sl_shared, v_sl_shared = k, v
            q_p = torch.arange(T_qa, device=device)[:, None]
            k_p = torch.arange(T_qa, device=device)[None, :]
            am = (k_p <= q_p) & (k_p > q_p - sw)
            n_rep = q.shape[1] // k.shape[1]
            ao = F.scaled_dot_product_attention(q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), attn_mask=am, scale=float(attn.scaling))
        else:
            ka = torch.cat([ctx_k_rot[li], k], dim=2)
            va = torch.cat([ctx_v[li], v], dim=2)
            if attn.store_full_length_kv:
                k_full_shared, v_full_shared = ka, va
            K_len = ka.shape[2]
            q_p = torch.arange(K_len - T_qa, K_len, device=device)[:, None]
            k_p = torch.arange(0, K_len, device=device)[None, :]
            am = k_p <= q_p
            n_rep = q.shape[1] // ka.shape[1]
            ao = F.scaled_dot_product_attention(q, ka.repeat_interleave(n_rep, dim=1), va.repeat_interleave(n_rep, dim=1), attn_mask=am, scale=float(attn.scaling))
        h = residual + layer.post_attention_layernorm(attn.o_proj(ao.transpose(1, 2).contiguous().view(1, T_qa, -1)))
        residual = h
        h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
        if pli_qa is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_qa[:, :, li, :]))
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar

    # Slice ONLY answer positions `[-T_ans:]` for upper L15..L34 (exact equivalence since L15..L34 share L13/L14 KV!)
    h_ans = h[:, -T_ans:, :]
    pli_ans = pli_qa[:, -T_ans:, :, :] if pli_qa is not None else None
    pe_ans = {lt: (c[:, -T_ans:, :], s[:, -T_ans:, :]) for lt, (c, s) in pe_qa.items()}
    logits = S2A.run_upper_l15_34_differentiable(model, h_ans, k_full_shared, v_full_shared, k_sl_shared, v_sl_shared, pli_ans, pe_ans, start_layer=kv_split)[0]
    tgt = torch.tensor(target_ids, dtype=torch.long, device=device)
    loss = F.cross_entropy(logits, tgt)
    with torch.no_grad():
        acc = float((logits.argmax(dim=-1) == tgt).float().mean().item())
    return loss, acc


# ---------------------------------------------------------------------------
# 2. Differentiable Full Contiguous L0..L34 Forward (Arm 3b — True E2B Upper Bound!)
# ---------------------------------------------------------------------------
def arm3b_contiguous_unfrozen_ce(
    model: nn.Module,
    hdr_ids: list[int],
    cand_tok_seqs: list[list[int]],
    prompt_ids: list[int],
    target_ids: list[int],
) -> tuple[torch.Tensor, float]:
    """Arm 3b: Full contiguous 24-block + prompt + target forward through L0..L34 (gradient-checkpointed per layer!)."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    sw = int(tc.sliding_window)
    device = next(tm.parameters()).device

    full_in = list(hdr_ids)
    for seq in cand_tok_seqs:
        full_in.extend(seq[:511])
    full_in.extend(prompt_ids)
    full_in.extend(target_ids[:-1])
    T_tot = len(full_in)
    T_ans = len(target_ids)

    inp_t = torch.tensor([full_in], dtype=torch.long, device=device)
    pos_ids = torch.arange(0, T_tot, dtype=torch.long, device=device).unsqueeze(0)
    h = tm.embed_tokens(inp_t)
    pli_all = tm.project_per_layer_inputs(h, tm.get_per_layer_inputs(inp_t, h)) if getattr(tm, "hidden_size_per_layer_input", 0) else None
    pe_all = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}

    def _run_layer_lower(li_int: int, h_in: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor, pli_slice: torch.Tensor | None):
        layer = tm.layers[li_int]; attn = layer.self_attn; ltype = tc.layer_types[li_int]
        res = h_in; hn = layer.input_layernorm(h_in)
        q = apply_rotary_pos_emb(attn.q_norm(attn.q_proj(hn).view(1, T_tot, -1, attn.head_dim)), cos_t, sin_t, unsqueeze_dim=2).transpose(1, 2)
        kr = attn.k_proj(hn).view(1, T_tot, -1, attn.head_dim)
        vr = attn.v_proj(hn).view(1, T_tot, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else kr
        k = apply_rotary_pos_emb(attn.k_norm(kr), cos_t, sin_t, unsqueeze_dim=2).transpose(1, 2)
        v = attn.v_norm(vr).transpose(1, 2)
        n_rep = q.shape[1] // k.shape[1]
        if ltype == "sliding_attention":
            # Tiled sliding window to keep O(T * sw) VRAM instead of O(T^2)!
            ao = YD._tiled_online_attention(q, k, v, scale=float(attn.scaling), causal_from_end=True, sliding_window=sw)
        else:
            ao = F.scaled_dot_product_attention(q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), is_causal=True, scale=float(attn.scaling))
        h_o = res + layer.post_attention_layernorm(attn.o_proj(ao.transpose(1, 2).contiguous().view(1, T_tot, -1)))
        res = h_o
        h_o = res + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h_o)))
        if pli_slice is not None and hasattr(layer, "per_layer_input_gate"):
            res = h_o
            h_o = res + layer.post_per_layer_input_norm(layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h_o)) * pli_slice))
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h_o = h_o * layer.layer_scalar
        return h_o, k, v

    k_sl_sh = v_sl_sh = k_full_sh = v_full_sh = None
    for li in range(kv_split):
        ltype = tc.layer_types[li]
        cos, sin = pe_all[ltype]
        pli_s = pli_all[:, :, li, :] if pli_all is not None else None
        h, k_o, v_o = checkpoint(_run_layer_lower, li, h, cos, sin, pli_s, use_reentrant=False)
        if tm.layers[li].self_attn.store_full_length_kv:
            if ltype == "sliding_attention":
                k_sl_sh, v_sl_sh = k_o[:, :, -(sw + T_ans):, :], v_o[:, :, -(sw + T_ans):, :]
            else:
                k_full_sh, v_full_sh = k_o, v_o

    h_ans = h[:, -T_ans:, :]
    pli_ans = pli_all[:, -T_ans:, :, :] if pli_all is not None else None
    pe_ans = {lt: (c[:, -T_ans:, :], s[:, -T_ans:, :]) for lt, (c, s) in pe_all.items()}
    logits = S2A.run_upper_l15_34_differentiable(model, h_ans, k_full_sh, v_full_sh, k_sl_sh, v_sl_sh, pli_ans, pe_ans, start_layer=kv_split)[0]
    tgt = torch.tensor(target_ids, dtype=torch.long, device=device)
    loss = F.cross_entropy(logits, tgt)
    with torch.no_grad():
        acc = float((logits.argmax(dim=-1) == tgt).float().mean().item())
    return loss, acc


@torch.no_grad()
def eval_unseen64_contiguous_bf16(model, tk, vidx, hdr_ids, token_seqs, val_eps, tag: str) -> dict:
    model.eval()
    t0 = time.time()
    scs, ms_list = [], []
    by_arch: dict[str, list[dict]] = {}
    for ep in val_eps:
        cands = ep["candidates"][:24]
        cseqs = [token_seqs[f"s1:{c['bank_idx']}"] for c in cands]
        p_ids = tk.encode(S2A.build_selector_prompt(ep, allow_abstain=False), add_special_tokens=False).ids
        cache, _, _, _ = H1.run_contiguous_l0_14(model, hdr_ids, cseqs)
        g = SGS.SelectorJSONGrammar(vidx, [c["bid"] for c in cands], [c["rel_path"] for c in cands], ep["max_selected"], max_deps=8, allow_empty_bids=False)
        res = H1.bf16_speculative_grammar_decode(model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8)
        sc = S2A.score_json_output(g.emitted_text, ep)
        scs.append(sc); ms_list.append(float(res["decode_ms"]))
        by_arch.setdefault(ep["archetype"], []).append(sc)
        del cache
    agg = S2A.agg_scores(scs)
    out = {"tag": tag, **agg, "by_arch": {k: S2A.agg_scores(v)["bid_f1"] for k, v in sorted(by_arch.items())}, "med_decode_ms": round(float(np.median(ms_list)), 1), "sec": round(time.time() - t0, 1)}
    log("EVAL_UNSEEN64_CONTIG", tag, json.dumps(out))
    return out


@torch.no_grad()
def eval_abstention_contiguous_bf16(model, tk, vidx, hdr_ids, token_seqs, abst_eps, tag: str) -> dict:
    model.eval()
    t0 = time.time()
    n_valid = n_abst = 0
    for ep in abst_eps:
        cands = ep["candidates"][:24]
        cseqs = [token_seqs[f"s2:{c['bank_idx']}"] for c in cands]
        p_ids = tk.encode(S2A.build_selector_prompt(ep, allow_abstain=True), add_special_tokens=False).ids
        cache, _, _, _ = H1.run_contiguous_l0_14(model, hdr_ids, cseqs)
        g = SGS.SelectorJSONGrammar(vidx, [c["bid"] for c in cands], [c["rel_path"] for c in cands], ep["max_selected"], max_deps=6, allow_empty_bids=True)
        H1.bf16_speculative_grammar_decode(model, cache, p_ids, grammar=g, max_new_tokens=64, max_draft_k=8)
        sc = S2A.score_json_output(g.emitted_text, ep)
        n_valid += sc["valid_json"]; n_abst += sc["abstained"]
        del cache
    n = max(1, len(abst_eps))
    out = {"tag": tag, "n_negative_windows": len(abst_eps), "valid_json": round(n_valid / n, 4), "abstention_rate": round(n_abst / n, 4), "sec": round(time.time() - t0, 1)}
    log("EVAL_ABST_CONTIG", tag, json.dumps(out))
    return out


# ---------------------------------------------------------------------------
# 3. Main Stage 2B Runner (Arm 3a + Arm 3b on E2B, then Arm 4 on Gemma-4 E4B)
# ---------------------------------------------------------------------------
def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["arm3", "arm4", "all"], default="all")
    args = ap.parse_args()

    random.seed(20261125)
    np.random.seed(20261125)
    torch.manual_seed(20261125)

    e2b_id = os.environ.get("KVHAWK_E2B_MODEL", "google/gemma-4-e2b-it-qat-q4_0-unquantized")
    e4b_id = os.environ.get("KVHAWK_E4B_MODEL", "google/gemma-4-e4b-it-qat-q4_0-unquantized")
    log(f"Stage 2B starting (part={args.part}) | gpu={torch.cuda.get_device_name(0)} | e2b={e2b_id} | e4b={e4b_id}")

    from huggingface_hub import snapshot_download
    e2b_dir = snapshot_download(e2b_id, local_files_only=False)
    tk = Tokenizer.from_file(f"{e2b_dir}/tokenizer.json")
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
    val_qa = S2A.synthesize_qa_episodes(s1_val, s1_bank, tk, n_target=40, seed=202, prefix_tag="val")
    train_qa = S2A.synthesize_qa_episodes(s1_train, s1_bank, tk, n_target=200, seed=101, prefix_tag="train")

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

    # Exact Strike-2 SFT & ORPO pools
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

    orpo_pool: list[tuple[str, dict]] = []
    s1_w = {"kvlayer_override_conflict": 5, "zero_stem_semantic": 5, "multi_hop_chain": 3, "exact_needle_precision": 2}
    for ep in s1_train:
        for _ in range(s1_w.get(ep["archetype"], 1)):
            orpo_pool.append(("s1", ep))
    s2_w = {"mined_bare_symbol": 2, "mined_conceptual_nl": 2, "mined_kvlayer_conflict": 3, "mined_abstention_negative": 3}
    for ep in s2_train:
        for _ in range(s2_w.get(ep["archetype"], 1)):
            orpo_pool.append(("s2", ep))
    rng.shuffle(orpo_pool)

    report: dict[str, Any] = {
        "stage": "stage2b_hunt2_arm3_unfrozen_and_arm4_e4b",
        "gpu": torch.cuda.get_device_name(0),
        "hunt2_arm3a_e2b_unfrozen_paged": {},
        "hunt2_arm3b_e2b_unfrozen_contiguous": {},
        "hunt2_arm4_gemma4_e4b_l24_41": {},
    }

    rep_path = OUT / (f"stage2b_{args.part}_results.json" if args.part != "all" else "stage2b_results.json")

    def save_rep():
        report["wall_s"] = round(time.time() - T0, 1)
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # =======================================================================
    # PART 1: Hunt 2 Arm 3a & 3b — E2B Full Unfrozen Control (L0..L34 LoRA!)
    # Explicit minimum step floor: 160 SFT x bs=4 (640 eps) + 60 ORPO x (2 ORPO + 1 SFT)
    # =======================================================================
    ARM3_SFT_STEPS = 160
    ARM3_SFT_BS = 4
    ARM3_ORPO_STEPS = 60
    probe_key = sorted(token_seqs)[0]

    if args.part in ("arm3", "all"):
        model = AutoModelForCausalLM.from_pretrained(e2b_dir, dtype=torch.bfloat16, device_map={"": 0})
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        base_snap_all = S2A.snapshot_layers(model, start_li=0)
        tm_e2b = YD.get_text_model(model)
        hd_e2b = int(tm_e2b.layers[4].self_attn.head_dim)
        nope_e2b = torch.ones((hd_e2b,), dtype=torch.bool, device="cuda")

        probe_ids = torch.tensor([[bos_id] + token_seqs[probe_key][:128]], dtype=torch.long, device="cuda")
        fp_b = S2.extract_batched_l14_features(model, probe_ids, torch.ones_like(probe_ids), nope_e2b, return_kv=True)
        k14_before = fp_b["kv_global_pre"][14][0].clone().cpu()
        v14_before = fp_b["kv_global_pre"][14][1].clone().cpu()

        q_proj_0 = tm_e2b.layers[0].self_attn.q_proj
        lin_sfx = r"\.linear" if hasattr(q_proj_0, "linear") else ""
        all_layers_rx = rf".*language_model\.layers\.([0-9]|[12][0-9]|3[0-4])\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj)){lin_sfx}$"

        for arm_tag in ("arm3a_paged", "arm3b_contiguous"):
            log(f"\n=== HUNT 2 {arm_tag.upper()} (E2B L0..L34 Unfrozen LoRA | floor={ARM3_SFT_STEPS} SFT x bs={ARM3_SFT_BS} + {ARM3_ORPO_STEPS} ORPO) ===")
            S2A.restore_layers(model, base_snap_all)
            torch.cuda.empty_cache()

            lcfg_all = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=all_layers_rx)
            pm = get_peft_model(model, lcfg_all)
            trainable = [(n, p) for n, p in pm.named_parameters() if p.requires_grad]
            n_l0_14_tr = sum(1 for n, _ in trainable if any(f".layers.{i}." in n for i in range(15)))
            log(f"  Attached FULL L0..L34 LoRA: {len(trainable)} total tensors ({n_l0_14_tr} in L0..L14!)")

            opt = torch.optim.AdamW([p for _, p in trainable], lr=6.0e-5, betas=(0.9, 0.999), weight_decay=0.04)
            pm.train()
            t_a3 = time.time()
            rng_a = random.Random(20261125)

            def _ce_fn(cseqs_in, p_ids_in, t_ids_in):
                if arm_tag == "arm3a_paged":
                    return arm3a_independent_unfrozen_ce(pm, hdr_ids, cseqs_in, p_ids_in, t_ids_in, bos_id=bos_id)
                else:
                    return arm3b_contiguous_unfrozen_ce(pm, hdr_ids, cseqs_in, p_ids_in, t_ids_in)

            # Stage 1: SFT
            for step in range(ARM3_SFT_STEPS):
                lr = 6.0e-5 * ((step + 1) / 16.0 if step < 16 else (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * (step - 16) / max(1, ARM3_SFT_STEPS - 16)))))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
                l_acc = 0.0
                for j in range(ARM3_SFT_BS):
                    kind, raw_item = sft_pool[(step * ARM3_SFT_BS + j) % len(sft_pool)]
                    if kind == "s1_qa":
                        cands_q = list(raw_item["candidates"][:24]); rng_a.shuffle(cands_q)
                        cseqs_i = [token_seqs[f"s1:{c['bank_idx']}"] for c in cands_q]
                        p_ids = tk.encode(f"\n--- END ARCHIVE ---\nQuestion: {raw_item['query']}{C_POST}", add_special_tokens=False).ids
                        t_ids = tk.encode(raw_item["answer"], add_special_tokens=False).ids[:31] + [turn_end_id]
                    else:
                        item = S2A.augment_selector_episode(raw_item, rng_a)
                        pref = "s1" if kind == "s1_sel" else "s2"
                        cseqs_i = [token_seqs[f"{pref}:{c['bank_idx']}"] for c in item["candidates"][:24]]
                        p_ids = tk.encode(S2A.build_selector_prompt(item, allow_abstain=(kind == "s2_sel")), add_special_tokens=False).ids
                        t_ids = tk.encode(item["target_json_tail"], add_special_tokens=False).ids[:63] + [turn_end_id]
                    loss_s, _ = _ce_fn(cseqs_i, p_ids, t_ids)
                    l_acc += float(loss_s.item())
                    (loss_s / ARM3_SFT_BS).backward()
                    del loss_s
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
                opt.step()
                if step % 20 == 0:
                    torch.cuda.empty_cache()
                if step == 0 or step % 10 == 0 or step == ARM3_SFT_STEPS - 1:
                    log(f"  {arm_tag} SFT step={step}/{ARM3_SFT_STEPS} loss={l_acc/ARM3_SFT_BS:.4f}")

            # Stage 2: ORPO + SFT Anchor Replay
            opt_o = torch.optim.AdamW([p for _, p in trainable], lr=2.0e-5, betas=(0.9, 0.999), weight_decay=0.04)
            for step in range(ARM3_ORPO_STEPS):
                lr = 2.0e-5 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, ARM3_ORPO_STEPS))))
                for pg in opt_o.param_groups:
                    pg["lr"] = lr
                opt_o.zero_grad(set_to_none=True)
                o_acc = 0.0
                for j in range(2):
                    src_t, raw_ep = orpo_pool[(step * 2 + j) % len(orpo_pool)]
                    ep = S2A.augment_selector_episode(raw_ep, rng_a)
                    cseqs_i = [token_seqs[f"{src_t}:{c['bank_idx']}"] for c in ep["candidates"][:24]]
                    p_ids = tk.encode(S2A.build_selector_prompt(ep, allow_abstain=(src_t == "s2")), add_special_tokens=False).ids
                    w_ids = tk.encode(ep["target_json_tail"], add_special_tokens=False).ids[:63] + [turn_end_id]
                    l_ids = tk.encode(ep["rejected_json_tail"], add_special_tokens=False).ids[:63] + [turn_end_id]
                    loss_w, _ = _ce_fn(cseqs_i, p_ids, w_ids)
                    ce_w = float(loss_w.item()); o_acc += ce_w
                    with torch.no_grad():
                        ce_l = float(_ce_fn(cseqs_i, p_ids, l_ids)[0].item())
                    cw, cl = max(ce_w, 0.08), max(ce_l, 0.08)
                    uw = -cw - math.log(max(1.0 - math.exp(-cw), 1e-12))
                    ul = -cl - math.log(max(1.0 - math.exp(-cl), 1e-12))
                    margin = uw - ul
                    if margin > 3.5:
                        (loss_w / 2.0).backward()
                    else:
                        p_err = 1.0 / (1.0 + math.exp(max(min(margin, 40.0), -40.0)))
                        c_pos = 1.0 + 0.40 * p_err / max(1.0 - math.exp(-cw), 1e-12)
                        c_neg = min(0.40 * p_err / max(1.0 - math.exp(-cl), 1e-12), 0.70 * c_pos)
                        (loss_w * (c_pos / 2.0)).backward()
                        if c_neg > 1e-8:
                            loss_l, _ = _ce_fn(cseqs_i, p_ids, l_ids)
                            (-loss_l * (c_neg / 2.0)).backward()
                            del loss_l
                    del loss_w
                kind, raw_item = sft_pool[step % len(sft_pool)]
                if kind != "s1_qa":
                    item = S2A.augment_selector_episode(raw_item, rng_a)
                    pref = "s1" if kind == "s1_sel" else "s2"
                    cseqs_i = [token_seqs[f"{pref}:{c['bank_idx']}"] for c in item["candidates"][:24]]
                    p_ids = tk.encode(S2A.build_selector_prompt(item, allow_abstain=(kind == "s2_sel")), add_special_tokens=False).ids
                    t_ids = tk.encode(item["target_json_tail"], add_special_tokens=False).ids[:63] + [turn_end_id]
                    loss_s, _ = _ce_fn(cseqs_i, p_ids, t_ids)
                    (loss_s * 0.35).backward()
                    del loss_s
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
                opt_o.step()
                if step % 15 == 0:
                    torch.cuda.empty_cache()
                if step == 0 or step % 10 == 0 or step == ARM3_ORPO_STEPS - 1:
                    log(f"  {arm_tag} ORPO step={step}/{ARM3_ORPO_STEPS} ce_w={o_acc/2:.4f}")

            merged_a3 = pm.merge_and_unload()
            merged_a3.eval()
            fp_a3 = S2.extract_batched_l14_features(merged_a3, probe_ids, torch.ones_like(probe_ids), nope_e2b, return_kv=True)
            k14_mut = float((fp_a3["kv_global_pre"][14][0].cpu() - k14_before).abs().max().item())
            v14_mut = float((fp_a3["kv_global_pre"][14][1].cpu() - v14_before).abs().max().item())
            log(f"  {arm_tag} L0..L14 MUTATION (expected > 0): k14_max_abs_diff={k14_mut:.5f} v14_max_abs_diff={v14_mut:.5f}")

            if arm_tag == "arm3a_paged":
                eval_keys = {}
                for ep in val_sel_64:
                    for c in ep["candidates"][:24]:
                        eval_keys[f"s1:{c['bank_idx']}"] = token_seqs[f"s1:{c['bank_idx']}"]
                for ep in s2_abst_val:
                    for c in ep["candidates"][:24]:
                        eval_keys[f"s2:{c['bank_idx']}"] = token_seqs[f"s2:{c['bank_idx']}"]
                for qa in val_qa:
                    for c in qa["candidates"][:24]:
                        eval_keys[f"s1:{c['bank_idx']}"] = token_seqs[f"s1:{c['bank_idx']}"]
                for pool in live_pools:
                    for c in pool["candidates"][:24]:
                        k = f"live:{pool['id']}:{c['bid']}"
                        eval_keys[k] = token_seqs[k]
                hdr_kv_3a, blk_kv_3a = S2A.build_frozen_l14_bank(merged_a3, hdr_ids, eval_keys, bos_id=bos_id, batch_size=24)
                ev64 = S2A.eval_unseen64(merged_a3, tk, vidx, hdr_kv_3a, blk_kv_3a, val_sel_64, tag="hunt2_arm3a_unfrozen_paged")
                ev_qa = S2A.eval_bench_b_qa(merged_a3, tk, hdr_kv_3a, blk_kv_3a, val_qa, eos_ids, tag="hunt2_arm3a_unfrozen_paged")
                ev_live = S2A.eval_live_100m_pools(merged_a3, tk, vidx, hdr_kv_3a, blk_kv_3a, live_pools, s2_abst_val, tag="hunt2_arm3a_unfrozen_paged")
                del hdr_kv_3a, blk_kv_3a
                report["hunt2_arm3a_e2b_unfrozen_paged"] = {
                    "training_config": {"sft_steps": ARM3_SFT_STEPS, "sft_bs": ARM3_SFT_BS, "orpo_steps": ARM3_ORPO_STEPS, "n_trainable_tensors": len(trainable), "n_l0_14_tensors": n_l0_14_tr, "train_sec": round(time.time() - t_a3, 1)},
                    "l0_14_mutation": {"k14_max_abs_diff": round(k14_mut, 5), "v14_max_abs_diff": round(v14_mut, 5), "breaks_nvme_archive": True},
                    "unseen64": ev64, "bench_b_qa": ev_qa, "live_100m_pools": ev_live,
                }
            else:
                ev64 = eval_unseen64_contiguous_bf16(merged_a3, tk, vidx, hdr_ids, token_seqs, val_sel_64, tag="hunt2_arm3b_unfrozen_contiguous")
                ev_abs = eval_abstention_contiguous_bf16(merged_a3, tk, vidx, hdr_ids, token_seqs, s2_abst_val, tag="hunt2_arm3b_unfrozen_contiguous")
                report["hunt2_arm3b_e2b_unfrozen_contiguous"] = {
                    "training_config": {"sft_steps": ARM3_SFT_STEPS, "sft_bs": ARM3_SFT_BS, "orpo_steps": ARM3_ORPO_STEPS, "n_trainable_tensors": len(trainable), "n_l0_14_tensors": n_l0_14_tr, "train_sec": round(time.time() - t_a3, 1)},
                    "l0_14_mutation": {"k14_max_abs_diff": round(k14_mut, 5), "v14_max_abs_diff": round(v14_mut, 5), "breaks_nvme_archive": True},
                    "unseen64": ev64, "abstention_neg24": ev_abs,
                }
            save_rep()
            model = merged_a3

        del model, base_snap_all
        gc.collect()
        torch.cuda.empty_cache()

    if args.part not in ("arm4", "all"):
        log("STAGE2B_COMPLETE:", str(rep_path), f"wall_s={report['wall_s']}")
        return

    # =======================================================================
    # PART 2: Hunt 2 Arm 4 — Backbone Scaling: Gemma-4 E4B (`L24..L41` Only, `0.0` `L0..L23` Drift!)
    # Explicit minimum step floor: 180 SFT x bs=6 (1,080 eps) + 80 ORPO x (4 ORPO + 2 SFT)
    # =======================================================================
    E4B_SFT_STEPS = 180
    E4B_SFT_BS = 6
    E4B_ORPO_STEPS = 80
    log(f"\n=== PART 2: Hunt 2 Arm 4 — Gemma-4 E4B ({e4b_id}) L24..L41 Only | floor={E4B_SFT_STEPS} SFT x bs={E4B_SFT_BS} + {E4B_ORPO_STEPS} ORPO ===")
    e4b_dir = snapshot_download(e4b_id, local_files_only=False)
    e4b_tk = Tokenizer.from_file(f"{e4b_dir}/tokenizer.json")
    e4b_vidx = SGS.VocabPrefixIndex.from_tokenizer(e4b_tk)
    e4b_bos = int(e4b_tk.token_to_id("<bos>") or 2)
    e4b_turn_end = int(e4b_tk.token_to_id("<turn|>") or 106)
    e4b_eos_ids = set(e4b_vidx.eos_ids) | {e4b_turn_end}
    e4b_hdr_ids = [e4b_bos] + e4b_tk.encode(f"{C_PRE}Answer concisely using the code archive below.\n--- ARCHIVE ---\n", add_special_tokens=False).ids

    e4b = AutoModelForCausalLM.from_pretrained(e4b_dir, dtype=torch.bfloat16, device_map={"": 0})
    e4b.eval()
    for p in e4b.parameters():
        p.requires_grad_(False)
    tm4 = YD.get_text_model(e4b)
    tc4 = tm4.config
    kv_split4 = YD.get_kv_split_index(e4b)
    n_layers4 = int(tc4.num_hidden_layers)
    globs4 = [li for li in range(kv_split4) if tc4.layer_types[li] == "full_attention"]
    hd4 = int(tm4.layers[globs4[0]].self_attn.head_dim)
    h_kv4 = int(tm4.layers[globs4[0]].self_attn.k_proj.out_features) // hd4
    log(f"Loaded E4B | layers={n_layers4} kv_split={kv_split4} global_below={globs4} H_kv={h_kv4} D={hd4} | est 3-bit KV = {len(globs4)*h_kv4*390} B/tok")

    # Verify tokenizer parity (E2B and E4B share Gemma-4 262K SentencePiece vocab!)
    base_snap_e4b = S2A.snapshot_layers(e4b, start_li=kv_split4)
    nope4 = torch.ones((hd4,), dtype=torch.bool, device="cuda")
    probe_e4b = torch.tensor([[e4b_bos] + token_seqs[probe_key][:128]], dtype=torch.long, device="cuda")
    fp4_before = S2.extract_batched_l14_features(e4b, probe_e4b, torch.ones_like(probe_e4b), nope4, return_kv=True)
    last_g4 = globs4[-1]  # L23
    k23_before = fp4_before["kv_global_pre"][last_g4][0].clone().cpu()
    v23_before = fp4_before["kv_global_pre"][last_g4][1].clone().cpu()

    # Compact 4-bit per-token CPU storage for E4B blk_kv4 (cuts 11,174-block host RAM from ~85 GB -> ~21 GB!)
    def _pack_i4_cpu(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (H_kv, L, D) on GPU
        xf = x.float()
        sc = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
        q = (torch.round(xf / sc).clamp(-7, 7).to(torch.int16) + 8).to(torch.uint8)
        packed = (q[..., 0::2] << 4) | q[..., 1::2]
        return packed.cpu().contiguous(), sc.to(torch.float16).cpu().contiguous()

    def _unpack_i4_gpu(pkg: tuple[torch.Tensor, torch.Tensor], device: torch.device) -> torch.Tensor:
        p = pkg[0].to(device=device, non_blocking=True)
        sc = pkg[1].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        hi = ((p >> 4).to(torch.bfloat16) - 8.0)
        lo = ((p & 0x0F).to(torch.bfloat16) - 8.0)
        out = torch.empty(p.shape[:-1] + (p.shape[-1] * 2,), dtype=torch.bfloat16, device=device)
        out[..., 0::2] = hi
        out[..., 1::2] = lo
        return out * sc

    @torch.no_grad()
    def build_e4b_bank_i4(m4, h_ids, seqs_dict, b_id, batch_size=12):
        dev = next(YD.get_text_model(m4).parameters()).device
        h_t = torch.tensor([h_ids], dtype=torch.long, device=dev)
        out_h = S2.extract_batched_l14_features(m4, h_t, torch.ones_like(h_t), nope4, return_kv=True)
        h_kv = {li: (out_h["kv_global_pre"][li][0][0].cpu().contiguous(), out_h["kv_global_pre"][li][1][0].cpu().contiguous()) for li in globs4}
        keys = sorted(seqs_dict.keys(), key=lambda k: len(seqs_dict[k]))
        b_kv = {}
        t_enc = time.time()
        for s0 in range(0, len(keys), batch_size):
            grp = keys[s0 : s0 + batch_size]
            seqs = [[b_id] + list(seqs_dict[k][:511]) for k in grp]
            max_l = max(len(s) for s in seqs)
            inp = torch.zeros((len(grp), max_l), dtype=torch.long, device=dev)
            msk = torch.zeros((len(grp), max_l), dtype=torch.long, device=dev)
            for ri, s in enumerate(seqs):
                inp[ri, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                msk[ri, : len(s)] = 1
            res = S2.extract_batched_l14_features(m4, inp, msk, nope4, return_kv=True)
            for ri, k in enumerate(grp):
                ln = len(seqs[ri])
                b_kv[k] = {
                    li: (
                        _pack_i4_cpu(res["kv_global_pre"][li][0][ri, :, 1:ln, :]),
                        _pack_i4_cpu(res["kv_global_pre"][li][1][ri, :, 1:ln, :]),
                    )
                    for li in globs4
                }
            if (s0 // batch_size) % 100 == 0 or s0 + batch_size >= len(keys):
                log(f"  E4B pre-encoded {min(len(keys), s0 + batch_size)}/{len(keys)} blocks (i4-packed, {time.time() - t_enc:.1f}s)")
        return h_kv, b_kv

    @torch.no_grad()
    def page_e4b_cache(m4, h_kv, b_kv, ckeys):
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
        tm_m = YD.get_text_model(m4)
        dev = next(tm_m.parameters()).device
        tot_len = int(h_kv[globs4[0]][0].shape[1]) + sum(int(b_kv[k][globs4[0]][0][0].shape[1]) for k in ckeys)
        cache = TTQ.PreallocTurboQuantKVCache(m4, k_mse_bits=2, v_mse_bits=3, max_seq_len=tot_len + 1280)
        pos_ids = torch.arange(0, tot_len, dtype=torch.long, device=dev).unsqueeze(0)
        dummy_h = torch.empty((1, tot_len, 1), dtype=torch.bfloat16, device=dev)
        cos_f, sin_f = tm_m.rotary_emb(dummy_h, pos_ids, "full_attention")
        for li in globs4:
            ks = [h_kv[li][0].to(device=dev, dtype=torch.bfloat16)] + [_unpack_i4_gpu(b_kv[k][li][0], dev) for k in ckeys]
            vs = [h_kv[li][1].to(device=dev, dtype=torch.bfloat16)] + [_unpack_i4_gpu(b_kv[k][li][1], dev) for k in ckeys]
            k_pre = torch.cat(ks, dim=1).unsqueeze(0)
            v_all = torch.cat(vs, dim=1).unsqueeze(0)
            k_rot = apply_rotary_pos_emb(k_pre.transpose(1, 2), cos_f, sin_f, unsqueeze_dim=2).transpose(1, 2)
            cache.update(li, k_rot, v_all)
        cache.seq_len = tot_len
        return cache

    # Monkey-patch S2A.page_episode_into_triton_cache ONLY during E4B phase so all S2A evaluators work seamlessly!
    _orig_page_fn = S2A.page_episode_into_triton_cache
    S2A.page_episode_into_triton_cache = page_e4b_cache

    log(f"Pre-encoding {len(token_seqs)} unique blocks through frozen E4B L0..L{kv_split4-1} (4-bit host RAM packed)...")
    hdr_kv4, blk_kv4 = build_e4b_bank_i4(e4b, e4b_hdr_ids, token_seqs, b_id=e4b_bos, batch_size=12)
    gc.collect()
    torch.cuda.empty_cache()

    # Measure Base E4B K23/V23 cos_sim (first 8 val episodes) + Base E4B Contiguous vs 3-Bit Paged unseen64!
    k23_cos_list, v23_cos_list = [], []
    for ep in val_sel_64[:8]:
        cands = ep["candidates"][:24]
        ckeys = [f"s1:{c['bank_idx']}" for c in cands]
        cseqs = [token_seqs[k] for k in ckeys]
        _, full_pre4, spans4, _ = H1.run_contiguous_l0_14(e4b, e4b_hdr_ids, cseqs)
        gb = set(int(b) for b in ep["gold_bids"])
        gi = next((i for i, c in enumerate(cands) if int(c["bid"]) in gb), 0)
        a, b = spans4[gi]
        k23_p = _unpack_i4_gpu(blk_kv4[ckeys[gi]][last_g4][0], torch.device("cuda")).cpu()
        v23_p = _unpack_i4_gpu(blk_kv4[ckeys[gi]][last_g4][1], torch.device("cuda")).cpu()
        k23_cos_list.append(F.cosine_similarity(k23_p.float(), full_pre4[last_g4][0][:, a:b, :].float(), dim=-1).mean().item())
        v23_cos_list.append(F.cosine_similarity(v23_p.float(), full_pre4[last_g4][1][:, a:b, :].float(), dim=-1).mean().item())
        del full_pre4
    e4b_k23_cos = round(float(np.mean(k23_cos_list)), 4)
    e4b_v23_cos = round(float(np.mean(v23_cos_list)), 4)
    log(f"BASE_E4B TENSOR_DIFF: K{last_g4}_cos_sim={e4b_k23_cos} V{last_g4}_cos_sim={e4b_v23_cos}")

    base_e4b_contig = eval_unseen64_contiguous_bf16(e4b, e4b_tk, e4b_vidx, e4b_hdr_ids, token_seqs, val_sel_64, tag="base_e4b_contiguous_bf16")
    base_e4b_paged = S2A.eval_unseen64(e4b, e4b_tk, e4b_vidx, hdr_kv4, blk_kv4, val_sel_64, tag="base_e4b_paged_3bit")

    # Attach strictly L24..L41 LoRA on E4B (0 L0..L23 tensors!)
    layer_nums4 = "|".join(str(i) for i in range(kv_split4, n_layers4))
    q_proj_24 = tm4.layers[kv_split4].self_attn.q_proj
    lin_sfx4 = r"\.linear" if hasattr(q_proj_24, "linear") else ""
    rx4 = rf".*language_model\.layers\.({layer_nums4})\.(self_attn\.(q_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj)){lin_sfx4}$"
    lcfg4 = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=rx4)
    peft4 = get_peft_model(e4b, lcfg4)
    tr4 = [(n, p) for n, p in peft4.named_parameters() if p.requires_grad]
    assert not any(f".layers.{i}." in n for n, _ in tr4 for i in range(kv_split4)), "Leaked frozen E4B L0..L23 param!"
    log(f"Attached STRICTLY E4B L{kv_split4}..L{n_layers4-1} LoRA: {len(tr4)} tensors, 0 L0..L{kv_split4-1} params")

    opt4 = torch.optim.AdamW([p for _, p in tr4], lr=8.0e-5, betas=(0.9, 0.999), weight_decay=0.04)
    peft4.train()
    t_e4b = time.time()
    rng4 = random.Random(20261125)
    for step in range(E4B_SFT_STEPS):
        lr = 8.0e-5 * ((step + 1) / 16.0 if step < 16 else (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * (step - 16) / max(1, E4B_SFT_STEPS - 16)))))
        for pg in opt4.param_groups:
            pg["lr"] = lr
        opt4.zero_grad(set_to_none=True)
        l_acc = 0.0
        for j in range(E4B_SFT_BS):
            kind, raw_item = sft_pool[(step * E4B_SFT_BS + j) % len(sft_pool)]
            if kind == "s1_qa":
                cands_q = list(raw_item["candidates"][:24]); rng4.shuffle(cands_q)
                ckeys = [f"s1:{c['bank_idx']}" for c in cands_q]
                p_ids = e4b_tk.encode(f"\n--- END ARCHIVE ---\nQuestion: {raw_item['query']}{C_POST}", add_special_tokens=False).ids
                t_ids = e4b_tk.encode(raw_item["answer"], add_special_tokens=False).ids[:31] + [e4b_turn_end]
            else:
                item = S2A.augment_selector_episode(raw_item, rng4)
                pref = "s1" if kind == "s1_sel" else "s2"
                ckeys = [f"{pref}:{c['bank_idx']}" for c in item["candidates"][:24]]
                p_ids = e4b_tk.encode(S2A.build_selector_prompt(item, allow_abstain=(kind == "s2_sel")), add_special_tokens=False).ids
                t_ids = e4b_tk.encode(item["target_json_tail"], add_special_tokens=False).ids[:63] + [e4b_turn_end]
            cache_s = S2A.page_episode_into_triton_cache(peft4, hdr_kv4, blk_kv4, ckeys)
            loss_s, _ = S2A.episode_upper_ce(peft4, cache_s, p_ids, t_ids, train_start_layer=kv_split4)
            l_acc += float(loss_s.item())
            (loss_s / E4B_SFT_BS).backward()
            del cache_s, loss_s
        torch.nn.utils.clip_grad_norm_([p for _, p in tr4], 1.0)
        opt4.step()
        if step % 20 == 0:
            torch.cuda.empty_cache()
        if step in (0, 45, 90, 135, E4B_SFT_STEPS - 1):
            log(f"  E4B_L24_41 SFT step={step}/{E4B_SFT_STEPS} loss={l_acc/E4B_SFT_BS:.4f}")

    # Stage 2: ORPO + 35% SFT Replay on E4B L24..L41
    opt4_o = torch.optim.AdamW([p for _, p in tr4], lr=2.2e-5, betas=(0.9, 0.999), weight_decay=0.05)
    for step in range(E4B_ORPO_STEPS):
        lr = 2.2e-5 * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, E4B_ORPO_STEPS))))
        for pg in opt4_o.param_groups:
            pg["lr"] = lr
        opt4_o.zero_grad(set_to_none=True)
        o_acc = 0.0
        for j in range(4):
            src_t, raw_ep = orpo_pool[(step * 4 + j) % len(orpo_pool)]
            ep = S2A.augment_selector_episode(raw_ep, rng4)
            ckeys = [f"{src_t}:{c['bank_idx']}" for c in ep["candidates"][:24]]
            p_ids = e4b_tk.encode(S2A.build_selector_prompt(ep, allow_abstain=(src_t == "s2")), add_special_tokens=False).ids
            w_ids = e4b_tk.encode(ep["target_json_tail"], add_special_tokens=False).ids[:63] + [e4b_turn_end]
            l_ids = e4b_tk.encode(ep["rejected_json_tail"], add_special_tokens=False).ids[:63] + [e4b_turn_end]
            cache = S2A.page_episode_into_triton_cache(peft4, hdr_kv4, blk_kv4, ckeys)
            snap_c = cache.snapshot_state()
            loss_w, _ = S2A.episode_upper_ce(peft4, cache, p_ids, w_ids, train_start_layer=kv_split4)
            ce_w = float(loss_w.item()); o_acc += ce_w
            cache.restore_state(snap_c)
            with torch.no_grad():
                ce_l = float(S2A.episode_upper_ce(peft4, cache, p_ids, l_ids, train_start_layer=kv_split4)[0].item())
            cw, cl = max(ce_w, 0.08), max(ce_l, 0.08)
            uw = -cw - math.log(max(1.0 - math.exp(-cw), 1e-12))
            ul = -cl - math.log(max(1.0 - math.exp(-cl), 1e-12))
            margin = uw - ul
            if margin > 3.5:
                (loss_w / 4.0).backward()
            else:
                p_err = 1.0 / (1.0 + math.exp(max(min(margin, 40.0), -40.0)))
                c_pos = 1.0 + 0.40 * p_err / max(1.0 - math.exp(-cw), 1e-12)
                c_neg = min(0.40 * p_err / max(1.0 - math.exp(-cl), 1e-12), 0.70 * c_pos)
                (loss_w * (c_pos / 4.0)).backward()
                if c_neg > 1e-8:
                    cache.restore_state(snap_c)
                    loss_l, _ = S2A.episode_upper_ce(peft4, cache, p_ids, l_ids, train_start_layer=kv_split4)
                    (-loss_l * (c_neg / 4.0)).backward()
                    del loss_l
            del cache, loss_w
        for j in range(2):
            kind, raw_item = sft_pool[(step * 2 + j) % len(sft_pool)]
            if kind == "s1_qa":
                cands_q = list(raw_item["candidates"][:24]); rng4.shuffle(cands_q)
                ckeys = [f"s1:{c['bank_idx']}" for c in cands_q]
                p_ids = e4b_tk.encode(f"\n--- END ARCHIVE ---\nQuestion: {raw_item['query']}{C_POST}", add_special_tokens=False).ids
                t_ids = e4b_tk.encode(raw_item["answer"], add_special_tokens=False).ids[:31] + [e4b_turn_end]
            else:
                item = S2A.augment_selector_episode(raw_item, rng4)
                pref = "s1" if kind == "s1_sel" else "s2"
                ckeys = [f"{pref}:{c['bank_idx']}" for c in item["candidates"][:24]]
                p_ids = e4b_tk.encode(S2A.build_selector_prompt(item, allow_abstain=(kind == "s2_sel")), add_special_tokens=False).ids
                t_ids = e4b_tk.encode(item["target_json_tail"], add_special_tokens=False).ids[:63] + [e4b_turn_end]
            cache_s = S2A.page_episode_into_triton_cache(peft4, hdr_kv4, blk_kv4, ckeys)
            loss_s, _ = S2A.episode_upper_ce(peft4, cache_s, p_ids, t_ids, train_start_layer=kv_split4)
            (loss_s * (0.35 / 2.0)).backward()
            del cache_s, loss_s
        torch.nn.utils.clip_grad_norm_([p for _, p in tr4], 1.0)
        opt4_o.step()
        if step % 15 == 0:
            torch.cuda.empty_cache()
        if step in (0, 40, E4B_ORPO_STEPS - 1):
            log(f"  E4B_L24_41 ORPO step={step}/{E4B_ORPO_STEPS} ce_w={o_acc/4:.4f}")

    # Export raw E4B L24..L41 adapter + sweep merge scales {0.8x, 0.9x, 1.0x} + bit-exact zero-drift proof!
    raw_e4b_dir = OUT / "adapter_kvhawk_e4b_l24_41_raw"
    peft4.save_pretrained(str(raw_e4b_dir))
    info4 = TTQ.validate_l15_34_selector_adapter(raw_e4b_dir, kv_split=kv_split4)
    assert info4["n_l0_14_keys"] == 0
    _ = peft4.unload()
    S2A.restore_layers(e4b, base_snap_e4b)
    torch.cuda.empty_cache()

    e4b_sweep = {}
    best_sc = 1.0; best_f1 = -1.0; best_u64 = None; best_dir = raw_e4b_dir
    for sc in (0.8, 0.9, 1.0):
        sdir = OUT / f"adapter_kvhawk_e4b_l24_41_{str(sc).replace('.', 'p')}x"
        sdir.mkdir(parents=True, exist_ok=True)
        cfg = json.loads((raw_e4b_dir / "adapter_config.json").read_text(encoding="utf-8"))
        tensors = {}
        with safe_open(str(raw_e4b_dir / "adapter_model.safetensors"), framework="pt") as fh:
            for k in fh.keys():
                t = fh.get_tensor(k)
                if ".lora_B." in k and abs(sc - 1.0) > 1e-6:
                    t = (t.float() * float(sc)).to(t.dtype).contiguous()
                tensors[k] = t
        save_file(tensors, str(sdir / "adapter_model.safetensors"))
        (sdir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        S2A.restore_layers(e4b, base_snap_e4b)
        TTQ.load_and_merge_l15_34_selector_adapter(e4b, sdir)
        ev64 = S2A.eval_unseen64(e4b, e4b_tk, e4b_vidx, hdr_kv4, blk_kv4, val_sel_64, tag=f"e4b_l24_41_{sc}x")
        ev_ab = S2A.eval_abstention_val(e4b, e4b_tk, e4b_vidx, hdr_kv4, blk_kv4, s2_abst_val, tag=f"e4b_l24_41_{sc}x")
        e4b_sweep[f"{sc}x"] = {"unseen64": ev64, "abstention_neg24": ev_ab}
        if float(ev64["bid_f1"]) > best_f1:
            best_f1 = float(ev64["bid_f1"]); best_sc = sc; best_u64 = ev64; best_dir = sdir

    # Final merge of winning E4B scale + exact zero-drift proof + full eval!
    S2A.restore_layers(e4b, base_snap_e4b)
    TTQ.load_and_merge_l15_34_selector_adapter(e4b, best_dir)
    e4b.eval()
    fp4_after = S2.extract_batched_l14_features(e4b, probe_e4b, torch.ones_like(probe_e4b), nope4, return_kv=True)
    k23_d = float((fp4_after["kv_global_pre"][last_g4][0].cpu() - k23_before).abs().max().item())
    v23_d = float((fp4_after["kv_global_pre"][last_g4][1].cpu() - v23_before).abs().max().item())
    assert k23_d == 0.0 and v23_d == 0.0, f"E4B L0..L23 DRIFT! k23={k23_d}, v23={v23_d}"
    log(f"ARM4_E4B_ZERO_DRIFT_PROOF: k{last_g4}={k23_d} v{last_g4}={v23_d}")

    e4b_qa = S2A.eval_bench_b_qa(e4b, e4b_tk, hdr_kv4, blk_kv4, val_qa, e4b_eos_ids, tag=f"e4b_l24_41_winner_{best_sc}x")
    e4b_live = S2A.eval_live_100m_pools(e4b, e4b_tk, e4b_vidx, hdr_kv4, blk_kv4, live_pools, s2_abst_val, tag=f"e4b_l24_41_winner_{best_sc}x")

    report["hunt2_arm4_gemma4_e4b_l24_41"] = {
        "model_id": e4b_id,
        "kv_split": kv_split4,
        "global_layers_below_split": globs4,
        "storage_bytes_per_tok_3bit": len(globs4) * h_kv4 * 390,
        "training_config": {"sft_steps": E4B_SFT_STEPS, "sft_bs": E4B_SFT_BS, "orpo_steps": E4B_ORPO_STEPS, "n_trainable_tensors": len(tr4), "train_sec": round(time.time() - t_e4b, 1)},
        "base_e4b_tensor_diff": {f"K{last_g4}_cos_sim": e4b_k23_cos, f"V{last_g4}_cos_sim": e4b_v23_cos},
        "base_e4b_contiguous_unseen64": base_e4b_contig,
        "base_e4b_paged_3bit_unseen64": base_e4b_paged,
        "zero_drift_proof": {f"k{last_g4}_max_abs_diff": k23_d, f"v{last_g4}_max_abs_diff": v23_d},
        "winning_scale": f"{best_sc}x",
        "scale_sweep": e4b_sweep,
        "unseen64": best_u64,
        "bench_b_qa": e4b_qa,
        "live_100m_pools": e4b_live,
    }
    save_rep()
    log("STAGE2B_COMPLETE:", str(OUT / "stage2b_results.json"), f"wall_s={report['wall_s']}")


if __name__ == "__main__":
    main()
