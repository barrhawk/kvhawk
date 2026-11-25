#!/usr/bin/env python3
"""Track 3: Sovereign `kvhawk-e2b-stitch-v1` Stitch-Native KV Compiler + Global-Only YaRN 64K Training & Eval.

Upgrades Gemma-4-E2B into a permanent, exported, SHA-256-verified independent-block KV compiler:
  1. Applies Global-Only YaRN (`factor=4.0`, `mscale=1+0.1*ln(4)`) ONLY to nonzero rotary dims of
     `full_attention_inv_freq` (`sliding_attention_inv_freq` stays 100.000% bitwise untouched!).
  2. Attaches full `L0..L34` LoRA (`r=16, alpha=32`) so `L0..L14` learns stitch-native boundary-invariant
     KV representations AND `L15..L34` learns calibrated selection, abstention, multi-hop reasoning,
     and 64K long-context verbatim needle retrieval.
  3. Multi-task curriculum with strict train/val isolation:
       - Independent-block `L0..L14 -> L15..L34` SFT (`s1_train`, `s2_train`, `train_qa`)
       - Memory-efficient `16K..64K` long-context needle QA replay (needle block gets full `L0..L14`
         gradients while detached train-only distractor blocks form a real `16K..64K` YaRN archive;
         peak VRAM < 15 GiB even at 64K!)
       - ORPO preference alignment + SFT + 64K needle anchor replay
  4. Exports permanent PEFT adapter `adapter_kvhawk_e2b_stitch_v1` (`adapter_config.json`,
     `adapter_model.safetensors`, `stitch_v1_manifest.json` with SHA-256).
  5. Evaluates end-to-end on REAL 3-bit TurboQuant Pre-RoPE KV (using Track 2 fused Triton paging!):
       - `unseen64` (4 archetypes), `neg24` abstention, `live_pools_s2` (48 pools), `Bench B` 40 QA
       - Canonical `4K / 12K / 32K / 64K` long-context needle QA (exact Hunt 3 needle eval protocol,
         100% disjoint from long-context training needles!).
"""
from __future__ import annotations

import gc
import hashlib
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
import selector_grammar_spec as SGS
import stage2_nope_kv_router as S2
import triton_turboquant_attn as TTQ
import stage2a_control_e_and_grpo as S2A
import stage2b_unfrozen_and_e4b as S2B

_ORIG_GET_TEXT_MODEL = YD.get_text_model


def _peft_safe_get_text_model(model: nn.Module) -> nn.Module:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return _ORIG_GET_TEXT_MODEL(base)


YD.get_text_model = _peft_safe_get_text_model

OUT = WDIR / "out_stitch_v1"
T0 = time.time()
C_PRE = "<|turn>user\n"
C_POST = "<turn|>\n<|turn>model\n"

_DEF_RE = re.compile(
    r"^\s*#define\s+([A-Z][A-Z0-9_]{4,44})\s+(0x[0-9a-fA-F]{2,12}|[1-9][0-9]{1,9}|\"[A-Za-z0-9_./:-]{3,32}\")\b",
    re.MULTILINE,
)
_PY_RE = re.compile(
    r"^\s*([A-Z][A-Z0-9_]{4,44})\s*=\s*([0-9]{2,8}|0x[0-9a-fA-F]{2,10}|['\"][A-Za-z0-9_./:-]{3,32}['\"])\s*(?:#.*)?$",
    re.MULTILINE,
)
_ENUM_RE = re.compile(
    r"^\s*([A-Z][A-Z0-9_]{5,44})\s*=\s*(0x[0-9a-fA-F]{1,10}|[1-9][0-9]{1,9})\s*,",
    re.MULTILINE,
)


def log(*a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    msg = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "stitch_v1.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def norm_ans(s: str) -> str:
    s = s.strip().strip("`\"'.,;:()[]{}")
    return re.sub(r"\s+", " ", s).strip()


def extract_needle_from_block(blk: dict, tk: Tokenizer) -> dict | None:
    txt = tk.decode(blk["token_ids"][:511], skip_special_tokens=False)
    m = _DEF_RE.search(txt) or _PY_RE.search(txt) or _ENUM_RE.search(txt)
    if m and len(m.group(2).strip()) >= 2:
        return {
            "sym": m.group(1),
            "val": m.group(2).strip(),
            "path": blk["rel_path"],
            "token_ids": list(blk["token_ids"][:511]),
        }
    return None


def build_canonical_eval_long_blocks(s1_bank: list[dict], tk: Tokenizer) -> tuple[list[dict], list[dict], set[str]]:
    """Exact Hunt-3 canonical 264-block 64K needle QA evaluation suite + excluded symbol set."""
    cand_long = [b for b in s1_bank if len(b["token_ids"]) >= 480]
    with_needle, without_needle = [], []
    seen_s0: set[str] = set()
    for b in cand_long:
        nd = extract_needle_from_block(b, tk)
        if nd and nd["sym"] not in seen_s0 and len(with_needle) < 8:
            seen_s0.add(nd["sym"])
            with_needle.append(b)
        else:
            without_needle.append(b)
    long_blocks = (with_needle + without_needle)[:264]
    if len(long_blocks) < 264:
        long_blocks = (long_blocks * ((264 // max(1, len(long_blocks))) + 1))[:264]

    eval_needles = []
    seen_eval = set()
    for i, b in enumerate(long_blocks):
        nd = extract_needle_from_block(b, tk)
        if nd and nd["sym"] not in seen_eval:
            seen_eval.add(nd["sym"])
            eval_needles.append({"blk_idx": i, **nd})
        if len(eval_needles) >= 8:
            break
    eval_paths = {b["rel_path"] for b in with_needle}
    return long_blocks, eval_needles, eval_paths


def build_train_only_long_needles(
    s1_train: list[dict],
    s1_bank: list[dict],
    tk: Tokenizer,
    excluded_syms: set[str],
    excluded_paths: set[str],
) -> tuple[list[dict], list[list[int]]]:
    """Build strictly train-only long-context needle items + distractor token pools (zero val/eval overlap)."""
    train_bidxs = sorted({c["bank_idx"] for ep in s1_train for c in ep["candidates"]})
    needles = []
    distractors = []
    seen_sym = set(excluded_syms)
    for bidx in train_bidxs:
        blk = s1_bank[bidx]
        if blk["rel_path"] in excluded_paths:
            continue
        toks = list(blk["token_ids"][:511])
        if len(toks) >= 300:
            distractors.append(toks)
        nd = extract_needle_from_block(blk, tk)
        if nd and nd["sym"] not in seen_sym:
            seen_sym.add(nd["sym"])
            needles.append(nd)
    return needles, distractors


@torch.no_grad()
def encode_detached_distractor_pool(
    model: nn.Module,
    hdr_ids: list[int],
    distractors: list[list[int]],
    bos_id: int,
    max_blocks: int = 140,
    batch_size: int = 16,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], list[dict[int, tuple[torch.Tensor, torch.Tensor]]]]:
    """Pre-encode detached Pre-RoPE K/V for train-only distractor blocks (refreshed periodically during training)."""
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]
    hd = int(tm.layers[global_lis[0]].self_attn.head_dim)
    device = next(tm.parameters()).device
    nope = torch.ones((hd,), dtype=torch.bool, device=device)

    was_train = model.training
    model.eval()
    ht = torch.tensor([hdr_ids], dtype=torch.long, device=device)
    ho = S2.extract_batched_l14_features(model, ht, torch.ones_like(ht), nope, return_kv=True)
    hdr_k = {li: ho["kv_global_pre"][li][0][0].detach().cpu().contiguous() for li in global_lis}
    hdr_v = {li: ho["kv_global_pre"][li][1][0].detach().cpu().contiguous() for li in global_lis}

    pool_blks: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = []
    sub = distractors[:max_blocks]
    for s0 in range(0, len(sub), batch_size):
        grp = [[bos_id] + list(x[:511]) for x in sub[s0 : s0 + batch_size]]
        ml = max(len(x) for x in grp)
        bt = torch.zeros((len(grp), ml), dtype=torch.long, device=device)
        bm = torch.zeros((len(grp), ml), dtype=torch.long, device=device)
        for ri, x in enumerate(grp):
            bt[ri, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            bm[ri, : len(x)] = 1
        bo = S2.extract_batched_l14_features(model, bt, bm, nope, return_kv=True)
        for ri, x in enumerate(grp):
            ln = len(x)
            entry = {}
            for li in global_lis:
                entry[li] = (
                    bo["kv_global_pre"][li][0][ri, :, 1:ln, :].detach().cpu().contiguous(),
                    bo["kv_global_pre"][li][1][ri, :, 1:ln, :].detach().cpu().contiguous(),
                )
            pool_blks.append(entry)
    if was_train:
        model.train()
    return hdr_k, hdr_v, pool_blks


def long_context_needle_ce(
    model: nn.Module,
    hdr_k: dict[int, torch.Tensor],
    hdr_v: dict[int, torch.Tensor],
    distractor_kvs: list[dict[int, tuple[torch.Tensor, torch.Tensor]]],
    needle_toks: list[int],
    prompt_ids: list[int],
    target_ids: list[int],
    bos_id: int,
    target_k_tokens: int,
    rng: random.Random,
) -> tuple[torch.Tensor, float]:
    """Differentiable 16K..64K needle QA step (<15 GiB VRAM!):
    - Needle block gets FULL `L0..L14` gradients!
    - Distractor blocks (`16K..64K`) are detached Pre-RoPE KV placed before & after the needle at random depth!
    - Global-Only YaRN RoPE is applied over the full stitched archive, then query+answer runs through `L0..L34`!
    """
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    sw = int(tc.sliding_window)
    device = next(tm.parameters()).device
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]

    def _blk_fn(ids_t):
        return S2B._encode_batched_blocks_l0_14_grad(tm, tc, kv_split, ids_t)

    # 1. Differentiable L0..L14 encode of the single needle block!
    n_seq = [bos_id] + list(needle_toks[:511])
    nt = torch.tensor([n_seq], dtype=torch.long, device=device)
    n_res = checkpoint(_blk_fn, nt, use_reentrant=False)
    needle_k = {li: n_res[2 * idx][:, :, 1:, :] for idx, li in enumerate(global_lis)}
    needle_v = {li: n_res[2 * idx + 1][:, :, 1:, :] for idx, li in enumerate(global_lis)}

    # 2. Sample detached distractors up to target_k_tokens and insert needle at random depth (front/mid/back!)
    n_dist = max(8, min(len(distractor_kvs), int(target_k_tokens // 490)))
    chosen_d = [distractor_kvs[rng.randrange(len(distractor_kvs))] for _ in range(n_dist)]
    ins_pos = rng.randint(0, len(chosen_d))

    ctx_k_pre: dict[int, torch.Tensor] = {}
    ctx_v: dict[int, torch.Tensor] = {}
    for li in global_lis:
        ks = [hdr_k[li].unsqueeze(0).to(device=device, dtype=torch.bfloat16)]
        vs = [hdr_v[li].unsqueeze(0).to(device=device, dtype=torch.bfloat16)]
        for idx_d, dkv in enumerate(chosen_d):
            if idx_d == ins_pos:
                ks.append(needle_k[li])
                vs.append(needle_v[li])
            ks.append(dkv[li][0].unsqueeze(0).to(device=device, dtype=torch.bfloat16))
            vs.append(dkv[li][1].unsqueeze(0).to(device=device, dtype=torch.bfloat16))
        if ins_pos == len(chosen_d):
            ks.append(needle_k[li])
            vs.append(needle_v[li])
        ctx_k_pre[li] = torch.cat(ks, dim=2)
        ctx_v[li] = torch.cat(vs, dim=2)

    ctx_len = int(ctx_k_pre[global_lis[0]].shape[2])
    pos_ctx = torch.arange(0, ctx_len, dtype=torch.long, device=device).unsqueeze(0)
    dummy_h = torch.empty((1, ctx_len, 1), dtype=torch.bfloat16, device=device)
    cos_ctx, sin_ctx = tm.rotary_emb(dummy_h, pos_ctx, "full_attention")

    ctx_k_rot: dict[int, torch.Tensor] = {}
    for li in global_lis:
        ctx_k_rot[li] = apply_rotary_pos_emb(
            ctx_k_pre[li].transpose(1, 2), cos_ctx, sin_ctx, unsqueeze_dim=2
        ).transpose(1, 2)
    del ctx_k_pre

    # 3. Query + target answer through L0..L34 attending to the full 16K..64K YaRN-rotated archive!
    qa_in = list(prompt_ids) + list(target_ids[:-1])
    T_qa = len(qa_in)
    T_ans = len(target_ids)
    qa_t = torch.tensor([qa_in], dtype=torch.long, device=device)
    pos_qa = torch.arange(ctx_len, ctx_len + T_qa, dtype=torch.long, device=device).unsqueeze(0)
    h = tm.embed_tokens(qa_t)
    pli_qa = (
        tm.project_per_layer_inputs(h, tm.get_per_layer_inputs(qa_t, h))
        if getattr(tm, "hidden_size_per_layer_input", 0)
        else None
    )
    pe_qa = {lt: tm.rotary_emb(h, pos_qa, lt) for lt in tm.unique_layer_types}

    k_sl_shared = v_sl_shared = k_full_shared = v_full_shared = None
    for li in range(kv_split):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pe_qa[ltype]
        residual = h
        h_norm = layer.input_layernorm(h)
        q = apply_rotary_pos_emb(
            attn.q_norm(attn.q_proj(h_norm).view(1, T_qa, -1, attn.head_dim)), cos, sin, unsqueeze_dim=2
        ).transpose(1, 2)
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
            ao = F.scaled_dot_product_attention(
                q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), attn_mask=am, scale=float(attn.scaling)
            )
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
            ao = F.scaled_dot_product_attention(
                q, ka.repeat_interleave(n_rep, dim=1), va.repeat_interleave(n_rep, dim=1), attn_mask=am, scale=float(attn.scaling)
            )
        h = residual + layer.post_attention_layernorm(attn.o_proj(ao.transpose(1, 2).contiguous().view(1, T_qa, -1)))
        residual = h
        h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
        if pli_qa is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_qa[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar

    h_ans = h[:, -T_ans:, :]
    pli_ans = pli_qa[:, -T_ans:, :, :] if pli_qa is not None else None
    pe_ans = {lt: (c[:, -T_ans:, :], s[:, -T_ans:, :]) for lt, (c, s) in pe_qa.items()}
    logits = S2A.run_upper_l15_34_differentiable(
        model, h_ans, k_full_shared, v_full_shared, k_sl_shared, v_sl_shared, pli_ans, pe_ans, start_layer=kv_split
    )[0]
    tgt = torch.tensor(target_ids, dtype=torch.long, device=device)
    loss = F.cross_entropy(logits, tgt)
    with torch.no_grad():
        acc = float((logits.argmax(dim=-1) == tgt).float().mean().item())
    return loss, acc


@torch.no_grad()
def eval_long_context_needle_3bit(
    model: nn.Module,
    tk: Tokenizer,
    hdr_ids: list[int],
    long_blocks: list[dict],
    eval_needles: list[dict],
    bos_id: int,
    turn_end_id: int,
    tag: str,
    ks: tuple[int, ...] = (4096, 12288, 32768, 65536),
) -> dict[str, Any]:
    """Canonical 4K/12K/32K/64K 3-bit TurboQuant paged needle QA eval (using Track 2 fused Triton kernel!)."""
    from fused_rope_paging import page_packed_blocks_into_triton_cache_fused

    model.eval()
    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)
    softcap = getattr(tc, "final_logit_softcapping", None)
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]
    hd = int(tm.layers[global_lis[0]].self_attn.head_dim)
    device = next(tm.parameters()).device
    nope = torch.ones((hd,), dtype=torch.bool, device=device)
    codecs = {li: TQ.TurboQuantCodec(hd, k_mse_bits=2, v_mse_bits=3, seed=1000 + li * 97, device=device) for li in global_lis}

    # Encode header + 140 blocks needed for up to 64K
    max_needed = min(len(long_blocks), 144)
    h_t = torch.tensor([hdr_ids], dtype=torch.long, device=device)
    ho = S2.extract_batched_l14_features(model, h_t, torch.ones_like(h_t), nope, return_kv=True)
    hdr_kv = {li: (ho["kv_global_pre"][li][0][0].cpu().contiguous(), ho["kv_global_pre"][li][1][0].cpu().contiguous()) for li in global_lis}

    blk_packed: list[dict[int, dict[str, torch.Tensor]]] = []
    blk_lens: list[int] = []
    for s0 in range(0, max_needed, 16):
        grp_b = long_blocks[s0 : s0 + 16]
        seqs = [[bos_id] + list(b["token_ids"][:511]) for b in grp_b]
        ml = max(len(x) for x in seqs)
        bt = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
        bm = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
        for ri, x in enumerate(seqs):
            bt[ri, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            bm[ri, : len(x)] = 1
        bo = S2.extract_batched_l14_features(model, bt, bm, nope, return_kv=True)
        for ri, x in enumerate(seqs):
            ln = len(x)
            blk_lens.append(ln - 1)
            entry = {}
            for li in global_lis:
                kp = codecs[li].quantize_keys(bo["kv_global_pre"][li][0][ri : ri + 1, :, 1:ln, :])
                vp = codecs[li].quantize_values(bo["kv_global_pre"][li][1][ri : ri + 1, :, 1:ln, :])
                entry[li] = {
                    "k_idx": kp["idx_p"].cpu(),
                    "k_qjl": kp["qjl_p"].cpu(),
                    "k_norm": kp["k_norm"].cpu(),
                    "r_norm": kp["r_norm"].cpu(),
                    "v_idx": vp["idx_p"].cpu(),
                    "v_norm": vp["v_norm"].cpu(),
                }
            blk_packed.append(entry)

    out: dict[str, Any] = {}
    for target_k in ks:
        sel_idxs = []
        acc_t = 0
        for i, ln in enumerate(blk_lens):
            sel_idxs.append(i)
            acc_t += ln
            if acc_t >= target_k:
                break
        # Concat packed GPU buffers ONCE for this target_k
        layer_gpu: dict[int, dict[str, torch.Tensor]] = {}
        for li in global_lis:
            layer_gpu[li] = {
                name: torch.cat([blk_packed[i][li][name] for i in sel_idxs], dim=2).to(device=device, non_blocking=True)
                for name in ("k_idx", "k_qjl", "k_norm", "r_norm", "v_idx", "v_norm")
            }
        torch.cuda.synchronize()
        base_cache = page_packed_blocks_into_triton_cache_fused(model, hdr_kv, layer_gpu, acc_t, global_lis, codecs)
        base_seq_len = int(base_cache.seq_len)

        n_ok = 0
        n_tot = 0
        details = []
        for nd in eval_needles:
            if nd["blk_idx"] not in sel_idxs:
                continue
            n_tot += 1
            q_str = (
                f"\n--- END ARCHIVE ---\nQuestion: In `{nd['path']}`, what exact literal value is defined for "
                f"`{nd['sym']}`? Reply with ONLY the exact value.{C_POST}"
            )
            qp_ids = tk.encode(q_str, add_special_tokens=False).ids
            gold = norm_ans(nd["val"])
            # Reset cache tail pointer cleanly to base_seq_len (O(1), zero re-paging!)
            base_cache.seq_len = base_seq_len
            for li_g in global_lis:
                base_cache.layer_len[li_g] = base_seq_len
            base_cache.slide_k.clear()
            base_cache.slide_v.clear()
            p_t = torch.tensor([qp_ids], dtype=torch.long, device=device)
            st = TTQ.prefill_into_cache_triton(
                model, p_t, base_cache, chunk_size=2048, need_final_logits_state=True, use_bf16_dot=False
            )
            h_last, skv, pli_l, pe_l = st["h_last"], st["shared_kv"], st["pli_last"], st["pe_last"]
            gen = []
            for _ in range(16):
                h_top = TTQ._run_upper_single_triton(tm, tc, kv_split, n_layers, h_last, skv, pli_l, pe_l, use_bf16_dot=False)
                nxt = int(torch.argmax(TTQ._compute_lm_logits(model, h_top, softcap)[0, 0]).item())
                gen.append(nxt)
                if nxt == turn_end_id:
                    break
                h_last, skv, pli_l, pe_l = TTQ._run_chunk_lower_triton(
                    tm, tc, kv_split, base_cache, torch.tensor([[nxt]], dtype=torch.long, device=device),
                    start_pos=base_cache.seq_len, need_shared_kv=True, use_bf16_dot=False,
                )
            pred = norm_ans(tk.decode(gen, skip_special_tokens=True))
            ok = gold in pred
            if ok:
                n_ok += 1
            details.append({"sym": nd["sym"], "gold": gold, "pred": pred[:40], "ok": ok})
        del base_cache, layer_gpu
        torch.cuda.empty_cache()
        out[str(target_k)] = {
            "n_queries": n_tot,
            "n_correct": n_ok,
            "acc": round(n_ok / max(1, n_tot), 4),
            "actual_ctx_tokens": acc_t,
            "details": details,
        }
        log(f"LONG_NEEDLE_3BIT [{tag}] K={target_k}: {n_ok}/{n_tot} ({out[str(target_k)]['acc']*100:.1f}%)")
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--sft-steps", type=int, default=160)
    ap.add_argument("--sft-bs", type=int, default=4)
    ap.add_argument("--orpo-steps", type=int, default=60)
    ap.add_argument("--long-qa-every", type=int, default=2, help="Inject 16K..64K needle QA every N SFT steps")
    args = ap.parse_args()

    random.seed(20261125)
    np.random.seed(20261125)
    torch.manual_seed(20261125)

    e2b_id = os.environ.get("KVHAWK_E2B_MODEL", "google/gemma-4-e2b-it-qat-q4_0-unquantized")
    gpu_name = torch.cuda.get_device_name(0)
    log(f"Track 3 kvhawk-e2b-stitch-v1 starting | gpu={gpu_name} | yarn_factor={args.yarn_factor} | sft={args.sft_steps}x{args.sft_bs} | orpo={args.orpo_steps}")

    from huggingface_hub import snapshot_download

    e2b_dir = snapshot_download(e2b_id, local_files_only=False)
    tk = Tokenizer.from_file(f"{e2b_dir}/tokenizer.json")
    vidx = SGS.VocabPrefixIndex.from_tokenizer(tk)
    bos_id = int(tk.token_to_id("<bos>") or 2)
    turn_end_id = int(tk.token_to_id("<turn|>") or 106)
    eos_ids = set(vidx.eos_ids) | {turn_end_id}
    hdr_ids = [bos_id] + tk.encode(
        f"{C_PRE}Answer concisely using the code archive below.\n--- ARCHIVE ---\n", add_special_tokens=False
    ).ids

    s1_bank = json.load(open(WDIR / "dataset/blocks_bank.json"))
    s1_train = [json.loads(l) for l in open(WDIR / "dataset/train_selector.jsonl")]
    s1_val = [json.loads(l) for l in open(WDIR / "dataset/val_selector.jsonl")]
    s2_bank = json.load(open(WDIR / "dataset_s2/mined_blocks.json"))
    s2_train = [json.loads(l) for l in open(WDIR / "dataset_s2/train_mined_s2.jsonl")]
    s2_abst_val = [json.loads(l) for l in open(WDIR / "dataset_s2/val_abstention_s2.jsonl")]
    live_pools = json.load(open(WDIR / "live_pools_s2.json"))
    val_qa = S2A.synthesize_qa_episodes(s1_val, s1_bank, tk, n_target=40, seed=202, prefix_tag="val")
    train_qa = S2A.synthesize_qa_episodes(s1_train, s1_bank, tk, n_target=200, seed=101, prefix_tag="train")

    long_blocks_eval, eval_needles, eval_paths = build_canonical_eval_long_blocks(s1_bank, tk)
    train_long_needles, train_distractors = build_train_only_long_needles(
        s1_train, s1_bank, tk, {n["sym"] for n in eval_needles}, eval_paths
    )
    log(f"Long-context pools: eval_needles={len(eval_needles)} | train_only_needles={len(train_long_needles)} | train_distractors={len(train_distractors)}")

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

    # Load Base Gemma-4 E2B & apply Global-Only YaRN!
    model = AutoModelForCausalLM.from_pretrained(e2b_dir, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    yarn_info = YD.apply_global_only_yarn(model, factor=args.yarn_factor, use_mscale=True)
    log("Applied Global-Only YaRN:", json.dumps(yarn_info))

    # Baseline check: Base E2B + YaRN (before LoRA) on 4K..64K needle QA
    base_yarn_needle = eval_long_context_needle_3bit(
        model, tk, hdr_ids, long_blocks_eval, eval_needles, bos_id, turn_end_id, tag=f"base_e2b_yarn_{args.yarn_factor}"
    )

    # Attach Full L0..L34 LoRA (Arm 3a architecture -> permanent kvhawk-e2b-stitch-v1!)
    tm_e2b = YD.get_text_model(model)
    q_proj_0 = tm_e2b.layers[0].self_attn.q_proj
    lin_sfx = r"\.linear" if hasattr(q_proj_0, "linear") else ""
    all_layers_rx = rf".*language_model\.layers\.([0-9]|[12][0-9]|3[0-4])\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj)){lin_sfx}$"

    lcfg = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=all_layers_rx)
    pm = get_peft_model(model, lcfg)
    trainable = [(n, p) for n, p in pm.named_parameters() if p.requires_grad]
    n_l0_14_tr = sum(1 for n, _ in trainable if any(f".layers.{i}." in n for i in range(15)))
    log(f"Attached FULL L0..L34 LoRA: {len(trainable)} tensors ({n_l0_14_tr} in L0..L14, {len(trainable)-n_l0_14_tr} in L15..L34)")

    opt = torch.optim.AdamW([p for _, p in trainable], lr=6.0e-5, betas=(0.9, 0.999), weight_decay=0.04)
    pm.train()
    t_tr0 = time.time()
    rng_a = random.Random(20261125)
    long_ks_schedule = (16384, 32768, 49152, 65536)

    # Refreshable detached distractor pool for 16K..64K needle QA replay
    hdr_k_d, hdr_v_d, dist_kvs = encode_detached_distractor_pool(pm, hdr_ids, train_distractors, bos_id=bos_id, max_blocks=140)
    log(f"Encoded initial detached distractor pool ({len(dist_kvs)} train-only blocks)")

    # Stage 1: Multi-Task SFT (Independent-Block Selector + Bench B QA + 16K..64K YaRN Needle QA)
    long_idx = 0
    for step in range(args.sft_steps):
        if step > 0 and step % 40 == 0:
            hdr_k_d, hdr_v_d, dist_kvs = encode_detached_distractor_pool(pm, hdr_ids, train_distractors, bos_id=bos_id, max_blocks=140)
        lr = 6.0e-5 * (
            (step + 1) / 16.0
            if step < 16
            else (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * (step - 16) / max(1, args.sft_steps - 16))))
        )
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        l_acc = 0.0
        for j in range(args.sft_bs):
            kind, raw_item = sft_pool[(step * args.sft_bs + j) % len(sft_pool)]
            if kind == "s1_qa":
                cands_q = list(raw_item["candidates"][:24])
                rng_a.shuffle(cands_q)
                cseqs_i = [token_seqs[f"s1:{c['bank_idx']}"] for c in cands_q]
                p_ids = tk.encode(f"\n--- END ARCHIVE ---\nQuestion: {raw_item['query']}{C_POST}", add_special_tokens=False).ids
                t_ids = tk.encode(raw_item["answer"], add_special_tokens=False).ids[:31] + [turn_end_id]
            else:
                item = S2A.augment_selector_episode(raw_item, rng_a)
                pref = "s1" if kind == "s1_sel" else "s2"
                cseqs_i = [token_seqs[f"{pref}:{c['bank_idx']}"] for c in item["candidates"][:24]]
                p_ids = tk.encode(S2A.build_selector_prompt(item, allow_abstain=(kind == "s2_sel")), add_special_tokens=False).ids
                t_ids = tk.encode(item["target_json_tail"], add_special_tokens=False).ids[:63] + [turn_end_id]
            loss_s, _ = S2B.arm3a_independent_unfrozen_ce(pm, hdr_ids, cseqs_i, p_ids, t_ids, bos_id=bos_id)
            l_acc += float(loss_s.item())
            (loss_s / args.sft_bs).backward()
            del loss_s

        l_long_val = None
        if train_long_needles and (step % max(1, args.long_qa_every) == 0):
            nd = train_long_needles[long_idx % len(train_long_needles)]
            k_tgt = long_ks_schedule[long_idx % len(long_ks_schedule)]
            long_idx += 1
            q_str = (
                f"\n--- END ARCHIVE ---\nQuestion: In `{nd['path']}`, what exact literal value is defined for "
                f"`{nd['sym']}`? Reply with ONLY the exact value.{C_POST}"
            )
            p_l = tk.encode(q_str, add_special_tokens=False).ids
            t_l = tk.encode(nd["val"], add_special_tokens=False).ids[:23] + [turn_end_id]
            loss_l, _ = long_context_needle_ce(
                pm, hdr_k_d, hdr_v_d, dist_kvs, nd["token_ids"], p_l, t_l, bos_id=bos_id, target_k_tokens=k_tgt, rng=rng_a
            )
            l_long_val = float(loss_l.item())
            (loss_l * 0.45).backward()
            del loss_l

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        opt.step()
        if step % 20 == 0:
            torch.cuda.empty_cache()
        if step == 0 or step % 10 == 0 or step == args.sft_steps - 1:
            lstr = f" long_loss={l_long_val:.4f}" if l_long_val is not None else ""
            log(f"  stitch_v1 SFT step={step}/{args.sft_steps} loss={l_acc/args.sft_bs:.4f}{lstr}")

    # Stage 2: ORPO Preference Alignment + SFT Anchor + 32K/64K Needle Anchor
    hdr_k_d, hdr_v_d, dist_kvs = encode_detached_distractor_pool(pm, hdr_ids, train_distractors, bos_id=bos_id, max_blocks=140)
    opt_o = torch.optim.AdamW([p for _, p in trainable], lr=2.0e-5, betas=(0.9, 0.999), weight_decay=0.04)
    for step in range(args.orpo_steps):
        lr = 2.0e-5 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, args.orpo_steps))))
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
            loss_w, _ = S2B.arm3a_independent_unfrozen_ce(pm, hdr_ids, cseqs_i, p_ids, w_ids, bos_id=bos_id)
            ce_w = float(loss_w.item())
            o_acc += ce_w
            with torch.no_grad():
                ce_l = float(S2B.arm3a_independent_unfrozen_ce(pm, hdr_ids, cseqs_i, p_ids, l_ids, bos_id=bos_id)[0].item())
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
                    loss_l, _ = S2B.arm3a_independent_unfrozen_ce(pm, hdr_ids, cseqs_i, p_ids, l_ids, bos_id=bos_id)
                    (-loss_l * (c_neg / 2.0)).backward()
                    del loss_l
            del loss_w

        # SFT + 32K/64K Needle Anchor
        kind, raw_item = sft_pool[step % len(sft_pool)]
        if kind != "s1_qa":
            item = S2A.augment_selector_episode(raw_item, rng_a)
            pref = "s1" if kind == "s1_sel" else "s2"
            cseqs_i = [token_seqs[f"{pref}:{c['bank_idx']}"] for c in item["candidates"][:24]]
            p_ids = tk.encode(S2A.build_selector_prompt(item, allow_abstain=(kind == "s2_sel")), add_special_tokens=False).ids
            t_ids = tk.encode(item["target_json_tail"], add_special_tokens=False).ids[:63] + [turn_end_id]
            loss_s, _ = S2B.arm3a_independent_unfrozen_ce(pm, hdr_ids, cseqs_i, p_ids, t_ids, bos_id=bos_id)
            (loss_s * 0.35).backward()
            del loss_s
        if train_long_needles and (step % 3 == 0):
            nd = train_long_needles[long_idx % len(train_long_needles)]
            k_tgt = (32768, 65536)[long_idx % 2]
            long_idx += 1
            q_str = (
                f"\n--- END ARCHIVE ---\nQuestion: In `{nd['path']}`, what exact literal value is defined for "
                f"`{nd['sym']}`? Reply with ONLY the exact value.{C_POST}"
            )
            p_l = tk.encode(q_str, add_special_tokens=False).ids
            t_l = tk.encode(nd["val"], add_special_tokens=False).ids[:23] + [turn_end_id]
            loss_ln, _ = long_context_needle_ce(
                pm, hdr_k_d, hdr_v_d, dist_kvs, nd["token_ids"], p_l, t_l, bos_id=bos_id, target_k_tokens=k_tgt, rng=rng_a
            )
            (loss_ln * 0.35).backward()
            del loss_ln

        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        opt_o.step()
        if step % 15 == 0:
            torch.cuda.empty_cache()
        if step == 0 or step % 10 == 0 or step == args.orpo_steps - 1:
            log(f"  stitch_v1 ORPO step={step}/{args.orpo_steps} ce_w={o_acc/2:.4f}")

    train_sec = round(time.time() - t_tr0, 1)
    del hdr_k_d, hdr_v_d, dist_kvs
    torch.cuda.empty_cache()

    # Export permanent PEFT adapter BEFORE merge_and_unload!
    adapter_dir = OUT / "adapter_kvhawk_e2b_stitch_v1"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    pm.save_pretrained(str(adapter_dir), safe_serialization=True)
    st_path = adapter_dir / "adapter_model.safetensors"
    st_sha256 = sha256_file(st_path) if st_path.exists() else ""
    st_mb = round(st_path.stat().st_size / (1024 * 1024), 2) if st_path.exists() else 0.0
    log(f"Exported permanent adapter -> {adapter_dir} ({st_mb} MiB, sha256={st_sha256[:16]}...)")

    merged = pm.merge_and_unload()
    merged.eval()

    # Full 5-benchmark end-to-end 3-bit TurboQuant evaluation!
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

    hdr_kv, blk_kv = S2A.build_frozen_l14_bank(merged, hdr_ids, eval_keys, bos_id=bos_id, batch_size=24)
    ev64 = S2A.eval_unseen64(merged, tk, vidx, hdr_kv, blk_kv, val_sel_64, tag="kvhawk_e2b_stitch_v1")
    ev_abs = S2A.eval_abstention_val(merged, tk, vidx, hdr_kv, blk_kv, s2_abst_val, tag="kvhawk_e2b_stitch_v1")
    ev_qa = S2A.eval_bench_b_qa(merged, tk, hdr_kv, blk_kv, val_qa, eos_ids, tag="kvhawk_e2b_stitch_v1")
    ev_live = S2A.eval_live_100m_pools(merged, tk, vidx, hdr_kv, blk_kv, live_pools, s2_abst_val, tag="kvhawk_e2b_stitch_v1")
    del hdr_kv, blk_kv
    torch.cuda.empty_cache()

    stitch_needle = eval_long_context_needle_3bit(
        merged, tk, hdr_ids, long_blocks_eval, eval_needles, bos_id, turn_end_id, tag="kvhawk_e2b_stitch_v1"
    )

    manifest = {
        "model_name": "kvhawk-e2b-stitch-v1",
        "base_model_id": e2b_id,
        "gpu": gpu_name,
        "yarn_config": yarn_info,
        "training_config": {
            "sft_steps": args.sft_steps,
            "sft_bs": args.sft_bs,
            "orpo_steps": args.orpo_steps,
            "long_qa_every": args.long_qa_every,
            "n_trainable_tensors": len(trainable),
            "n_l0_14_tensors": n_l0_14_tr,
            "train_sec": train_sec,
        },
        "artifact": {
            "adapter_dir": "adapter_kvhawk_e2b_stitch_v1",
            "safetensors_mb": st_mb,
            "safetensors_sha256": st_sha256,
        },
        "eval": {
            "base_e2b_yarn_long_needle_3bit": base_yarn_needle,
            "stitch_v1_unseen64": ev64,
            "stitch_v1_abstention_neg24": ev_abs,
            "stitch_v1_bench_b_qa": ev_qa,
            "stitch_v1_live_100m_pools": ev_live,
            "stitch_v1_long_needle_3bit": stitch_needle,
        },
        "wall_s": round(time.time() - T0, 1),
    }
    (adapter_dir / "stitch_v1_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "stitch_v1_results.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log("STITCH_V1_COMPLETE:", str(OUT / "stitch_v1_results.json"), f"wall_s={manifest['wall_s']}")


if __name__ == "__main__":
    main()
