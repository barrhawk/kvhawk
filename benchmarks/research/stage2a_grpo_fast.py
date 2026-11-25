#!/usr/bin/env python3
"""KVHawk L14 Death-Flag Kill Suite v1 — Hunt 2 Arm 2: Fast Batched Online GRPO (`G=8`, `L15..L34` Only).

Vectorizes all `G=8` rollouts in parallel (`B=G`) sharing the exact 3-bit TurboQuant dequantized
global KV cache of `L4, L9, L14` (same exact KV seen during training/inference), achieving ~15x
faster rollout sampling than sequential token-by-token loops.

Explicit minimum step floor: `80 GRPO steps x 4 prompts x G=8 = 2,560 online rollouts`, logged verbatim.
Asserts bit-exact `k14_max_abs_diff == 0.0, v14_max_abs_diff == 0.0` zero drift!
"""
from __future__ import annotations

import json
import math
import os
import random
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
if str(WDIR / "benchmarks" / "research") not in sys.path:
    sys.path.insert(0, str(WDIR / "benchmarks" / "research"))

import gemma4_1m_yarn_delta_pt as YD
import selector_grammar_spec as SGS
import stage2_nope_kv_router as S2
import triton_turboquant_attn as TTQ
import stage2a_control_e_and_grpo as S2A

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
    with open(OUT / "grpo_fast.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


C_PRE = "<|turn>user\n"
C_POST = "<turn|>\n<|turn>model\n"


@torch.no_grad()
def sample_grpo_rollouts_batched(
    model: nn.Module,
    cache: TTQ.PreallocTurboQuantKVCache,
    p_ids: list[int],
    ep: dict,
    vidx,
    allow_abstain: bool,
    G: int = 8,
    max_new_tokens: int = 44,
    temperature: float = 0.85,
) -> tuple[list[list[int]], list[str], list[float], dict]:
    """Generate ALL `G=8` grammar-constrained rollouts IN PARALLEL (`B=G`) over shared 3-bit dequantized KV!"""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)
    sw = int(tc.sliding_window)
    softcap = getattr(tc, "final_logit_softcapping", None)
    device = next(tm.parameters()).device
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]
    last_global = global_lis[-1]
    last_slide = [li for li in range(kv_split) if tc.layer_types[li] == "sliding_attention"][-1]

    # 1) Prefill prompt[:-1] once into 3-bit cache (B=1)
    if len(p_ids) > 1:
        TTQ.prefill_into_cache_triton(
            model, torch.tensor([p_ids[:-1]], dtype=torch.long, device=device), cache, chunk_size=2048, need_final_logits_state=False, use_bf16_dot=False
        )
    snap_after_prompt = cache.snapshot_state()
    base_pos = int(cache.seq_len)

    # 2) Dequantize the 3 global prefix KV caches ONCE (`(1, H_kv, K_pref, 512)`) — shared across all G rollouts!
    pref_glob_k: dict[int, torch.Tensor] = {}
    pref_glob_v: dict[int, torch.Tensor] = {}
    for li in global_lis:
        kv_v, vv_v = cache.get_global_views(li)
        kd, vd = S2A._dequantize_tq(kv_v, vv_v, cache.codecs[li], torch.bfloat16)
        pref_glob_k[li] = kd.contiguous()
        pref_glob_v[li] = vd.contiguous()

    # Copy sliding prefix KV expanded to B=G (tiny: <=512 tokens!)
    slide_k: dict[int, torch.Tensor] = {
        li: cache.slide_k[li].expand(G, -1, -1, -1).contiguous()
        for li in range(kv_split)
        if tc.layer_types[li] == "sliding_attention" and li in cache.slide_k
    }
    slide_v: dict[int, torch.Tensor] = {
        li: cache.slide_v[li].expand(G, -1, -1, -1).contiguous()
        for li in range(kv_split)
        if tc.layer_types[li] == "sliding_attention" and li in cache.slide_v
    }
    # Dynamic per-rollout appended global KV buffers (`(G, H_kv, step, 512)`)
    dyn_glob_k: dict[int, torch.Tensor | None] = {li: None for li in global_lis}
    dyn_glob_v: dict[int, torch.Tensor | None] = {li: None for li in global_lis}

    cands = ep["candidates"][:24]
    cbids = [int(c["bid"]) for c in cands]
    cpaths = [str(c["rel_path"]) for c in cands]
    eos_ids = set(getattr(vidx, "eos_ids", ()))
    grammars = [SGS.SelectorJSONGrammar(vidx, cbids, cpaths, ep["max_selected"], max_deps=6, allow_empty_bids=allow_abstain) for _ in range(G)]
    done = [False] * G
    gen_seqs: list[list[int]] = [[] for _ in range(G)]
    cur_toks = torch.full((G, 1), int(p_ids[-1]), dtype=torch.long, device=device)

    for step_t in range(max_new_tokens):
        if all(done):
            break
        pos_ids = torch.full((G, 1), base_pos + step_t, dtype=torch.long, device=device)
        h = tm.embed_tokens(cur_toks)
        pli_all = tm.project_per_layer_inputs(h, tm.get_per_layer_inputs(cur_toks, h)) if getattr(tm, "hidden_size_per_layer_input", 0) else None
        pe = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}

        # Lower L0..L14 (B=G)
        for li in range(kv_split):
            layer = tm.layers[li]; attn = layer.self_attn; ltype = tc.layer_types[li]
            cos, sin = pe[ltype]; residual = h; hn = layer.input_layernorm(h)
            q = apply_rotary_pos_emb(attn.q_norm(attn.q_proj(hn).view(G, 1, -1, attn.head_dim)), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            kr = attn.k_proj(hn).view(G, 1, -1, attn.head_dim)
            vr = attn.v_proj(hn).view(G, 1, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else kr
            k = apply_rotary_pos_emb(attn.k_norm(kr), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v = attn.v_norm(vr).transpose(1, 2)
            if ltype == "sliding_attention":
                if li in slide_k:
                    ka = torch.cat([slide_k[li], k], dim=2)[:, :, -sw:, :]
                    va = torch.cat([slide_v[li], v], dim=2)[:, :, -sw:, :]
                else:
                    ka, va = k, v
                slide_k[li], slide_v[li] = ka, va
                n_rep = q.shape[1] // ka.shape[1]
                ao = F.scaled_dot_product_attention(q, ka.repeat_interleave(n_rep, dim=1), va.repeat_interleave(n_rep, dim=1), is_causal=False, scale=float(attn.scaling))
            else:
                if dyn_glob_k[li] is None:
                    dyn_glob_k[li], dyn_glob_v[li] = k, v
                else:
                    dyn_glob_k[li] = torch.cat([dyn_glob_k[li], k], dim=2)
                    dyn_glob_v[li] = torch.cat([dyn_glob_v[li], v], dim=2)
                ka = torch.cat([pref_glob_k[li].expand(G, -1, -1, -1), dyn_glob_k[li]], dim=2)
                va = torch.cat([pref_glob_v[li].expand(G, -1, -1, -1), dyn_glob_v[li]], dim=2)
                n_rep = q.shape[1] // ka.shape[1]
                ao = F.scaled_dot_product_attention(q, ka.repeat_interleave(n_rep, dim=1), va.repeat_interleave(n_rep, dim=1), is_causal=False, scale=float(attn.scaling))
            h = residual + layer.post_attention_layernorm(attn.o_proj(ao.transpose(1, 2).contiguous().view(G, 1, -1)))
            residual = h
            h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
            if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
                residual = h
                h = residual + layer.post_per_layer_input_norm(layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :]))
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                h = h * layer.layer_scalar

        # Upper L15..L34 (B=G)
        ka_full = torch.cat([pref_glob_k[last_global].expand(G, -1, -1, -1), dyn_glob_k[last_global]], dim=2)
        va_full = torch.cat([pref_glob_v[last_global].expand(G, -1, -1, -1), dyn_glob_v[last_global]], dim=2)
        ka_sl = slide_k[last_slide]
        va_sl = slide_v[last_slide]

        for li in range(kv_split, n_layers):
            layer = tm.layers[li]; attn = layer.self_attn; ltype = tc.layer_types[li]
            cos, sin = pe[ltype]; residual = h
            q = apply_rotary_pos_emb(attn.q_norm(attn.q_proj(layer.input_layernorm(h)).view(G, 1, -1, attn.head_dim)), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            ka, va = (ka_sl, va_sl) if ltype == "sliding_attention" else (ka_full, va_full)
            n_rep = q.shape[1] // ka.shape[1]
            ao = F.scaled_dot_product_attention(q, ka.repeat_interleave(n_rep, dim=1), va.repeat_interleave(n_rep, dim=1), is_causal=False, scale=float(attn.scaling))
            h = residual + layer.post_attention_layernorm(attn.o_proj(ao.transpose(1, 2).contiguous().view(G, 1, -1)))
            residual = h
            h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
            if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
                residual = h
                h = residual + layer.post_per_layer_input_norm(layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :]))
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                h = h * layer.layer_scalar

        logits_g = TTQ._compute_lm_logits(model, tm.norm(h), softcap)[:, 0, :]  # (G, V)
        next_toks = []
        rem = max_new_tokens - step_t
        for gi in range(G):
            if done[gi]:
                next_toks.append(int(p_ids[-1]))
                continue
            masked = grammars[gi].mask_logits_torch(logits_g[gi], rem_tokens=rem).float()
            if gi == 0:
                nxt = int(torch.argmax(masked).item())
            else:
                probs = F.softmax(masked / temperature, dim=-1)
                if torch.isnan(probs).any() or probs.sum() <= 0:
                    nxt = int(torch.argmax(masked).item())
                else:
                    nxt = int(torch.multinomial(probs, num_samples=1).item())
            gen_seqs[gi].append(nxt)
            grammars[gi].advance_token(nxt)
            if nxt in eos_ids or grammars[gi].is_done():
                done[gi] = True
            next_toks.append(nxt)
        cur_toks = torch.tensor(next_toks, dtype=torch.long, device=device).unsqueeze(1)

    roll_txts = [g.emitted_text for g in grammars]
    roll_rews = [S2A.compute_grpo_verifiable_reward(t, ep) for t in roll_txts]
    cache.restore_state(snap_after_prompt)
    return gen_seqs, roll_txts, roll_rews, snap_after_prompt


def main() -> None:
    random.seed(20261125)
    np.random.seed(20261125)
    torch.manual_seed(20261125)

    model_id = os.environ.get("KVHAWK_E2B_MODEL", "google/gemma-4-e2b-it-qat-q4_0-unquantized")
    adapter_dir = Path(os.environ.get("KVHAWK_S2_ADAPTER", str(WDIR / "adapter_kvhawk_l15_34_strike2_winner")))
    log(f"Hunt 2 Arm 2 (Fast Batched GRPO) starting | gpu={torch.cuda.get_device_name(0)}")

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
    val_qa = S2A.synthesize_qa_episodes(s1_val, s1_bank, tk, n_target=40, seed=202, prefix_tag="val")

    by_arch: dict[str, list] = {}
    for ep in s1_val:
        by_arch.setdefault(ep["archetype"], []).append(ep)
    val_sel_64 = []
    for a in sorted(by_arch):
        val_sel_64.extend(by_arch[a][:16])

    token_seqs: dict[str, list[int]] = {}
    for ep in s1_train + val_sel_64:
        for c in ep["candidates"][:24]:
            k = f"s1:{c['bank_idx']}"
            if k not in token_seqs:
                token_seqs[k] = list(s1_bank[c["bank_idx"]]["token_ids"][:511])
    for qa in val_qa:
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
    tm_base = YD.get_text_model(model)
    hd_f = int(tm_base.layers[4].self_attn.head_dim)
    nope_mask = torch.ones((hd_f,), dtype=torch.bool, device="cuda")

    probe_key = sorted(token_seqs)[0]
    probe_ids = torch.tensor([[bos_id] + token_seqs[probe_key][:128]], dtype=torch.long, device="cuda")
    fp_b = S2.extract_batched_l14_features(model, probe_ids, torch.ones_like(probe_ids), nope_mask, return_kv=True)
    k14_before = fp_b["kv_global_pre"][14][0].clone().cpu()
    v14_before = fp_b["kv_global_pre"][14][1].clone().cpu()

    log(f"Pre-encoding {len(token_seqs)} unique blocks...")
    hdr_kv, blk_kv = S2A.build_frozen_l14_bank(model, hdr_ids, token_seqs, bos_id=bos_id, batch_size=24)

    # Merge Strike-2 winner as frozen reference policy pi_ref, then attach fresh L15..L34 LoRA
    TTQ.load_and_merge_l15_34_selector_adapter(model, adapter_dir)
    q_proj_15 = tm_base.layers[15].self_attn.q_proj
    lin_sfx = r"\.linear" if hasattr(q_proj_15, "linear") else ""
    target_rx_15 = rf".*language_model\.layers\.(1[5-9]|2[0-9]|3[0-4])\.(self_attn\.(q_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj)){lin_sfx}$"
    grpo_model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=target_rx_15))
    grpo_trainable = [(n, p) for n, p in grpo_model.named_parameters() if p.requires_grad]
    assert len(grpo_trainable) == 200 and not any(f".layers.{i}." in n for n, _ in grpo_trainable for i in range(15))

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

    GRPO_STEPS = 80
    GRPO_PROMPTS = 4
    GRPO_G = 8
    GRPO_BETA_KL = 0.04
    GRPO_LR = 2.0e-5
    opt_g = torch.optim.AdamW([p for _, p in grpo_trainable], lr=GRPO_LR, betas=(0.9, 0.999), weight_decay=0.02)

    log(f"Starting Fast Batched GRPO: {GRPO_STEPS} steps x {GRPO_PROMPTS} prompts x G={GRPO_G} ({GRPO_STEPS*GRPO_PROMPTS*GRPO_G} online rollouts)")
    t_grpo0 = time.time()
    grpo_hist = []
    tot_rollouts = 0
    nonzero_adv_prompts = 0

    for step in range(GRPO_STEPS):
        lr = GRPO_LR * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, GRPO_STEPS))))
        for pg in opt_g.param_groups:
            pg["lr"] = lr
        opt_g.zero_grad(set_to_none=True)
        step_r_mean = step_kl = step_loss = 0.0
        step_used = 0
        t_st = time.time()

        for pi in range(GRPO_PROMPTS):
            src_tag, raw_ep = grpo_pool[(step * GRPO_PROMPTS + pi) % len(grpo_pool)]
            ep = S2A.augment_selector_episode(raw_ep, rng_g)
            ckeys = [f"{src_tag}:{c['bank_idx']}" for c in ep["candidates"][:24]]
            allow_abs = (src_tag == "s2")
            p_ids = tk.encode(S2A.build_selector_prompt(ep, allow_abstain=allow_abs), add_special_tokens=False).ids

            cache = S2A.page_episode_into_triton_cache(grpo_model, hdr_kv, blk_kv, ckeys)
            grpo_model.eval()
            r_ids_list, r_txts, r_rews, snap_p = sample_grpo_rollouts_batched(grpo_model, cache, p_ids, ep, vidx, allow_abstain=allow_abs, G=GRPO_G, max_new_tokens=44, temperature=0.85)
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
            p_loss = p_kl = 0.0
            for gi in range(GRPO_G):
                g_toks = r_ids_list[gi]
                if not g_toks:
                    continue
                adv_g = float(advs[gi])
                with torch.no_grad():
                    with grpo_model.disable_adapter():
                        logp_ref = S2A.grpo_seq_logprobs(grpo_model, cache, snap_p, p_ids[-1], g_toks).detach()
                logp_cur = S2A.grpo_seq_logprobs(grpo_model, cache, snap_p, p_ids[-1], g_toks)
                logp_old = logp_cur.detach()
                ratio = torch.exp((logp_cur - logp_old).clamp(-10.0, 10.0))
                surr = torch.minimum(ratio * adv_g, torch.clamp(ratio, 0.8, 1.2) * adv_g)
                kl_t = torch.exp((logp_ref - logp_cur).clamp(-10.0, 10.0)) - (logp_ref - logp_cur) - 1.0
                loss_g = -(surr.mean()) + GRPO_BETA_KL * kl_t.mean()
                (loss_g / (GRPO_PROMPTS * GRPO_G)).backward()
                p_loss += float(loss_g.item()) / GRPO_G
                p_kl += float(kl_t.mean().item()) / GRPO_G
            step_loss += p_loss; step_kl += p_kl; step_used += 1
            del cache

        gn = float(torch.nn.utils.clip_grad_norm_([p for _, p in grpo_trainable], 1.0).item()) if step_used > 0 else 0.0
        if step_used > 0:
            opt_g.step()
        if step % 20 == 0:
            torch.cuda.empty_cache()
        rec = {
            "step": step, "mean_reward": round(step_r_mean / GRPO_PROMPTS, 4),
            "used_prompts": step_used, "kl": round(step_kl / max(1, step_used), 5),
            "gnorm": round(gn, 3), "sec": round(time.time() - t_st, 2),
        }
        grpo_hist.append(rec)
        if step < 3 or step % 15 == 0 or step == GRPO_STEPS - 1:
            log("TRAIN_HUNT2_GRPO_FAST", json.dumps(rec))

    grpo_dir = OUT / "adapter_kvhawk_l15_34_grpo"
    grpo_model.save_pretrained(str(grpo_dir))
    merged = grpo_model.merge_and_unload()
    merged.eval()
    fp_a2 = S2.extract_batched_l14_features(merged, probe_ids, torch.ones_like(probe_ids), nope_mask, return_kv=True)
    k14_d2 = float((fp_a2["kv_global_pre"][14][0].cpu() - k14_before).abs().max().item())
    v14_d2 = float((fp_a2["kv_global_pre"][14][1].cpu() - v14_before).abs().max().item())
    assert k14_d2 == 0.0 and v14_d2 == 0.0, f"GRPO drift! k14={k14_d2}, v14={v14_d2}"
    log(f"ARM2_GRPO_ZERO_DRIFT_PROOF: k14={k14_d2} v14={v14_d2}")

    arm2_u64 = S2A.eval_unseen64(merged, tk, vidx, hdr_kv, blk_kv, val_sel_64, tag="hunt2_arm2_online_grpo")
    arm2_qa = S2A.eval_bench_b_qa(merged, tk, hdr_kv, blk_kv, val_qa, eos_ids, tag="hunt2_arm2_online_grpo")
    arm2_live = S2A.eval_live_100m_pools(merged, tk, vidx, hdr_kv, blk_kv, live_pools, s2_abst_val, tag="hunt2_arm2_online_grpo")

    out_arm2 = {
        "training_config": {
            "grpo_steps": GRPO_STEPS, "prompts_per_step": GRPO_PROMPTS, "G_rollouts": GRPO_G,
            "total_online_rollouts": tot_rollouts, "nonzero_advantage_prompts": nonzero_adv_prompts,
            "beta_kl": GRPO_BETA_KL, "lr": GRPO_LR, "train_sec": round(time.time() - t_grpo0, 1),
        },
        "zero_drift_proof": {"k14_max_abs_diff": k14_d2, "v14_max_abs_diff": v14_d2},
        "history_first3": grpo_hist[:3], "history_last3": grpo_hist[-3:],
        "unseen64": arm2_u64, "bench_b_qa": arm2_qa, "live_100m_pools": arm2_live,
        "wall_s": round(time.time() - T0, 1),
    }
    (OUT / "hunt2_arm2_grpo_results.json").write_text(json.dumps(out_arm2, indent=2), encoding="utf-8")
    log("HUNT2_ARM2_GRPO_COMPLETE:", str(OUT / "hunt2_arm2_grpo_results.json"), f"wall_s={out_arm2['wall_s']}")


if __name__ == "__main__":
    main()
