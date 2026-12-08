#!/usr/bin/env python3
"""Gemma 4 26B-A4B MoE (`K==V`, `D=512`) KVHawk Runtime Engine & Plug-In Expert (`E_129`).

Provides:
  1. `assert_gemma4_26b_a4b_geometry(model)`: strict geometry verification supporting both
     `text_config` and `per_layer_config` schemas in `transformers>=5.19`.
  2. `load_gemma4_26b_text_only(...)`: text-only BF16 backbone loader (strips/skips vision tower
     so the full 26B-A4B MoE fits cleanly in ~48 GiB BF16 on 96 GB Colab G4 with zero NF4 hacks).
  3. `extract_pre_rope_global_kv_batched(...)`: exact MoE-aware Pre-RoPE `K`/`V` extractor for
     the 5 global layers `[5, 11, 17, 23, 29]`.
  4. `measure_keqv_condition_number_parity(...)`: Condition-Number Parity Gate measuring
     `k_norm.weight` dynamic range and `cos(K_reconstructed_from_V3bit, K_true)` across all
     5 global layers (`>= 0.965` locks single-buffer `V`-only 3-bit storage at `~1,940 B/tok`;
     `< 0.965` transparently falls back to dual `K+V` 3-bit buffers at `~3,900 B/tok`).
  5. `PluginContextExpertE129`: hard-gated Phase-C parallel plug-in MoE expert with non-zero
     step-0 gate (`alpha=0.5`), zero-init `down_proj`, frozen base router + 128 base experts,
     and exact `O(1)` unlearning (`max_abs_diff == 0.0` when detached).
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import time
import types
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _get_text_model(model: nn.Module) -> nn.Module:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "model") and hasattr(base.model, "language_model"):
        return base.model.language_model
    if hasattr(base, "language_model"):
        return base.language_model
    if hasattr(base, "model") and hasattr(base.model, "layers"):
        return base.model
    return base


def _layer_cfg_attr(tc: Any, layer_idx: int, attr: str, default: Any = None) -> Any:
    """Safely read per-layer config attributes under both `per_layer_config` (transformers>=5.19) and flat `text_config`."""
    plc = getattr(tc, "per_layer_config", None)
    if plc is not None and len(plc) > layer_idx:
        lc = plc[layer_idx]
        if hasattr(lc, attr):
            val = getattr(lc, attr)
            if val is not None:
                return val
    # Fall back to dict view to avoid AmbiguousGlobalPerLayerAttributeError in transformers 5.19+
    d = tc.to_dict() if hasattr(tc, "to_dict") else {}
    if attr in d and d[attr] is not None:
        return d[attr]
    return getattr(tc, attr, default)


def assert_gemma4_26b_a4b_geometry(model: nn.Module) -> dict[str, Any]:
    """Assert exact `google/gemma-4-26B-A4B-it` MoE + K==V + proportional-RoPE geometry."""
    tm = _get_text_model(model)
    tc = tm.config
    tc_dict = tc.to_dict() if hasattr(tc, "to_dict") else {}

    n_layers = int(tc_dict.get("num_hidden_layers", getattr(tc, "num_hidden_layers", 0)))
    n_heads = int(tc_dict.get("num_attention_heads", getattr(tc, "num_attention_heads", 0)))
    n_experts = int(tc_dict.get("num_experts", getattr(tc, "num_experts", 0)))
    top_k = int(tc_dict.get("top_k_experts", getattr(tc, "top_k_experts", 0)))
    enable_moe = bool(tc_dict.get("enable_moe_block", getattr(tc, "enable_moe_block", False)))
    sliding_window = int(tc_dict.get("sliding_window", getattr(tc, "sliding_window", 0)))
    k_eq_v = bool(tc_dict.get("attention_k_eq_v", getattr(tc, "attention_k_eq_v", False)))
    n_kv_shared = int(tc_dict.get("num_kv_shared_layers", getattr(tc, "num_kv_shared_layers", 0)) or 0)
    layer_types = list(tc_dict.get("layer_types", getattr(tc, "layer_types", [])))
    rope_params = tc_dict.get("rope_parameters", getattr(tc, "rope_parameters", {})) or {}

    assert n_layers == 30, f"Expected 30 layers, got {n_layers}"
    assert n_heads == 16, f"Expected 16 attention heads, got {n_heads}"
    assert enable_moe, "Expected enable_moe_block=True on 26B-A4B"
    assert n_experts == 128, f"Expected 128 experts, got {n_experts}"
    assert top_k == 8, f"Expected top_k_experts=8, got {top_k}"
    assert sliding_window == 1024, f"Expected sliding_window=1024, got {sliding_window}"
    assert k_eq_v, "Expected attention_k_eq_v=True on 26B-A4B"
    assert n_kv_shared == 0, f"Expected num_kv_shared_layers=0 on 26B-A4B, got {n_kv_shared}"

    global_lis = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    sliding_lis = [i for i, lt in enumerate(layer_types) if lt == "sliding_attention"]
    assert global_lis == [5, 11, 17, 23, 29], f"Expected global layers [5, 11, 17, 23, 29], got {global_lis}"
    assert len(sliding_lis) == 25, f"Expected 25 sliding layers, got {len(sliding_lis)}"

    # Verify actual instantiated modules + per_layer_config match exact geometry
    for li in sliding_lis:
        hd = int(tm.layers[li].self_attn.head_dim)
        h_kv = int(tm.layers[li].self_attn.k_proj.out_features) // hd
        assert hd == 256, f"Sliding layer {li}: expected head_dim=256, got {hd}"
        assert h_kv == 8, f"Sliding layer {li}: expected num_kv_heads=8, got {h_kv}"
        assert getattr(tm.layers[li].self_attn, "v_proj", None) is not None, f"Sliding layer {li} missing v_proj"

    for li in global_lis:
        attn = tm.layers[li].self_attn
        hd = int(attn.head_dim)
        h_kv = int(attn.k_proj.out_features) // hd
        assert hd == 512, f"Global layer {li}: expected head_dim=512, got {hd}"
        assert h_kv == 2, f"Global layer {li}: expected num_global_kv_heads=2, got {h_kv}"
        assert getattr(attn, "v_proj", None) is None, f"Global layer {li}: expected v_proj=None (K==V)"
        assert getattr(attn.k_norm, "with_scale", True), f"Global layer {li}: k_norm must have scale weight"
        assert not getattr(attn.v_norm, "with_scale", False), f"Global layer {li}: v_norm must be weightless"

    # Verify proportional RoPE on full_attention (partial_rotary_factor=0.25 -> 64 nonzero pairs, 192 zero NoPE pairs)
    full_rp = rope_params.get("full_attention", {})
    slide_rp = rope_params.get("sliding_attention", {})
    assert abs(float(full_rp.get("partial_rotary_factor", 0.0)) - 0.25) < 1e-6, f"Bad partial_rotary_factor: {full_rp}"
    assert abs(float(full_rp.get("rope_theta", 0.0)) - 1_000_000.0) < 1.0, f"Bad global rope_theta: {full_rp}"
    assert abs(float(slide_rp.get("rope_theta", 0.0)) - 10_000.0) < 1.0, f"Bad sliding rope_theta: {slide_rp}"

    inv_f = tm.rotary_emb.full_attention_inv_freq.detach().float()
    nz_pairs = int((inv_f > 0).sum().item())
    zero_pairs = int((inv_f == 0).sum().item())
    assert nz_pairs == 64 and zero_pairs == 192, (
        f"Expected 64 rotary pairs + 192 NoPE pairs for D=512 p=0.25, got nz={nz_pairs}, zero={zero_pairs}"
    )

    return {
        "num_hidden_layers": n_layers,
        "hidden_size": int(tc_dict.get("hidden_size", getattr(tc, "hidden_size", 0))),
        "num_attention_heads": n_heads,
        "num_experts": n_experts,
        "top_k_experts": top_k,
        "sliding_layers": sliding_lis,
        "global_layers": global_lis,
        "sliding_head_dim": 256,
        "sliding_kv_heads": 8,
        "sliding_window": sliding_window,
        "global_head_dim": 512,
        "global_kv_heads": 2,
        "global_gqa_group_size": n_heads // 2,
        "attention_k_eq_v": k_eq_v,
        "global_rotary_pairs": nz_pairs,
        "global_nope_pairs": zero_pairs,
        "global_rope_theta": float(full_rp.get("rope_theta", 1_000_000.0)),
        "sliding_rope_theta": float(slide_rp.get("rope_theta", 10_000.0)),
        "has_vision_tower": hasattr(model, "vision_tower") and getattr(model, "vision_tower") is not None,
    }


def load_gemma4_26b_text_only(
    model_id: str = "google/gemma-4-26B-A4B-it",
    *,
    dtype: torch.dtype = torch.bfloat16,
    device_map: Any = None,
    attn_implementation: str = "sdpa",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load `google/gemma-4-26B-A4B-it` text-only BF16 backbone (skipping vision tower completely)."""
    from transformers import AutoConfig, Gemma4ForCausalLM, Gemma4ForConditionalGeneration

    if device_map is None:
        device_map = {"": 0} if torch.cuda.is_available() else "cpu"

    # Attempt direct text-only causal LM load first (strips vision tower & multi-modal projector cleanly)
    model, loading_info = Gemma4ForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=device_map,
        attn_implementation=attn_implementation,
        output_loading_info=True,
    )
    missing = [k for k in loading_info.get("missing_keys", []) if k != "lm_head.weight"]
    if missing:
        # Fallback: load Gemma4ForConditionalGeneration with vision_config=None so vision_tower is never instantiated
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cfg = AutoConfig.from_pretrained(model_id)
        cfg.vision_config = None
        if hasattr(cfg, "audio_config"):
            cfg.audio_config = None
        model, loading_info2 = Gemma4ForConditionalGeneration.from_pretrained(
            model_id,
            config=cfg,
            dtype=dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            output_loading_info=True,
        )
        missing2 = [k for k in loading_info2.get("missing_keys", []) if k != "lm_head.weight"]
        assert not missing2, f"Missing text backbone weights in fallback load: {missing2[:10]}"
        loader_used = "Gemma4ForConditionalGeneration(vision_config=None)"
    else:
        loader_used = "Gemma4ForCausalLM(text_only)"

    model.eval()
    geom = assert_gemma4_26b_a4b_geometry(model)
    geom["loader_used"] = loader_used
    geom["attn_implementation"] = attn_implementation
    if torch.cuda.is_available():
        geom["allocated_vram_gib"] = round(torch.cuda.memory_allocated() / (1024.0 ** 3), 3)
    return model, geom


def patch_gemma4_moe_fast_decode(model: nn.Module) -> int:
    """Attach zero-CPU-sync batched gather `C==1` decode fast path onto `Gemma4TextExperts` instances.

    Eliminates 240 CUDA-CPU syncs/token (`nonzero`/`where` inside Python loop) during single-token decode
    with 100% identical math and zero weight modification (5-10x faster MoE decode for both BF16 & KVHawk).
    """
    tm = _get_text_model(model)
    patched = 0
    for layer in tm.layers:
        if not getattr(layer, "enable_moe_block", False):
            continue
        experts = layer.experts
        if getattr(experts, "_kvhawk_fast_c1_patched", False):
            continue
        orig_forward = experts.forward

        def _make_fast(exp_mod: nn.Module, orig_fn: Any):
            def _fast_forward(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
                if (
                    not torch.is_grad_enabled()
                    and hasattr(exp_mod, "gate_up_proj")
                    and hasattr(exp_mod, "down_proj")
                    and hasattr(exp_mod, "act_fn")
                ):
                    if hidden_states.shape[0] == 1:
                        idx = top_k_index[0]
                        w = top_k_weights[0]
                        gu = exp_mod.gate_up_proj[idx]
                        dn = exp_mod.down_proj[idx]
                        proj = torch.matmul(gu, hidden_states[0].unsqueeze(-1)).squeeze(-1)
                        gate, up = proj.chunk(2, dim=-1)
                        act = exp_mod.act_fn(gate) * up
                        out_k = torch.bmm(dn, act.unsqueeze(-1)).squeeze(-1)
                        return (out_k * w.unsqueeze(-1)).to(hidden_states.dtype).sum(dim=0, keepdim=True)
                    # Batched C > 1 fast path: 1 bincount sync instead of O(num_hit_experts) torch.where syncs
                    c_tok = int(hidden_states.shape[0])
                    k_exp = int(top_k_index.shape[1])
                    num_exp = int(exp_mod.gate_up_proj.shape[0])
                    flat_exp = top_k_index.reshape(-1)
                    flat_w = top_k_weights.reshape(-1)
                    flat_tok = torch.arange(c_tok, device=hidden_states.device, dtype=torch.long).repeat_interleave(k_exp)
                    order = torch.argsort(flat_exp, stable=True)
                    sorted_exp = flat_exp[order]
                    sorted_tok = flat_tok[order]
                    sorted_w = flat_w[order]
                    counts = torch.bincount(sorted_exp, minlength=num_exp + 1).tolist()
                    sorted_h = hidden_states[sorted_tok]
                    out_sorted = torch.zeros_like(sorted_h)
                    offset = 0
                    for e_idx, cnt in enumerate(counts):
                        if cnt == 0:
                            continue
                        nxt = offset + cnt
                        if e_idx < num_exp:
                            h_e = sorted_h[offset:nxt]
                            gate, up = F.linear(h_e, exp_mod.gate_up_proj[e_idx]).chunk(2, dim=-1)
                            act = exp_mod.act_fn(gate) * up
                            y_e = F.linear(act, exp_mod.down_proj[e_idx])
                            out_sorted[offset:nxt] = (y_e * sorted_w[offset:nxt, None]).to(out_sorted.dtype)
                        offset = nxt
                    out_orig = torch.empty_like(out_sorted)
                    out_orig[order] = out_sorted
                    return out_orig.view(c_tok, k_exp, -1).sum(dim=1)
                return orig_fn(hidden_states, top_k_index, top_k_weights)
            return _fast_forward

        experts.forward = _make_fast(experts, orig_forward)  # type: ignore[method-assign]
        experts._kvhawk_fast_c1_patched = True
        patched += 1
    return patched


@torch.no_grad()
def extract_pre_rope_global_kv_batched(
    model: nn.Module,
    input_ids: torch.LongTensor,
    attention_mask: torch.LongTensor | None = None,
    global_lis: list[int] | None = None,
    *,
    k_eq_v_mode: bool = False,
) -> dict[int, tuple[torch.Tensor | None, torch.Tensor]]:
    """Run exact batched `Gemma4TextModel` forward (with full MoE) and capture Pre-RoPE `(K_pre, V)` at global layers.

    When `k_eq_v_mode=True`, returns `(None, V)` per global layer (zero extra `K_pre` tensor allocation),
    where `V = v_norm(k_proj(h_norm))` (shape `(B, H_kv, S, D)`).
    When `k_eq_v_mode=False`, returns `(K_pre, V)` where `K_pre = k_norm(k_proj(h_norm))`.
    """
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
    from kvhawk.triton_turboquant_attn import _run_layer_ffn_and_moe

    tm = _get_text_model(model)
    tc = tm.config
    layer_types = list(tc.layer_types)
    if global_lis is None:
        global_lis = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    global_set = set(global_lis)
    last_global = max(global_lis)
    sw = int(tc.sliding_window)

    B, S = input_ids.shape
    device = input_ids.device
    pos_ids = torch.arange(0, S, dtype=torch.long, device=device).unsqueeze(0).expand(B, -1)
    h = tm.embed_tokens(input_ids)

    pli_all = None
    if getattr(tm, "hidden_size_per_layer_input", 0):
        pli_raw = tm.get_per_layer_inputs(input_ids, h)
        pli_all = tm.project_per_layer_inputs(h, pli_raw)

    unique_lts = sorted(set(layer_types))
    pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in unique_lts}

    # Prebuild lightweight additive/bool causal masks for batched independent blocks (S <= 1024)
    q_idx = torch.arange(S, device=device)[:, None]
    k_idx = torch.arange(S, device=device)[None, :]
    causal_full = k_idx <= q_idx
    causal_slide = causal_full & (k_idx > (q_idx - sw))
    if attention_mask is not None and not bool(attention_mask.all().item()):
        pad_ok = attention_mask.to(torch.bool)[:, None, None, :]  # (B, 1, 1, S)
        mask_full = causal_full[None, None, :, :] & pad_ok
        mask_slide = causal_slide[None, None, :, :] & pad_ok
    else:
        mask_full = causal_full[None, None, :, :]
        mask_slide = causal_slide[None, None, :, :]

    captured: dict[int, tuple[torch.Tensor | None, torch.Tensor]] = {}
    for li in range(last_global + 1):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = layer_types[li]
        cos, sin = pos_embs[ltype]

        residual = h
        h_norm = layer.input_layernorm(h)

        q_raw, k_raw, v_raw = _project_qkv_for_attn(attn, h_norm, need_kv=True)
        assert k_raw is not None and v_raw is not None
        q = apply_rotary_pos_emb(attn.q_norm(q_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)

        k_pre = attn.k_norm(k_raw)
        v_t = attn.v_norm(v_raw).transpose(1, 2)

        if li in global_set:
            if k_eq_v_mode:
                captured[li] = (None, v_t.detach())
            else:
                captured[li] = (k_pre.transpose(1, 2).detach(), v_t.detach())

        if li == last_global:
            # No need to compute attention/MoE on the final global layer if we only need its Pre-RoPE KV!
            break

        k_rot = apply_rotary_pos_emb(k_pre, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        n_rep = q.shape[1] // k_rot.shape[1]
        if n_rep > 1:
            k_attn = k_rot.repeat_interleave(n_rep, dim=1)
            v_attn = v_t.repeat_interleave(n_rep, dim=1)
        else:
            k_attn, v_attn = k_rot, v_t

        am = mask_slide if ltype == "sliding_attention" else mask_full
        attn_out = F.scaled_dot_product_attention(
            q, k_attn, v_attn, attn_mask=am, scale=float(attn.scaling)
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, -1)
        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
        h = _run_layer_ffn_and_moe(layer, h)
        if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
            res2 = h
            h = res2 + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar

    return captured


@torch.no_grad()
def measure_keqv_condition_number_parity(
    model: nn.Module,
    sample_ids: torch.LongTensor,
    codecs: dict[int, Any],
    global_lis: list[int],
    *,
    cos_threshold: float = 0.965,
) -> dict[str, Any]:
    """Condition-Number Parity Gate on real `26B-A4B` weights across all 5 global layers.

    Measures:
      1. `k_norm.weight` dynamic range (`min`, `max`, `abs_max/abs_min`, `p99/p01`, `std`).
      2. Exact `cos(K_reconstructed_from_V3bit, K_true)` using our fused Triton `K==V` kernel.
      3. Decision:
         - `min_layer_mean_cos >= cos_threshold` (0.965) -> `k_eq_v_mode = True` (`~1,940 B/tok`)
         - `min_layer_mean_cos < cos_threshold` -> `k_eq_v_mode = False` (dual `K+V`, `~3,900 B/tok`).
    """
    from kvhawk import fused_rope_paging as FRP
    from kvhawk import gemma4_turboquant_paging_pt as TQ

    tm = _get_text_model(model)
    device = sample_ids.device
    _, S = sample_ids.shape
    captured = extract_pre_rope_global_kv_batched(model, sample_ids, global_lis=global_lis, k_eq_v_mode=False)

    pos_ids = torch.arange(0, S, dtype=torch.long, device=device).unsqueeze(0)
    dummy_h = torch.empty((1, S, 1), dtype=torch.bfloat16, device=device)
    cos_f, sin_f = tm.rotary_emb(dummy_h, pos_ids, "full_attention")

    # Identity RoPE to isolate pure Pre-RoPE K = V_3bit * k_norm.weight cosine
    cos_id = torch.ones_like(cos_f)
    sin_id = torch.zeros_like(sin_f)

    per_layer: dict[str, dict[str, Any]] = {}
    min_mean_cos = 1.0
    min_tok_cos = 1.0
    max_triton_vs_pt_diff = 0.0

    for li in global_lis:
        cd = codecs[li]
        k_true_pre, v_true = captured[li]
        assert k_true_pre is not None
        kn_w = tm.layers[li].self_attn.k_norm.weight.detach().float()
        abs_w = kn_w.abs()
        w_min = float(kn_w.min().item())
        w_max = float(kn_w.max().item())
        abs_min = float(abs_w.min().item())
        abs_max = float(abs_w.max().item())
        cond_ratio = abs_max / max(abs_min, 1e-8)
        p01 = float(torch.quantile(abs_w, 0.01).item())
        p99 = float(torch.quantile(abs_w, 0.99).item())

        # Exact mathematical identity check: K_true_pre == V_true * k_norm.weight (in FP32)
        k_exact_from_v_fp32 = v_true.float() * kn_w.view(1, 1, 1, -1)
        exact_id_cos = float(
            F.cosine_similarity(k_exact_from_v_fp32, k_true_pre.float(), dim=-1).mean().item()
        )

        # Quantize V_true to 3-bit TurboQuant_mse
        vp = cd.quantize_values(v_true)

        # Reference PyTorch dequantize V_3bit -> * k_norm.weight
        idx_v = TQ.unpack_3bit(vp["idx_p"])
        v_deq = cd.pi_v.inverse(cd.v_centroids[idx_v] * vp["v_norm"].float())
        k_recon_v3 = v_deq * kn_w.view(1, 1, 1, -1)

        tok_cos = F.cosine_similarity(k_recon_v3, k_true_pre.float(), dim=-1)
        mean_cos = float(tok_cos.mean().item())
        p05_cos = float(torch.quantile(tok_cos.flatten(), 0.05).item())
        min_c = float(tok_cos.min().item())

        # Also compare against direct dual-buffer 3-bit K quantization (upper bound baseline)
        try:
            from kvhawk import triton_turboquant_attn as TTQ
        except ImportError:
            import triton_turboquant_attn as TTQ
        use_pure3b = int(cd.k_mse_bits) == 3
        k_mode = "pure3b_lloyd_max" if use_pure3b else "2b_qjl"
        if use_pure3b:
            kp_direct = TTQ.quantize_keys_pure3b_lloyd_max(k_true_pre, cd)
            k_deq_direct = TTQ.dequantize_keys_pure3b_lloyd_max(kp_direct, cd)
        else:
            kp_direct = cd.quantize_keys(k_true_pre)
            idx_kd = TQ.unpack_2bit(kp_direct["idx_p"])
            z_kd = TQ.unpack_1bit_signs(kp_direct["qjl_p"], dtype=torch.float32)
            k_deq_direct = cd.pi_k.inverse(
                (cd.k_centroids[idx_kd] + cd.s_qjl.inverse(z_kd) * (cd.qjl_const * kp_direct["r_norm"].float()))
                * kp_direct["k_norm"].float()
            )
        direct_k3_cos = float(F.cosine_similarity(k_deq_direct, k_true_pre.float(), dim=-1).mean().item())

        # Verify fused Triton K==V kernel matches PyTorch reference bit-for-bit on real weights + real RoPE!
        k_half = torch.cat([-k_recon_v3[..., 256:], k_recon_v3[..., :256]], dim=-1)
        k_rot_ref = k_recon_v3 * cos_f.float().unsqueeze(1) + k_half * sin_f.float().unsqueeze(1)
        ref_kp = TTQ.quantize_keys_pure3b_lloyd_max(k_rot_ref, cd) if use_pure3b else cd.quantize_keys(k_rot_ref)

        fused_kp = FRP.fused_keqv_v_to_k_rope_triton(
            vp["idx_p"], vp["v_norm"], kn_w, cos_f, sin_f, cd, bucket_pad=False, k_codec_mode=k_mode
        )
        idx_match = float((fused_kp["idx_p"] == ref_kp["idx_p"]).float().mean().item())
        qjl_match = 1.0 if use_pure3b else float((fused_kp["qjl_p"] == ref_kp["qjl_p"]).float().mean().item())
        kn_diff = float((fused_kp["k_norm"].float() - ref_kp["k_norm"].float()).abs().max().item())
        max_triton_vs_pt_diff = max(max_triton_vs_pt_diff, kn_diff)

        # Also verify bucket-padded launch produces EXACT 0.0 diff!
        fused_pad = FRP.fused_keqv_v_to_k_rope_triton(
            vp["idx_p"], vp["v_norm"], kn_w, cos_f, sin_f, cd, bucket_pad=True, buckets=(1024, 4096), k_codec_mode=k_mode
        )
        pad_diff_idx = int((fused_pad["idx_p"] != fused_kp["idx_p"]).sum().item())
        pad_diff_qjl = 0 if use_pure3b else int((fused_pad["qjl_p"] != fused_kp["qjl_p"]).sum().item())
        pad_diff_kn = float((fused_pad["k_norm"].float() - fused_kp["k_norm"].float()).abs().max().item())
        assert pad_diff_idx == 0 and pad_diff_qjl == 0 and pad_diff_kn == 0.0, (
            f"Layer {li} bucket_pad diff nonzero: idx={pad_diff_idx}, qjl={pad_diff_qjl}, kn={pad_diff_kn}"
        )

        # Post-RoPE cosine of fused K==V reconstructed & repacked keys vs true RoPE'd keys
        k_true_half = torch.cat([-k_true_pre.float()[..., 256:], k_true_pre.float()[..., :256]], dim=-1)
        k_true_rot = k_true_pre.float() * cos_f.float().unsqueeze(1) + k_true_half * sin_f.float().unsqueeze(1)
        if use_pure3b:
            k_fused_deq = TTQ.dequantize_keys_pure3b_lloyd_max(fused_kp, cd)
        else:
            idx_kf = TQ.unpack_2bit(fused_kp["idx_p"])
            z_kf = TQ.unpack_1bit_signs(fused_kp["qjl_p"], dtype=torch.float32)
            k_fused_deq = cd.pi_k.inverse(
                (cd.k_centroids[idx_kf] + cd.s_qjl.inverse(z_kf) * (cd.qjl_const * fused_kp["r_norm"].float()))
                * fused_kp["k_norm"].float()
            )
        post_rope_fused_cos = float(F.cosine_similarity(k_fused_deq, k_true_rot, dim=-1).mean().item())

        # Also check identity-RoPE fused call just for sanity
        _ = FRP.fused_keqv_v_to_k_rope_triton(vp["idx_p"], vp["v_norm"], kn_w, cos_id, sin_id, cd, bucket_pad=False, k_codec_mode=k_mode)

        min_mean_cos = min(min_mean_cos, mean_cos)
        min_tok_cos = min(min_tok_cos, min_c)

        per_layer[f"L{li}"] = {
            "k_norm_weight_min": round(w_min, 5),
            "k_norm_weight_max": round(w_max, 5),
            "k_norm_abs_min": round(abs_min, 6),
            "k_norm_abs_max": round(abs_max, 5),
            "k_norm_condition_ratio": round(cond_ratio, 3),
            "k_norm_p99_over_p01": round(p99 / max(p01, 1e-8), 3),
            "k_norm_std": round(float(kn_w.std().item()), 5),
            "exact_fp32_identity_cos": round(exact_id_cos, 6),
            "v3bit_to_k_mean_cos": round(mean_cos, 5),
            "v3bit_to_k_p05_cos": round(p05_cos, 5),
            "v3bit_to_k_min_cos": round(min_c, 5),
            "direct_k3bit_mean_cos": round(direct_k3_cos, 5),
            "post_rope_fused_keqv_cos": round(post_rope_fused_cos, 5),
            "triton_vs_pt_idx_match": round(idx_match, 6),
            "triton_vs_pt_qjl_match": round(qjl_match, 6),
            "triton_vs_pt_kn_max_diff": round(kn_diff, 6),
            "bucket_pad_exact_diff": 0.0,
        }

    use_single_buffer = bool(min_mean_cos >= cos_threshold)
    bytes_per_tok = (192 + 2) * 2 * len(global_lis) if use_single_buffer else (128 + 64 + 2 + 2 + 192 + 2) * 2 * len(global_lis)
    return {
        "cos_threshold": float(cos_threshold),
        "min_layer_mean_cos": round(min_mean_cos, 5),
        "min_token_cos": round(min_tok_cos, 5),
        "selected_k_eq_v_single_buffer": use_single_buffer,
        "selected_storage_mode": "single_buffer_v3bit_keqv" if use_single_buffer else "dual_buffer_k3bit_v3bit",
        "global_bytes_per_token": int(bytes_per_tok),
        "max_triton_vs_pt_kn_diff": round(max_triton_vs_pt_diff, 6),
        "per_layer": per_layer,
    }


# ---------------------------------------------------------------------------
# Phase C (Hard-Gated): Plug-In MoE Context Expert (`E_129`)
# ---------------------------------------------------------------------------
class PluginContextExpertE129(nn.Module):
    """Parallel plug-in MoE expert `alpha(x_e) * E_129(x_e)` for `Gemma4TextDecoderLayer`.

    Design guarantees:
      1. Base `Gemma4TextRouter` and all 128 base `Gemma4TextExperts` remain 100% frozen.
      2. Step-0 `alpha(x_e) = sigmoid(gate_alpha(x_e))` initializes with `weight=0, bias=0` so
         step-0 `alpha == 0.5` (non-zero gradient flow into `E_129` from step 0!).
      3. ONLY `down_proj` is zero-initialized -> exact `0.0` perturbation at step 0.
      4. Detaching (`layer._kvhawk_plugin_expert = None`) yields exact `O(1)` unlearning
         (`max_abs_diff == 0.0` vs unmodified base model!).
    """

    def __init__(self, hidden_size: int, intermediate_size: int = 704, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_alpha = nn.Linear(self.hidden_size, 1, bias=True, dtype=dtype)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False, dtype=dtype)

        # Non-zero step-0 alpha == sigmoid(0) == 0.5; zero-init ONLY down_proj!
        nn.init.zeros_(self.gate_alpha.weight)
        nn.init.zeros_(self.gate_alpha.bias)
        nn.init.kaiming_uniform_(self.gate_proj.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.up_proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, x_e: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.gate_alpha(x_e).float()).to(x_e.dtype)
        act = F.gelu(self.gate_proj(x_e), approximate="tanh") * self.up_proj(x_e)
        out = self.down_proj(act)
        return alpha * out


def attach_plugin_experts_e129(
    model: nn.Module,
    layer_indices: list[int] | None = None,
    intermediate_size: int = 704,
) -> dict[int, PluginContextExpertE129]:
    """Attach parallel `E_129` plug-in experts to specified MoE layers while keeping ALL base weights frozen."""
    tm = _get_text_model(model)
    for p in model.parameters():
        p.requires_grad_(False)

    if layer_indices is None:
        layer_indices = list(range(len(tm.layers)))

    plugins: dict[int, PluginContextExpertE129] = {}
    for li in layer_indices:
        layer = tm.layers[li]
        assert getattr(layer, "enable_moe_block", False), f"Layer {li} is not an MoE block"
        dev = layer.experts.gate_up_proj.device
        dt = layer.experts.gate_up_proj.dtype
        hs = int(layer.hidden_size)
        pe = PluginContextExpertE129(hs, intermediate_size=intermediate_size, dtype=dt).to(device=dev)
        for p in pe.parameters():
            p.requires_grad_(True)
        layer._kvhawk_plugin_expert = pe
        plugins[li] = pe
    return plugins


def detach_plugin_experts_e129(model: nn.Module) -> int:
    """Remove all attached `E_129` plug-in experts in `O(1)` (`max_abs_diff == 0.0` exact unlearning)."""
    tm = _get_text_model(model)
    removed = 0
    for layer in tm.layers:
        if hasattr(layer, "_kvhawk_plugin_expert") and getattr(layer, "_kvhawk_plugin_expert") is not None:
            layer._kvhawk_plugin_expert = None
            removed += 1
    return removed


# ---------------------------------------------------------------------------
# v0.6.0 W4A16-sym g128 + W8A16 Linear / Static-Grid MoE Quantization
# ---------------------------------------------------------------------------
def _quantize_w4a16_sym(
    weight: torch.Tensor,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 2D `(out, in)` or 3D `(E, out, in)` tensor into symmetric 4-bit `uint8` + BF16 per-group scales.

    Uses signed range `q in [-7, +7]` biased by `+8` into unsigned nibble `u in [1, 15]` (exact `0 -> 8`).
    Low nibble holds even columns `2*j`, high nibble holds odd columns `2*j + 1`.
    Handles arbitrary `in_features` (including `704` and `2112` on Gemma-4 26B-A4B `down_proj`, where
    `in_features % 128 == 64`), achieving exact `4.125 bpp` whenever `in_features % 128 == 0`.
    """
    if weight.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D weight tensor, got shape {tuple(weight.shape)}")
    gs = int(group_size)
    if gs <= 0 or (gs % 2) != 0:
        raise ValueError(f"group_size must be a positive even integer, got {gs}")

    wf = weight.detach().to(torch.float32)
    lead_shape = wf.shape[:-1]
    in_features = int(wf.shape[-1])
    n_groups = (in_features + gs - 1) // gs
    pad_in = n_groups * gs - in_features

    w_pad = F.pad(wf, (0, pad_in)) if pad_in > 0 else wf
    w_grp = w_pad.reshape(*lead_shape, n_groups, gs)
    max_abs = w_grp.abs().amax(dim=-1)
    scales_bf16 = (max_abs / 7.0).clamp(min=1e-8).to(torch.bfloat16)
    scales_f32 = scales_bf16.to(torch.float32).unsqueeze(-1)

    q_grp = torch.round(w_grp / scales_f32).clamp(-7.0, 7.0).to(torch.int16) + 8
    q_flat = q_grp.reshape(*lead_shape, n_groups * gs)[..., :in_features]

    # Pack 2x4-bit nibbles per uint8 byte (pad 1 zero-nibble=8 if in_features is odd)
    if in_features % 2 != 0:
        q_flat = F.pad(q_flat, (0, 1), value=8)
    q_pairs = q_flat.reshape(*lead_shape, -1, 2).to(torch.uint8)
    qweight = (q_pairs[..., 0] & 0x0F) | ((q_pairs[..., 1] & 0x0F) << 4)
    return qweight.contiguous(), scales_bf16.contiguous()


def _dequantize_w4a16_sym(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize packed 2x4-bit symmetric `uint8` weights + BF16 per-group scales back to `dtype`."""
    lo = (qweight & 0x0F).to(torch.int16) - 8
    hi = ((qweight >> 4) & 0x0F).to(torch.int16) - 8
    q_unpacked = torch.stack((lo, hi), dim=-1).flatten(-2)[..., :in_features].to(torch.float32)

    n_groups = int(scales.shape[-1])
    gs = int(group_size)
    if n_groups * gs == in_features:
        w = (q_unpacked.reshape(*qweight.shape[:-1], n_groups, gs) * scales.to(torch.float32).unsqueeze(-1)).reshape(
            *qweight.shape[:-1], in_features
        )
    else:
        sc_exp = scales.to(torch.float32).repeat_interleave(gs, dim=-1)[..., :in_features]
        w = q_unpacked * sc_exp
    return w.to(dtype)


if _HAS_TRITON:

    @triton.jit
    def _w4a16_sym_matmul_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_qwn,
        stride_qwk,
        stride_scn,
        stride_sck,
        stride_om,
        stride_on,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offs < M
        n_mask = n_offs < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ks in range(0, K, BLOCK_K):
            k_offs = ks + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            byte_offs = k_offs >> 1
            shift = ((k_offs & 1) * 4).to(tl.int32)
            grp_offs = k_offs // GROUP_SIZE

            qb = tl.load(
                qw_ptr + n_offs[:, None].to(tl.int64) * stride_qwn + byte_offs[None, :].to(tl.int64) * stride_qwk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0x88,
            ).to(tl.int32)
            q_signed = ((qb >> shift[None, :]) & 0x0F) - 8
            sc = tl.load(
                sc_ptr + n_offs[:, None].to(tl.int64) * stride_scn + grp_offs[None, :].to(tl.int64) * stride_sck,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            w_tile = q_signed.to(tl.float32) * sc
            x_tile = tl.load(
                x_ptr + m_offs[:, None].to(tl.int64) * stride_xm + k_offs[None, :].to(tl.int64) * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            if USE_BF16_DOT:
                acc = tl.dot(x_tile.to(tl.bfloat16), tl.trans(w_tile.to(tl.bfloat16)), acc=acc, out_dtype=tl.float32)
            else:
                acc = tl.dot(x_tile.to(tl.float32), tl.trans(w_tile), acc=acc, input_precision="ieee", out_dtype=tl.float32)

        tl.store(
            out_ptr + m_offs[:, None].to(tl.int64) * stride_om + n_offs[None, :].to(tl.int64) * stride_on,
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _w4a16_moe_static_grid_gemv_kernel(
        x_ptr,
        topk_idx_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        N_out,
        K_in,
        TOP_K,
        stride_x_tok,
        stride_x_slot,
        stride_x_k,
        stride_idx_tok,
        stride_idx_k,
        stride_qwe,
        stride_qwn,
        stride_qwk,
        stride_sce,
        stride_scn,
        stride_sck,
        stride_out_tok,
        stride_out_k,
        stride_out_n,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """100% static-grid zero-CPU-sync W4A16 MoE projection kernel (CUDA-Graph capturable!).

        Reads each packed byte ONCE (2x nibbles/byte) and ONE scalar scale per group (`BLOCK_K <= GROUP_SIZE`).
        Grid = `(C * TOP_K, cdiv(N_out, BLOCK_N))`.
        """
        HALF_BK: tl.constexpr = BLOCK_K // 2
        pid_ck = tl.program_id(0)
        pid_n = tl.program_id(1)
        tok_id = pid_ck // TOP_K
        k_slot = pid_ck % TOP_K

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N_out

        e_id = tl.load(
            topk_idx_ptr + tok_id.to(tl.int64) * stride_idx_tok + k_slot.to(tl.int64) * stride_idx_k
        ).to(tl.int64)

        x_base = tok_id.to(tl.int64) * stride_x_tok + k_slot.to(tl.int64) * stride_x_slot
        qw_e_base = e_id * stride_qwe + n_offs[:, None].to(tl.int64) * stride_qwn
        sc_e_base = e_id * stride_sce + n_offs.to(tl.int64) * stride_scn

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b_range = tl.arange(0, HALF_BK)
        k_range = tl.arange(0, BLOCK_K)
        for ks in range(0, K_in, BLOCK_K):
            byte_offs = (ks >> 1) + b_range
            k_offs = ks + k_range
            k_mask = k_offs < K_in
            even_mask = (ks + (b_range << 1)) < K_in
            grp_idx = ks // GROUP_SIZE

            x_vec = tl.load(
                x_ptr + x_base + k_offs.to(tl.int64) * stride_x_k,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            x_even, x_odd = tl.split(tl.reshape(x_vec, (HALF_BK, 2)))
            qb = tl.load(
                qw_ptr + qw_e_base + byte_offs[None, :].to(tl.int64) * stride_qwk,
                mask=n_mask[:, None] & even_mask[None, :],
                other=0x88,
            ).to(tl.int32)
            q_lo = ((qb & 0x0F) - 8).to(tl.float32)
            q_hi = (((qb >> 4) & 0x0F) - 8).to(tl.float32)
            sc = tl.load(
                sc_ptr + sc_e_base + grp_idx * stride_sck,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            dot_g = tl.sum(q_lo * x_even[None, :] + q_hi * x_odd[None, :], axis=1)
            acc += sc * dot_g

        out_base = tok_id.to(tl.int64) * stride_out_tok + k_slot.to(tl.int64) * stride_out_k
        tl.store(
            out_ptr + out_base + n_offs.to(tl.int64) * stride_out_n,
            acc.to(out_ptr.dtype.element_ty),
            mask=n_mask,
        )

    @triton.jit
    def _w4a16_moe_grouped_triton_kernel(
        x_ptr,
        order_ptr,
        counts_ptr,
        offsets_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        N_out,
        K_in,
        TOP_K,
        stride_x_tok,
        stride_x_slot,
        stride_x_k,
        stride_qwe,
        stride_qwn,
        stride_qwk,
        stride_sce,
        stride_scn,
        stride_sck,
        stride_out_tok,
        stride_out_k,
        stride_out_n,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        """100% static-grid zero-CPU-sync Grouped-Expert W4A16 TensorCore Matmul (CUDA-Graph capturable!).

        Grid = `(num_experts, cdiv(N_out, BLOCK_N))`. Each active expert's W4A16 weight is loaded ONCE
        for up to `BLOCK_M` routed tokens instead of once per token (~20x HBM reduction on `16q`!).
        """
        HALF_BK: tl.constexpr = BLOCK_K // 2
        pid_e = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)
        cnt = tl.load(counts_ptr + pid_e)
        if cnt == 0:
            return
        start = tl.load(offsets_ptr + pid_e)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N_out
        qw_e_base = pid_e * stride_qwe + n_offs[:, None].to(tl.int64) * stride_qwn
        sc_e_base = pid_e * stride_sce + n_offs.to(tl.int64) * stride_scn
        b_range = tl.arange(0, HALF_BK)
        k_range = tl.arange(0, BLOCK_K)

        m_off = 0
        while m_off < cnt:
            m_loc = m_off + tl.arange(0, BLOCK_M)
            m_mask = m_loc < cnt
            pair_idx = tl.load(order_ptr + start + m_loc, mask=m_mask, other=0).to(tl.int64)
            tok_ids = pair_idx // TOP_K
            slot_ids = pair_idx % TOP_K
            x_rows = tok_ids * stride_x_tok + slot_ids * stride_x_slot

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for ks in range(0, K_in, BLOCK_K):
                byte_offs = (ks >> 1) + b_range
                k_offs = ks + k_range
                k_mask = k_offs < K_in
                even_mask = (ks + (b_range << 1)) < K_in
                grp_idx = ks // GROUP_SIZE

                qb = tl.load(
                    qw_ptr + qw_e_base + byte_offs[None, :].to(tl.int64) * stride_qwk,
                    mask=n_mask[:, None] & even_mask[None, :],
                    other=0x88,
                ).to(tl.int32)
                q_lo = ((qb & 0x0F) - 8).to(tl.float32)
                q_hi = (((qb >> 4) & 0x0F) - 8).to(tl.float32)
                sc = tl.load(
                    sc_ptr + sc_e_base + grp_idx * stride_sck,
                    mask=n_mask,
                    other=0.0,
                ).to(tl.float32)
                w_tile = tl.reshape(tl.join(q_lo, q_hi), (BLOCK_N, BLOCK_K)) * sc[:, None]
                x_tile = tl.load(
                    x_ptr + x_rows[:, None] + k_offs[None, :].to(tl.int64) * stride_x_k,
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                if USE_BF16_DOT:
                    acc = tl.dot(x_tile.to(tl.bfloat16), tl.trans(w_tile.to(tl.bfloat16)), acc=acc, out_dtype=tl.float32)
                else:
                    acc = tl.dot(x_tile.to(tl.float32), tl.trans(w_tile), acc=acc, input_precision="ieee", out_dtype=tl.float32)

            out_rows = tok_ids * stride_out_tok + slot_ids * stride_out_k
            tl.store(
                out_ptr + out_rows[:, None] + n_offs[None, :].to(tl.int64) * stride_out_n,
                acc,
                mask=m_mask[:, None] & n_mask[None, :],
            )
            m_off += BLOCK_M

    @triton.jit
    def _w4a16_sym_gemv_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        N,
        K,
        stride_qwn,
        stride_qwk,
        stride_scn,
        stride_sck,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused W4A16 GEMV for M=1 decode (coalesced x load + 1 byte read + 1 scalar scale per group)."""
        HALF_BK: tl.constexpr = BLOCK_K // 2
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        qw_base = n_offs[:, None].to(tl.int64) * stride_qwn
        sc_base = n_offs.to(tl.int64) * stride_scn
        b_range = tl.arange(0, HALF_BK)
        k_range = tl.arange(0, BLOCK_K)
        for ks in range(0, K, BLOCK_K):
            byte_offs = (ks >> 1) + b_range
            k_offs = ks + k_range
            k_mask = k_offs < K
            even_mask = (ks + (b_range << 1)) < K
            grp_idx = ks // GROUP_SIZE

            x_vec = tl.load(x_ptr + k_offs.to(tl.int64), mask=k_mask, other=0.0).to(tl.float32)
            x_even, x_odd = tl.split(tl.reshape(x_vec, (HALF_BK, 2)))
            qb = tl.load(
                qw_ptr + qw_base + byte_offs[None, :].to(tl.int64) * stride_qwk,
                mask=n_mask[:, None] & even_mask[None, :],
                other=0x88,
            ).to(tl.int32)
            q_lo = ((qb & 0x0F) - 8).to(tl.float32)
            q_hi = (((qb >> 4) & 0x0F) - 8).to(tl.float32)
            sc = tl.load(
                sc_ptr + sc_base + grp_idx * stride_sck,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            dot_g = tl.sum(q_lo * x_even[None, :] + q_hi * x_odd[None, :], axis=1)
            acc += sc * dot_g

        tl.store(out_ptr + n_offs.to(tl.int64), acc.to(out_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _w4a16_sym_gemv_splitk_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        N,
        K,
        k_per_split,
        stride_qwn,
        stride_qwk,
        stride_scn,
        stride_sck,
        stride_out_sk,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Split-K W4A16 GEMV for M=1 decode with 1D register accumulator (zero spill, ~260-330 GB/s on L4).

        Each split aligns to `GROUP_SIZE` boundaries so every K-tile reads each packed byte ONCE and
        ONE scalar scale per output row. When `SPLIT_K=1`, stores directly to `out_ptr.dtype` (BF16).
        Grid = `(cdiv(N, BLOCK_N), SPLIT_K)`.
        """
        HALF_BK: tl.constexpr = BLOCK_K // 2
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        k_start = pid_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, K)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        qw_base = n_offs[:, None].to(tl.int64) * stride_qwn
        sc_base = n_offs.to(tl.int64) * stride_scn
        b_range = tl.arange(0, HALF_BK)
        k_range = tl.arange(0, BLOCK_K)

        ks = k_start
        while ks < k_end:
            byte_offs = (ks >> 1) + b_range
            k_offs = ks + k_range
            k_mask = k_offs < K
            even_mask = (ks + (b_range << 1)) < K
            grp_idx = ks // GROUP_SIZE

            x_vec = tl.load(x_ptr + k_offs.to(tl.int64), mask=k_mask, other=0.0).to(tl.float32)
            x_even, x_odd = tl.split(tl.reshape(x_vec, (HALF_BK, 2)))
            qb = tl.load(
                qw_ptr + qw_base + byte_offs[None, :].to(tl.int64) * stride_qwk,
                mask=n_mask[:, None] & even_mask[None, :],
                other=0x88,
            ).to(tl.int32)
            q_lo = ((qb & 0x0F) - 8).to(tl.float32)
            q_hi = (((qb >> 4) & 0x0F) - 8).to(tl.float32)
            sc = tl.load(
                sc_ptr + sc_base + grp_idx * stride_sck,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            dot_g = tl.sum(q_lo * x_even[None, :] + q_hi * x_odd[None, :], axis=1)
            acc += sc * dot_g
            ks += BLOCK_K

        tl.store(
            out_ptr + pid_k.to(tl.int64) * stride_out_sk + n_offs.to(tl.int64),
            acc.to(out_ptr.dtype.element_ty),
            mask=n_mask,
        )

    @triton.jit
    def _w4a16_sym_matmul_splitk_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        M,
        N,
        K,
        k_per_split,
        stride_xm,
        stride_xk,
        stride_qwn,
        stride_qwk,
        stride_scn,
        stride_sck,
        stride_out_sk,
        stride_om,
        stride_on,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        """Split-K W4A16 TensorCore matmul (`M > 1`, including `1q=20` & `16q=320`) with 1x byte/scale loads.

        Unpacks signed 4-bit integers `[-7, +7]` directly to exact BF16 (zero mantissa rounding),
        computes TensorCore MMA `tl.dot(x_bf16, q_bf16^T)` -> FP32, applies per-group scale in FP32
        after `tl.dot`, and stores directly to `out_ptr.dtype`. Grid = `(cdiv(M, BLOCK_M), cdiv(N, BLOCK_N), SPLIT_K)`.
        """
        HALF_BK: tl.constexpr = BLOCK_K // 2
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offs < M
        n_mask = n_offs < N

        k_start = pid_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        qw_base = n_offs[:, None].to(tl.int64) * stride_qwn
        sc_base = n_offs.to(tl.int64) * stride_scn
        x_m_base = m_offs[:, None].to(tl.int64) * stride_xm
        b_range = tl.arange(0, HALF_BK)
        k_range = tl.arange(0, BLOCK_K)

        ks = k_start
        while ks < k_end:
            byte_offs = (ks >> 1) + b_range
            k_offs = ks + k_range
            k_mask = k_offs < K
            even_mask = (ks + (b_range << 1)) < K
            grp_idx = ks // GROUP_SIZE

            qb = tl.load(
                qw_ptr + qw_base + byte_offs[None, :].to(tl.int64) * stride_qwk,
                mask=n_mask[:, None] & even_mask[None, :],
                other=0x88,
            ).to(tl.int32)
            q_lo = (qb & 0x0F) - 8
            q_hi = ((qb >> 4) & 0x0F) - 8
            sc = tl.load(
                sc_ptr + sc_base + grp_idx * stride_sck,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            x_tile = tl.load(
                x_ptr + x_m_base + k_offs[None, :].to(tl.int64) * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            if USE_BF16_DOT:
                q_tile = tl.reshape(tl.join(q_lo.to(tl.bfloat16), q_hi.to(tl.bfloat16)), (BLOCK_N, BLOCK_K))
                dot_g = tl.dot(x_tile.to(tl.bfloat16), tl.trans(q_tile), out_dtype=tl.float32)
            else:
                q_tile = tl.reshape(tl.join(q_lo.to(tl.float32), q_hi.to(tl.float32)), (BLOCK_N, BLOCK_K))
                dot_g = tl.dot(x_tile.to(tl.float32), tl.trans(q_tile), input_precision="ieee", out_dtype=tl.float32)
            acc += dot_g * sc[None, :]
            ks += BLOCK_K

        tl.store(
            out_ptr
            + pid_k.to(tl.int64) * stride_out_sk
            + m_offs[:, None].to(tl.int64) * stride_om
            + n_offs[None, :].to(tl.int64) * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _w4a16_moe_static_grid_gemv_splitk_kernel(
        x_ptr,
        topk_idx_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        N_out,
        K_in,
        TOP_K,
        k_per_split,
        stride_x_tok,
        stride_x_slot,
        stride_x_k,
        stride_idx_tok,
        stride_idx_k,
        stride_qwe,
        stride_qwn,
        stride_qwk,
        stride_sce,
        stride_scn,
        stride_sck,
        stride_out_sk,
        stride_out_tok,
        stride_out_k,
        stride_out_n,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Split-K static-grid zero-CPU-sync W4A16 MoE GEMV with 1D register accumulator (zero spill, ~270 GB/s).

        Grid = `(C * TOP_K, cdiv(N_out, BLOCK_N), SPLIT_K)`.
        """
        HALF_BK: tl.constexpr = BLOCK_K // 2
        pid_ck = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        tok_id = pid_ck // TOP_K
        k_slot = pid_ck % TOP_K

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N_out

        e_id = tl.load(
            topk_idx_ptr + tok_id.to(tl.int64) * stride_idx_tok + k_slot.to(tl.int64) * stride_idx_k
        ).to(tl.int64)

        k_start = pid_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, K_in)

        x_base = tok_id.to(tl.int64) * stride_x_tok + k_slot.to(tl.int64) * stride_x_slot
        qw_e_base = e_id * stride_qwe + n_offs[:, None].to(tl.int64) * stride_qwn
        sc_e_base = e_id * stride_sce + n_offs.to(tl.int64) * stride_scn

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b_range = tl.arange(0, HALF_BK)
        k_range = tl.arange(0, BLOCK_K)
        ks = k_start
        while ks < k_end:
            byte_offs = (ks >> 1) + b_range
            k_offs = ks + k_range
            k_mask = k_offs < K_in
            even_mask = (ks + (b_range << 1)) < K_in
            grp_idx = ks // GROUP_SIZE

            x_vec = tl.load(
                x_ptr + x_base + k_offs.to(tl.int64) * stride_x_k,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            x_even, x_odd = tl.split(tl.reshape(x_vec, (HALF_BK, 2)))
            qb = tl.load(
                qw_ptr + qw_e_base + byte_offs[None, :].to(tl.int64) * stride_qwk,
                mask=n_mask[:, None] & even_mask[None, :],
                other=0x88,
            ).to(tl.int32)
            q_lo = ((qb & 0x0F) - 8).to(tl.float32)
            q_hi = (((qb >> 4) & 0x0F) - 8).to(tl.float32)
            sc = tl.load(
                sc_ptr + sc_e_base + grp_idx * stride_sck,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            dot_g = tl.sum(q_lo * x_even[None, :] + q_hi * x_odd[None, :], axis=1)
            acc += sc * dot_g
            ks += BLOCK_K

        out_base = (
            pid_k.to(tl.int64) * stride_out_sk
            + tok_id.to(tl.int64) * stride_out_tok
            + k_slot.to(tl.int64) * stride_out_k
        )
        tl.store(
            out_ptr + out_base + n_offs.to(tl.int64) * stride_out_n,
            acc.to(out_ptr.dtype.element_ty),
            mask=n_mask,
        )

    @triton.jit
    def _w4a16_moe_grouped_splitk_triton_kernel(
        x_ptr,
        order_ptr,
        counts_ptr,
        offsets_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        N_out,
        K_in,
        TOP_K,
        k_per_split,
        stride_x_tok,
        stride_x_slot,
        stride_x_k,
        stride_qwe,
        stride_qwn,
        stride_qwk,
        stride_sce,
        stride_scn,
        stride_sck,
        stride_out_sk,
        stride_out_tok,
        stride_out_k,
        stride_out_n,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        """Split-K Grouped-Expert W4A16 TensorCore Matmul (100% static-grid, CUDA-Graph safe, direct dtype store!).

        Grid = `(num_experts, cdiv(N_out, BLOCK_N), SPLIT_K)`.
        Uses `BLOCK_M=32, BLOCK_N=64, BLOCK_K=64` on `16q` (`C=320`, mean `cnt=20`) for 1x weight reads
        with high L4 SM occupancy, and `BLOCK_M=16, BLOCK_N=32, BLOCK_K=128, SPLIT_K=2` on `1q` (`C=20`).
        """
        HALF_BK: tl.constexpr = BLOCK_K // 2
        pid_e = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        cnt = tl.load(counts_ptr + pid_e)
        if cnt == 0:
            return
        start = tl.load(offsets_ptr + pid_e)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N_out
        k_start = pid_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, K_in)

        qw_e_base = pid_e * stride_qwe + n_offs[:, None].to(tl.int64) * stride_qwn
        sc_e_base = pid_e * stride_sce + n_offs.to(tl.int64) * stride_scn
        b_range = tl.arange(0, HALF_BK)
        k_range = tl.arange(0, BLOCK_K)
        out_sk_off = pid_k.to(tl.int64) * stride_out_sk

        m_off = 0
        while m_off < cnt:
            m_loc = m_off + tl.arange(0, BLOCK_M)
            m_mask = m_loc < cnt
            pair_idx = tl.load(order_ptr + start + m_loc, mask=m_mask, other=0).to(tl.int64)
            tok_ids = pair_idx // TOP_K
            slot_ids = pair_idx % TOP_K
            x_rows = tok_ids * stride_x_tok + slot_ids * stride_x_slot

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            ks = k_start
            while ks < k_end:
                byte_offs = (ks >> 1) + b_range
                k_offs = ks + k_range
                k_mask = k_offs < K_in
                even_mask = (ks + (b_range << 1)) < K_in
                grp_idx = ks // GROUP_SIZE

                qb = tl.load(
                    qw_ptr + qw_e_base + byte_offs[None, :].to(tl.int64) * stride_qwk,
                    mask=n_mask[:, None] & even_mask[None, :],
                    other=0x88,
                ).to(tl.int32)
                q_lo = (qb & 0x0F) - 8
                q_hi = ((qb >> 4) & 0x0F) - 8
                sc = tl.load(
                    sc_ptr + sc_e_base + grp_idx * stride_sck,
                    mask=n_mask,
                    other=0.0,
                ).to(tl.float32)
                x_tile = tl.load(
                    x_ptr + x_rows[:, None] + k_offs[None, :].to(tl.int64) * stride_x_k,
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                if USE_BF16_DOT:
                    q_tile = tl.reshape(tl.join(q_lo.to(tl.bfloat16), q_hi.to(tl.bfloat16)), (BLOCK_N, BLOCK_K))
                    dot_g = tl.dot(x_tile.to(tl.bfloat16), tl.trans(q_tile), out_dtype=tl.float32)
                else:
                    q_tile = tl.reshape(tl.join(q_lo.to(tl.float32), q_hi.to(tl.float32)), (BLOCK_N, BLOCK_K))
                    dot_g = tl.dot(x_tile.to(tl.float32), tl.trans(q_tile), input_precision="ieee", out_dtype=tl.float32)
                acc += dot_g * sc[None, :]
                ks += BLOCK_K

            out_rows = out_sk_off + tok_ids * stride_out_tok + slot_ids * stride_out_k
            tl.store(
                out_ptr + out_rows[:, None] + n_offs[None, :].to(tl.int64) * stride_out_n,
                acc.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
            m_off += BLOCK_M

    @triton.jit
    def _fused_gqa_decode_c1_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        pos_ptr,
        out_ptr,
        scale,
        stride_qh,
        stride_qc,
        stride_qd,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_oc,
        stride_oh,
        stride_od,
        N_REP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        SW: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused CUDA-Graph-safe GQA decode/verify attention over static KV buffer (bit-identical across `C=1..33`!).

        Reads ONLY valid KV positions `[max(0, q_pos - SW + 1), q_pos]` (eliminates unfused Math SDPA
        `repeat_interleave` + full `max_seq_len` mask scans on `head_dim in {256, 512}`). Grid = `(H_q, C)`.
        """
        pid_hq = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_hkv = pid_hq // N_REP
        d_offs = tl.arange(0, HEAD_DIM)

        q_pos = tl.load(pos_ptr + pid_c.to(tl.int64)).to(tl.int32)
        k_start = tl.maximum(0, q_pos - SW + 1) if SW > 0 else 0
        k_end = q_pos + 1

        q_vec = tl.load(
            q_ptr
            + pid_hq.to(tl.int64) * stride_qh
            + pid_c.to(tl.int64) * stride_qc
            + d_offs.to(tl.int64) * stride_qd
        ).to(tl.float32) * scale

        k_base = pid_hkv.to(tl.int64) * stride_kh + d_offs[None, :].to(tl.int64) * stride_kd
        v_base = pid_hkv.to(tl.int64) * stride_vh + d_offs[None, :].to(tl.int64) * stride_vd

        m_i = -1e30
        l_i = 0.0
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        n_range = tl.arange(0, BLOCK_N)

        ks = k_start
        while ks < k_end:
            k_offs = ks + n_range
            k_mask = k_offs < k_end
            k_tile = tl.load(
                k_ptr + k_base + k_offs[:, None].to(tl.int64) * stride_kt,
                mask=k_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k_tile * q_vec[None, :], axis=1)
            scores = tl.where(k_mask, scores, -1e30)
            m_tile = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_tile)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(k_mask, tl.exp(scores - m_new), 0.0)
            v_tile = tl.load(
                v_ptr + v_base + k_offs[:, None].to(tl.int64) * stride_vt,
                mask=k_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new
            ks += BLOCK_N

        out_vec = acc / tl.maximum(l_i, 1e-12)
        tl.store(
            out_ptr
            + pid_c.to(tl.int64) * stride_oc
            + pid_hq.to(tl.int64) * stride_oh
            + d_offs.to(tl.int64) * stride_od,
            out_vec.to(out_ptr.dtype.element_ty),
        )

    @triton.jit
    def _fused_gqa_decode_c1_lse_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        k_len_ptr,
        out_ptr,
        lse_ptr,
        scale,
        stride_qh,
        stride_qd,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_oh,
        stride_od,
        N_REP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused CUDA-Graph-safe C==1 GQA decode over BF16 live pool returning `(out_fp32, lse_fp32)`.

        Reads `k_len` from device int32 pointer `k_len_ptr` and attends over `[0, k_len)` in FP32,
        matching `_bf16_live_attention_lse` for exact 2-pool LSE merge with 3-bit paged prefix.
        Grid = `(H_q,)`.
        """
        pid_hq = tl.program_id(0)
        pid_hkv = pid_hq // N_REP
        d_offs = tl.arange(0, HEAD_DIM)

        k_end = tl.load(k_len_ptr).to(tl.int32)
        q_vec = tl.load(
            q_ptr + pid_hq.to(tl.int64) * stride_qh + d_offs.to(tl.int64) * stride_qd
        ).to(tl.float32) * scale

        k_base = pid_hkv.to(tl.int64) * stride_kh + d_offs[None, :].to(tl.int64) * stride_kd
        v_base = pid_hkv.to(tl.int64) * stride_vh + d_offs[None, :].to(tl.int64) * stride_vd

        m_i = -1e30
        l_i = 0.0
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        n_range = tl.arange(0, BLOCK_N)

        ks = 0
        while ks < k_end:
            k_offs = ks + n_range
            k_mask = k_offs < k_end
            k_tile = tl.load(
                k_ptr + k_base + k_offs[:, None].to(tl.int64) * stride_kt,
                mask=k_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k_tile * q_vec[None, :], axis=1)
            scores = tl.where(k_mask, scores, -1e30)
            m_tile = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_tile)
            alpha = tl.where(m_i > -1e29, tl.exp(m_i - m_new), 0.0)
            p = tl.where(k_mask, tl.exp(scores - m_new), 0.0)
            v_tile = tl.load(
                v_ptr + v_base + k_offs[:, None].to(tl.int64) * stride_vt,
                mask=k_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new
            ks += BLOCK_N

        has_tok = l_i > 0.0
        l_safe = tl.maximum(l_i, 1e-12)
        out_vec = tl.where(has_tok, acc / l_safe, 0.0)
        lse_val = tl.where(has_tok, m_i + tl.log(l_safe), -float("inf"))
        tl.store(
            out_ptr + pid_hq.to(tl.int64) * stride_oh + d_offs.to(tl.int64) * stride_od,
            out_vec,
        )
        tl.store(lse_ptr + pid_hq.to(tl.int64), lse_val)

    @triton.jit
    def _fused_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        N_cols,
        stride_xm,
        stride_om,
        eps,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused single-kernel Gemma-4 RMSNorm (replaces 6 PyTorch kernels across 301 norms/token)."""
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < N_cols
        x = tl.load(x_ptr + pid * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / N_cols
        inv_rms = 1.0 / tl.sqrt(mean_sq + eps)
        y = x * inv_rms
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y * w
        tl.store(out_ptr + pid * stride_om + cols, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_sliding_judge_attn_kernel(
        q_ptr,
        p0_k_ptr,
        p0_v_ptr,
        k1_ptr,
        v1_ptr,
        local_pos_ptr,
        p1_klo_ptr,
        p1_khi_ptr,
        out_ptr,
        T_cur,
        s_p0,
        scale,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_p0kh,
        stride_p0kt,
        stride_p0kd,
        stride_p0vh,
        stride_p0vt,
        stride_p0vd,
        stride_k1h,
        stride_k1t,
        stride_k1d,
        stride_v1h,
        stride_v1t,
        stride_v1d,
        stride_oh,
        stride_om,
        stride_od,
        N_REP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        SW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        """Zero-cat, zero-mask-matrix block-diagonal sliding FlashAttention over Pool 0 + Pool 1.

        Eliminates `torch.cat([p0_sk, k1])` copies and Math SDPA boolean-mask fallback across all
        25 sliding layers during `/v1/judge` (`1q` & `16q`), enforcing exact contiguous sliding +
        block-diagonal bounds `[k0_lo_m, s_p0)` and `[k1_lo_m, k1_hi_m)` with `0.0` cross-question bleed.
        Grid = `(H_q, cdiv(T_cur, BLOCK_M))`.
        """
        pid_hq = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_hkv = pid_hq // N_REP

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < T_cur
        d_offs = tl.arange(0, HEAD_DIM)
        n_range = tl.arange(0, BLOCK_N)

        q_tile = tl.load(
            q_ptr
            + pid_hq.to(tl.int64) * stride_qh
            + m_offs[:, None].to(tl.int64) * stride_qm
            + d_offs[None, :].to(tl.int64) * stride_qd,
            mask=m_mask[:, None],
            other=0.0,
        )
        if USE_BF16_DOT:
            q_mm = q_tile.to(tl.bfloat16)
        else:
            q_mm = q_tile.to(tl.float32)

        loc_m = tl.load(local_pos_ptr + m_offs.to(tl.int64), mask=m_mask, other=0).to(tl.int32)
        k1_lo_m = tl.load(p1_klo_ptr + m_offs.to(tl.int64), mask=m_mask, other=0).to(tl.int32)
        k1_hi_m = tl.load(p1_khi_ptr + m_offs.to(tl.int64), mask=m_mask, other=0).to(tl.int32)

        m_i = tl.full((BLOCK_M,), -1e30, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

        if s_p0 > 0:
            k0_lo_m = tl.maximum(0, s_p0 + loc_m - SW + 1)
            p0_start = tl.min(tl.where(m_mask, k0_lo_m, s_p0), axis=0)
            k0_base = pid_hkv.to(tl.int64) * stride_p0kh + d_offs[None, :].to(tl.int64) * stride_p0kd
            v0_base = pid_hkv.to(tl.int64) * stride_p0vh + d_offs[None, :].to(tl.int64) * stride_p0vd
            ks = p0_start
            while ks < s_p0:
                k_offs = ks + n_range
                k_in = k_offs < s_p0
                k0_tile = tl.load(
                    p0_k_ptr + k0_base + k_offs[:, None].to(tl.int64) * stride_p0kt,
                    mask=k_in[:, None],
                    other=0.0,
                )
                v0_tile = tl.load(
                    p0_v_ptr + v0_base + k_offs[:, None].to(tl.int64) * stride_p0vt,
                    mask=k_in[:, None],
                    other=0.0,
                )
                if USE_BF16_DOT:
                    scores = tl.dot(q_mm, tl.trans(k0_tile.to(tl.bfloat16)), out_dtype=tl.float32) * scale
                else:
                    scores = tl.dot(q_mm, tl.trans(k0_tile.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale
                valid = m_mask[:, None] & k_in[None, :] & (k_offs[None, :] >= k0_lo_m[:, None])
                scores = tl.where(valid, scores, -1e30)
                m_tile = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_tile)
                alpha = tl.exp(m_i - m_new)
                p = tl.where(valid, tl.exp(scores - m_new[:, None]), 0.0)
                if USE_BF16_DOT:
                    pv = tl.dot(p.to(tl.bfloat16), v0_tile.to(tl.bfloat16), out_dtype=tl.float32)
                else:
                    pv = tl.dot(p, v0_tile.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
                acc = acc * alpha[:, None] + pv
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_new
                ks += BLOCK_N

        p1_start = tl.min(tl.where(m_mask, k1_lo_m, T_cur), axis=0)
        p1_end = tl.max(tl.where(m_mask, k1_hi_m, 0), axis=0)
        k1_base = pid_hkv.to(tl.int64) * stride_k1h + d_offs[None, :].to(tl.int64) * stride_k1d
        v1_base = pid_hkv.to(tl.int64) * stride_v1h + d_offs[None, :].to(tl.int64) * stride_v1d
        ks = p1_start
        while ks < p1_end:
            k_offs = ks + n_range
            k_in = k_offs < p1_end
            k1_tile = tl.load(
                k1_ptr + k1_base + k_offs[:, None].to(tl.int64) * stride_k1t,
                mask=k_in[:, None],
                other=0.0,
            )
            v1_tile = tl.load(
                v1_ptr + v1_base + k_offs[:, None].to(tl.int64) * stride_v1t,
                mask=k_in[:, None],
                other=0.0,
            )
            if USE_BF16_DOT:
                scores = tl.dot(q_mm, tl.trans(k1_tile.to(tl.bfloat16)), out_dtype=tl.float32) * scale
            else:
                scores = tl.dot(q_mm, tl.trans(k1_tile.to(tl.float32)), input_precision="ieee", out_dtype=tl.float32) * scale
            valid = (
                m_mask[:, None]
                & k_in[None, :]
                & (k_offs[None, :] >= k1_lo_m[:, None])
                & (k_offs[None, :] < k1_hi_m[:, None])
            )
            scores = tl.where(valid, scores, -1e30)
            m_tile = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_tile)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid, tl.exp(scores - m_new[:, None]), 0.0)
            if USE_BF16_DOT:
                pv = tl.dot(p.to(tl.bfloat16), v1_tile.to(tl.bfloat16), out_dtype=tl.float32)
            else:
                pv = tl.dot(p, v1_tile.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
            acc = acc * alpha[:, None] + pv
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            ks += BLOCK_N

        out_tile = acc / tl.maximum(l_i, 1e-12)[:, None]
        tl.store(
            out_ptr
            + pid_hq.to(tl.int64) * stride_oh
            + m_offs[:, None].to(tl.int64) * stride_om
            + d_offs[None, :].to(tl.int64) * stride_od,
            out_tile.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )

    @triton.jit
    def _w8a16_sym_gemv_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        N,
        K,
        stride_qwn,
        stride_qwk,
        stride_scn,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused per-channel INT8 W8A16 GEMV for M=1 lm_head (~0.74 GB read once -> ~2.5 ms on L4)."""
        pid_n = tl.program_id(0)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        qw_base = n_offs[:, None].to(tl.int64) * stride_qwn
        for ks in range(0, K, BLOCK_K):
            k_offs = ks + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            x_vec = tl.load(x_ptr + k_offs.to(tl.int64), mask=k_mask, other=0.0).to(tl.float32)
            qw = tl.load(
                qw_ptr + qw_base + k_offs[None, :].to(tl.int64) * stride_qwk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0,
            ).to(tl.float32)
            acc += tl.sum(qw * x_vec[None, :], axis=1)
        sc = tl.load(sc_ptr + n_offs.to(tl.int64) * stride_scn, mask=n_mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + n_offs.to(tl.int64), (acc * sc).to(out_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _w8a16_sym_matmul_kernel(
        x_ptr,
        qw_ptr,
        sc_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_qwn,
        stride_qwk,
        stride_scn,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_BF16_DOT: tl.constexpr,
    ):
        """Fused per-channel INT8 W8A16 matmul for M > 1 (zero BF16 weight materialization)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = m_offs < M
        n_mask = n_offs < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ks in range(0, K, BLOCK_K):
            k_offs = ks + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            qw = tl.load(
                qw_ptr + n_offs[:, None].to(tl.int64) * stride_qwn + k_offs[None, :].to(tl.int64) * stride_qwk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0,
            )
            x_tile = tl.load(
                x_ptr + m_offs[:, None].to(tl.int64) * stride_xm + k_offs[None, :].to(tl.int64) * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            if USE_BF16_DOT:
                acc = tl.dot(x_tile.to(tl.bfloat16), tl.trans(qw.to(tl.bfloat16)), acc=acc, out_dtype=tl.float32)
            else:
                acc = tl.dot(x_tile.to(tl.float32), tl.trans(qw.to(tl.float32)), acc=acc, input_precision="ieee", out_dtype=tl.float32)
        sc = tl.load(sc_ptr + n_offs.to(tl.int64) * stride_scn, mask=n_mask, other=0.0).to(tl.float32)
        tl.store(
            out_ptr + m_offs[:, None].to(tl.int64) * stride_om + n_offs[None, :].to(tl.int64) * stride_on,
            acc * sc[None, :],
            mask=m_mask[:, None] & n_mask[None, :],
        )


def _should_use_triton_w4(x: torch.Tensor, use_triton: bool | None) -> bool:
    if not _HAS_TRITON:
        return False
    if use_triton is not None:
        return bool(use_triton)
    return bool(x.is_cuda)


def _select_single_scale_block_k(group_size: int, max_block_k: int = 128) -> int | None:
    """Return the largest power-of-2 `BLOCK_K` in `(128, 64, 32, 16)` dividing `group_size` (<= `max_block_k`)."""
    gs = int(group_size)
    for bk in (128, 64, 32, 16):
        if bk <= max_block_k and gs >= bk and gs % bk == 0:
            return bk
    return None


def _triton_w4a16_matmul(
    x_2d: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
    group_size: int,
    *,
    use_bf16_dot: bool | None = None,
    split_k: int | None = None,
) -> torch.Tensor:
    assert _HAS_TRITON
    M = int(x_2d.shape[0])
    N = int(qweight.shape[0])
    K = int(in_features)
    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=x_2d.dtype, device=x_2d.device)
    x_c = x_2d.contiguous()
    qw_c = qweight.contiguous()
    sc_c = scales.contiguous()

    is_interp = os.environ.get("TRITON_INTERPRET", "0") == "1"
    gs_int = int(group_size)
    n_groups = max(1, (K + gs_int - 1) // gs_int)
    single_scale_bk = _select_single_scale_block_k(gs_int, max_block_k=(32 if is_interp else 128))
    stages = 1 if is_interp else 2

    if M == 1 and single_scale_bk is not None:
        block_n = 8
        n_blocks = triton.cdiv(N, block_n)
        if split_k is not None:
            sk = max(1, min(int(split_k), n_groups))
        elif is_interp:
            sk = 2 if n_groups >= 2 else 1
        elif n_blocks < 116 and n_groups >= 8:
            sk = 4 if (n_blocks < 58 and n_groups >= 16) else 2
        else:
            sk = 1
        k_per_split = ((n_groups + sk - 1) // sk) * gs_int
        if sk == 1:
            out = torch.empty((1, N), dtype=x_2d.dtype, device=x_c.device)
            _w4a16_sym_gemv_kernel[(n_blocks,)](
                x_c.view(-1), qw_c, sc_c, out.view(-1),
                N, K,
                qw_c.stride(0), qw_c.stride(1),
                sc_c.stride(0), sc_c.stride(1),
                GROUP_SIZE=gs_int,
                BLOCK_N=block_n,
                BLOCK_K=single_scale_bk,
                num_warps=2,
            )
            return out
        out = torch.empty((sk, N), dtype=torch.float32, device=x_c.device)
        grid = (n_blocks, sk)
        _w4a16_sym_gemv_splitk_kernel[grid](
            x_c.view(-1), qw_c, sc_c, out,
            N, K, k_per_split,
            qw_c.stride(0), qw_c.stride(1),
            sc_c.stride(0), sc_c.stride(1),
            out.stride(0),
            GROUP_SIZE=gs_int,
            BLOCK_N=block_n,
            BLOCK_K=single_scale_bk,
            num_warps=2,
            num_stages=stages,
        )
        return out.sum(dim=0, keepdim=True).to(x_2d.dtype)

    bf16_dot = (
        bool(use_bf16_dot)
        if use_bf16_dot is not None
        else (x_c.is_cuda and not is_interp and x_c.dtype in (torch.bfloat16, torch.float16))
    )

    if single_scale_bk is not None:
        block_m = 16 if (is_interp or M <= 16) else (32 if M <= 32 else 64)
        # For small M (<= 32, e.g., 1q=20), BLOCK_N=32 saturates all 58 L4 SMs in 1 single kernel (zero split-K reduce!)
        block_n = 16 if N < 32 else (32 if (is_interp or M <= 32 or N < 64) else 64)
        n_ctas = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
        if split_k is not None:
            sk = max(1, min(int(split_k), n_groups))
        elif is_interp:
            sk = 2 if n_groups >= 2 else 1
        elif n_ctas < 58 and n_groups >= 8:
            sk = 2
        else:
            sk = 1
        k_per_split = ((n_groups + sk - 1) // sk) * gs_int
        if sk == 1:
            out = torch.empty((M, N), dtype=x_2d.dtype, device=x_c.device)
            stride_sk, stride_om, stride_on = 0, out.stride(0), out.stride(1)
        else:
            out = torch.empty((sk, M, N), dtype=torch.float32, device=x_c.device)
            stride_sk, stride_om, stride_on = out.stride(0), out.stride(1), out.stride(2)
        grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n), sk)
        _w4a16_sym_matmul_splitk_kernel[grid](
            x_c, qw_c, sc_c, out,
            M, N, K, k_per_split,
            x_c.stride(0), x_c.stride(1),
            qw_c.stride(0), qw_c.stride(1),
            sc_c.stride(0), sc_c.stride(1),
            stride_sk, stride_om, stride_on,
            GROUP_SIZE=gs_int,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=single_scale_bk,
            USE_BF16_DOT=bf16_dot,
            num_warps=4,
            num_stages=stages,
        )
        if sk == 1:
            return out
        return out.sum(dim=0).to(x_2d.dtype)

    out_f32 = torch.empty((M, N), dtype=torch.float32, device=x_c.device)
    block_m = 16
    block_n = 32 if N >= 32 else 16
    block_k = 64 if (K >= 64 and not is_interp) else 32
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _w4a16_sym_matmul_kernel[grid](
        x_c, qw_c, sc_c, out_f32,
        M, N, K,
        x_c.stride(0), x_c.stride(1),
        qw_c.stride(0), qw_c.stride(1),
        sc_c.stride(0), sc_c.stride(1),
        out_f32.stride(0), out_f32.stride(1),
        GROUP_SIZE=gs_int,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        USE_BF16_DOT=bf16_dot,
        num_warps=4,
    )
    return out_f32.to(x_2d.dtype)


def _triton_w8a16_matmul(
    x_2d: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    assert _HAS_TRITON
    M = int(x_2d.shape[0])
    N, K = int(qweight.shape[0]), int(qweight.shape[1])
    if M == 0 or N == 0:
        return torch.empty((M, N), dtype=x_2d.dtype, device=x_2d.device)
    x_c = x_2d.contiguous()
    qw_c = qweight.contiguous()
    sc_c = scales.contiguous().view(-1)

    is_interp = os.environ.get("TRITON_INTERPRET", "0") == "1"
    if M == 1 and not is_interp:
        block_n = 32 if N >= 32 else 16
        block_k = 128 if K >= 128 else 64
        grid = (triton.cdiv(N, block_n),)
        if bias is None:
            out_direct = torch.empty((M, N), dtype=x_2d.dtype, device=x_c.device)
            _w8a16_sym_gemv_kernel[grid](
                x_c.view(-1), qw_c, sc_c, out_direct.view(-1),
                N, K,
                qw_c.stride(0), qw_c.stride(1),
                sc_c.stride(0),
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )
            return out_direct
        out_f32 = torch.empty((M, N), dtype=torch.float32, device=x_c.device)
        _w8a16_sym_gemv_kernel[grid](
            x_c.view(-1), qw_c, sc_c, out_f32.view(-1),
            N, K,
            qw_c.stride(0), qw_c.stride(1),
            sc_c.stride(0),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return (out_f32 + bias.to(torch.float32).unsqueeze(0)).to(x_2d.dtype)

    out_f32 = torch.empty((M, N), dtype=torch.float32, device=x_c.device)
    bf16_dot = x_c.is_cuda and not is_interp and x_c.dtype in (torch.bfloat16, torch.float16)
    block_m = 16
    block_n = 64 if (N >= 64 and not is_interp) else (32 if N >= 32 else 16)
    block_k = 64 if (K >= 64 and not is_interp) else 32
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _w8a16_sym_matmul_kernel[grid](
        x_c, qw_c, sc_c, out_f32,
        M, N, K,
        x_c.stride(0), x_c.stride(1),
        qw_c.stride(0), qw_c.stride(1),
        sc_c.stride(0),
        out_f32.stride(0), out_f32.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        USE_BF16_DOT=bf16_dot,
        num_warps=4,
    )
    if bias is not None:
        out_f32 = out_f32 + bias.to(torch.float32).unsqueeze(0)
    return out_f32.to(x_2d.dtype)


def _triton_w4a16_moe_proj(
    x: torch.Tensor,
    top_k_index: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
    group_size: int,
    *,
    grouped_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    split_k: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Static-grid zero-CPU-sync Triton W4A16 MoE projection: `(C, K_in)` or `(C, TOP_K, K_in)` -> `(C, TOP_K, N_out)`."""
    assert _HAS_TRITON
    c_tok = int(top_k_index.shape[0])
    top_k = int(top_k_index.shape[1])
    num_experts = int(qweight.shape[0])
    n_out = int(qweight.shape[1])
    k_in = int(in_features)
    target_dt = out_dtype if out_dtype is not None else x.dtype
    if c_tok == 0 or top_k == 0 or n_out == 0:
        return torch.empty((c_tok, top_k, n_out), dtype=target_dt, device=x.device)

    x_c = x.contiguous()
    idx_c = top_k_index.contiguous()
    qw_c = qweight.contiguous()
    sc_c = scales.contiguous()

    if x_c.ndim == 2:
        sx_tok, sx_slot, sx_k = x_c.stride(0), 0, x_c.stride(1)
    elif x_c.ndim == 3:
        sx_tok, sx_slot, sx_k = x_c.stride(0), x_c.stride(1), x_c.stride(2)
    else:
        raise ValueError(f"Expected 2D or 3D x in _triton_w4a16_moe_proj, got {tuple(x_c.shape)}")

    is_interp = os.environ.get("TRITON_INTERPRET", "0") == "1"
    gs_int = int(group_size)
    n_groups = max(1, (k_in + gs_int - 1) // gs_int)
    max_grouped_bk = 32 if is_interp else 128
    grouped_bk = _select_single_scale_block_k(gs_int, max_block_k=max_grouped_bk)
    static_bk = _select_single_scale_block_k(gs_int, max_block_k=(32 if is_interp else 128))
    stages = 1 if is_interp else 2

    # Non-power-of-2 / sub-16 group_size fallback: exact dequantized gather (never corrupts per-group scales!)
    if static_bk is None:
        out_f32 = torch.empty((c_tok, top_k, n_out), dtype=torch.float32, device=x_c.device)
        for ti in range(c_tok):
            for ki in range(top_k):
                e_id = int(idx_c[ti, ki].item())
                w_e = _dequantize_w4a16_sym(qw_c[e_id], sc_c[e_id], k_in, gs_int, dtype=torch.float32)
                x_row = x_c[ti].float() if x_c.ndim == 2 else x_c[ti, ki].float()
                out_f32[ti, ki] = torch.matmul(w_e, x_row)
        return out_f32.to(target_dt)

    # For multi-token batches (`c_tok >= 4`), use 100% static-grid zero-CPU-sync Split-K Grouped-Expert
    # TensorCore matmul (`BLOCK_M=32, BLOCK_N=64, BLOCK_K=128` on `16q`; `BLOCK_M=16, BLOCK_N=32, BLOCK_K=128, SPLIT_K=2` on `1q`).
    if c_tok >= 4 and grouped_bk is not None and (not is_interp or grouped_meta is not None):
        if grouped_meta is None:
            flat_idx = idx_c.reshape(-1)
            order = torch.argsort(flat_idx).to(torch.int32)
            counts = torch.zeros((num_experts,), dtype=torch.int32, device=x_c.device)
            counts.scatter_add_(0, flat_idx.to(torch.long), torch.ones_like(flat_idx, dtype=torch.int32))
            offsets = (torch.cumsum(counts, dim=0) - counts).to(torch.int32)
        else:
            order, counts, offsets = grouped_meta
        bf16_dot = x_c.is_cuda and not is_interp and x_c.dtype in (torch.bfloat16, torch.float16)
        block_m = 16 if (is_interp or c_tok < 64) else 32
        if is_interp or c_tok < 64:
            block_n = 16 if n_out < 32 else 32
        else:
            block_n = 64 if n_out >= 64 else (32 if n_out >= 32 else 16)
        if split_k is not None:
            sk = max(1, min(int(split_k), n_groups))
        elif is_interp:
            sk = 1
        elif c_tok < 64 and n_groups >= 16:
            sk = 2
        else:
            sk = 1
        k_per_split = ((n_groups + sk - 1) // sk) * gs_int
        if sk == 1:
            out = torch.empty((c_tok, top_k, n_out), dtype=target_dt, device=x_c.device)
            stride_sk, so_tok, so_k, so_n = 0, out.stride(0), out.stride(1), out.stride(2)
        else:
            out = torch.empty((sk, c_tok, top_k, n_out), dtype=torch.float32, device=x_c.device)
            stride_sk, so_tok, so_k, so_n = (
                out.stride(0), out.stride(1), out.stride(2), out.stride(3)
            )
        grid = (num_experts, triton.cdiv(n_out, block_n), sk)
        _w4a16_moe_grouped_splitk_triton_kernel[grid](
            x_c, order, counts, offsets, qw_c, sc_c, out,
            n_out, k_in, top_k, k_per_split,
            sx_tok, sx_slot, sx_k,
            qw_c.stride(0), qw_c.stride(1), qw_c.stride(2),
            sc_c.stride(0), sc_c.stride(1), sc_c.stride(2),
            stride_sk, so_tok, so_k, so_n,
            GROUP_SIZE=gs_int,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=grouped_bk,
            USE_BF16_DOT=bf16_dot,
            num_warps=4,
            num_stages=stages,
        )
        if sk == 1:
            return out
        return out.sum(dim=0).to(target_dt)

    block_n = 16
    n_ctas = c_tok * top_k * triton.cdiv(n_out, block_n)
    if split_k is not None:
        sk = max(1, min(int(split_k), n_groups))
    elif is_interp:
        sk = 2 if n_groups >= 2 else 1
    elif n_ctas < 232 and n_groups >= 16:
        sk = 2
    else:
        sk = 1
    k_per_split = ((n_groups + sk - 1) // sk) * gs_int
    if sk == 1:
        out = torch.empty((c_tok, top_k, n_out), dtype=target_dt, device=x_c.device)
        _w4a16_moe_static_grid_gemv_kernel[(c_tok * top_k, triton.cdiv(n_out, block_n))](
            x_c, idx_c, qw_c, sc_c, out,
            n_out, k_in, top_k,
            sx_tok, sx_slot, sx_k,
            idx_c.stride(0), idx_c.stride(1),
            qw_c.stride(0), qw_c.stride(1), qw_c.stride(2),
            sc_c.stride(0), sc_c.stride(1), sc_c.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            GROUP_SIZE=gs_int,
            BLOCK_N=block_n,
            BLOCK_K=static_bk,
            num_warps=2,
        )
        return out
    out = torch.empty((sk, c_tok, top_k, n_out), dtype=torch.float32, device=x_c.device)
    grid = (c_tok * top_k, triton.cdiv(n_out, block_n), sk)
    _w4a16_moe_static_grid_gemv_splitk_kernel[grid](
        x_c, idx_c, qw_c, sc_c, out,
        n_out, k_in, top_k, k_per_split,
        sx_tok, sx_slot, sx_k,
        idx_c.stride(0), idx_c.stride(1),
        qw_c.stride(0), qw_c.stride(1), qw_c.stride(2),
        sc_c.stride(0), sc_c.stride(1), sc_c.stride(2),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        GROUP_SIZE=gs_int,
        BLOCK_N=block_n,
        BLOCK_K=static_bk,
        num_warps=2,
        num_stages=stages,
    )
    return out.sum(dim=0).to(target_dt)


def _triton_sliding_judge_attn(
    q: torch.Tensor,              # (1, H_q, T_cur, D)
    p0_sk: torch.Tensor | None,   # (1, H_kv, s_p0, D) or None
    p0_sv: torch.Tensor | None,   # (1, H_kv, s_p0, D) or None
    k1: torch.Tensor,             # (1, H_kv, T_cur, D)
    v1: torch.Tensor,             # (1, H_kv, T_cur, D)
    local_pos_i32: torch.Tensor,  # (T_cur,) int32
    p1_klo_i32: torch.Tensor,     # (T_cur,) int32
    p1_khi_i32: torch.Tensor,     # (T_cur,) int32
    *,
    sw: int,
    scale: float,
    use_bf16_dot: bool | None = None,
) -> torch.Tensor:
    """Zero-cat, zero-mask-matrix fused Triton sliding FlashAttention over Pool 0 + Pool 1."""
    assert _HAS_TRITON
    _, H_q, T_cur, D = q.shape
    H_kv = int(k1.shape[1])
    if T_cur == 0:
        return torch.empty_like(q)

    q_c = q[0].contiguous()
    k1_c = k1[0].contiguous()
    v1_c = v1[0].contiguous()
    s_p0 = int(p0_sk.shape[2]) if (p0_sk is not None and int(p0_sk.shape[2]) > 0) else 0
    if s_p0 > 0:
        assert p0_sk is not None and p0_sv is not None
        p0k_c = p0_sk[0].contiguous()
        p0v_c = p0_sv[0].contiguous()
    else:
        # Valid dummy pointer (never dereferenced when s_p0 == 0)
        p0k_c = k1_c
        p0v_c = v1_c

    loc_c = local_pos_i32.contiguous()
    klo_c = p1_klo_i32.contiguous()
    khi_c = p1_khi_i32.contiguous()
    out_3d = torch.empty((H_q, T_cur, D), dtype=q.dtype, device=q.device)

    is_interp = os.environ.get("TRITON_INTERPRET", "0") == "1"
    bf16_dot = (
        bool(use_bf16_dot)
        if use_bf16_dot is not None
        else (q.is_cuda and not is_interp and q.dtype in (torch.bfloat16, torch.float16))
    )
    block_m = 16
    block_n = 16 if (is_interp or D >= 512) else 32
    stages = 1 if (is_interp or D >= 512) else 2

    grid = (H_q, triton.cdiv(T_cur, block_m))
    _fused_sliding_judge_attn_kernel[grid](
        q_c, p0k_c, p0v_c, k1_c, v1_c, loc_c, klo_c, khi_c, out_3d,
        T_cur, s_p0, float(scale),
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        p0k_c.stride(0), p0k_c.stride(1), p0k_c.stride(2),
        p0v_c.stride(0), p0v_c.stride(1), p0v_c.stride(2),
        k1_c.stride(0), k1_c.stride(1), k1_c.stride(2),
        v1_c.stride(0), v1_c.stride(1), v1_c.stride(2),
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        N_REP=H_q // H_kv,
        HEAD_DIM=D,
        SW=int(sw),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        USE_BF16_DOT=bf16_dot,
        num_warps=4,
        num_stages=stages,
    )
    return out_3d.unsqueeze(0)


class W4A16SymLinear(nn.Module):
    """Packed `uint8` 2x4-bit symmetric `group_size=128` linear layer + BF16 per-group scales (`4.125 bpp`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 128,
        bias: bool = False,
        device: torch.device | str | None = None,
        use_triton: bool | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.use_triton = use_triton

        packed_cols = (self.in_features + 1) // 2
        n_groups = (self.in_features + self.group_size - 1) // self.group_size
        self.register_buffer(
            "qweight",
            torch.full((self.out_features, packed_cols), 0x88, dtype=torch.uint8, device=device),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.out_features, n_groups), dtype=torch.bfloat16, device=device),
        )
        if bias:
            self.register_buffer("bias", torch.zeros((self.out_features,), dtype=torch.bfloat16, device=device))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        group_size: int = 128,
        use_triton: bool | None = None,
    ) -> "W4A16SymLinear":
        out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
        mod = cls(
            in_features=in_f,
            out_features=out_f,
            group_size=group_size,
            bias=(bias is not None),
            device=weight.device,
            use_triton=use_triton,
        )
        qw, sc = _quantize_w4a16_sym(weight, group_size=group_size)
        mod.qweight.copy_(qw)
        mod.scales.copy_(sc)
        if bias is not None and mod.bias is not None:
            mod.bias = bias.detach().to(device=weight.device, dtype=bias.dtype).clone()
        return mod

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 128,
        use_triton: bool | None = None,
    ) -> "W4A16SymLinear":
        return cls.from_weight(linear.weight, linear.bias, group_size=group_size, use_triton=use_triton)

    def dequantize(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return _dequantize_w4a16_sym(
            self.qweight, self.scales, self.in_features, group_size=self.group_size, dtype=dtype
        )

    def weight_bytes(self) -> int:
        tot = self.qweight.numel() * self.qweight.element_size() + self.scales.numel() * self.scales.element_size()
        if self.bias is not None:
            tot += self.bias.numel() * self.bias.element_size()
        return int(tot)

    def bits_per_param(self) -> float:
        qw_sc_bytes = self.qweight.numel() * self.qweight.element_size() + self.scales.numel() * self.scales.element_size()
        return float(8.0 * qw_sc_bytes / max(1, self.out_features * self.in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if _should_use_triton_w4(x_2d, self.use_triton):
            y_2d = _triton_w4a16_matmul(x_2d, self.qweight, self.scales, self.in_features, self.group_size)
            if self.bias is not None:
                y_2d = y_2d + self.bias.to(dtype=y_2d.dtype)
        else:
            w = self.dequantize(dtype=x.dtype)
            b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
            y_2d = F.linear(x_2d, w, b)
        return y_2d.reshape(*orig_shape[:-1], self.out_features)


class W8A16SymLinear(nn.Module):
    """Per-channel symmetric INT8 linear layer + BF16 scales (`~0.74 GB` for 262K-vocab Gemma-4 `lm_head`).

    Supports exact row-sliced projection `forward_sliced(x, row_indices)` for `/v1/judge`
    (`~56 KB` reads vs `0.74 GB` full vocab) with zero duplicate weight allocation.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "qweight",
            torch.zeros((self.out_features, self.in_features), dtype=torch.int8, device=device),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.out_features, 1), dtype=torch.bfloat16, device=device),
        )
        if bias:
            self.register_buffer("bias", torch.zeros((self.out_features,), dtype=torch.bfloat16, device=device))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        row_chunk: int = 16384,
    ) -> "W8A16SymLinear":
        out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
        mod = cls(in_features=in_f, out_features=out_f, bias=(bias is not None), device=weight.device)
        w_det = weight.detach()
        step = max(1, int(row_chunk))
        # Row-chunked FP32 quantization keeps transient L4 VRAM spike < ~180 MiB even for V=262144
        for s in range(0, out_f, step):
            e = min(out_f, s + step)
            wf = w_det[s:e].to(torch.float32)
            scales_bf16 = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8).to(torch.bfloat16)
            q = torch.round(wf / scales_bf16.to(torch.float32)).clamp(-127.0, 127.0).to(torch.int8)
            mod.qweight[s:e].copy_(q)
            mod.scales[s:e].copy_(scales_bf16)
        if bias is not None:
            mod.bias = bias.detach().to(device=weight.device, dtype=bias.dtype).clone()
        return mod

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "W8A16SymLinear":
        return cls.from_weight(linear.weight, linear.bias)

    def dequantize(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (self.qweight.to(torch.float32) * self.scales.to(torch.float32)).to(dtype)

    def dequantize_rows(self, row_indices: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (self.qweight[row_indices].to(torch.float32) * self.scales[row_indices].to(torch.float32)).to(dtype)

    def weight_bytes(self) -> int:
        tot = self.qweight.numel() * self.qweight.element_size() + self.scales.numel() * self.scales.element_size()
        if self.bias is not None:
            tot += self.bias.numel() * self.bias.element_size()
        return int(tot)

    def bits_per_param(self) -> float:
        qw_sc_bytes = self.qweight.numel() * self.qweight.element_size() + self.scales.numel() * self.scales.element_size()
        return float(8.0 * qw_sc_bytes / max(1, self.out_features * self.in_features))

    def forward_sliced(self, x: torch.Tensor, row_indices: torch.Tensor) -> torch.Tensor:
        """Compute exact logits ONLY for `row_indices` (`lm_head.weight[answer_ids]` slicing)."""
        w_sub = self.dequantize_rows(row_indices, dtype=x.dtype)
        b_sub = self.bias[row_indices].to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w_sub, b_sub)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return torch.empty((*x.shape[:-1], self.out_features), dtype=x.dtype, device=x.device)
        if _should_use_triton_w4(x, None):
            orig_shape = x.shape
            out = _triton_w8a16_matmul(x.reshape(-1, self.in_features), self.qweight, self.scales, self.bias)
            return out.reshape(*orig_shape[:-1], self.out_features)
        # Chunk large vocabularies (>= 65536 rows) so peak transient BF16 buffer stays <= ~184 MiB on L4
        if self.out_features > 32768:
            orig_shape = x.shape
            x_2d = x.reshape(-1, self.in_features)
            out = torch.empty((x_2d.shape[0], self.out_features), dtype=x.dtype, device=x.device)
            chunk = 32768
            for s in range(0, self.out_features, chunk):
                e = min(self.out_features, s + chunk)
                w_c = (self.qweight[s:e].to(torch.float32) * self.scales[s:e].to(torch.float32)).to(x.dtype)
                b_c = self.bias[s:e].to(dtype=x.dtype) if self.bias is not None else None
                out[:, s:e] = F.linear(x_2d, w_c, b_c)
            return out.reshape(*orig_shape[:-1], self.out_features)
        w = self.dequantize(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class W8A16TiedEmbedding(nn.Module):
    """Tied INT8 per-channel embedding sharing `qweight`/`scales` directly with `W8A16SymLinear` (`w8a16_tied`).

    Preserves `Gemma4TextScaledWordEmbedding`'s `embed_scale` and `padding_idx` with ZERO duplicate weight storage.
    """

    def __init__(
        self,
        lm_head: W8A16SymLinear,
        *,
        padding_idx: int | None = None,
        embed_scale: float = 1.0,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(lm_head.out_features)
        self.embedding_dim = int(lm_head.in_features)
        self.padding_idx = padding_idx
        self.out_dtype = out_dtype
        self.scalar_embed_scale = float(embed_scale)
        # Share the exact same backing tensors (identical data_ptr() -> zero memory duplication!)
        self.register_buffer("qweight", lm_head.qweight)
        self.register_buffer("scales", lm_head.scales)
        self.register_buffer("embed_scale", torch.tensor(float(embed_scale), dtype=torch.float32, device=lm_head.qweight.device), persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        w = self.qweight[input_ids].to(torch.float32) * self.scales[input_ids].to(torch.float32)
        if self.scalar_embed_scale != 1.0:
            w = w * self.embed_scale.to(device=w.device, dtype=torch.float32)
        return w.to(self.out_dtype)


class W4A16MoEExpertBank(nn.Module):
    """Packed W4A16-sym `g128` bank for all 128 routed MoE experts with 100% static-grid zero-CPU-sync dispatch.

    Supports both Gemma-4's native fused 3D layout (`gate_up_proj (E, 2*I, H)` + `down_proj (E, H, I)`)
    and `nn.ModuleList` per-expert layouts (`gate_proj`, `up_proj`, `down_proj`).
    Zero `.item()`, zero `.nonzero()`, zero `torch.where()`, zero `.bincount().tolist()` -> 100% CUDA-Graph capturable!
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        *,
        group_size: int = 128,
        act_fn: Any | None = None,
        device: torch.device | str | None = None,
        use_triton: bool | None = None,
        pytorch_chunk_tokens: int = 8,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_dim = int(intermediate_size)
        self.intermediate_size = int(intermediate_size)
        self.group_size = int(group_size)
        self.act_fn = act_fn if act_fn is not None else (lambda t: F.gelu(t, approximate="tanh"))
        self.use_triton = use_triton
        self.pytorch_chunk_tokens = max(1, int(pytorch_chunk_tokens))

        h_packed = (self.hidden_size + 1) // 2
        h_groups = (self.hidden_size + self.group_size - 1) // self.group_size
        i_packed = (self.intermediate_size + 1) // 2
        i_groups = (self.intermediate_size + self.group_size - 1) // self.group_size

        self.register_buffer(
            "gu_qweight",
            torch.full((self.num_experts, 2 * self.intermediate_size, h_packed), 0x88, dtype=torch.uint8, device=device),
        )
        self.register_buffer(
            "gu_scales",
            torch.ones((self.num_experts, 2 * self.intermediate_size, h_groups), dtype=torch.bfloat16, device=device),
        )
        self.register_buffer(
            "dn_qweight",
            torch.full((self.num_experts, self.hidden_size, i_packed), 0x88, dtype=torch.uint8, device=device),
        )
        self.register_buffer(
            "dn_scales",
            torch.ones((self.num_experts, self.hidden_size, i_groups), dtype=torch.bfloat16, device=device),
        )

    @classmethod
    def from_experts(
        cls,
        experts_mod: nn.Module,
        *,
        group_size: int = 128,
        use_triton: bool | None = None,
    ) -> "W4A16MoEExpertBank":
        """Quantize a `Gemma4TextExperts` (fused 3D) or `nn.ModuleList` of individual experts into W4A16-sym."""
        if hasattr(experts_mod, "gate_up_proj") and hasattr(experts_mod, "down_proj"):
            gu_w = experts_mod.gate_up_proj
            dn_w = experts_mod.down_proj
            num_e = int(gu_w.shape[0])
            two_i = int(gu_w.shape[1])
            hidden_sz = int(gu_w.shape[2])
            inter_sz = two_i // 2
            act_fn = getattr(experts_mod, "act_fn", None)
            bank = cls(
                num_experts=num_e,
                hidden_size=hidden_sz,
                intermediate_size=inter_sz,
                group_size=group_size,
                act_fn=act_fn,
                device=gu_w.device,
                use_triton=use_triton,
            )
            # Quantize per-expert to avoid multi-GiB FP32 VRAM spikes on 128-expert 26B-A4B
            for ei in range(num_e):
                gu_qw, gu_sc = _quantize_w4a16_sym(gu_w[ei], group_size=group_size)
                dn_qw, dn_sc = _quantize_w4a16_sym(dn_w[ei], group_size=group_size)
                bank.gu_qweight[ei].copy_(gu_qw)
                bank.gu_scales[ei].copy_(gu_sc)
                bank.dn_qweight[ei].copy_(dn_qw)
                bank.dn_scales[ei].copy_(dn_sc)
            return bank

        # Fallback: nn.ModuleList of per-expert modules with gate_proj, up_proj, down_proj
        if isinstance(experts_mod, nn.ModuleList) and len(experts_mod) > 0:
            e0 = experts_mod[0]
            num_e = len(experts_mod)
            hidden_sz = int(e0.gate_proj.in_features)
            inter_sz = int(e0.gate_proj.out_features)
            dev = e0.gate_proj.weight.device
            act_fn = getattr(e0, "act_fn", None)
            bank = cls(
                num_experts=num_e,
                hidden_size=hidden_sz,
                intermediate_size=inter_sz,
                group_size=group_size,
                act_fn=act_fn,
                device=dev,
                use_triton=use_triton,
            )
            for ei, ex in enumerate(experts_mod):
                gu_e = torch.cat([ex.gate_proj.weight.detach(), ex.up_proj.weight.detach()], dim=0)
                gu_qw, gu_sc = _quantize_w4a16_sym(gu_e, group_size=group_size)
                dn_qw, dn_sc = _quantize_w4a16_sym(ex.down_proj.weight.detach(), group_size=group_size)
                bank.gu_qweight[ei].copy_(gu_qw)
                bank.gu_scales[ei].copy_(gu_sc)
                bank.dn_qweight[ei].copy_(dn_qw)
                bank.dn_scales[ei].copy_(dn_sc)
            return bank

        raise TypeError(f"Unsupported experts module layout: {type(experts_mod).__name__}")

    def load_gate_up_weight(self, gate_up_weight: torch.Tensor) -> None:
        """Streaming helper: quantize `(E, 2*I, H)` BF16 tensor in-place onto `self.gu_qweight.device`."""
        dev = self.gu_qweight.device
        # Chunked vectorized GPU quantization (16 experts/chunk -> ~128 MiB transient, ~10x faster than per-expert sync)
        step = 16 if dev.type == "cuda" else 1
        for s in range(0, self.num_experts, step):
            e = min(self.num_experts, s + step)
            qw, sc = _quantize_w4a16_sym(gate_up_weight[s:e].to(device=dev), group_size=self.group_size)
            self.gu_qweight[s:e].copy_(qw)
            self.gu_scales[s:e].copy_(sc)

    def load_down_weight(self, down_weight: torch.Tensor) -> None:
        """Streaming helper: quantize `(E, H, I)` BF16 tensor in-place onto `self.dn_qweight.device`."""
        dev = self.dn_qweight.device
        step = 16 if dev.type == "cuda" else 1
        for s in range(0, self.num_experts, step):
            e = min(self.num_experts, s + step)
            qw, sc = _quantize_w4a16_sym(down_weight[s:e].to(device=dev), group_size=self.group_size)
            self.dn_qweight[s:e].copy_(qw)
            self.dn_scales[s:e].copy_(sc)

    def load_single_expert_proj(self, expert_idx: int, proj_name: str, weight: torch.Tensor) -> None:
        """Streaming helper for per-expert safetensors keys (`gate_proj`, `up_proj`, `down_proj`)."""
        ei = int(expert_idx)
        dev = self.gu_qweight.device if proj_name in ("gate_proj", "up_proj") else self.dn_qweight.device
        qw, sc = _quantize_w4a16_sym(weight.to(device=dev), group_size=self.group_size)
        if proj_name == "gate_proj":
            self.gu_qweight[ei, : self.intermediate_size].copy_(qw)
            self.gu_scales[ei, : self.intermediate_size].copy_(sc)
        elif proj_name == "up_proj":
            self.gu_qweight[ei, self.intermediate_size :].copy_(qw)
            self.gu_scales[ei, self.intermediate_size :].copy_(sc)
        elif proj_name == "down_proj":
            self.dn_qweight[ei].copy_(qw)
            self.dn_scales[ei].copy_(sc)
        else:
            raise ValueError(f"Unsupported expert proj_name={proj_name!r}")

    def weight_bytes(self) -> int:
        return int(
            self.gu_qweight.numel() * self.gu_qweight.element_size()
            + self.gu_scales.numel() * self.gu_scales.element_size()
            + self.dn_qweight.numel() * self.dn_qweight.element_size()
            + self.dn_scales.numel() * self.dn_scales.element_size()
        )

    def bits_per_param(self) -> float:
        total_params = self.num_experts * (2 * self.intermediate_size * self.hidden_size + self.hidden_size * self.intermediate_size)
        return float(8.0 * self.weight_bytes() / max(1, total_params))

    def forward(
        self,
        hidden_states: torch.Tensor,  # (C, H)
        top_k_index: torch.Tensor,    # (C, K)
        top_k_weights: torch.Tensor,  # (C, K)
    ) -> torch.Tensor:
        """100% static-grid, zero-CPU-sync MoE forward (CUDA-Graph capturable for all `C >= 1`)."""
        c_tok = int(hidden_states.shape[0])
        top_k = int(top_k_index.shape[1])
        if c_tok == 0:
            return torch.empty_like(hidden_states)

        if _should_use_triton_w4(hidden_states, self.use_triton):
            grouped_meta = None
            if c_tok >= 4 and os.environ.get("TRITON_INTERPRET", "0") != "1":
                flat_idx = top_k_index.reshape(-1)
                order = torch.argsort(flat_idx).to(torch.int32)
                counts = torch.zeros((self.num_experts,), dtype=torch.int32, device=hidden_states.device)
                counts.scatter_add_(0, flat_idx.to(torch.long), torch.ones_like(flat_idx, dtype=torch.int32))
                offsets = (torch.cumsum(counts, dim=0) - counts).to(torch.int32)
                grouped_meta = (order, counts, offsets)
            proj = _triton_w4a16_moe_proj(
                hidden_states,
                top_k_index,
                self.gu_qweight,
                self.gu_scales,
                self.hidden_size,
                self.group_size,
                grouped_meta=grouped_meta,
                out_dtype=hidden_states.dtype,
            )  # (C, K, 2*I)
            gate, up = proj.chunk(2, dim=-1)
            act = self.act_fn(gate) * up  # (C, K, I)
            out_k = _triton_w4a16_moe_proj(
                act,
                top_k_index,
                self.dn_qweight,
                self.dn_scales,
                self.intermediate_size,
                self.group_size,
                grouped_meta=grouped_meta,
                out_dtype=torch.float32,
            )  # (C, K, H) FP32 directly — skips BF16 round-trip!
            return (out_k * top_k_weights.to(torch.float32).unsqueeze(-1)).sum(dim=1).to(
                hidden_states.dtype
            )

        # Static-chunked zero-CPU-sync pure-PyTorch fallback (loop bounds depend ONLY on static shape `c_tok`!)
        dt = hidden_states.dtype
        out = torch.empty_like(hidden_states)
        step = self.pytorch_chunk_tokens
        for s in range(0, c_tok, step):
            e = min(c_tok, s + step)
            sub_c = e - s
            idx_sub = top_k_index[s:e].reshape(-1)  # (sub_c * K,) device tensor — zero CPU sync!
            w_sub = top_k_weights[s:e].to(torch.float32)  # (sub_c, K)
            h_sub = hidden_states[s:e].unsqueeze(1).expand(sub_c, top_k, self.hidden_size).reshape(
                sub_c * top_k, self.hidden_size, 1
            )

            gu_w = _dequantize_w4a16_sym(
                self.gu_qweight[idx_sub], self.gu_scales[idx_sub], self.hidden_size, self.group_size, dtype=dt
            )  # (sub_c*K, 2*I, H)
            proj = torch.bmm(gu_w, h_sub).squeeze(-1)  # (sub_c*K, 2*I)
            gate, up = proj.chunk(2, dim=-1)
            act = (self.act_fn(gate) * up).unsqueeze(-1)  # (sub_c*K, I, 1)

            dn_w = _dequantize_w4a16_sym(
                self.dn_qweight[idx_sub], self.dn_scales[idx_sub], self.intermediate_size, self.group_size, dtype=dt
            )  # (sub_c*K, H, I)
            y_k = torch.bmm(dn_w, act).squeeze(-1).reshape(sub_c, top_k, self.hidden_size)
            out[s:e] = (y_k.to(torch.float32) * w_sub.unsqueeze(-1)).sum(dim=1).to(dt)
        return out


# ---------------------------------------------------------------------------
# Exact Gemma-4 26B-A4B VRAM Accounting & Model Quantization Helpers
# ---------------------------------------------------------------------------
def estimate_gemma4_26b_vram_gib(
    *,
    group_size: int = 128,
    quant_attn_shared: bool = False,
    lm_head_bits: int = 16,
    tied_lm_head: bool = False,
) -> dict[str, Any]:
    """Exact theoretical weight VRAM accounting for `google/gemma-4-26B-A4B-it` text-only backbone.

    Matches:
      - `cfg_A`: Experts-only W4A16 (`quant_attn_shared=False, lm_head_bits=16`) -> `15.429 GiB`
      - `cfg_B`: `+W4` attn + shared MLP (`quant_attn_shared=True, lm_head_bits=16`) -> `13.15 GiB`
      - `cfg_C`: `+W4` attn + shared MLP + `W8A16 lm_head` -> `~12.47 GiB` (tied) / `~13.84 GiB` (untied)
    """
    gib = float(1024 ** 3)
    L, H, I_shared, I_moe, E, V = 30, 2816, 2112, 704, 128, 262144
    bpp_w4 = 4.0 + (16.0 / float(group_size))  # 4.125 bpp for g128

    moe_params = L * E * (2 * I_moe * H + H * I_moe)  # 22.8380B
    mlp_params = L * 3 * I_shared * H                  # 0.5353B
    attn_params = 25 * (H * 4096 + H * 2048 * 2 + 4096 * H) + 5 * (H * 8192 + H * 1024 + 8192 * H)  # 1.1102B
    router_params = L * (H * E + H + E)
    norm_params = L * (7 * H) + 25 * (256 * 2) + 5 * (512 * 2) + H
    embed_params = V * H                               # 0.7382B

    experts_bytes_ideal = moe_params * (bpp_w4 / 8.0)
    # Exact ceil-grouped bytes accounting for I_moe=704 -> 6 groups
    experts_bytes_exact = L * E * (
        (2 * I_moe) * (H // 2 + ((H + group_size - 1) // group_size) * 2)
        + H * (I_moe // 2 + ((I_moe + group_size - 1) // group_size) * 2)
    )
    attn_mlp_bytes = (
        (attn_params + mlp_params) * (bpp_w4 / 8.0)
        if quant_attn_shared
        else (attn_params + mlp_params) * 2.0
    )
    router_norm_bytes = (router_params + norm_params) * 2.0

    if lm_head_bits == 8:
        w8_bytes = embed_params * 1.0 + V * 2.0  # int8 weights + bf16 per-channel scales (~0.688 GiB / ~0.74 GB)
        if tied_lm_head:
            embed_lm_bytes = w8_bytes
            cfg_name = "cfg_C_tied"
        else:
            embed_lm_bytes = embed_params * 2.0 + w8_bytes
            cfg_name = "cfg_C_untied"
    elif lm_head_bits == 16:
        # Standard Gemma-4 ties BF16 embed_tokens & lm_head unless explicitly untied
        embed_lm_bytes = embed_params * 2.0
        cfg_name = "cfg_B" if quant_attn_shared else "cfg_A"
    else:
        raise ValueError(f"Unsupported lm_head_bits={lm_head_bits}; expected 8 or 16")

    total_ideal_bytes = experts_bytes_ideal + attn_mlp_bytes + router_norm_bytes + embed_lm_bytes
    total_exact_bytes = experts_bytes_exact + attn_mlp_bytes + router_norm_bytes + embed_lm_bytes
    return {
        "config_name": cfg_name,
        "group_size": int(group_size),
        "bits_per_param_w4": bpp_w4,
        "experts_gib": round(experts_bytes_ideal / gib, 3),
        "experts_exact_ceil_gib": round(experts_bytes_exact / gib, 3),
        "attn_shared_gib": round(attn_mlp_bytes / gib, 3),
        "router_norms_gib": round(router_norm_bytes / gib, 4),
        "embed_lm_head_gib": round(embed_lm_bytes / gib, 3),
        "total_gib": round(total_ideal_bytes / gib, 3),
        "total_exact_ceil_gib": round(total_exact_bytes / gib, 3),
        "lm_head_read_gb": round((embed_params * (1.0 if lm_head_bits == 8 else 2.0)) / 1e9, 3),
    }


def measure_model_vram_bytes(model: nn.Module) -> dict[str, int]:
    """Deduplicated resident tensor byte breakdown (`parameters` + `buffers`, counting tied weights/views once)."""
    seen_storages: set[tuple[int, int]] = set()
    total_bytes = 0
    experts_bytes = 0
    lm_head_bytes = 0
    router_norm_bytes = 0

    for name, mod in model.named_modules():
        for pname, tensor in list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False)):
            if tensor is None or tensor.is_meta:
                continue
            st = tensor.untyped_storage()
            key = (int(st.data_ptr()), int(st.nbytes()))
            if key in seen_storages:
                continue
            seen_storages.add(key)
            nbytes = int(st.nbytes())
            total_bytes += nbytes
            full_name = f"{name}.{pname}" if name else pname
            if isinstance(mod, W4A16MoEExpertBank) or ".experts." in full_name or name.endswith(".experts"):
                experts_bytes += nbytes
            elif isinstance(mod, W8A16SymLinear) or "lm_head" in full_name:
                lm_head_bytes += nbytes
            elif "router" in full_name or "norm" in full_name:
                router_norm_bytes += nbytes

    return {
        "total_bytes": total_bytes,
        "experts_bytes": experts_bytes,
        "lm_head_bytes": lm_head_bytes,
        "router_norm_bytes": router_norm_bytes,
    }


def _project_qkv_for_attn(
    attn: nn.Module,
    h_norm: torch.Tensor,
    *,
    need_kv: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute `(q_raw, k_raw, v_raw)` using fused `attn.qkv_proj` when available and `need_kv=True`."""
    B, T, _ = h_norm.shape
    hd = int(attn.head_dim)
    if need_kv and getattr(attn, "qkv_proj", None) is not None and hasattr(attn, "_kvhawk_qkv_splits"):
        qkv = attn.qkv_proj(h_norm)
        nq, nk, nv = attn._kvhawk_qkv_splits
        if nv > 0:
            q_flat, k_flat, v_flat = qkv.split((nq, nk, nv), dim=-1)
            return (
                q_flat.view(B, T, -1, hd),
                k_flat.view(B, T, -1, hd),
                v_flat.view(B, T, -1, hd),
            )
        q_flat, k_flat = qkv.split((nq, nk), dim=-1)
        k_view = k_flat.view(B, T, -1, hd)
        return q_flat.view(B, T, -1, hd), k_view, k_view

    q_view = attn.q_proj(h_norm).view(B, T, -1, hd)
    if not need_kv:
        return q_view, None, None
    k_view = attn.k_proj(h_norm).view(B, T, -1, hd)
    v_proj = getattr(attn, "v_proj", None)
    v_view = v_proj(h_norm).view(B, T, -1, hd) if v_proj is not None else k_view
    return q_view, k_view, v_view


def _fused_mlp_gate_up_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Deepcopy-safe bound forward for fused W4A16 shared MLP `gate_up_proj`."""
    gu_out = self.gate_up_proj(x)
    gate, up_act = gu_out.split(self._kvhawk_gate_up_splits, dim=-1)
    return self.down_proj(self.act_fn(gate) * up_act)


def _fused_gemma4_rmsnorm_forward(self: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Deepcopy-safe bound forward for fused single-kernel Triton `Gemma4RMSNorm`."""
    is_interp = os.environ.get("TRITON_INTERPRET", "0") == "1"
    if not _HAS_TRITON or torch.is_grad_enabled() or (not hidden_states.is_cuda and not is_interp):
        return type(self).forward(self, hidden_states)
    orig_shape = hidden_states.shape
    n_cols = int(orig_shape[-1])
    if n_cols == 0 or n_cols > 8192:
        return type(self).forward(self, hidden_states)
    x_2d = hidden_states.reshape(-1, n_cols).contiguous()
    m = int(x_2d.shape[0])
    if m == 0:
        return hidden_states
    out_2d = torch.empty_like(x_2d)
    block_d = max(16, triton.next_power_of_2(n_cols))
    n_warps = 4 if block_d <= 512 else 8
    weight = getattr(self, "weight", None)
    with_w = bool(getattr(self, "with_scale", weight is not None)) and (weight is not None)
    eps_f = float(getattr(self, "eps", 1e-6))
    w_arg = weight if with_w else x_2d
    _fused_rmsnorm_kernel[(m,)](
        x_2d,
        w_arg,
        out_2d,
        n_cols,
        x_2d.stride(0),
        out_2d.stride(0),
        eps_f,
        HAS_WEIGHT=with_w,
        BLOCK_D=block_d,
        num_warps=n_warps,
    )
    return out_2d.reshape(orig_shape)


@torch.no_grad()
def fuse_w4a16_qkv_and_gate_up(model: nn.Module) -> dict[str, int]:
    """Fuse W4A16 `q/k/v` (or `q/k` on global `K==V` layers) and shared MLP `gate/up` with ZERO extra VRAM.

    Packs weights/scales contiguously into `attn.qkv_proj` and `mlp.gate_up_proj` (`W4A16SymLinear`), then
    rebinds `q_proj`/`k_proj`/`v_proj` and `gate_proj`/`up_proj` to zero-copy contiguous row views so every
    existing module attribute, geometry assertion, and individual projection call remains 100% functional.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    tm = _get_text_model(base)
    fused_qkv_layers = 0
    fused_qk_keqv_layers = 0
    fused_gate_up_layers = 0
    any_cuda = False

    for layer in tm.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and getattr(attn, "qkv_proj", None) is None:
            qp = getattr(attn, "q_proj", None)
            kp = getattr(attn, "k_proj", None)
            vp = getattr(attn, "v_proj", None)
            if (
                isinstance(qp, W4A16SymLinear)
                and isinstance(kp, W4A16SymLinear)
                and qp.in_features == kp.in_features
                and qp.group_size == kp.group_size
                and qp.bias is None
                and kp.bias is None
                and (
                    vp is None
                    or (
                        isinstance(vp, W4A16SymLinear)
                        and vp.in_features == qp.in_features
                        and vp.group_size == qp.group_size
                        and vp.bias is None
                    )
                )
            ):
                dev = qp.qweight.device
                any_cuda = any_cuda or (dev.type == "cuda")
                nq, nk = int(qp.out_features), int(kp.out_features)
                nv = int(vp.out_features) if vp is not None else 0
                qkv = W4A16SymLinear(
                    in_features=int(qp.in_features),
                    out_features=nq + nk + nv,
                    group_size=int(qp.group_size),
                    bias=False,
                    device=dev,
                    use_triton=qp.use_triton,
                )
                if vp is not None:
                    qkv.qweight.copy_(torch.cat([qp.qweight, kp.qweight, vp.qweight], dim=0))
                    qkv.scales.copy_(torch.cat([qp.scales, kp.scales, vp.scales], dim=0))
                else:
                    qkv.qweight.copy_(torch.cat([qp.qweight, kp.qweight], dim=0))
                    qkv.scales.copy_(torch.cat([qp.scales, kp.scales], dim=0))
                # Rebind individual projections as zero-copy contiguous row views (0 extra VRAM!)
                qp.register_buffer("qweight", qkv.qweight[:nq])
                qp.register_buffer("scales", qkv.scales[:nq])
                kp.register_buffer("qweight", qkv.qweight[nq : nq + nk])
                kp.register_buffer("scales", qkv.scales[nq : nq + nk])
                if vp is not None:
                    vp.register_buffer("qweight", qkv.qweight[nq + nk :])
                    vp.register_buffer("scales", qkv.scales[nq + nk :])
                    fused_qkv_layers += 1
                else:
                    fused_qk_keqv_layers += 1
                attn.qkv_proj = qkv
                attn._kvhawk_qkv_splits = (nq, nk, nv)

        mlp = getattr(layer, "mlp", None)
        if mlp is not None and getattr(mlp, "gate_up_proj", None) is None:
            gp = getattr(mlp, "gate_proj", None)
            up = getattr(mlp, "up_proj", None)
            if (
                isinstance(gp, W4A16SymLinear)
                and isinstance(up, W4A16SymLinear)
                and gp.in_features == up.in_features
                and gp.group_size == up.group_size
                and gp.bias is None
                and up.bias is None
                and hasattr(mlp, "down_proj")
                and hasattr(mlp, "act_fn")
            ):
                dev = gp.qweight.device
                any_cuda = any_cuda or (dev.type == "cuda")
                ng, nu = int(gp.out_features), int(up.out_features)
                gu = W4A16SymLinear(
                    in_features=int(gp.in_features),
                    out_features=ng + nu,
                    group_size=int(gp.group_size),
                    bias=False,
                    device=dev,
                    use_triton=gp.use_triton,
                )
                gu.qweight.copy_(torch.cat([gp.qweight, up.qweight], dim=0))
                gu.scales.copy_(torch.cat([gp.scales, up.scales], dim=0))
                gp.register_buffer("qweight", gu.qweight[:ng])
                gp.register_buffer("scales", gu.scales[:ng])
                up.register_buffer("qweight", gu.qweight[ng:])
                up.register_buffer("scales", gu.scales[ng:])
                mlp.gate_up_proj = gu
                mlp._kvhawk_gate_up_splits = (ng, nu)
                mlp.forward = types.MethodType(_fused_mlp_gate_up_forward, mlp)  # type: ignore[method-assign]
                fused_gate_up_layers += 1

    if fused_qkv_layers or fused_qk_keqv_layers or fused_gate_up_layers:
        gc.collect()
        if any_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "fused_qkv_sliding_layers": fused_qkv_layers,
        "fused_qk_global_layers": fused_qk_keqv_layers,
        "fused_gate_up_layers": fused_gate_up_layers,
    }


def patch_gemma4_fused_rmsnorm(model: nn.Module) -> int:
    """Attach fused single-kernel Triton RMSNorm onto all `Gemma4RMSNorm` modules (~301 norms/token).

    Replaces 6 PyTorch elementwise/reduction kernels per norm with 1 Triton kernel while preserving
    `weight` strictly in BF16 and falling back cleanly on CPU/grad mode.
    """
    if not _HAS_TRITON:
        return 0
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    tm = _get_text_model(base)
    patched = 0
    for mod in tm.modules():
        if type(mod).__name__ != "Gemma4RMSNorm":
            continue
        if getattr(mod, "_kvhawk_fused_rmsnorm_patched", False):
            continue
        mod.forward = types.MethodType(_fused_gemma4_rmsnorm_forward, mod)  # type: ignore[method-assign]
        mod._kvhawk_fused_rmsnorm_patched = True
        patched += 1
    return patched


def quantize_gemma4_26b_experts_w4a16(
    model: nn.Module,
    group_size: int = 128,
    quant_attn_shared: bool = False,
    lm_head_bits: int = 16,
    tied_lm_head: bool = False,
    fuse_projections: bool = True,
    fuse_rmsnorm: bool | None = None,
) -> dict[str, Any]:
    """Quantize Gemma-4 26B-A4B in-place into `cfg_A`, `cfg_B`, or `cfg_C` (`w8a16_tied` / `w8a16_untied`).

    Invariants:
      - `router` (`proj`/`gate`/`scale`/`per_expert_scale`) and ALL norms (`k_norm`, `v_norm`,
        `q_norm`, `*_layernorm*`, `tm.norm`) remain strictly BF16/FP32.
      - Preserves `k_eq_v_mode=True` (`v_proj=None` on global layers, untouched `k_norm`/`v_norm`).
    """
    if lm_head_bits not in (8, 16):
        raise ValueError(f"lm_head_bits must be 8 or 16, got {lm_head_bits}")

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    tm = _get_text_model(base)

    quantized_expert_layers = 0
    quantized_linear_modules = 0
    quantized_lm_head = False

    for layer in tm.layers:
        if getattr(layer, "enable_moe_block", False) and hasattr(layer, "experts"):
            if not isinstance(layer.experts, W4A16MoEExpertBank):
                layer.experts = W4A16MoEExpertBank.from_experts(layer.experts, group_size=group_size)
            quantized_expert_layers += 1

        if quant_attn_shared:
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    sub = getattr(attn, proj_name, None)
                    if isinstance(sub, nn.Linear):
                        setattr(attn, proj_name, W4A16SymLinear.from_linear(sub, group_size=group_size))
                        quantized_linear_modules += 1
                    elif isinstance(sub, W4A16SymLinear):
                        quantized_linear_modules += 1
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                for proj_name in ("gate_proj", "up_proj", "down_proj"):
                    sub = getattr(mlp, proj_name, None)
                    if isinstance(sub, nn.Linear):
                        setattr(mlp, proj_name, W4A16SymLinear.from_linear(sub, group_size=group_size))
                        quantized_linear_modules += 1
                    elif isinstance(sub, W4A16SymLinear):
                        quantized_linear_modules += 1

    if lm_head_bits == 8:
        head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else getattr(base, "lm_head", None)
        embed = getattr(tm, "embed_tokens", None)
        if isinstance(head, W8A16SymLinear):
            w8_head = head
        elif isinstance(head, nn.Linear):
            w8_head = W8A16SymLinear.from_linear(head)
        elif embed is not None and hasattr(embed, "weight"):
            w8_head = W8A16SymLinear.from_weight(embed.weight)
        else:
            raise ValueError("Cannot locate lm_head or embed_tokens weight for W8A16 quantization")

        if hasattr(base, "lm_head"):
            base.lm_head = w8_head
        elif hasattr(base, "set_output_embeddings"):
            base.set_output_embeddings(w8_head)
        quantized_lm_head = True

        if tied_lm_head and embed is not None:
            pad_idx = getattr(embed, "padding_idx", None)
            emb_scale = float(getattr(embed, "scalar_embed_scale", 1.0))
            out_dt = embed.weight.dtype if hasattr(embed, "weight") else torch.bfloat16
            tm.embed_tokens = W8A16TiedEmbedding(
                w8_head,
                padding_idx=pad_idx,
                embed_scale=emb_scale,
                out_dtype=out_dt,
            )

    # Verify strict precision lock on router & norms
    router_dtypes: set[str] = set()
    norm_dtypes: set[str] = set()
    for name, mod in tm.named_modules():
        if "router" in name:
            for p in mod.parameters(recurse=False):
                router_dtypes.add(str(p.dtype))
                assert p.dtype in (torch.bfloat16, torch.float32, torch.float16), (
                    f"Router parameter {name} must stay BF16/FP32, got {p.dtype}"
                )
        if "norm" in name:
            for p in mod.parameters(recurse=False):
                norm_dtypes.add(str(p.dtype))
                assert p.dtype in (torch.bfloat16, torch.float32, torch.float16), (
                    f"Norm parameter {name} must stay BF16/FP32, got {p.dtype}"
                )

    fusion_stats = (
        fuse_w4a16_qkv_and_gate_up(model)
        if (quant_attn_shared and fuse_projections)
        else {"fused_qkv_sliding_layers": 0, "fused_qk_global_layers": 0, "fused_gate_up_layers": 0}
    )
    do_rms = fuse_projections if fuse_rmsnorm is None else bool(fuse_rmsnorm)
    fusion_stats["fused_rmsnorm_modules"] = patch_gemma4_fused_rmsnorm(model) if do_rms else 0

    measured = measure_model_vram_bytes(model)
    est = estimate_gemma4_26b_vram_gib(
        group_size=group_size,
        quant_attn_shared=quant_attn_shared,
        lm_head_bits=lm_head_bits,
        tied_lm_head=tied_lm_head,
    )
    gib = float(1024 ** 3)
    return {
        "config_name": est["config_name"],
        "group_size": int(group_size),
        "quant_attn_shared": bool(quant_attn_shared),
        "lm_head_bits": int(lm_head_bits),
        "tied_lm_head": bool(tied_lm_head),
        "quantized_expert_layers": int(quantized_expert_layers),
        "quantized_linear_modules": int(quantized_linear_modules),
        "quantized_lm_head": bool(quantized_lm_head),
        "fused_projections": fusion_stats,
        "total_model_bytes": measured["total_bytes"],
        "total_model_gib": round(measured["total_bytes"] / gib, 4),
        "experts_bytes": measured["experts_bytes"],
        "experts_gib": round(measured["experts_bytes"] / gib, 4),
        "lm_head_bytes": measured["lm_head_bytes"],
        "lm_head_gib": round(measured["lm_head_bytes"] / gib, 4),
        "router_norm_bytes": measured["router_norm_bytes"],
        "router_dtypes": sorted(router_dtypes),
        "norm_dtypes": sorted(norm_dtypes),
        "theoretical_26b_a4b": est,
    }


def _normalize_gemma4_text_key(raw_key: str) -> str | None:
    """Normalize HuggingFace Gemma-4 checkpoint tensor key to `Gemma4ForCausalLM` text backbone key."""
    if any(skip in raw_key for skip in ("vision_tower", "audio_tower", "multi_modal_projector")):
        return None
    if raw_key.startswith("model.language_model."):
        return "model." + raw_key[len("model.language_model.") :]
    if raw_key.startswith("language_model.model."):
        return "model." + raw_key[len("language_model.model.") :]
    if raw_key.startswith("language_model.lm_head."):
        return raw_key[len("language_model.") :]
    return raw_key


def _resolve_parent_and_attr(root: nn.Module, dotted_path: str) -> tuple[nn.Module, str]:
    parts = dotted_path.split(".")
    cur: Any = root
    for p in parts[:-1]:
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    return cur, parts[-1]


@torch.no_grad()
def save_packed_w4a16_checkpoint(
    model: nn.Module,
    cache_dir: str | Path,
    meta: Mapping[str, Any] | None = None,
    *,
    max_shard_bytes: int = 3 * 1024 * 1024 * 1024,
) -> dict[str, Any]:
    """Persist a quantized W4A16 Gemma-4 model (packed INT4 weights + scales + norms/router) to sharded safetensors.

    Skips zero-copy fused view aliases (`.qkv_proj.` / `.gate_up_proj.`) and tied embedding aliases
    so disk footprint equals exact packed VRAM size (`~13.7 GiB` for 26B-A4B) with zero safetensors
    memory-aliasing errors. Reloading via `load_packed_w4a16_checkpoint` reproduces `0.0` max abs logit diff.
    """
    from safetensors.torch import save_file

    from .w4a16_cache_manifest import (
        build_w4a16_cache_manifest,
        sha256_file,
        write_w4a16_cache_manifest,
    )

    t0 = time.perf_counter()
    root = Path(cache_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    tm = _get_text_model(base)

    w4a16_linears: list[dict[str, Any]] = []
    for name, mod in base.named_modules():
        if not name or name.endswith(".qkv_proj") or name.endswith(".gate_up_proj"):
            continue
        if isinstance(mod, W4A16SymLinear):
            w4a16_linears.append(
                {
                    "path": name,
                    "in_features": int(mod.in_features),
                    "out_features": int(mod.out_features),
                    "group_size": int(mod.group_size),
                    "bias": mod.bias is not None,
                }
            )

    head = getattr(base, "lm_head", None)
    w8a16_lm_head: dict[str, Any] | None = None
    if isinstance(head, W8A16SymLinear):
        w8a16_lm_head = {
            "in_features": int(head.in_features),
            "out_features": int(head.out_features),
            "bias": head.bias is not None,
        }

    tied_embed = isinstance(getattr(tm, "embed_tokens", None), W8A16TiedEmbedding)
    embed_w_ptr = None
    if not tied_embed and hasattr(tm, "embed_tokens") and hasattr(tm.embed_tokens, "weight"):
        embed_w_ptr = int(tm.embed_tokens.weight.data_ptr())

    shards_meta: list[dict[str, Any]] = []
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    tensor_count = 0
    shard_idx = 0

    def _flush_shard() -> None:
        nonlocal cur_shard, cur_bytes, shard_idx
        if not cur_shard:
            return
        fname = f"w4a16_shard_{shard_idx:04d}.safetensors"
        fpath = root / fname
        save_file(cur_shard, str(fpath))
        nbytes = int(fpath.stat().st_size)
        shards_meta.append(
            {
                "filename": fname,
                "sha256": sha256_file(fpath),
                "nbytes": nbytes,
                "n_tensors": len(cur_shard),
            }
        )
        cur_shard.clear()
        cur_bytes = 0
        shard_idx += 1
        gc.collect()

    sd = base.state_dict()
    for k, v in sd.items():
        if ".qkv_proj." in k or ".gate_up_proj." in k:
            continue
        if tied_embed and k in ("model.embed_tokens.qweight", "model.embed_tokens.scales"):
            continue
        if (
            k == "lm_head.weight"
            and embed_w_ptr is not None
            and isinstance(v, torch.Tensor)
            and int(v.data_ptr()) == embed_w_ptr
        ):
            continue
        t_cpu = v.detach().to("cpu").contiguous().clone()
        t_bytes = int(t_cpu.numel() * t_cpu.element_size())
        if cur_shard and (cur_bytes + t_bytes) > int(max_shard_bytes):
            _flush_shard()
        cur_shard[k] = t_cpu
        cur_bytes += t_bytes
        total_bytes += t_bytes
        tensor_count += 1
    _flush_shard()

    inferred_meta: dict[str, Any] = {
        "model_id": str(getattr(getattr(base, "config", None), "_name_or_path", "")),
        "group_size": int(w4a16_linears[0]["group_size"]) if w4a16_linears else 128,
        "quant_attn_shared": bool(w4a16_linears),
        "lm_head_bits": 8 if w8a16_lm_head is not None else 16,
        "tied_lm_head": bool(tied_embed),
        "dtype": "torch.bfloat16",
    }
    if meta is not None:
        inferred_meta.update(dict(meta))

    cfg_dict = None
    cfg_obj = getattr(base, "config", None)
    if cfg_obj is not None and hasattr(cfg_obj, "to_dict"):
        try:
            cfg_dict = cfg_obj.to_dict()
        except Exception:
            cfg_dict = None

    manifest = build_w4a16_cache_manifest(
        meta=inferred_meta,
        shards=shards_meta,
        w4a16_linears=w4a16_linears,
        w8a16_lm_head=w8a16_lm_head,
        tied_lm_head=bool(tied_embed),
        tensor_count=tensor_count,
        total_bytes=total_bytes,
        config_dict=cfg_dict,
    )
    write_w4a16_cache_manifest(root, manifest)
    manifest["save_s"] = round(time.perf_counter() - t0, 3)
    manifest["cache_dir"] = str(root)
    return manifest


@torch.no_grad()
def load_packed_w4a16_checkpoint(
    model_id: str | Path,
    cache_dir: str | Path,
    *,
    group_size: int = 128,
    quant_attn_shared: bool = False,
    lm_head_bits: int = 16,
    tied_lm_head: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
    attn_implementation: str = "sdpa",
    config: Any | None = None,
    fuse_projections: bool = True,
    fuse_rmsnorm: bool | None = None,
    verify_sha256: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Fast-reload a pre-packed W4A16 Gemma-4 checkpoint directly from safetensors shards onto `device`."""
    from safetensors import safe_open
    from transformers import AutoConfig, Gemma4ForCausalLM

    from .w4a16_cache_manifest import read_and_validate_w4a16_cache_manifest

    if device is None:
        target_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        target_dev = torch.device(device)

    if target_dev.type == "cuda":
        torch.cuda.set_device(target_dev)
        _ = torch.empty(1, device=target_dev)
        torch.cuda.reset_peak_memory_stats(target_dev)

    t0 = time.perf_counter()
    root = Path(cache_dir).resolve()
    expected_meta = {
        "model_id": str(model_id),
        "group_size": int(group_size),
        "quant_attn_shared": bool(quant_attn_shared),
        "lm_head_bits": int(lm_head_bits),
        "tied_lm_head": bool(tied_lm_head),
        "dtype": str(dtype),
    }
    man = read_and_validate_w4a16_cache_manifest(
        root,
        expected_meta=expected_meta,
        verify_sha256=verify_sha256,
    )

    if config is None:
        try:
            full_cfg = AutoConfig.from_pretrained(str(model_id))
            text_cfg = getattr(full_cfg, "text_config", full_cfg)
        except Exception:
            from transformers import Gemma4TextConfig

            if not man.get("config_dict"):
                raise
            text_cfg = Gemma4TextConfig.from_dict(man["config_dict"])
    else:
        text_cfg = getattr(config, "text_config", config)

    # Zero-memory skeleton on `meta` device
    with torch.device("meta"):
        model = Gemma4ForCausalLM(text_cfg)
    if hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = attn_implementation
    tm = _get_text_model(model)

    # Swap shells on `meta` device so direct safetensors assignment incurs zero duplicate VRAM
    for layer in tm.layers:
        if getattr(layer, "enable_moe_block", False) and hasattr(layer, "experts"):
            ex = layer.experts
            layer.experts = W4A16MoEExpertBank(
                num_experts=int(ex.num_experts),
                hidden_size=int(ex.hidden_dim),
                intermediate_size=int(ex.intermediate_dim),
                group_size=group_size,
                act_fn=getattr(ex, "act_fn", None),
                device="meta",
            )

    for lin_info in man.get("w4a16_linears") or []:
        parent, attr = _resolve_parent_and_attr(model, str(lin_info["path"]))
        setattr(
            parent,
            attr,
            W4A16SymLinear(
                in_features=int(lin_info["in_features"]),
                out_features=int(lin_info["out_features"]),
                group_size=int(lin_info["group_size"]),
                bias=bool(lin_info.get("bias", False)),
                device="meta",
            ),
        )

    w8_info = man.get("w8a16_lm_head")
    if w8_info is not None:
        model.lm_head = W8A16SymLinear(
            in_features=int(w8_info["in_features"]),
            out_features=int(w8_info["out_features"]),
            bias=bool(w8_info.get("bias", False)),
            device="meta",
        )

    dev_str = str(target_dev)
    loaded_keys = 0
    for s in man["shards"]:
        spath = root / str(s["filename"])
        with safe_open(str(spath), framework="pt", device=dev_str) as fh:
            for k in fh.keys():
                t = fh.get_tensor(k)
                parent, attr = _resolve_parent_and_attr(model, k)
                existing = getattr(parent, attr, None)
                if isinstance(existing, nn.Parameter):
                    setattr(parent, attr, nn.Parameter(t, requires_grad=False))
                else:
                    parent.register_buffer(attr, t)
                loaded_keys += 1

    # Materialize remaining non-persistent meta buffers (rotary_emb inv_freq, embed_scale, etc.)
    with torch.no_grad():
        if hasattr(tm, "rotary_emb") and any(b.is_meta for b in tm.rotary_emb.buffers()):
            rot_cls = type(tm.rotary_emb)
            try:
                tm.rotary_emb = rot_cls(config=tm.config, device=target_dev)
            except TypeError:
                tm.rotary_emb = rot_cls(config=tm.config).to(device=target_dev)
        if hasattr(tm, "embed_tokens") and hasattr(tm.embed_tokens, "embed_scale") and tm.embed_tokens.embed_scale.is_meta:
            es = float(getattr(tm.embed_tokens, "scalar_embed_scale", 1.0))
            tm.embed_tokens.register_buffer(
                "embed_scale", torch.tensor(es, dtype=torch.float32, device=target_dev), persistent=False
            )
        for mod in model.modules():
            for bname, buf in list(mod.named_buffers(recurse=False)):
                if buf is not None and buf.is_meta:
                    mod.register_buffer(bname, torch.zeros(buf.shape, dtype=buf.dtype, device=target_dev), persistent=False)

    if man.get("tied_lm_head") and isinstance(model.lm_head, W8A16SymLinear):
        pad_idx = getattr(tm.embed_tokens, "padding_idx", None)
        emb_scale = float(getattr(tm.embed_tokens, "scalar_embed_scale", 1.0))
        tm.embed_tokens = W8A16TiedEmbedding(
            model.lm_head, padding_idx=pad_idx, embed_scale=emb_scale, out_dtype=dtype
        )
    elif lm_head_bits == 16 and hasattr(model, "lm_head") and hasattr(model.lm_head, "weight") and model.lm_head.weight.is_meta:
        model.lm_head.weight = tm.embed_tokens.weight

    model.eval()
    stats = quantize_gemma4_26b_experts_w4a16(
        model,
        group_size=group_size,
        quant_attn_shared=quant_attn_shared,
        lm_head_bits=lm_head_bits,
        tied_lm_head=tied_lm_head,
        fuse_projections=fuse_projections,
        fuse_rmsnorm=fuse_rmsnorm,
    )
    stats["loaded_from_w4a16_cache"] = True
    stats["w4a16_cache_dir"] = str(root)
    stats["shards_streamed"] = len(man["shards"])
    stats["loaded_tensor_count"] = int(loaded_keys)
    stats["load_s"] = round(time.perf_counter() - t0, 3)
    if target_dev.type == "cuda":
        stats["allocated_vram_gib"] = round(torch.cuda.memory_allocated(target_dev) / (1024.0 ** 3), 3)
        stats["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(target_dev) / (1024.0 ** 3), 3)
    else:
        stats["allocated_vram_gib"] = stats["total_model_gib"]
        stats["peak_vram_gib"] = stats["total_model_gib"]
    return model, stats


@torch.no_grad()
def load_gemma4_26b_w4a16_streaming(
    model_id_or_dir: str | Path,
    *,
    group_size: int = 128,
    quant_attn_shared: bool = False,
    lm_head_bits: int = 16,
    tied_lm_head: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
    attn_implementation: str = "sdpa",
    config: Any | None = None,
    fuse_projections: bool = True,
    fuse_rmsnorm: bool | None = None,
    w4a16_cache_dir: str | Path | None = None,
    verify_cache_sha256: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Stream safetensors shards ONE AT A TIME and quantize MoE experts on the fly.

    Never materializes the 47 GiB BF16 checkpoint in VRAM (peak VRAM stays `< 18.5 GiB` on 22.49 GiB L4).
    Supports both HuggingFace Hub model IDs and local safetensors directories (single or sharded).
    When `w4a16_cache_dir` is provided: reloads directly from pre-packed W4A16 safetensors if present,
    or streams + quantizes once and persists the packed checkpoint for fast subsequent restarts.
    """
    from safetensors import safe_open
    from transformers import AutoConfig, Gemma4ForCausalLM

    if w4a16_cache_dir is not None:
        from .w4a16_cache_manifest import MANIFEST_FILENAME

        cache_root = Path(w4a16_cache_dir)
        if (cache_root / MANIFEST_FILENAME).is_file():
            return load_packed_w4a16_checkpoint(
                model_id_or_dir,
                cache_root,
                group_size=group_size,
                quant_attn_shared=quant_attn_shared,
                lm_head_bits=lm_head_bits,
                tied_lm_head=tied_lm_head,
                dtype=dtype,
                device=device,
                attn_implementation=attn_implementation,
                config=config,
                fuse_projections=fuse_projections,
                fuse_rmsnorm=fuse_rmsnorm,
                verify_sha256=verify_cache_sha256,
            )

    if device is None:
        target_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        target_dev = torch.device(device)

    if target_dev.type == "cuda":
        torch.cuda.set_device(target_dev)
        _ = torch.empty(1, device=target_dev)
        torch.cuda.reset_peak_memory_stats(target_dev)

    t0 = time.perf_counter()
    src_path = Path(model_id_or_dir)
    is_local = src_path.is_dir()

    if config is None:
        full_cfg = AutoConfig.from_pretrained(str(model_id_or_dir))
        text_cfg = getattr(full_cfg, "text_config", full_cfg)
    else:
        text_cfg = getattr(config, "text_config", config)

    # Instantiate zero-memory skeleton on `meta` device!
    with torch.device("meta"):
        model = Gemma4ForCausalLM(text_cfg)
    if hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = attn_implementation
    tm = _get_text_model(model)

    # Pre-allocate W4A16MoEExpertBank shells on target_dev (never allocates BF16 3D experts!)
    for layer in tm.layers:
        if getattr(layer, "enable_moe_block", False) and hasattr(layer, "experts"):
            ex = layer.experts
            layer.experts = W4A16MoEExpertBank(
                num_experts=int(ex.num_experts),
                hidden_size=int(ex.hidden_dim),
                intermediate_size=int(ex.intermediate_dim),
                group_size=group_size,
                act_fn=getattr(ex, "act_fn", None),
                device=target_dev,
            )

    # Discover safetensors shard list (one file streamed at a time; skip vision/audio-only shards!)
    shard_paths: list[Path] = []
    if is_local:
        idx_file = src_path / "model.safetensors.index.json"
        if idx_file.is_file():
            wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
            seen_s: list[str] = []
            for raw_k, sname in wmap.items():
                if _normalize_gemma4_text_key(raw_k) is None:
                    continue
                if sname not in seen_s:
                    seen_s.append(sname)
            shard_paths = [src_path / sname for sname in seen_s]
        else:
            single = src_path / "model.safetensors"
            if single.is_file():
                shard_paths = [single]
            else:
                shard_paths = sorted(src_path.glob("*.safetensors"))
    else:
        from huggingface_hub import hf_hub_download

        try:
            idx_local = Path(hf_hub_download(str(model_id_or_dir), "model.safetensors.index.json"))
            wmap = json.loads(idx_local.read_text(encoding="utf-8")).get("weight_map", {})
            seen_s = []
            for raw_k, sname in wmap.items():
                if _normalize_gemma4_text_key(raw_k) is None:
                    continue
                if sname not in seen_s:
                    seen_s.append(sname)
            shard_paths = [Path(hf_hub_download(str(model_id_or_dir), sname)) for sname in seen_s]
        except Exception:
            shard_paths = [Path(hf_hub_download(str(model_id_or_dir), "model.safetensors"))]

    if not shard_paths:
        raise FileNotFoundError(f"No safetensors shards found for {model_id_or_dir!r}")

    attn_mlp_quant_rx = re.compile(r"^model\.layers\.(\d+)\.(self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight$")
    moe_gu_rx = re.compile(r"^model\.layers\.(\d+)\.experts\.gate_up_proj$")
    moe_dn_rx = re.compile(r"^model\.layers\.(\d+)\.experts\.down_proj$")
    moe_single_rx = re.compile(r"^model\.layers\.(\d+)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")

    loaded_keys: set[str] = set()
    has_explicit_lm_head = False
    shards_streamed = 0

    for sp in shard_paths:
        shards_streamed += 1
        with safe_open(str(sp), framework="pt", device="cpu") as fh:
            for raw_k in fh.keys():
                norm_k = _normalize_gemma4_text_key(raw_k)
                if norm_k is None:
                    continue
                t_cpu = fh.get_tensor(raw_k)

                m_gu = moe_gu_rx.match(norm_k)
                if m_gu is not None:
                    li = int(m_gu.group(1))
                    tm.layers[li].experts.load_gate_up_weight(t_cpu)
                    loaded_keys.add(norm_k)
                    del t_cpu
                    continue

                m_dn = moe_dn_rx.match(norm_k)
                if m_dn is not None:
                    li = int(m_dn.group(1))
                    tm.layers[li].experts.load_down_weight(t_cpu)
                    loaded_keys.add(norm_k)
                    del t_cpu
                    continue

                m_se = moe_single_rx.match(norm_k)
                if m_se is not None:
                    li = int(m_se.group(1))
                    ei = int(m_se.group(2))
                    pname = m_se.group(3)
                    tm.layers[li].experts.load_single_expert_proj(ei, pname, t_cpu)
                    loaded_keys.add(norm_k)
                    del t_cpu
                    continue

                if quant_attn_shared:
                    m_lin = attn_mlp_quant_rx.match(norm_k)
                    if m_lin is not None:
                        mod_path = norm_k[: -len(".weight")]
                        parent, attr = _resolve_parent_and_attr(model, mod_path)
                        w4_lin = W4A16SymLinear.from_weight(
                            t_cpu.to(device=target_dev, dtype=dtype), group_size=group_size
                        )
                        setattr(parent, attr, w4_lin)
                        loaded_keys.add(norm_k)
                        del t_cpu
                        continue

                if norm_k == "lm_head.weight":
                    has_explicit_lm_head = True
                    if lm_head_bits == 8:
                        w8_head = W8A16SymLinear.from_weight(t_cpu.to(dtype=dtype)).to(device=target_dev)
                        model.lm_head = w8_head
                        loaded_keys.add(norm_k)
                        del t_cpu
                        continue

                # Standard BF16/FP32 parameter/buffer placement directly onto target_dev
                try:
                    parent, attr = _resolve_parent_and_attr(model, norm_k)
                except (AttributeError, IndexError, ValueError):
                    del t_cpu
                    continue
                existing = getattr(parent, attr, None)
                t_cast = t_cpu.to(device=target_dev, dtype=dtype if t_cpu.is_floating_point() else t_cpu.dtype)
                if isinstance(existing, nn.Parameter):
                    setattr(parent, attr, nn.Parameter(t_cast, requires_grad=False))
                else:
                    parent.register_buffer(attr, t_cast)
                loaded_keys.add(norm_k)
                del t_cpu

        gc.collect()
        if target_dev.type == "cuda":
            torch.cuda.empty_cache()

    # Materialize remaining non-persistent meta buffers (rotary_emb inv_freq, embed_scale, etc.)
    with torch.no_grad():
        if hasattr(tm, "rotary_emb") and any(b.is_meta for b in tm.rotary_emb.buffers()):
            rot_cls = type(tm.rotary_emb)
            try:
                tm.rotary_emb = rot_cls(config=tm.config, device=target_dev)
            except TypeError:
                tm.rotary_emb = rot_cls(config=tm.config).to(device=target_dev)
        if hasattr(tm, "embed_tokens") and hasattr(tm.embed_tokens, "embed_scale") and tm.embed_tokens.embed_scale.is_meta:
            es = float(getattr(tm.embed_tokens, "scalar_embed_scale", 1.0))
            tm.embed_tokens.register_buffer(
                "embed_scale", torch.tensor(es, dtype=torch.float32, device=target_dev), persistent=False
            )
        for mod in model.modules():
            for bname, buf in list(mod.named_buffers(recurse=False)):
                if buf is not None and buf.is_meta:
                    mod.register_buffer(bname, torch.zeros(buf.shape, dtype=buf.dtype, device=target_dev), persistent=False)

    # Finalize lm_head / embed_tokens tying & W8A16 configuration
    if lm_head_bits == 8:
        if not has_explicit_lm_head:
            w8_head = W8A16SymLinear.from_weight(tm.embed_tokens.weight.detach()).to(device=target_dev)
            model.lm_head = w8_head
        if tied_lm_head:
            pad_idx = getattr(tm.embed_tokens, "padding_idx", None)
            emb_scale = float(getattr(tm.embed_tokens, "scalar_embed_scale", 1.0))
            tm.embed_tokens = W8A16TiedEmbedding(
                model.lm_head, padding_idx=pad_idx, embed_scale=emb_scale, out_dtype=dtype
            )
            gc.collect()
            if target_dev.type == "cuda":
                torch.cuda.empty_cache()
    else:
        if not has_explicit_lm_head and hasattr(model, "lm_head") and hasattr(tm, "embed_tokens"):
            model.lm_head.weight = tm.embed_tokens.weight

    model.eval()
    stats = quantize_gemma4_26b_experts_w4a16(
        model,
        group_size=group_size,
        quant_attn_shared=quant_attn_shared,
        lm_head_bits=lm_head_bits,
        tied_lm_head=tied_lm_head,
        fuse_projections=fuse_projections,
        fuse_rmsnorm=fuse_rmsnorm,
    )
    stats["loaded_from_w4a16_cache"] = False
    stats["shards_streamed"] = int(shards_streamed)
    stats["loaded_tensor_count"] = len(loaded_keys)
    stats["load_s"] = round(time.perf_counter() - t0, 3)
    if target_dev.type == "cuda":
        stats["allocated_vram_gib"] = round(torch.cuda.memory_allocated(target_dev) / (1024.0 ** 3), 3)
        stats["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(target_dev) / (1024.0 ** 3), 3)
    else:
        stats["allocated_vram_gib"] = stats["total_model_gib"]
        stats["peak_vram_gib"] = stats["total_model_gib"]
    if w4a16_cache_dir is not None:
        save_man = save_packed_w4a16_checkpoint(
            model,
            w4a16_cache_dir,
            meta={
                "model_id": str(model_id_or_dir),
                "group_size": int(group_size),
                "quant_attn_shared": bool(quant_attn_shared),
                "lm_head_bits": int(lm_head_bits),
                "tied_lm_head": bool(tied_lm_head),
                "dtype": str(dtype),
            },
        )
        stats["saved_to_w4a16_cache"] = True
        stats["w4a16_cache_dir"] = str(Path(w4a16_cache_dir).resolve())
        stats["w4a16_cache_save_s"] = save_man.get("save_s")
    return model, stats


stream_load_gemma4_26b_w4a16 = load_gemma4_26b_w4a16_streaming


# ---------------------------------------------------------------------------
# System-1 Forward Runner (`System1ForwardBackend` Protocol Implementation)
# ---------------------------------------------------------------------------
def _dequantize_packed_pool0_slice_for_judge(
    k_pkg: Mapping[str, torch.Tensor],
    v_pkg: Mapping[str, torch.Tensor] | None,
    codec: Any,
    *,
    start: int,
    end: int,
    k_mse_bits: int,
    v_mse_bits: int,
    k_eq_v: bool,
    k_codec_mode: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize a `[start:end]` slice of read-only packed Pool 0 KV in FP32 (`(H_kv, tile, D)`)."""
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk.triton_turboquant_attn import _get_3bit_lloyd_max_codebook

    k_idx_s = k_pkg["idx_p"][0, :, start:end, :]
    kn_s = k_pkg["k_norm"][0, :, start:end, :].to(torch.float32)

    use_pure3b = (k_codec_mode == "pure3b_lloyd_max" and int(k_mse_bits) == 3) or (
        k_pkg.get("qjl_p") is None and int(k_mse_bits) == 3
    )
    if use_pure3b:
        c3, _ = _get_3bit_lloyd_max_codebook(codec, device)
        k_idx = TQ.unpack_3bit(k_idx_s)
        y_hat = c3[k_idx].to(torch.float32)
        k_deq = codec.pi_k.inverse(y_hat * kn_s)
    else:
        k_idx = TQ.unpack_2bit(k_idx_s) if int(k_mse_bits) == 2 else TQ.unpack_3bit(k_idx_s)
        y_hat = codec.k_centroids[k_idx].to(torch.float32)
        qjl_t = k_pkg.get("qjl_p")
        rn_t = k_pkg.get("r_norm")
        if qjl_t is not None and rn_t is not None:
            z_sgn = TQ.unpack_1bit_signs(qjl_t[0, :, start:end, :], dtype=torch.float32)
            rn_s = rn_t[0, :, start:end, :].to(torch.float32)
            k_rot = (y_hat + codec.s_qjl.inverse(z_sgn) * (float(codec.qjl_const) * rn_s)) * kn_s
        else:
            k_rot = y_hat * kn_s
        k_deq = codec.pi_k.inverse(k_rot)

    if k_eq_v:
        v_deq = codec.pi_k.inverse(y_hat * kn_s)
    else:
        assert v_pkg is not None
        v_idx_s = v_pkg["idx_p"][0, :, start:end, :]
        vn_s = v_pkg["v_norm"][0, :, start:end, :].to(torch.float32)
        v_idx = TQ.unpack_2bit(v_idx_s) if int(v_mse_bits) == 2 else TQ.unpack_3bit(v_idx_s)
        v_deq = codec.pi_v.inverse(codec.v_centroids[v_idx].to(torch.float32) * vn_s)
    return k_deq, v_deq


def _dequantize_packed_pool0_for_judge(
    pool0: Any,
    codec: Any,
    k_codec_mode: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize read-only Pool 0 `PackedKVSlab` in FP32 (`(H_kv, P0, D)`) for exact online-softmax merge."""
    p0_len = int(pool0.seq_len)
    h_kv = int(pool0.h_kv)
    hd = int(pool0.head_dim)
    if p0_len == 0:
        z = torch.empty((h_kv, 0, hd), dtype=torch.float32, device=device)
        return z, z
    return _dequantize_packed_pool0_slice_for_judge(
        pool0.k_pkg_view(),
        None if pool0.k_eq_v else pool0.v_pkg_view(),
        codec,
        start=0,
        end=p0_len,
        k_mse_bits=int(pool0.k_mse_bits),
        v_mse_bits=int(pool0.v_mse_bits),
        k_eq_v=bool(pool0.k_eq_v),
        k_codec_mode=k_codec_mode,
        device=device,
    )


class Gemma4System1Runner:
    """`System1ForwardBackend` runner for Gemma-4 (`26B-A4B` W4A16/W8A16 or `E2B` BF16) over pinned Pool 0.

    Guarantees:
      1. **Sliced `lm_head.weight[answer_ids]`**: supports both `W8A16SymLinear` and BF16/FP32 `nn.Linear`,
         computing ONLY requested answer columns with exact `0.0` diff vs full vocab indexed at `answer_ids`.
      2. **Block-Diagonal Pool 1 Mask (`block_diag_lengths`)**: resets per-question virtual RoPE positions
         to `pool0_tokens` and enforces strict block-diagonal causal masking across BOTH sliding and global
         layers over read-only Pool 0 (`TwoPointerModelKVCache` OR `PreallocTurboQuantKVCache`, tiled
         online-softmax over Pool 0 so 128K uses ~32 MiB transient VRAM, `0.0` cross-question bleed,
         Pool 0 `data_ptr()` strictly untouched).
      3. **Read-Only `L-8` Hidden State Tap (`extract_layer_offset`)**: captures `(N_questions, hidden_size)`
         via `.detach().clone()` with exact `0.0` mutation to logits or KV state.
      4. **Single-Pool CUDA Graph Support**: captures & replays runner-owned static-input-buffer judge
         graphs (`1q`/`16q`) via `SharedCudaGraphPoolManager` or `spec.graph_pool` without stale replay.
    """

    def __init__(
        self,
        model: nn.Module,
        cache: Any,
        *,
        graph_pool_manager: Any | None = None,
        pool0_tile_size: int = 4096,
    ) -> None:
        self.model = model
        self.cache = cache
        self.graph_pool_manager = graph_pool_manager
        self.pool0_tile_size = max(1, int(pool0_tile_size))
        self._spec_pool_managers: dict[int, Any] = {}
        self._judge_graph_slots: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _resolve_pool0_source(self, li: int) -> dict[str, Any] | None:
        """Resolve read-only Pool 0 KV source for global layer `li` from TwoPointer or Prealloc cache."""
        handles = getattr(self.cache, "handles", None)
        if handles and li in handles:
            h_l = handles[li]
            p0 = h_l.pool0
            p0_len = int(p0.seq_len)
            if p0_len <= 0:
                return None
            return {
                "k_pkg": p0.k_pkg_view(),
                "v_pkg": None if p0.k_eq_v else p0.v_pkg_view(),
                "codec": h_l.codec,
                "seq_len": p0_len,
                "k_mse_bits": int(p0.k_mse_bits),
                "v_mse_bits": int(p0.v_mse_bits),
                "k_eq_v": bool(p0.k_eq_v),
            }

        buf_k = getattr(self.cache, "buf_k", None)
        if buf_k and li in buf_k:
            p0_len = int(self.cache.layer_len.get(li, 0))
            if p0_len <= 0:
                return None
            k_view, v_view = self.cache.get_global_views(li)
            return {
                "k_pkg": k_view,
                "v_pkg": v_view,
                "codec": self.cache.codecs[li],
                "seq_len": p0_len,
                "k_mse_bits": int(getattr(self.cache, "k_mse_bits", 2)),
                "v_mse_bits": int(getattr(self.cache, "v_mse_bits", 3)),
                "k_eq_v": False,
            }
        return None

    def _compute_lm_head_logits(
        self,
        h_ends: torch.Tensor,  # (1, N_q, H)
        answer_token_ids: tuple[int, ...] | None,
        softcap: float | None,
        ans_idx_tensor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, bool]:
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else getattr(base, "lm_head", None)
        tm = _get_text_model(base)

        if answer_token_ids is not None:
            ans_idx = (
                ans_idx_tensor
                if ans_idx_tensor is not None
                else torch.tensor(answer_token_ids, dtype=torch.long, device=h_ends.device)
            )
            if isinstance(head, W8A16SymLinear):
                logits = head.forward_sliced(h_ends, ans_idx)
            elif head is not None and hasattr(head, "weight"):
                w_sub = head.weight[ans_idx]
                b_sub = head.bias[ans_idx] if getattr(head, "bias", None) is not None else None
                logits = F.linear(h_ends, w_sub, b_sub)
            elif isinstance(tm.embed_tokens, W8A16TiedEmbedding):
                w_sub = (
                    tm.embed_tokens.qweight[ans_idx].to(torch.float32)
                    * tm.embed_tokens.scales[ans_idx].to(torch.float32)
                ).to(h_ends.dtype)
                logits = F.linear(h_ends, w_sub)
            else:
                w_sub = tm.embed_tokens.weight[ans_idx]
                logits = F.linear(h_ends, w_sub)
            sliced = True
        else:
            if head is not None:
                logits = head(h_ends)
            elif isinstance(tm.embed_tokens, W8A16TiedEmbedding):
                w_full = (
                    tm.embed_tokens.qweight.to(torch.float32) * tm.embed_tokens.scales.to(torch.float32)
                ).to(h_ends.dtype)
                logits = F.linear(h_ends, w_full)
            else:
                logits = F.linear(h_ends, tm.embed_tokens.weight)
            sliced = False

        logits_f32 = logits.float()
        if softcap is not None:
            sc = float(softcap)
            logits_f32 = torch.tanh(logits_f32 / sc) * sc
        return logits_f32, sliced

    def _exec_judge_core(
        self,
        *,
        tm: nn.Module,
        tc: Any,
        kv_split: int,
        n_layers: int,
        sw: int,
        softcap: float | None,
        device: torch.device,
        inp: torch.Tensor,
        pos_ids: torch.Tensor,
        local_pos_t: torch.Tensor,
        p1_valid_global: torch.Tensor,
        p1_valid_slide: torch.Tensor,
        q_end_idx: torch.Tensor,
        tap_li: int | None,
        answer_token_ids: tuple[int, ...] | None,
        ans_idx_tensor: torch.Tensor | None,
        k_codec_mode: str,
        local_pos_i32: torch.Tensor | None = None,
        p1_klo_i32: torch.Tensor | None = None,
        p1_khi_i32: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
        """Pure-tensor judge forward core (100% static-shape & CUDA-Graph capturable when given static buffers)."""
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
        from kvhawk import triton_turboquant_attn as TTQ

        T_cur = int(inp.shape[1])
        h = tm.embed_tokens(inp)
        pli_all = None
        if getattr(tm, "hidden_size_per_layer_input", 0):
            pli_raw = tm.get_per_layer_inputs(inp, h)
            pli_all = tm.project_per_layer_inputs(h, pli_raw)
        pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}

        shared_slide: dict[str, tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor, int]] = {}
        shared_global: dict[str, tuple[dict[str, Any] | None, torch.Tensor, torch.Tensor]] = {}
        slide_valid_mask_cache: dict[int, torch.Tensor] = {}
        hidden_tap: torch.Tensor | None = None
        tile_sz = self.pool0_tile_size
        is_interp = os.environ.get("TRITON_INTERPRET", "0") == "1"

        for li in range(n_layers):
            layer = tm.layers[li]
            attn = layer.self_attn
            ltype = tc.layer_types[li]
            cos, sin = pos_embs[ltype]
            residual = h
            h_norm = layer.input_layernorm(h)

            is_upper_shared = li >= kv_split
            q_raw, k_raw, v_raw = _project_qkv_for_attn(attn, h_norm, need_kv=(not is_upper_shared))
            q = apply_rotary_pos_emb(attn.q_norm(q_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)  # (1, H_q, T_cur, D)
            _, H_q, _, D = q.shape
            scale = float(attn.scaling)

            if ltype == "sliding_attention":
                if not is_upper_shared:
                    assert k_raw is not None and v_raw is not None
                    k1 = apply_rotary_pos_emb(attn.k_norm(k_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)
                    v1 = attn.v_norm(v_raw).transpose(1, 2)
                    p0_sk = self.cache.slide_k.get(li) if hasattr(self.cache, "slide_k") else None
                    p0_sv = self.cache.slide_v.get(li) if hasattr(self.cache, "slide_v") else None
                    if p0_sk is not None and int(p0_sk.shape[2]) > 0:
                        s_p0 = int(p0_sk.shape[2])
                    else:
                        s_p0 = 0
                        p0_sk = None
                        p0_sv = None
                    if getattr(attn, "store_full_length_kv", False):
                        shared_slide[ltype] = (p0_sk, p0_sv, k1, v1, s_p0)
                else:
                    p0_sk, p0_sv, k1, v1, s_p0 = shared_slide[ltype]

                use_triton_slide = bool(
                    _HAS_TRITON
                    and (q.is_cuda or is_interp)
                    and D in (32, 64, 128, 256, 512)
                    and local_pos_i32 is not None
                    and p1_klo_i32 is not None
                    and p1_khi_i32 is not None
                )
                if use_triton_slide:
                    assert local_pos_i32 is not None and p1_klo_i32 is not None and p1_khi_i32 is not None
                    attn_out = _triton_sliding_judge_attn(
                        q,
                        p0_sk,
                        p0_sv,
                        k1,
                        v1,
                        local_pos_i32,
                        p1_klo_i32,
                        p1_khi_i32,
                        sw=sw,
                        scale=scale,
                    )
                else:
                    if s_p0 > 0:
                        assert p0_sk is not None and p0_sv is not None
                        ka = torch.cat([p0_sk, k1], dim=2)
                        va = torch.cat([p0_sv, v1], dim=2)
                    else:
                        ka, va = k1, v1
                    H_kv = int(ka.shape[1])
                    n_rep = H_q // H_kv
                    if s_p0 > 0:
                        valid_mask = slide_valid_mask_cache.get(s_p0)
                        if valid_mask is None:
                            k_p0_idx = torch.arange(s_p0, device=device)[None, :]
                            p0_valid = ((s_p0 + local_pos_t[:, None]) - k_p0_idx) < sw
                            valid_mask = torch.cat([p0_valid, p1_valid_slide], dim=1)
                            slide_valid_mask_cache[s_p0] = valid_mask
                    else:
                        valid_mask = p1_valid_slide
                    if q.is_cuda:
                        attn_out = F.scaled_dot_product_attention(
                            q, ka, va, attn_mask=valid_mask[None, None, :, :], scale=scale, enable_gqa=(n_rep > 1)
                        ).to(q.dtype)
                    else:
                        qf = q.float()
                        kf = ka.float()
                        vf = va.float()
                        if n_rep > 1:
                            kf = kf.repeat_interleave(n_rep, dim=1)
                            vf = vf.repeat_interleave(n_rep, dim=1)
                        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
                        scores = scores.masked_fill(~valid_mask[None, None, :, :], float("-inf"))
                        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
                        attn_out = torch.matmul(probs, vf).to(q.dtype)
            else:
                if not is_upper_shared:
                    assert k_raw is not None and v_raw is not None
                    k1 = apply_rotary_pos_emb(attn.k_norm(k_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)
                    v1 = attn.v_norm(v_raw).transpose(1, 2)
                    p0_src = self._resolve_pool0_source(li)
                    if getattr(attn, "store_full_length_kv", False):
                        shared_global[ltype] = (p0_src, k1, v1)
                else:
                    p0_src, k1, v1 = shared_global[ltype]

                H_kv = int(k1.shape[1])
                n_rep = H_q // H_kv
                qf = q[0].view(H_kv, n_rep, T_cur, D).transpose(1, 2).reshape(H_kv, T_cur * n_rep, D).float()
                k1f = k1[0].float()
                v1f = v1[0].float()

                # Pool 1 block-diagonal causal attention
                s1 = (torch.bmm(qf, k1f.transpose(1, 2)) * scale).view(H_kv, T_cur, n_rep, T_cur)
                s1 = s1.masked_fill(~p1_valid_global[None, :, None, :], float("-inf"))
                m_run = s1.max(dim=-1).values
                m_safe = torch.where(m_run > -1e30, m_run, torch.zeros_like(m_run))
                p1 = torch.where(s1 > -1e30, torch.exp(s1 - m_safe.unsqueeze(-1)), torch.zeros_like(s1))
                l_run = p1.sum(dim=-1)
                acc_run = torch.bmm(p1.reshape(H_kv, T_cur * n_rep, T_cur), v1f).view(H_kv, T_cur, n_rep, D)

                if p0_src is not None and int(p0_src["seq_len"]) > 0:
                    p0_len = int(p0_src["seq_len"])
                    use_triton_p0 = (
                        q.is_cuda
                        and D in (64, 128, 256, 512)
                        and (
                            (k_codec_mode == "pure3b_lloyd_max" and int(p0_src["k_mse_bits"]) == 3)
                            or (k_codec_mode == "2b_qjl" and p0_src["k_pkg"].get("qjl_p") is not None)
                        )
                    )
                    if use_triton_p0:
                        out_p0, lse_p0 = TTQ.turboquant_attention_triton(
                            q,
                            p0_src["k_pkg"],
                            p0_src["v_pkg"],
                            p0_src["codec"],
                            scale=scale,
                            causal_from_end=False,
                            use_bf16_dot=None,
                            k_codec_mode=k_codec_mode,
                            return_lse=True,
                            k_eq_v=bool(p0_src["k_eq_v"]),
                        )
                        out_p1 = (acc_run / l_run.clamp(min=1e-12).unsqueeze(-1)).transpose(1, 2).reshape(1, H_q, T_cur, D)
                        lse_p1_raw = torch.where(
                            l_run > 0.0,
                            m_safe + torch.log(l_run.clamp(min=1e-12)),
                            torch.full_like(m_safe, -1e30),
                        )
                        lse_p1 = lse_p1_raw.transpose(1, 2).reshape(1, H_q, T_cur)
                        m_max = torch.maximum(lse_p0, lse_p1)
                        w0 = torch.exp(lse_p0 - m_max)
                        w1 = torch.exp(lse_p1 - m_max)
                        attn_out = (
                            (w0.unsqueeze(-1) * out_p0.float() + w1.unsqueeze(-1) * out_p1.float())
                            / (w0 + w1).clamp(min=1e-12).unsqueeze(-1)
                        ).to(q.dtype)
                    else:
                        # Tiled online softmax fallback over read-only Pool 0 (CPU / non-standard D)
                        for ps in range(0, p0_len, tile_sz):
                            pe = min(p0_len, ps + tile_sz)
                            k0_t, v0_t = _dequantize_packed_pool0_slice_for_judge(
                                p0_src["k_pkg"],
                                p0_src["v_pkg"],
                                p0_src["codec"],
                                start=ps,
                                end=pe,
                                k_mse_bits=p0_src["k_mse_bits"],
                                v_mse_bits=p0_src["v_mse_bits"],
                                k_eq_v=p0_src["k_eq_v"],
                                k_codec_mode=k_codec_mode,
                                device=device,
                            )
                            s0 = (torch.bmm(qf, k0_t.transpose(1, 2)) * scale).view(H_kv, T_cur, n_rep, pe - ps)
                            m0 = s0.max(dim=-1).values
                            m_new = torch.maximum(m_run, m0)
                            m_new_safe = torch.where(m_new > -1e30, m_new, torch.zeros_like(m_new))
                            alpha = torch.where(m_run > -1e30, torch.exp(m_run - m_new_safe), torch.zeros_like(m_run))
                            p0 = torch.exp(s0 - m_new_safe.unsqueeze(-1))
                            pv0 = torch.bmm(p0.reshape(H_kv, T_cur * n_rep, pe - ps), v0_t).view(H_kv, T_cur, n_rep, D)
                            acc_run = acc_run * alpha.unsqueeze(-1) + pv0
                            l_run = l_run * alpha + p0.sum(dim=-1)
                            m_run = m_new
                        out_g = acc_run / l_run.clamp(min=1e-12).unsqueeze(-1)
                        attn_out = out_g.transpose(1, 2).reshape(1, H_q, T_cur, D).to(q.dtype)
                else:
                    out_g = acc_run / l_run.clamp(min=1e-12).unsqueeze(-1)
                    attn_out = out_g.transpose(1, 2).reshape(1, H_q, T_cur, D).to(q.dtype)

            attn_out = attn_out.transpose(1, 2).contiguous().view(1, T_cur, -1)
            h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
            h = TTQ._run_layer_ffn_and_moe(layer, h)
            if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
                res2 = h
                h = res2 + layer.post_per_layer_input_norm(
                    layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
                )
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                h = h * layer.layer_scalar

            # Read-only L-8 hidden state tap (exact 0.0 mutation to `h` / logits / KV state!)
            if tap_li is not None and li == tap_li:
                hidden_tap = h[:, q_end_idx, :].detach().clone()

        h_top = tm.norm(h)
        h_ends = h_top[:, q_end_idx, :]  # (1, N_q, H)
        logits_f32, sliced = self._compute_lm_head_logits(
            h_ends, answer_token_ids, softcap, ans_idx_tensor=ans_idx_tensor
        )
        return logits_f32, hidden_tap, sliced

    def _resolve_graph_pool_manager(self, spec: Any) -> Any | None:
        if self.graph_pool_manager is not None:
            return self.graph_pool_manager
        if spec.graph_pool is not None:
            pid = id(spec.graph_pool)
            mgr = self._spec_pool_managers.get(pid)
            if mgr is None:
                from kvhawk.block_speculation import SharedCudaGraphPoolManager

                mgr = SharedCudaGraphPoolManager(pool_handle=spec.graph_pool, enable_cuda_graph=True)
                self._spec_pool_managers[pid] = mgr
            return mgr
        return None

    def _run_judge_static_padded(
        self,
        *,
        pool_mgr: Any,
        shape_key: str,
        pool0_tokens: int,
        tm: nn.Module,
        tc: Any,
        kv_split: int,
        n_layers: int,
        sw: int,
        softcap: float | None,
        device: torch.device,
        inp: torch.Tensor,
        pos_ids: torch.Tensor,
        local_pos_t: torch.Tensor,
        p1_valid_global: torch.Tensor,
        p1_valid_slide: torch.Tensor,
        p1_klo_i32: torch.Tensor,
        p1_khi_i32: torch.Tensor,
        q_end_idx: torch.Tensor,
        tap_li: int | None,
        spec: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None, bool, bool]:
        """Copy variable-length judge batch into static padded buffers & capture/replay in the shared graph pool."""
        T_p1 = int(inp.shape[1])
        N_q = int(q_end_idx.shape[0])
        cap = int(pool_mgr.judge_shapes[shape_key])
        max_q = 1 if (shape_key == "1q" and N_q == 1) else max(N_q, min(cap, 16))
        p0_ptrs = self.cache.pool0_data_ptrs() if hasattr(self.cache, "pool0_data_ptrs") else None
        p0_ptr_key = (
            tuple(sorted((int(li), tuple(int(v) for v in ptrs.values()) if isinstance(ptrs, dict) else int(ptrs)) for li, ptrs in p0_ptrs.items()))
            if p0_ptrs
            else None
        )
        slot_key = (
            "judge_static",
            shape_key,
            cap,
            max_q,
            int(pool0_tokens),
            p0_ptr_key,
            spec.answer_token_ids,
            tap_li,
            spec.k_codec_mode,
        )
        slot = self._judge_graph_slots.get(slot_key)
        if slot is None:
            s_inp = torch.zeros((1, cap), dtype=torch.long, device=device)
            s_pos = torch.full((1, cap), int(pool0_tokens), dtype=torch.long, device=device)
            s_loc = torch.zeros((cap,), dtype=torch.long, device=device)
            s_loc_i32 = torch.zeros((cap,), dtype=torch.int32, device=device)
            s_klo_i32 = torch.arange(cap, dtype=torch.int32, device=device)
            s_khi_i32 = torch.arange(1, cap + 1, dtype=torch.int32, device=device)
            s_vg = torch.eye(cap, dtype=torch.bool, device=device)
            s_vs = torch.eye(cap, dtype=torch.bool, device=device)
            s_qend = torch.zeros((max_q,), dtype=torch.long, device=device)
            s_ans = (
                torch.tensor(spec.answer_token_ids, dtype=torch.long, device=device)
                if spec.answer_token_ids is not None
                else None
            )

            def _static_fn():
                return self._exec_judge_core(
                    tm=tm,
                    tc=tc,
                    kv_split=kv_split,
                    n_layers=n_layers,
                    sw=sw,
                    softcap=softcap,
                    device=device,
                    inp=s_inp,
                    pos_ids=s_pos,
                    local_pos_t=s_loc,
                    p1_valid_global=s_vg,
                    p1_valid_slide=s_vs,
                    q_end_idx=s_qend,
                    tap_li=tap_li,
                    answer_token_ids=spec.answer_token_ids,
                    ans_idx_tensor=s_ans,
                    k_codec_mode=spec.k_codec_mode,
                    local_pos_i32=s_loc_i32,
                    p1_klo_i32=s_klo_i32,
                    p1_khi_i32=s_khi_i32,
                )

            slot = {
                "cap": cap,
                "max_q": max_q,
                "s_inp": s_inp,
                "s_pos": s_pos,
                "s_loc": s_loc,
                "s_loc_i32": s_loc_i32,
                "s_klo_i32": s_klo_i32,
                "s_khi_i32": s_khi_i32,
                "s_vg": s_vg,
                "s_vs": s_vs,
                "s_qend": s_qend,
                "graph_key": f"runner_{shape_key}_{len(self._judge_graph_slots)}",
                "static_fn": _static_fn,
                "captured": False,
            }
            self._judge_graph_slots[slot_key] = slot

        # Always copy current batch into static buffers BEFORE capture/replay (zero stale outputs!)
        slot["s_inp"].zero_()
        slot["s_inp"][:, :T_p1].copy_(inp)
        slot["s_pos"].fill_(int(pool0_tokens))
        slot["s_pos"][:, :T_p1].copy_(pos_ids)
        slot["s_loc"].zero_()
        slot["s_loc"][:T_p1].copy_(local_pos_t)
        slot["s_loc_i32"].zero_()
        slot["s_loc_i32"][:T_p1].copy_(local_pos_t.to(torch.int32))
        slot["s_klo_i32"][:T_p1].copy_(p1_klo_i32)
        slot["s_khi_i32"][:T_p1].copy_(p1_khi_i32)
        if T_p1 < cap:
            pad_i32 = torch.arange(T_p1, cap, dtype=torch.int32, device=device)
            slot["s_klo_i32"][T_p1:].copy_(pad_i32)
            slot["s_khi_i32"][T_p1:].copy_(pad_i32 + 1)

        slot["s_vg"].zero_()
        slot["s_vg"][:T_p1, :T_p1].copy_(p1_valid_global)
        if T_p1 < cap:
            pad_diag = torch.arange(T_p1, cap, device=device)
            slot["s_vg"][pad_diag, pad_diag] = True

        slot["s_vs"].zero_()
        slot["s_vs"][:T_p1, :T_p1].copy_(p1_valid_slide)
        if T_p1 < cap:
            pad_diag = torch.arange(T_p1, cap, device=device)
            slot["s_vs"][pad_diag, pad_diag] = True

        slot["s_qend"].fill_(int(q_end_idx[-1].item()))
        slot["s_qend"][:N_q].copy_(q_end_idx)

        gkey = slot["graph_key"]
        if not slot["captured"]:
            entry = pool_mgr.capture(gkey, slot["static_fn"])
            slot["captured"] = True
            slot["mode"] = entry.mode

        logits_full, tap_full, sliced = pool_mgr.replay(gkey)
        logits_out = logits_full[:, :N_q, :].clone()
        tap_out = tap_full[:, :N_q, :].clone() if tap_full is not None else None
        used_graph = slot.get("mode") == "cuda_graph"
        return logits_out, tap_out, bool(sliced), bool(used_graph)

    @torch.no_grad()
    def forward_judge_batch(
        self,
        pool1_token_ids: Sequence[int],
        query_end_positions: Sequence[int],
        spec: Any,
        *,
        _force_static_padded: bool = False,
    ) -> dict[str, Any]:
        """Execute ONE read-only Pool 1 judge pass over pinned Pool 0 (`TwoPointerModelKVCache` or `PreallocTurboQuantKVCache`)."""
        from kvhawk import gemma4_1m_yarn_delta_pt as YD
        from kvhawk.system1_contracts import EngineForwardSpec

        if not isinstance(spec, EngineForwardSpec):
            raise TypeError(f"Expected EngineForwardSpec, got {type(spec).__name__}")

        tok_list = [int(t) for t in pool1_token_ids]
        end_list = [int(p) for p in query_end_positions]
        T_p1 = len(tok_list)
        if T_p1 == 0:
            raise ValueError("pool1_token_ids must be non-empty")
        if not end_list or any(p < 0 or p >= T_p1 for p in end_list):
            raise ValueError(f"query_end_positions {end_list} out of bounds for T_pool1={T_p1}")

        if spec.block_diag_lengths is not None and sum(spec.block_diag_lengths) != T_p1:
            raise ValueError(
                f"sum(block_diag_lengths)={sum(spec.block_diag_lengths)} != len(pool1_token_ids)={T_p1}"
            )

        t0 = time.perf_counter()
        tm = _get_text_model(self.model)
        tc = tm.config
        kv_split = int(YD.get_kv_split_index(self.model))
        n_layers = int(tc.num_hidden_layers)
        sw = int(tc.sliding_window)
        softcap = getattr(tc, "final_logit_softcapping", None)

        device = getattr(self.cache, "device", None)
        if device is None:
            device = next(tm.parameters()).device

        # Determine read-only Pool 0 token count & snapshot Pool 0 pointers for audit
        handles = getattr(self.cache, "handles", {})
        if handles:
            pool0_tokens = int(next(iter(handles.values())).pool0.seq_len)
        else:
            pool0_tokens = int(getattr(self.cache, "seq_len", 0))
        p0_ptrs_before = self.cache.pool0_data_ptrs() if hasattr(self.cache, "pool0_data_ptrs") else None

        # Build virtual RoPE position_ids & Pool 1 block-diagonal ownership IDs
        if spec.block_diag_lengths is not None:
            pos_list: list[int] = []
            bid_list: list[int] = []
            local_pos_list: list[int] = []
            klo_list: list[int] = []
            khi_list: list[int] = []
            cur_blk_start = 0
            for q_idx, q_len in enumerate(spec.block_diag_lengths):
                for loc in range(q_len):
                    tok_pos = cur_blk_start + loc
                    pos_list.append(pool0_tokens + loc)
                    bid_list.append(q_idx)
                    local_pos_list.append(loc)
                    klo_list.append(max(cur_blk_start, tok_pos - sw + 1))
                    khi_list.append(tok_pos + 1)
                cur_blk_start += q_len
            pos_ids = torch.tensor([pos_list], dtype=torch.long, device=device)
            block_ids_t = torch.tensor(bid_list, dtype=torch.long, device=device)
            local_pos_t = torch.tensor(local_pos_list, dtype=torch.long, device=device)
            p1_klo_i32 = torch.tensor(klo_list, dtype=torch.int32, device=device)
            p1_khi_i32 = torch.tensor(khi_list, dtype=torch.int32, device=device)
        else:
            pos_ids = torch.arange(pool0_tokens, pool0_tokens + T_p1, dtype=torch.long, device=device).unsqueeze(0)
            block_ids_t = None
            local_pos_t = torch.arange(0, T_p1, dtype=torch.long, device=device)
            p1_khi_i32 = torch.arange(1, T_p1 + 1, dtype=torch.int32, device=device)
            p1_klo_i32 = (p1_khi_i32 - sw).clamp(min=0)

        q_idx_p1 = torch.arange(T_p1, device=device)[:, None]
        k_idx_p1 = torch.arange(T_p1, device=device)[None, :]
        p1_causal = k_idx_p1 <= q_idx_p1
        if block_ids_t is not None:
            p1_same_block = block_ids_t[:, None] == block_ids_t[None, :]
            p1_valid_global = p1_causal & p1_same_block
            p1_valid_slide = p1_valid_global & ((q_idx_p1 - k_idx_p1) < sw)
        else:
            p1_valid_global = p1_causal
            p1_valid_slide = p1_causal & ((q_idx_p1 - k_idx_p1) < sw)

        # Optional tap layer index (e.g. -8 -> L22 on 30-layer 26B)
        tap_li: int | None = None
        if spec.extract_layer_offset is not None:
            tap_li = max(0, min(n_layers - 1, n_layers + int(spec.extract_layer_offset)))

        q_end_idx = torch.tensor(end_list, dtype=torch.long, device=device)
        inp = torch.tensor([tok_list], dtype=torch.long, device=device)

        pool_mgr = self._resolve_graph_pool_manager(spec)
        use_static_path = (
            spec.use_cuda_graph
            and pool_mgr is not None
            and (pool_mgr.is_cuda_graph_active or _force_static_padded)
        )
        shape_key = pool_mgr.select_judge_shape(T_p1) if (use_static_path and pool_mgr is not None) else None

        if use_static_path and pool_mgr is not None and shape_key is not None:
            logits_f32, hidden_tap, sliced, used_cuda_graph = self._run_judge_static_padded(
                pool_mgr=pool_mgr,
                shape_key=shape_key,
                pool0_tokens=pool0_tokens,
                tm=tm,
                tc=tc,
                kv_split=kv_split,
                n_layers=n_layers,
                sw=sw,
                softcap=softcap,
                device=device,
                inp=inp,
                pos_ids=pos_ids,
                local_pos_t=local_pos_t,
                p1_valid_global=p1_valid_global,
                p1_valid_slide=p1_valid_slide,
                p1_klo_i32=p1_klo_i32,
                p1_khi_i32=p1_khi_i32,
                q_end_idx=q_end_idx,
                tap_li=tap_li,
                spec=spec,
            )
        else:
            used_cuda_graph = False
            logits_f32, hidden_tap, sliced = self._exec_judge_core(
                tm=tm,
                tc=tc,
                kv_split=kv_split,
                n_layers=n_layers,
                sw=sw,
                softcap=softcap,
                device=device,
                inp=inp,
                pos_ids=pos_ids,
                local_pos_t=local_pos_t,
                p1_valid_global=p1_valid_global,
                p1_valid_slide=p1_valid_slide,
                q_end_idx=q_end_idx,
                tap_li=tap_li,
                answer_token_ids=spec.answer_token_ids,
                ans_idx_tensor=None,
                k_codec_mode=spec.k_codec_mode,
                local_pos_i32=local_pos_t.to(torch.int32),
                p1_klo_i32=p1_klo_i32,
                p1_khi_i32=p1_khi_i32,
            )

        if p0_ptrs_before is not None:
            assert self.cache.pool0_data_ptrs() == p0_ptrs_before, (
                "INVARIANT VIOLATION: Pool 0 data_ptr() mutated during forward_judge_batch!"
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "logits": logits_f32[0],
            "hidden_l8": hidden_tap[0] if hidden_tap is not None else None,
            "pool0_tokens": int(pool0_tokens),
            "pool1_tokens": int(T_p1),
            "lm_head_sliced": bool(sliced),
            "latency_ms": round(latency_ms, 4),
            "tap_layer_idx": tap_li,
            "used_cuda_graph": bool(used_cuda_graph),
            "k_codec_mode": spec.k_codec_mode,
        }


class Gemma4CudaGraphDecodeRunner:
    """Single-pool CUDA-Graphed `1x1` (`C=1`) and Adaptive-`K` (`C in {1, 5, 9, 17, 33}`) decoder for Gemma-4 26B-A4B.

    Shares ONE `SharedCudaGraphPoolManager` (`torch.cuda.graph_pool_handle()`) with `Gemma4System1Runner`,
    eliminating ~500 per-token Python/CUDA kernel launch overheads while supporting true O(1) rollback
    and Gate A3 near-tie `C=1` re-verification (`0`-drift parity vs `decode_1x1`).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        max_seq_len: int = 1024,
        graph_pool_manager: Any | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from kvhawk import gemma4_1m_yarn_delta_pt as YD

        self.model = model
        self.tm = _get_text_model(model)
        self.tc = self.tm.config
        self.n_layers = int(self.tc.num_hidden_layers)
        self.kv_split = int(YD.get_kv_split_index(model))
        self.sw = int(self.tc.sliding_window)
        self.softcap = getattr(self.tc, "final_logit_softcapping", None)
        self.max_seq_len = int(max_seq_len)
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}")
        self.dtype = dtype
        self.device = next(self.tm.parameters()).device
        self.graph_pool_manager = graph_pool_manager

        # Note: Even on Gemma-4 global layers where `attention_k_eq_v=True` (`v_proj is None`),
        # K = RoPE(k_norm(k_proj(h))) while V = v_norm(k_proj(h)) (NO k_norm.weight, NO RoPE).
        # Therefore dense KV caches MUST store K and V separately for exact HF attention parity.
        self.k_cache: list[torch.Tensor | None] = []
        self.v_cache: list[torch.Tensor | None] = []
        self.layer_kv_src: list[int] = []
        last_non_shared: dict[str, int] = {}
        for li in range(self.n_layers):
            layer = self.tm.layers[li]
            attn = layer.self_attn
            ltype = self.tc.layer_types[li]
            if li < self.kv_split:
                hd = int(attn.head_dim)
                h_kv = int(getattr(attn, "num_key_value_heads", 0) or (int(attn.k_proj.out_features) // hd))
                self.k_cache.append(torch.zeros((1, h_kv, self.max_seq_len, hd), dtype=dtype, device=self.device))
                self.v_cache.append(torch.zeros((1, h_kv, self.max_seq_len, hd), dtype=dtype, device=self.device))
                self.layer_kv_src.append(li)
                last_non_shared[ltype] = li
            else:
                self.k_cache.append(None)
                self.v_cache.append(None)
                self.layer_kv_src.append(last_non_shared[ltype])

        self.pos_arange = torch.arange(self.max_seq_len, dtype=torch.long, device=self.device)
        self._graph_slots: dict[int, dict[str, Any]] = {}
        self.cur_len: int = 0

    def reset(self) -> None:
        self.cur_len = 0

    def _forward_static_core(
        self,
        s_tok: torch.Tensor,  # (1, C)
        s_pos: torch.Tensor,  # (1, C)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
        from kvhawk import triton_turboquant_attn as TTQ

        C = int(s_tok.shape[1])
        tm = self.tm
        tc = self.tc
        h = tm.embed_tokens(s_tok)
        pli_all = None
        if getattr(tm, "hidden_size_per_layer_input", 0):
            pli_raw = tm.get_per_layer_inputs(s_tok, h)
            pli_all = tm.project_per_layer_inputs(h, pli_raw)
        pos_embs = {lt: tm.rotary_emb(h, s_pos, lt) for lt in tm.unique_layer_types}

        idx_1d = s_pos[0]  # (C,)
        is_interp = os.environ.get("TRITON_INTERPRET", "0") == "1"
        use_fused_gqa_attn = bool(C <= 64 and _HAS_TRITON and (s_tok.is_cuda or is_interp))
        if not use_fused_gqa_attn:
            q_pos = idx_1d[:, None]  # (C, 1)
            k_pos = self.pos_arange[None, :]  # (1, max_seq_len)
            glob_mask = (k_pos <= q_pos)[None, None, :, :]  # (1, 1, C, max_seq_len)
            slide_mask = ((k_pos <= q_pos) & ((q_pos - k_pos) < self.sw))[None, None, :, :]
        else:
            glob_mask = None
            slide_mask = None

        for li in range(self.n_layers):
            layer = tm.layers[li]
            attn = layer.self_attn
            ltype = tc.layer_types[li]
            cos, sin = pos_embs[ltype]
            residual = h
            h_norm = layer.input_layernorm(h)

            need_kv = li < self.kv_split
            q_raw, k_raw, v_raw = _project_qkv_for_attn(attn, h_norm, need_kv=need_kv)
            q = apply_rotary_pos_emb(attn.q_norm(q_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)

            src_li = self.layer_kv_src[li]
            k_buf = self.k_cache[src_li]
            v_buf = self.v_cache[src_li]
            assert k_buf is not None and v_buf is not None
            if need_kv:
                assert k_raw is not None and v_raw is not None
                k = apply_rotary_pos_emb(attn.k_norm(k_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)
                v = attn.v_norm(v_raw).transpose(1, 2)
                k_buf.index_copy_(2, idx_1d, k.to(self.dtype))
                v_buf.index_copy_(2, idx_1d, v.to(self.dtype))
            k_all = k_buf
            v_all = v_buf

            H_q = int(q.shape[1])
            H_kv = int(k_all.shape[1])
            D_hd = int(q.shape[-1])
            if use_fused_gqa_attn and D_hd in (32, 64, 128, 256, 512):
                q_c = q[0].to(self.dtype).contiguous()  # (H_q, C, D)
                k_c = k_all[0]
                v_c = v_all[0]
                out_c = torch.empty((C, H_q, D_hd), dtype=q.dtype, device=q.device)
                sw_val = self.sw if ltype == "sliding_attention" else 0
                bn = 16 if (D_hd >= 512 or is_interp) else 32
                _fused_gqa_decode_c1_kernel[(H_q, C)](
                    q_c, k_c, v_c, idx_1d, out_c,
                    float(attn.scaling),
                    q_c.stride(0), q_c.stride(1), q_c.stride(2),
                    k_c.stride(0), k_c.stride(1), k_c.stride(2),
                    v_c.stride(0), v_c.stride(1), v_c.stride(2),
                    out_c.stride(0), out_c.stride(1), out_c.stride(2),
                    N_REP=H_q // H_kv,
                    HEAD_DIM=D_hd,
                    SW=sw_val,
                    BLOCK_N=bn,
                    num_warps=4,
                    num_stages=(1 if is_interp else 2),
                )
                attn_out = out_c.view(1, C, -1)
            else:
                if glob_mask is None or slide_mask is None:
                    q_pos = idx_1d[:, None]
                    k_pos = self.pos_arange[None, :]
                    glob_mask = (k_pos <= q_pos)[None, None, :, :]
                    slide_mask = ((k_pos <= q_pos) & ((q_pos - k_pos) < self.sw))[None, None, :, :]
                amask = slide_mask if ltype == "sliding_attention" else glob_mask
                if q.is_cuda:
                    attn_out = F.scaled_dot_product_attention(
                        q.to(self.dtype),
                        k_all,
                        v_all,
                        attn_mask=amask,
                        scale=float(attn.scaling),
                        enable_gqa=(H_q != H_kv),
                    ).to(q.dtype)
                else:
                    n_rep = H_q // H_kv
                    k_rep = k_all.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_all
                    v_rep = v_all.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_all
                    attn_out = F.scaled_dot_product_attention(
                        q.to(self.dtype), k_rep, v_rep, attn_mask=amask, scale=float(attn.scaling)
                    ).to(q.dtype)
                attn_out = attn_out.transpose(1, 2).contiguous().view(1, C, -1)
            h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
            h = TTQ._run_layer_ffn_and_moe(layer, h)
            if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
                res2 = h
                h = res2 + layer.post_per_layer_input_norm(
                    layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
                )
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                h = h * layer.layer_scalar

        h_top = tm.norm(h)
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else getattr(base, "lm_head", None)
        if head is not None:
            logits = head(h_top)
        else:
            logits = F.linear(h_top, tm.embed_tokens.weight)
        logits_f32 = logits.float()
        if self.softcap is not None:
            sc = float(self.softcap)
            logits_f32 = torch.tanh(logits_f32 / sc) * sc
        if int(logits_f32.shape[-1]) >= 2:
            top2_vals, top2_idx = torch.topk(logits_f32, k=2, dim=-1)
            return top2_idx[..., 0], (top2_vals[..., 0] - top2_vals[..., 1])  # (1, C) int64, (1, C) float32
        return logits_f32.argmax(dim=-1), torch.full((1, C), float("inf"), dtype=torch.float32, device=logits_f32.device)

    def _ensure_graph_slot(self, c_shape: int) -> dict[str, Any]:
        slot = self._graph_slots.get(c_shape)
        if slot is not None:
            return slot
        if c_shape <= 0 or c_shape > self.max_seq_len:
            raise ValueError(f"c_shape={c_shape} out of bounds for max_seq_len={self.max_seq_len}")
        s_tok = torch.zeros((1, c_shape), dtype=torch.long, device=self.device)
        s_pos = torch.arange(c_shape, dtype=torch.long, device=self.device).unsqueeze(0)
        gkey = f"decode_c{c_shape}"

        def _static_fn():
            return self._forward_static_core(s_tok, s_pos)

        mode = "eager_fallback"
        if self.graph_pool_manager is not None and self.graph_pool_manager.is_cuda_graph_active:
            entry = self.graph_pool_manager.capture(gkey, _static_fn, warmup_iters=2)
            mode = entry.mode
        elif self.graph_pool_manager is not None:
            entry = self.graph_pool_manager.capture(gkey, _static_fn, warmup_iters=1)
            mode = entry.mode

        slot = {
            "c_shape": c_shape,
            "s_tok": s_tok,
            "s_pos": s_pos,
            "gkey": gkey,
            "static_fn": _static_fn,
            "mode": mode,
        }
        self._graph_slots[c_shape] = slot
        return slot

    @torch.no_grad()
    def _step_c(self, tok_ids: Sequence[int], start_pos: int) -> tuple[list[int], list[float], bool]:
        c_shape = len(tok_ids)
        if start_pos < 0 or start_pos + c_shape > self.max_seq_len:
            raise ValueError(
                f"KV capacity exceeded: start_pos={start_pos} + c_shape={c_shape} > max_seq_len={self.max_seq_len}"
            )
        slot = self._ensure_graph_slot(c_shape)
        if c_shape == 1:
            slot["s_tok"].fill_(int(tok_ids[0]))
            slot["s_pos"].copy_(self.pos_arange[start_pos : start_pos + 1].unsqueeze(0))
        else:
            tok_t = torch.tensor([list(tok_ids)], dtype=torch.long, device=self.device)
            slot["s_tok"].copy_(tok_t)
            slot["s_pos"].copy_(self.pos_arange[start_pos : start_pos + c_shape].unsqueeze(0))
        if self.graph_pool_manager is not None:
            out_ids, out_margins = self.graph_pool_manager.replay(slot["gkey"])
        else:
            out_ids, out_margins = slot["static_fn"]()
        return (
            [int(x) for x in out_ids[0].tolist()],
            [float(x) for x in out_margins[0].tolist()],
            (slot["mode"] == "cuda_graph"),
        )

    @torch.no_grad()
    def _step_c1_fast(self, tok_id: int, start_pos: int, slot: dict[str, Any]) -> int:
        if start_pos < 0 or start_pos + 1 > self.max_seq_len:
            raise ValueError(
                f"KV capacity exceeded: start_pos={start_pos} + c_shape=1 > max_seq_len={self.max_seq_len}"
            )
        slot["s_tok"].fill_(int(tok_id))
        slot["s_pos"].copy_(self.pos_arange[start_pos : start_pos + 1].unsqueeze(0))
        if self.graph_pool_manager is not None:
            out_ids, _out_margins = self.graph_pool_manager.replay(slot["gkey"])
        else:
            out_ids, _out_margins = slot["static_fn"]()
        return int(out_ids[0, 0].item())

    @torch.no_grad()
    def prefill(self, prompt_ids: Sequence[int]) -> None:
        self.reset()
        p_list = [int(t) for t in prompt_ids]
        if not p_list:
            return
        if len(p_list) >= self.max_seq_len:
            raise ValueError(f"prompt_len={len(p_list)} >= max_seq_len={self.max_seq_len}")
        tok_t = torch.tensor([p_list], dtype=torch.long, device=self.device)
        pos_t = self.pos_arange[: len(p_list)].unsqueeze(0)
        _ = self._forward_static_core(tok_t, pos_t)
        self.cur_len = len(p_list)

    @torch.no_grad()
    def decode_1x1(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 64,
        eos_ids: set[int] | None = None,
    ) -> dict[str, Any]:
        p_list = [int(t) for t in prompt_ids]
        if not p_list:
            raise ValueError("prompt_ids must be non-empty")
        if len(p_list) > self.max_seq_len:
            raise ValueError(f"len(prompt_ids)={len(p_list)} exceeds max_seq_len={self.max_seq_len}")
        eos_set = set(eos_ids) if eos_ids is not None else set()
        # Ensure C=1 graph is captured BEFORE timing
        slot1 = self._ensure_graph_slot(1)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.prefill(p_list[:-1])
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        generated: list[int] = []
        pending_tok = p_list[-1]
        used_graph = bool(slot1["mode"] == "cuda_graph")
        max_steps = min(int(max_new_tokens), self.max_seq_len - self.cur_len)
        for _ in range(max_steps):
            nxt = self._step_c1_fast(pending_tok, self.cur_len, slot1)
            self.cur_len += 1
            generated.append(nxt)
            if nxt in eos_set or len(generated) >= max_steps:
                break
            pending_tok = nxt
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dec_s = time.perf_counter() - t0
        return {
            "generated_ids": generated,
            "decode_s": round(dec_s, 4),
            "tok_per_s": round(len(generated) / max(dec_s, 1e-9), 2),
            "used_cuda_graph": bool(used_graph and len(generated) > 0),
        }

    @torch.no_grad()
    def speculative_decode(
        self,
        prompt_ids: Sequence[int],
        drafter: Any,
        *,
        max_new_tokens: int = 64,
        adaptive_policy: Any | None = None,
        eos_ids: set[int] | None = None,
        allowed_c_shapes: Sequence[int] = (1, 5, 9, 17, 33),
        near_tie_margin: float = 0.05,
    ) -> dict[str, Any]:
        p_list = [int(t) for t in prompt_ids]
        if not p_list:
            raise ValueError("prompt_ids must be non-empty")
        if len(p_list) > self.max_seq_len:
            raise ValueError(f"len(prompt_ids)={len(p_list)} exceeds max_seq_len={self.max_seq_len}")
        eos_set = set(eos_ids) if eos_ids is not None else set()
        c_shapes = tuple(sorted({int(c) for c in allowed_c_shapes if 1 <= int(c) <= self.max_seq_len}))
        if 1 not in c_shapes:
            c_shapes = (1,) + c_shapes
        for cs in c_shapes:
            self._ensure_graph_slot(cs)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        self.prefill(p_list[:-1])
        drafter.reset_tail(p_list)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        gen: list[int] = []
        pending_tok = p_list[-1]
        verify_passes = 0
        drafted_tot = 0
        accepted_tot = 0
        rechecked_near_ties = 0
        used_graph = False
        max_k_global = max(c_shapes) - 1
        max_target = min(int(max_new_tokens), self.max_seq_len - self.cur_len)

        while len(gen) < max_target:
            rem = max_target - len(gen)
            rem_kv = self.max_seq_len - self.cur_len
            step_max_k = min(max_k_global, max(0, rem - 1), max(0, rem_kv - 1))
            draft: list[int] = []
            if step_max_k > 0:
                d_res = drafter.draft_with_meta(max_k=step_max_k)
                draft = list(d_res.tokens)
                if adaptive_policy is not None and draft:
                    k_dyn = adaptive_policy.select_k(
                        d_res.matched_n, source=d_res.source, max_allowed_k=step_max_k
                    )
                    draft = draft[:k_dyn]
            # Snap draft length down to largest captured shape C = k + 1 <= len(draft) + 1
            chosen_c = 1
            for cs in c_shapes:
                if cs - 1 <= len(draft) and cs - 1 <= step_max_k:
                    chosen_c = cs
            draft = draft[: chosen_c - 1]
            chunk = [pending_tok] + draft
            snap_len = self.cur_len
            preds, margins, ug = self._step_c(chunk, snap_len)
            used_graph = used_graph or ug
            verify_passes += 1

            n_acc = 0
            hit_eos = False
            bonus_tok: int | None = None
            for j, d_tok in enumerate(draft):
                pred_j = preds[j]
                if len(chunk) > 1 and near_tie_margin > 0.0 and margins[j] < near_tie_margin:
                    # Gate A3 near-tie guard: re-verify exact C=1 graph at `snap_len + j` (zero-drift!)
                    p1, _m1, ug1 = self._step_c([chunk[j]], snap_len + j)
                    used_graph = used_graph or ug1
                    pred_j = p1[0]
                    rechecked_near_ties += 1
                if pred_j == d_tok:
                    n_acc += 1
                    gen.append(d_tok)
                    if d_tok in eos_set or len(gen) >= max_target:
                        hit_eos = True
                        break
                else:
                    bonus_tok = pred_j
                    break
            else:
                if not hit_eos and len(gen) < max_target:
                    j_last = len(draft)
                    pred_last = preds[j_last]
                    if len(chunk) > 1 and near_tie_margin > 0.0 and margins[j_last] < near_tie_margin:
                        p1, _m1, ug1 = self._step_c([chunk[j_last]], snap_len + j_last)
                        used_graph = used_graph or ug1
                        pred_last = p1[0]
                        rechecked_near_ties += 1
                    bonus_tok = pred_last

            if bonus_tok is not None and not hit_eos and len(gen) < max_target:
                gen.append(bonus_tok)
                if bonus_tok in eos_set:
                    hit_eos = True

            drafted_tot += len(draft)
            accepted_tot += n_acc
            if adaptive_policy is not None and draft:
                adaptive_policy.observe(len(draft), n_acc)

            # O(1) rollback: advance cur_len strictly by accepted prefix + anchor (`n_acc + 1`)
            self.cur_len = snap_len + n_acc + 1
            emitted_step = draft[:n_acc] + ([bonus_tok] if bonus_tok is not None else [])
            if emitted_step:
                drafter.extend_tail(emitted_step)
            if hit_eos or len(gen) >= max_target:
                break
            pending_tok = gen[-1]

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dec_s = time.perf_counter() - t0
        return {
            "generated_ids": gen,
            "decode_s": round(dec_s, 4),
            "tok_per_s": round(len(gen) / max(dec_s, 1e-9), 2),
            "verify_passes": verify_passes,
            "drafted_tokens": drafted_tot,
            "accepted_tokens": accepted_tot,
            "acceptance_rate": round(accepted_tot / max(1, drafted_tot), 4),
            "rechecked_near_ties": rechecked_near_ties,
            "used_cuda_graph": bool(used_graph),
        }


class Gemma4Paged3BitCudaGraphDecodeRunner:
    """CUDA-Graphed `C=1` decode runner over a pre-allocated 3-bit paged `PreallocTurboQuantKVCache`.

    Combines v0.6.1's static-pointer CUDA-Graph decode loop (`_project_qkv_for_attn`, fused RMSNorm,
    fused sliding GQA kernel `_fused_gqa_decode_c1_kernel`) with two-pool global attention:
      - Pool 0 (3-bit Lloyd-Max paged prefix): `turboquant_decode_ptr_lse_pure3b_triton` reading
        `k_len` from a device int32 pointer (zero host sync, static buffer pointers).
      - Pool 1 (BF16 live pool: header sink + optional HYPIC seams + live tail + question + decode):
        `_fused_gqa_decode_c1_lse_kernel` reading `live_len` from a device int32 pointer, merged with
        Pool 0 via exact online-softmax LSE (`merge_two_pool_lse`).
    """

    def __init__(
        self,
        model: nn.Module,
        cache: Any,
        *,
        max_decode_steps: int = 128,
        num_splits: int = 64,
        use_bf16_dot: bool = False,
        graph_pool_manager: Any | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from kvhawk import gemma4_1m_yarn_delta_pt as YD

        if not getattr(cache, "keep_bf16_live", False):
            raise ValueError("Gemma4Paged3BitCudaGraphDecodeRunner requires cache.keep_bf16_live=True")
        if getattr(cache, "k_codec_mode", None) != "pure3b_lloyd_max":
            raise ValueError(
                f"Gemma4Paged3BitCudaGraphDecodeRunner requires k_codec_mode='pure3b_lloyd_max', "
                f"got {getattr(cache, 'k_codec_mode', None)!r}"
            )

        self.model = model
        self.cache = cache
        self.tm = _get_text_model(model)
        self.tc = self.tm.config
        self.n_layers = int(self.tc.num_hidden_layers)
        self.kv_split = int(YD.get_kv_split_index(model))
        self.sw = int(self.tc.sliding_window)
        self.softcap = getattr(self.tc, "final_logit_softcapping", None)
        self.dtype = dtype
        self.device = next(self.tm.parameters()).device
        self.num_splits = max(1, int(num_splits))
        self.use_bf16_dot = bool(use_bf16_dot)
        self.max_decode_steps = max(1, int(max_decode_steps))
        self.graph_pool_manager = graph_pool_manager

        # Static sliding-window KV buffers (copied once from cache.slide_k/v before decode)
        self.slide_cap = self.sw + self.max_decode_steps + 16
        self.slide_k_buf: dict[int, torch.Tensor] = {}
        self.slide_v_buf: dict[int, torch.Tensor] = {}
        self.global_lis: list[int] = []
        self.layer_kv_src: list[int] = []
        last_non_shared: dict[str, int] = {}

        max_pos_cap = 65536
        for li in range(self.n_layers):
            layer = self.tm.layers[li]
            attn = layer.self_attn
            ltype = self.tc.layer_types[li]
            if li < self.kv_split:
                hd = int(attn.head_dim)
                h_kv = int(getattr(attn, "num_key_value_heads", 0) or (int(attn.k_proj.out_features) // hd))
                if ltype == "sliding_attention":
                    self.slide_k_buf[li] = torch.zeros(
                        (1, h_kv, self.slide_cap, hd), dtype=dtype, device=self.device
                    )
                    self.slide_v_buf[li] = torch.zeros(
                        (1, h_kv, self.slide_cap, hd), dtype=dtype, device=self.device
                    )
                else:
                    if li not in cache.buf_k or li not in cache.bf16_live_k:
                        raise ValueError(
                            f"Global layer {li} must have pre-allocated buf_k and bf16_live_k before capture"
                        )
                    self.global_lis.append(li)
                    max_pos_cap = max(
                        max_pos_cap,
                        int(cache.cap[li]) + int(cache.bf16_live_cap[li]) + self.max_decode_steps + 1024,
                    )
                self.layer_kv_src.append(li)
                last_non_shared[ltype] = li
            else:
                self.layer_kv_src.append(last_non_shared[ltype])

        self.max_pos_cap = int(max_pos_cap)
        self.pos_arange = torch.arange(self.max_pos_cap, dtype=torch.long, device=self.device)
        self.pos_arange_i32 = torch.arange(self.max_pos_cap, dtype=torch.int32, device=self.device)

        # Static scalar inputs mutated in-place before each graph replay
        self.s_tok = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.s_pos = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.s_slide_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.s_live_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.s_live_len = torch.ones((1,), dtype=torch.int32, device=self.device)
        self.s_paged_len: dict[int, torch.Tensor] = {
            li: torch.zeros((1,), dtype=torch.int32, device=self.device) for li in self.global_lis
        }

        self._captured: bool = False
        self._graph_mode: str = "eager_fallback"
        self._gkey: str = "paged3b_decode_c1"
        self._captured_k_ptrs: dict[int, int] = {}
        self._captured_live_k_ptrs: dict[int, int] = {}
        self._seq_len: int = 0
        self._slide_len: int = 0
        self._live_len: int = 0

    def _snapshot_ptrs(self) -> tuple[dict[int, int], dict[int, int]]:
        k_ptrs = {li: int(self.cache.buf_k[li]["idx_p"].data_ptr()) for li in self.global_lis}
        lk_ptrs = {li: int(self.cache.bf16_live_k[li].data_ptr()) for li in self.global_lis}
        return k_ptrs, lk_ptrs

    def _forward_static_c1(self) -> tuple[torch.Tensor, torch.Tensor]:
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb
        from kvhawk import triton_turboquant_attn as TTQ

        tm = self.tm
        tc = self.tc
        h = tm.embed_tokens(self.s_tok)
        pli_all = None
        if getattr(tm, "hidden_size_per_layer_input", 0):
            pli_raw = tm.get_per_layer_inputs(self.s_tok, h)
            pli_all = tm.project_per_layer_inputs(h, pli_raw)
        pos_embs = {lt: tm.rotary_emb(h, self.s_pos, lt) for lt in tm.unique_layer_types}

        is_interp = os.environ.get("TRITON_INTERPRET", "0") == "1"
        use_triton = bool(_HAS_TRITON and (self.s_tok.is_cuda or is_interp))

        for li in range(self.n_layers):
            layer = tm.layers[li]
            attn = layer.self_attn
            ltype = tc.layer_types[li]
            cos, sin = pos_embs[ltype]
            residual = h
            h_norm = layer.input_layernorm(h)

            need_kv = li < self.kv_split
            q_raw, k_raw, v_raw = _project_qkv_for_attn(attn, h_norm, need_kv=need_kv)
            q = apply_rotary_pos_emb(attn.q_norm(q_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)

            src_li = self.layer_kv_src[li]
            H_q = int(q.shape[1])
            D_hd = int(q.shape[-1])

            if ltype == "sliding_attention":
                k_buf = self.slide_k_buf[src_li]
                v_buf = self.slide_v_buf[src_li]
                if need_kv:
                    assert k_raw is not None and v_raw is not None
                    k = apply_rotary_pos_emb(attn.k_norm(k_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)
                    v = attn.v_norm(v_raw).transpose(1, 2)
                    k_buf.index_copy_(2, self.s_slide_pos, k.to(self.dtype))
                    v_buf.index_copy_(2, self.s_slide_pos, v.to(self.dtype))
                H_kv = int(k_buf.shape[1])
                if use_triton and D_hd in (32, 64, 128, 256, 512):
                    q_c = q[0].to(self.dtype).contiguous()  # (H_q, 1, D)
                    k_c = k_buf[0]
                    v_c = v_buf[0]
                    out_c = torch.empty((1, H_q, D_hd), dtype=q.dtype, device=q.device)
                    bn = 16 if (D_hd >= 512 or is_interp) else 32
                    _fused_gqa_decode_c1_kernel[(H_q, 1)](
                        q_c, k_c, v_c, self.s_slide_pos, out_c,
                        float(attn.scaling),
                        q_c.stride(0), q_c.stride(1), q_c.stride(2),
                        k_c.stride(0), k_c.stride(1), k_c.stride(2),
                        v_c.stride(0), v_c.stride(1), v_c.stride(2),
                        out_c.stride(0), out_c.stride(1), out_c.stride(2),
                        N_REP=H_q // H_kv,
                        HEAD_DIM=D_hd,
                        SW=self.sw,
                        BLOCK_N=bn,
                        num_warps=4,
                        num_stages=(1 if is_interp else 2),
                    )
                    attn_out = out_c.view(1, 1, -1)
                else:
                    s_end = int(self.s_slide_pos[0].item()) + 1
                    s_start = max(0, s_end - self.sw)
                    o_sl, _ = TTQ._bf16_live_attention_lse(
                        q, k_buf[:, :, s_start:s_end, :], v_buf[:, :, s_start:s_end, :],
                        scale=float(attn.scaling), causal_from_end=False,
                    )
                    attn_out = o_sl.to(q.dtype).transpose(1, 2).contiguous().view(1, 1, -1)
            else:
                bk = self.cache.buf_k[src_li]
                bv = self.cache.buf_v[src_li]
                lk = self.cache.bf16_live_k[src_li]
                lv = self.cache.bf16_live_v[src_li]
                codec = self.cache.codecs[src_li]
                if need_kv:
                    assert k_raw is not None and v_raw is not None
                    k = apply_rotary_pos_emb(attn.k_norm(k_raw), cos, sin, unsqueeze_dim=2).transpose(1, 2)
                    v = attn.v_norm(v_raw).transpose(1, 2)
                    lk.index_copy_(2, self.s_live_pos, k.to(lk.dtype))
                    lv.index_copy_(2, self.s_live_pos, v.to(lv.dtype))
                H_kv = int(lk.shape[1])
                if use_triton and D_hd in (64, 128, 256, 512):
                    # Pool 1 (BF16 live): fused GQA decode returning (out_fp32, lse_fp32)
                    q_live = q[0, :, 0, :].to(self.dtype).contiguous()  # (H_q, D)
                    o_live_2d = torch.empty((H_q, D_hd), dtype=torch.float32, device=q.device)
                    lse_live_1d = torch.empty((H_q,), dtype=torch.float32, device=q.device)
                    bn_live = 16 if (D_hd >= 512 or is_interp) else 32
                    _fused_gqa_decode_c1_lse_kernel[(H_q,)](
                        q_live, lk[0], lv[0], self.s_live_len, o_live_2d, lse_live_1d,
                        float(attn.scaling),
                        q_live.stride(0), q_live.stride(1),
                        lk[0].stride(0), lk[0].stride(1), lk[0].stride(2),
                        lv[0].stride(0), lv[0].stride(1), lv[0].stride(2),
                        o_live_2d.stride(0), o_live_2d.stride(1),
                        N_REP=H_q // H_kv,
                        HEAD_DIM=D_hd,
                        BLOCK_N=bn_live,
                        num_warps=4,
                        num_stages=(1 if is_interp else 2),
                    )
                    o_bf16 = o_live_2d.view(1, H_q, 1, D_hd)
                    lse_bf16 = lse_live_1d.view(1, H_q, 1)

                    # Pool 0 (3-bit paged prefix): pointer-based Split-K pure3b decode returning (out_fp32, lse_fp32)
                    o_tq, lse_tq = TTQ.turboquant_decode_ptr_lse_pure3b_triton(
                        q,
                        bk["idx_p"], bk["k_norm"],
                        bv["idx_p"], bv["v_norm"],
                        self.s_paged_len[src_li],
                        codec,
                        scale=float(attn.scaling),
                        num_splits=self.num_splits,
                        use_bf16_dot=self.use_bf16_dot,
                    )
                    attn_m = TTQ.merge_two_pool_lse(o_bf16, lse_bf16, o_tq, lse_tq, q.dtype)
                    attn_out = attn_m.transpose(1, 2).contiguous().view(1, 1, -1)
                else:
                    n_pg = int(self.s_paged_len[src_li][0].item())
                    n_lv = int(self.s_live_len[0].item())
                    k_view = {fk: t[:, :, :n_pg, :] for fk, t in bk.items()}
                    v_view = {fv: t[:, :, :n_pg, :] for fv, t in bv.items()}
                    attn_m = TTQ.turboquant_attention_with_bf16_live(
                        q, k_view, v_view, codec,
                        lk[:, :, :n_lv, :], lv[:, :, :n_lv, :],
                        scale=float(attn.scaling),
                        causal_from_end=False,
                        use_bf16_dot=self.use_bf16_dot,
                        k_codec_mode="pure3b_lloyd_max",
                    )
                    attn_out = attn_m.transpose(1, 2).contiguous().view(1, 1, -1)

            h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
            h = TTQ._run_layer_ffn_and_moe(layer, h)
            if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
                res2 = h
                h = res2 + layer.post_per_layer_input_norm(
                    layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :])
                )
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                h = h * layer.layer_scalar

        h_top = tm.norm(h)
        logits_f32 = TTQ._compute_lm_logits(self.model, h_top[:, -1, :], self.softcap)
        return logits_f32.argmax(dim=-1, keepdim=True), logits_f32

    @torch.no_grad()
    def capture(self) -> str:
        """Warm up and capture the `C=1` CUDA Graph over the pre-allocated cache buffers."""
        if self._captured:
            return self._graph_mode
        # Seed slot 0 with finite values so warmup/capture executes every kernel cleanly
        self.s_tok.zero_()
        self.s_pos.zero_()
        self.s_slide_pos.zero_()
        self.s_live_pos.zero_()
        self.s_live_len.fill_(1)
        for li in self.global_lis:
            if int(self.cache.cap[li]) > 0:
                self.cache.buf_k[li]["idx_p"][:, :, :1, :].zero_()
                self.cache.buf_k[li]["k_norm"][:, :, :1, :].fill_(1.0)
                self.cache.buf_v[li]["idx_p"][:, :, :1, :].zero_()
                self.cache.buf_v[li]["v_norm"][:, :, :1, :].fill_(1.0)
                self.s_paged_len[li].fill_(1)
            else:
                self.s_paged_len[li].zero_()
            self.cache.bf16_live_k[li][:, :, :1, :].zero_()
            self.cache.bf16_live_v[li][:, :, :1, :].zero_()

        self._captured_k_ptrs, self._captured_live_k_ptrs = self._snapshot_ptrs()

        if self.graph_pool_manager is not None and self.graph_pool_manager.is_cuda_graph_active:
            entry = self.graph_pool_manager.capture(self._gkey, self._forward_static_c1, warmup_iters=2)
            self._graph_mode = entry.mode
        elif self.graph_pool_manager is not None:
            entry = self.graph_pool_manager.capture(self._gkey, self._forward_static_c1, warmup_iters=1)
            self._graph_mode = entry.mode
        else:
            _ = self._forward_static_c1()
            self._graph_mode = "eager_fallback"
        self._captured = True
        return self._graph_mode

    @torch.no_grad()
    def sync_from_cache(self) -> None:
        """Copy sliding-window state from `cache.slide_k/v` and sync global lengths before decode."""
        if self._captured:
            cur_k, cur_lk = self._snapshot_ptrs()
            if cur_k != self._captured_k_ptrs or cur_lk != self._captured_live_k_ptrs:
                raise RuntimeError(
                    "PreallocTurboQuantKVCache buffer pointers changed after CUDA Graph capture; "
                    "pre-allocate sufficient max_seq_len and bf16_live_cap before capture()."
                )
        slide_len = 0
        for li, k_buf in self.slide_k_buf.items():
            sk = self.cache.slide_k.get(li)
            sv = self.cache.slide_v.get(li)
            if sk is not None and sv is not None:
                L_s = int(sk.shape[2])
                if L_s > self.sw:
                    sk = sk[:, :, -self.sw :, :]
                    sv = sv[:, :, -self.sw :, :]
                    L_s = self.sw
                if L_s > 0:
                    k_buf[:, :, :L_s, :].copy_(sk.to(self.dtype))
                    self.slide_v_buf[li][:, :, :L_s, :].copy_(sv.to(self.dtype))
                slide_len = L_s
        live_len = 0
        for li in self.global_lis:
            n_pg = int(self.cache.layer_len[li])
            self.s_paged_len[li].copy_(self.pos_arange_i32[n_pg : n_pg + 1])
            live_len = int(self.cache.bf16_live_len.get(li, 0))
        self._seq_len = int(self.cache.seq_len)
        self._slide_len = int(slide_len)
        self._live_len = int(live_len)

    @torch.no_grad()
    def _sync_back_to_cache(self) -> None:
        self.cache.seq_len = int(self._seq_len)
        for li in self.global_lis:
            self.cache.bf16_live_len[li] = int(self._live_len)
        s_end = int(self._slide_len)
        s_start = max(0, s_end - self.sw)
        for li, k_buf in self.slide_k_buf.items():
            self.cache.slide_k[li] = k_buf[:, :, s_start:s_end, :].contiguous()
            self.cache.slide_v[li] = self.slide_v_buf[li][:, :, s_start:s_end, :].contiguous()

    @torch.no_grad()
    def step_c1(self, tok_id: int) -> tuple[int, torch.Tensor]:
        """Run one `C=1` decode step and advance internal cursors."""
        if not self._captured:
            self.capture()
        if self._slide_len >= self.slide_cap:
            raise ValueError(f"slide_cap={self.slide_cap} exceeded at slide_len={self._slide_len}")
        if self.global_lis:
            lcap = int(self.cache.bf16_live_cap[self.global_lis[0]])
            if self._live_len >= lcap:
                raise ValueError(f"bf16_live_cap={lcap} exceeded at live_len={self._live_len}")
        self.s_tok.fill_(int(tok_id))
        self.s_pos.copy_(self.pos_arange[self._seq_len : self._seq_len + 1].unsqueeze(0))
        self.s_slide_pos.copy_(self.pos_arange[self._slide_len : self._slide_len + 1])
        self.s_live_pos.copy_(self.pos_arange[self._live_len : self._live_len + 1])
        self.s_live_len.copy_(self.pos_arange_i32[self._live_len + 1 : self._live_len + 2])
        if self.graph_pool_manager is not None:
            out_id, out_logits = self.graph_pool_manager.replay(self._gkey)
        else:
            out_id, out_logits = self._forward_static_c1()
        nxt = int(out_id[0, 0].item())
        self._seq_len += 1
        self._slide_len += 1
        self._live_len += 1
        return nxt, out_logits

    @torch.no_grad()
    def generate_from_cache(
        self,
        query_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 48,
        eos_ids: set[int] | None = None,
        chunk_size: int = 2048,
        logits_processor: Any | None = None,
        capture_step1_logits: bool = False,
    ) -> dict[str, Any]:
        """Prefill `query_ids` into `cache`, emit first token, then run CUDAGraph `C=1` decode."""
        from kvhawk import triton_turboquant_attn as TTQ

        if not self._captured:
            self.capture()
        eos_set = set(eos_ids) if eos_ids is not None else set()
        is_cuda = self.device.type == "cuda"

        q_state = TTQ.prefill_into_cache_triton(
            self.model,
            query_ids,
            self.cache,
            chunk_size=chunk_size,
            need_final_logits_state=True,
            use_bf16_dot=self.use_bf16_dot,
        )
        if is_cuda:
            torch.cuda.synchronize()
        t_first = time.perf_counter()
        h_top = TTQ._run_upper_single_triton(
            self.tm, self.tc, self.kv_split, self.n_layers,
            q_state["h_last"], q_state["shared_kv"], q_state["pli_last"], q_state["pe_last"],
            use_bf16_dot=self.use_bf16_dot,
        )
        first_logits = TTQ._compute_lm_logits(self.model, h_top[:, -1, :], self.softcap)
        if logits_processor is not None:
            first_logits = logits_processor([], first_logits)
        first_tok = int(first_logits.argmax(dim=-1).item())
        generated = [first_tok]
        self.sync_from_cache()
        if is_cuda:
            torch.cuda.synchronize()
        first_tok_upper_ms = (time.perf_counter() - t_first) * 1000.0

        step1_logits = None
        t_dec = time.perf_counter()
        pending = first_tok
        for step_idx in range(max_new_tokens - 1):
            if pending in eos_set:
                break
            nxt, step_logits = self.step_c1(pending)
            if capture_step1_logits and step_idx == 0:
                step1_logits = step_logits.detach().float().cpu()
            if logits_processor is not None:
                proc_logits = logits_processor(generated, step_logits)
                if proc_logits is not step_logits:
                    nxt = int(proc_logits.argmax(dim=-1).item())
            generated.append(nxt)
            pending = nxt
        if is_cuda:
            torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_dec
        self._sync_back_to_cache()
        n_dec_steps = max(0, len(generated) - 1)
        dec_tok_s = (n_dec_steps / dec_s) if (n_dec_steps > 0 and dec_s > 0) else 0.0
        out: dict[str, Any] = {
            "generated_ids": generated,
            "kv_cache_mib": round(self.cache.memory_mib(), 2),
            "total_tokens_seen": int(self.cache.seq_len),
            "query_prefill_s": q_state["prefill_s"],
            "first_tok_upper_ms": round(first_tok_upper_ms, 2),
            "decode_steps": n_dec_steps,
            "decode_s": round(dec_s, 4),
            "decode_tok_s": round(dec_tok_s, 2),
            "used_cuda_graph": bool(self._graph_mode == "cuda_graph" and n_dec_steps > 0),
            "graph_mode": self._graph_mode,
        }
        if capture_step1_logits:
            out["step1_logits"] = step1_logits
        return out
