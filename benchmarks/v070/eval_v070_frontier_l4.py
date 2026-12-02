#!/usr/bin/env python3
"""KVHawk v0.7.0 Unified Live Colab L4 (sm_89) Silicon Proof Harness.

Proves all four v0.7.0 frontier breakthroughs on ONE warm CUDA sm_89 GPU:
  - Track 1 (KVH-025 + KVH-027 + KVH-028):
      * 1A: Live sm_89 PTX compile, VRAM cut (1.60x), latency (ms), HBM bandwidth (GB/s),
            and numerical parity of `_single_row_keqv_decode_kernel` (`gemma4_neox` & `prefix`)
            at kv_len in {8192, 32768, 65536, 131072} (exact Gemma-4 26B-A4B global geometry)
            vs standard dual-(K, V) PyTorch SDPA and dual-(K, V) Triton decode.
      * 1B: Live `google/gemma-4-E2B-it` global layer activations + 26B-A4B geometry on
            `SingleRow3BitPagedCache` (partial-rotary repack cosine vs naive full-dim double-quant
            repack, plus real `<bos>` + pos 0..3 BF16 sink guard `n_bf16_sinks=4` vs quantized sinks).
      * 1C: Live CUDA `KVH-028` FCA stair schedule (`M=16` parallel spans over `32K` Pool 0)
            using real `Gemma 4 E2B` global projection weights -> latency (ms) and exact `0.0`
            adversarial cross-span bleed.
  - Track 2 (Zero-Token Latent L-8 Memory Paging):
      * Live `eval_latent_l8_hop_l4.py` on frozen `google/gemma-4-E2B-it` over strictly
        repo-disjoint real multi-hop Python code splits (train/val/heldout) -> held-out
        Recall@5, Hit@5, MRR vs random & Hop-1 baselines, `< 1 MiB` artifact, `0.0` logit drift,
        `decode_tokens_spent == 0`, and wall-latency speedup vs 32-token text `[HOP_QUERY: ...]`.
  - Track 3 (Live CUDA KV-LSM Compactor):
      * Wires `BackgroundKVLSMCompactor` directly to a live CUDA `TwoPointerModelKVCache`
        performing real GPU `swap_pool0_slab(...)` across a 500-mutation concurrent stress test
        with foreground snapshot + GPU decode reads -> `stale_reads == 0`, `lost_writes == 0`,
        `final_erratum_count == 0`, `final_tombstone_count == 0`, `0` Pool-1 `data_ptr()` changes,
        and sub-0.1 ms GPU pointer-swap p50/p95.
  - Track 4 (Real Gemma-4 TurboQuant `KVPoisoningSentinel` & RFC-6962 Attestation):
      * Harvests real `Gemma 4 E2B` 3-bit TurboQuant `k_norm`/`r_norm` tensors live on GPU,
        fits `KVPoisoningSentinel` strictly on clean calibration blocks, evaluates all 5
        adversarial attack classes (bit-flip, swapped block ID, 100x cosine-preserving norm spike,
        NaN/+Inf poison, forged signature), and reports held-out AUROC, TPR, clean FPR, and scan ms.

Zero-PyTorch Import Purity:
  All `torch`, `triton`, and `transformers` imports are lazy inside execution functions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("src", "src/kvhawk", "benchmarks"):
    _p = str(_REPO_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCHEMA_VERSION = "kvhawk.v070.frontier_silicon_proof/v1"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _gpu_sync_ms(fn: Any, *, warmup: int = 5, iters: int = 20) -> tuple[float, float, Any]:
    """Run CUDA-event-timed benchmark returning (p50_ms, min_ms, last_output)."""
    import torch

    out = None
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        torch.cuda.synchronize()
        times_ms.append(float(e0.elapsed_time(e1)))
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.min(arr)), out


def _load_frozen_gemma4(model_id: str, device: Any) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    _log(f"Loading frozen {model_id} on {device} ({dtype})...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    if getattr(cfg, "model_type", "") == "gemma4" or "gemma-4" in model_id.lower():
        from transformers import Gemma4ForConditionalGeneration

        if hasattr(cfg, "vision_config"):
            cfg.vision_config = None
        if hasattr(cfg, "audio_config"):
            cfg.audio_config = None
        model = Gemma4ForConditionalGeneration.from_pretrained(
            model_id,
            config=cfg,
            dtype=dtype,
            attn_implementation="sdpa",
        ).to(device).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()

    for p in model.parameters():
        p.requires_grad_(False)

    from kvhawk import gemma4_1m_yarn_delta_pt as YD

    tm = YD.get_text_model(model)
    tc = tm.config
    global_layers = YD.get_unique_global_layer_indices(model)
    li0 = global_layers[0]
    attn0 = tm.layers[li0].self_attn
    head_dim = int(attn0.head_dim)
    h_kv = int(attn0.k_proj.out_features) // head_dim
    h_q = int(attn0.q_proj.out_features) // head_dim
    rotary = tm.rotary_emb
    nz_pairs = int((rotary.full_attention_inv_freq > 0).sum().item()) if hasattr(rotary, "full_attention_inv_freq") else (head_dim // 8)
    rot_dim = nz_pairs * 2
    has_v_proj = getattr(attn0, "v_proj", None) is not None
    k_norm_w = getattr(getattr(attn0, "k_norm", None), "weight", None)
    knorm_cond = (
        float(k_norm_w.detach().float().abs().max().item() / max(k_norm_w.detach().float().abs().min().item(), 1e-8))
        if k_norm_w is not None
        else 1.0
    )
    meta = {
        "model_id": model_id,
        "load_seconds": round(time.perf_counter() - t0, 2),
        "hidden_size": int(getattr(tc, "hidden_size")),
        "num_hidden_layers": int(getattr(tc, "num_hidden_layers")),
        "num_kv_shared_layers": int(getattr(tc, "num_kv_shared_layers", 0) or 0),
        "unique_global_layers": global_layers,
        "global_head_dim": head_dim,
        "global_rot_dim": rot_dim,
        "global_partial_rotary_factor": round(rot_dim / float(head_dim), 4),
        "global_h_q": h_q,
        "global_h_kv": h_kv,
        "global_has_v_proj": has_v_proj,
        "attention_k_eq_v": bool(getattr(tc, "attention_k_eq_v", False)),
        "global_k_norm_cond_ratio": round(knorm_cond, 4),
        "vram_allocated_mib": round(torch.cuda.memory_allocated(device) / (1024.0 ** 2), 2) if device.type == "cuda" else 0.0,
    }
    _log(f"Loaded {model_id}: {json.dumps(meta)}")
    return model, tokenizer, meta


# ---------------------------------------------------------------------------
# Track 1A: Live sm_89 CUDA PTX Compile & Throughput of _single_row_keqv_decode_kernel
# ---------------------------------------------------------------------------
def _make_dual_kv_triton_decode_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _dual_kv_decode_splitk_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        PART_M_ptr,
        PART_L_ptr,
        PART_O_ptr,
        scale,
        kv_len,
        h_q,
        n_rep,
        num_splits,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_pm_b, stride_pm_h, stride_pm_s,
        stride_po_b, stride_po_h, stride_po_s, stride_po_d,
        CHUNK_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid0 = tl.program_id(0)
        si = tl.program_id(1)
        bi = pid0 // h_q
        hq = pid0 % h_q
        hkv = hq // n_rep

        offs_c = tl.arange(0, CHUNK_DIM)
        q_base = Q_ptr + bi * stride_qb + hq * stride_qh
        q0 = tl.load(q_base + (0 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
        q1 = tl.load(q_base + (1 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
        q2 = tl.load(q_base + (2 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)
        q3 = tl.load(q_base + (3 * CHUNK_DIM + offs_c) * stride_qd).to(tl.float32)

        k_head_base = K_ptr + bi * stride_kb + hkv * stride_kh
        v_head_base = V_ptr + bi * stride_vb + hkv * stride_vh

        chunk_tokens = tl.cdiv(kv_len, num_splits)
        split_start = si * chunk_tokens
        split_end = tl.minimum(split_start + chunk_tokens, kv_len)

        m_i = -float("inf")
        l_i = 0.0
        acc0 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        acc1 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        acc2 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        acc3 = tl.zeros((CHUNK_DIM,), dtype=tl.float32)
        offs_n_base = tl.arange(0, BLOCK_N)

        for start_n in range(split_start, split_end, BLOCK_N):
            offs_n = start_n + offs_n_base
            valid_n = offs_n < split_end
            k_ptrs = k_head_base + offs_n[:, None] * stride_kn
            v_ptrs = v_head_base + offs_n[:, None] * stride_vn

            k0 = tl.load(k_ptrs + (0 * CHUNK_DIM + offs_c[None, :]) * stride_kd, mask=valid_n[:, None], other=0.0).to(tl.float32)
            k1 = tl.load(k_ptrs + (1 * CHUNK_DIM + offs_c[None, :]) * stride_kd, mask=valid_n[:, None], other=0.0).to(tl.float32)
            k2 = tl.load(k_ptrs + (2 * CHUNK_DIM + offs_c[None, :]) * stride_kd, mask=valid_n[:, None], other=0.0).to(tl.float32)
            k3 = tl.load(k_ptrs + (3 * CHUNK_DIM + offs_c[None, :]) * stride_kd, mask=valid_n[:, None], other=0.0).to(tl.float32)

            s = (
                tl.sum(k0 * q0[None, :], axis=1)
                + tl.sum(k1 * q1[None, :], axis=1)
                + tl.sum(k2 * q2[None, :], axis=1)
                + tl.sum(k3 * q3[None, :], axis=1)
            ) * scale
            s = tl.where(valid_n, s, -float("inf"))

            v0 = tl.load(v_ptrs + (0 * CHUNK_DIM + offs_c[None, :]) * stride_vd, mask=valid_n[:, None], other=0.0).to(tl.float32)
            v1 = tl.load(v_ptrs + (1 * CHUNK_DIM + offs_c[None, :]) * stride_vd, mask=valid_n[:, None], other=0.0).to(tl.float32)
            v2 = tl.load(v_ptrs + (2 * CHUNK_DIM + offs_c[None, :]) * stride_vd, mask=valid_n[:, None], other=0.0).to(tl.float32)
            v3 = tl.load(v_ptrs + (3 * CHUNK_DIM + offs_c[None, :]) * stride_vd, mask=valid_n[:, None], other=0.0).to(tl.float32)

            m_ij = tl.max(s, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_new), 0.0)
            p = tl.where(valid_n, tl.exp(s - m_new), 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc0 = acc0 * alpha + tl.sum(p[:, None] * v0, axis=0)
            acc1 = acc1 * alpha + tl.sum(p[:, None] * v1, axis=0)
            acc2 = acc2 * alpha + tl.sum(p[:, None] * v2, axis=0)
            acc3 = acc3 * alpha + tl.sum(p[:, None] * v3, axis=0)
            m_i = m_new

        pm_off = bi * stride_pm_b + hq * stride_pm_h + si * stride_pm_s
        tl.store(PART_M_ptr + pm_off, m_i)
        tl.store(PART_L_ptr + pm_off, l_i)
        po_base = PART_O_ptr + bi * stride_po_b + hq * stride_po_h + si * stride_po_s
        tl.store(po_base + (0 * CHUNK_DIM + offs_c) * stride_po_d, acc0)
        tl.store(po_base + (1 * CHUNK_DIM + offs_c) * stride_po_d, acc1)
        tl.store(po_base + (2 * CHUNK_DIM + offs_c) * stride_po_d, acc2)
        tl.store(po_base + (3 * CHUNK_DIM + offs_c) * stride_po_d, acc3)

    return _dual_kv_decode_splitk_kernel


def _dual_kv_decode_triton(
    q: Any,
    k: Any,
    v: Any,
    *,
    scale: float,
    kernel: Any,
    reduce_kernel: Any,
    num_splits: int = 8,
    block_n: int = 16,
) -> Any:
    import torch
    import triton

    b, h_q, q_len, d = q.shape
    assert q_len == 1
    _, h_kv, kv_len, _ = k.shape
    n_rep = h_q // h_kv
    q3 = q[:, :, 0, :]
    out_4d = torch.empty((b, h_q, 1, d), dtype=torch.float32, device=q.device)
    out_3d = out_4d[:, :, 0, :]
    part_m = torch.empty((b, h_q, num_splits), dtype=torch.float32, device=q.device)
    part_l = torch.empty((b, h_q, num_splits), dtype=torch.float32, device=q.device)
    part_o = torch.empty((b, h_q, num_splits, d), dtype=torch.float32, device=q.device)
    kernel[(b * h_q, num_splits)](
        q3, k, v, part_m, part_l, part_o,
        float(scale), int(kv_len), int(h_q), int(n_rep), int(num_splits),
        q3.stride(0), q3.stride(1), q3.stride(2),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        part_m.stride(0), part_m.stride(1), part_m.stride(2),
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
        CHUNK_DIM=d // 4,
        BLOCK_N=block_n,
        num_warps=4,
    )
    split_pad = int(triton.next_power_of_2(num_splits))
    reduce_kernel[(b * h_q,)](
        part_m,
        part_l,
        part_o,
        out_3d,
        int(h_q),
        int(num_splits),
        part_m.stride(0),
        part_m.stride(1),
        part_m.stride(2),
        part_o.stride(0),
        part_o.stride(1),
        part_o.stride(2),
        part_o.stride(3),
        out_3d.stride(0),
        out_3d.stride(1),
        out_3d.stride(2),
        CHUNK_DIM=d // 4,
        SPLIT_PAD=split_pad,
        num_warps=4,
    )
    return out_4d.to(q.dtype)


def run_track1a_single_row_triton_sm89(*, seed: int = 2026) -> dict[str, Any]:
    """Track 1A: Live sm_89 PTX compile, VRAM cut, bandwidth, latency, and parity of single-row K=V Triton kernel."""
    import torch
    import torch.nn.functional as F
    import kvhawk.keqv_single_row as KSR

    device = torch.device("cuda")
    torch.manual_seed(seed)
    h_q, h_kv, head_dim, rot_dim = 16, 2, 512, 128
    scale = head_dim ** -0.5
    kv_lens = [8192, 32768, 65536, 131072]
    layouts = ["gemma4_neox", "prefix"]

    _log("Track 1A: Benchmarking _single_row_keqv_decode_kernel on live sm_89 (H_q=16, H_kv=2, D=512, R=128)...")
    dual_triton_kernel = _make_dual_kv_triton_decode_kernel()
    splitk_reduce_kernel = KSR._get_triton_single_row_splitk_reduce_kernel()

    # Exact numerical parity check on cond=1.0, cond=5.0, batched B=2 decode, and causal Q=4 prefill on CUDA
    parity_checks: dict[str, Any] = {}
    for layout in layouts:
        for regime, w_k in (
            ("cond_1_0", torch.ones(head_dim, dtype=torch.float32, device=device)),
            ("cond_5_0", torch.linspace(0.5, 2.5, head_dim, dtype=torch.float32, device=device)),
        ):
            n_check = 8192
            raw = torch.randn(1, h_kv, n_check, head_dim, dtype=torch.float32, device=device)
            v_bf16 = (raw * torch.pow(raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6, -0.5)).to(torch.bfloat16)
            q_bf16 = torch.randn(1, h_q, 1, head_dim, dtype=torch.bfloat16, device=device)
            cos, sin = KSR.build_partial_rope_cos_sin(
                torch.arange(n_check, device=device),
                head_dim=head_dim,
                rot_dim=rot_dim,
                rotary_layout=layout,
                device=device,
            )
            cache = KSR.Gemma4SingleRowKVCache(
                max_seq_len=n_check,
                num_kv_heads=h_kv,
                head_dim=head_dim,
                rot_dim=rot_dim,
                k_norm_weight=w_k,
                dtype=torch.bfloat16,
                device=device,
                rotary_layout=layout,
            )
            cache.append(v_bf16, cos, sin)
            out_tr = cache.attend(q_bf16, scale=scale, causal=False, use_triton=True)
            out_pt = cache.attend(q_bf16, scale=scale, causal=False, use_triton=False)
            k_full_ref = cache.reconstruct_full_k()
            out_sdpa = F.scaled_dot_product_attention(q_bf16, k_full_ref, cache.v_view, scale=scale, enable_gqa=True)
            q4_bf16 = torch.randn(1, h_q, 4, head_dim, dtype=torch.bfloat16, device=device)
            out_tr_q4 = cache.attend(q4_bf16, scale=scale, causal=True, use_triton=True)
            out_pt_q4 = cache.attend(q4_bf16, scale=scale, causal=True, use_triton=False)
            parity_checks[f"{layout}__{regime}"] = {
                "triton_vs_single_row_pt_max_abs_diff": round(float((out_tr.float() - out_pt.float()).abs().max().item()), 6),
                "triton_vs_dual_sdpa_max_abs_diff": round(float((out_tr.float() - out_sdpa.float()).abs().max().item()), 6),
                "causal_q4_triton_vs_pt_max_abs_diff": round(float((out_tr_q4.float() - out_pt_q4.float()).abs().max().item()), 6),
                "memory_savings_ratio": cache.memory_savings_ratio(),
                "memory_reduction_pct": cache.memory_reduction_pct(),
            }
            del cache, raw, v_bf16, q_bf16, q4_bf16, cos, sin, k_full_ref
            torch.cuda.empty_cache()

        # Batched B=2 Split-K CUDA parity check (kv_len=4096, cond=5.0)
        w_b2 = torch.linspace(0.5, 2.5, head_dim, dtype=torch.float32, device=device)
        row_b2 = torch.randn(2, h_kv, 4096, head_dim + rot_dim, dtype=torch.bfloat16, device=device)
        q_b2 = torch.randn(2, h_q, 1, head_dim, dtype=torch.bfloat16, device=device)
        out_b2_tr = KSR.single_row_keqv_decode_triton(
            q_b2, row_b2, kv_len=4096, k_norm_weight=w_b2, rot_dim=rot_dim, scale=scale, rotary_layout=layout
        )
        out_b2_pt = KSR.single_row_keqv_attention(
            q_b2, row_b2, kv_len=4096, k_norm_weight=w_b2, rot_dim=rot_dim, scale=scale, rotary_layout=layout
        )
        parity_checks[f"{layout}__batched_b2_cond_5_0"] = {
            "triton_vs_single_row_pt_max_abs_diff": round(float((out_b2_tr.float() - out_b2_pt.float()).abs().max().item()), 6),
            "batch_size": 2,
            "kv_len": 4096,
        }
        del row_b2, q_b2, w_b2, out_b2_tr, out_b2_pt
        torch.cuda.empty_cache()

    sweep_results: dict[str, dict[str, Any]] = {}
    max_kv = max(kv_lens)
    raw_all = torch.randn(1, h_kv, max_kv, head_dim, dtype=torch.bfloat16, device=device)
    v_all = (raw_all.float() * torch.rsqrt(raw_all.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    del raw_all
    q_dec = torch.randn(1, h_q, 1, head_dim, dtype=torch.bfloat16, device=device)
    w_k_ones = torch.ones(head_dim, dtype=torch.float32, device=device)

    for layout in layouts:
        cos_all, sin_all = KSR.build_partial_rope_cos_sin(
            torch.arange(max_kv, device=device),
            head_dim=head_dim,
            rot_dim=rot_dim,
            rotary_layout=layout,
            device=device,
        )
        # Build full 131K single-row cache once per layout (335 MiB vs 536 MiB dual KV)
        sr_cache = KSR.Gemma4SingleRowKVCache(
            max_seq_len=max_kv,
            num_kv_heads=h_kv,
            head_dim=head_dim,
            rot_dim=rot_dim,
            k_norm_weight=w_k_ones,
            dtype=torch.bfloat16,
            device=device,
            rotary_layout=layout,
        )
        # Append in 32K chunks to keep peak scratch VRAM tiny
        for s0 in range(0, max_kv, 32768):
            s1 = min(max_kv, s0 + 32768)
            sr_cache.append(v_all[:, :, s0:s1, :], cos_all[:, s0:s1, :], sin_all[:, s0:s1, :])

        k_dual_all = sr_cache.reconstruct_full_k().contiguous()
        v_dual_all = sr_cache.v_view.contiguous()

        layout_rows: dict[str, Any] = {}
        for kv_len in kv_lens:
            sr_bytes = h_kv * kv_len * (rot_dim + head_dim) * 2
            dual_bytes = 2 * h_kv * kv_len * head_dim * 2
            q_bytes = h_q * head_dim * 2
            sr_traffic_bytes = sr_bytes + q_bytes
            dual_traffic_bytes = dual_bytes + q_bytes

            row_slice = sr_cache.row[:, :, :kv_len, :]
            k_slice = k_dual_all[:, :, :kv_len, :]
            v_slice = v_dual_all[:, :, :kv_len, :]

            # 1. KVH-025 Single-Row Triton decode
            sr_p50, sr_min, out_sr = _gpu_sync_ms(
                lambda: KSR.single_row_keqv_decode_triton(
                    q_dec,
                    row_slice,
                    kv_len=kv_len,
                    k_norm_weight=w_k_ones,
                    rot_dim=rot_dim,
                    scale=scale,
                    causal=False,
                    rotary_layout=layout,
                ),
                warmup=5,
                iters=25,
            )

            # 2. Standard Dual (K, V) PyTorch SDPA decode
            sdpa_p50, sdpa_min, out_sdpa = _gpu_sync_ms(
                lambda: F.scaled_dot_product_attention(q_dec, k_slice, v_slice, scale=scale, enable_gqa=True),
                warmup=5,
                iters=25,
            )

            # 3. Standard Dual (K, V) Split-K Triton decode (strictly apples-to-apples n_splits + fused reduce!)
            n_splits = 8 if kv_len <= 8192 else (16 if kv_len <= 32768 else 32)
            dtr_p50, dtr_min, out_dtr = _gpu_sync_ms(
                lambda: _dual_kv_decode_triton(
                    q_dec,
                    k_slice,
                    v_slice,
                    scale=scale,
                    kernel=dual_triton_kernel,
                    reduce_kernel=splitk_reduce_kernel,
                    num_splits=n_splits,
                    block_n=16,
                ),
                warmup=5,
                iters=25,
            )

            sr_vs_sdpa_diff = float((out_sr.float() - out_sdpa.float()).abs().max().item())
            sr_vs_dtr_diff = float((out_sr.float() - out_dtr.float()).abs().max().item())
            sr_bw_gbs = (sr_traffic_bytes / 1e9) / (sr_p50 / 1000.0)
            sdpa_bw_gbs = (dual_traffic_bytes / 1e9) / (sdpa_p50 / 1000.0)
            dtr_bw_gbs = (dual_traffic_bytes / 1e9) / (dtr_p50 / 1000.0)

            layout_rows[str(kv_len)] = {
                "kv_len": kv_len,
                "single_row_vram_bytes": sr_bytes,
                "dual_kv_vram_bytes": dual_bytes,
                "vram_savings_ratio": round(dual_bytes / float(sr_bytes), 4),
                "vram_reduction_pct": round((1.0 - sr_bytes / float(dual_bytes)) * 100.0, 2),
                "single_row_triton_p50_ms": round(sr_p50, 4),
                "single_row_triton_min_ms": round(sr_min, 4),
                "single_row_eff_hbm_gbs": round(sr_bw_gbs, 2),
                "dual_sdpa_p50_ms": round(sdpa_p50, 4),
                "dual_sdpa_min_ms": round(sdpa_min, 4),
                "dual_sdpa_eff_hbm_gbs": round(sdpa_bw_gbs, 2),
                "dual_triton_p50_ms": round(dtr_p50, 4),
                "dual_triton_min_ms": round(dtr_min, 4),
                "dual_triton_eff_hbm_gbs": round(dtr_bw_gbs, 2),
                "speedup_vs_dual_sdpa_x": round(sdpa_p50 / max(sr_p50, 1e-6), 3),
                "speedup_vs_dual_triton_x": round(dtr_p50 / max(sr_p50, 1e-6), 3),
                "max_abs_diff_vs_sdpa": round(sr_vs_sdpa_diff, 6),
                "max_abs_diff_vs_dual_triton": round(sr_vs_dtr_diff, 6),
            }
            _log(
                f"  [1A {layout} kv={kv_len}] SR={sr_p50:.3f}ms ({sr_bw_gbs:.1f} GB/s) | "
                f"Dual-SDPA={sdpa_p50:.3f}ms ({sdpa_p50/sr_p50:.2f}x) | "
                f"Dual-Triton={dtr_p50:.3f}ms ({dtr_p50/sr_p50:.2f}x) | diff={sr_vs_sdpa_diff:.5f}"
            )
        sweep_results[layout] = layout_rows
        del sr_cache, k_dual_all, v_dual_all, cos_all, sin_all
        torch.cuda.empty_cache()

    del v_all, q_dec
    torch.cuda.empty_cache()

    passed = all(
        row["max_abs_diff_vs_sdpa"] <= 0.02
        and abs(row["vram_savings_ratio"] - 1.60) < 1e-4
        for layout_map in sweep_results.values()
        for row in layout_map.values()
    )
    return {
        "passed": bool(passed),
        "geometry": {"h_q": h_q, "h_kv": h_kv, "head_dim": head_dim, "rot_dim": rot_dim, "dtype": "bfloat16"},
        "parity_checks": parity_checks,
        "sweep": sweep_results,
    }


# ---------------------------------------------------------------------------
# Track 1B: Real Gemma-4 E2B + 26B-A4B SingleRow3BitPagedCache & BF16 Sink Guard
# ---------------------------------------------------------------------------
def _extract_real_global_layer_kv(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    layer_idx: int,
    max_length: int = 512,
) -> dict[str, Any]:
    """Run live Gemma-4 forward pass and extract real global layer pre-RoPE K, V, Q, and k_norm.weight."""
    import torch
    from kvhawk import gemma4_1m_yarn_delta_pt as YD

    device = next(model.parameters()).device
    tm = YD.get_text_model(model)
    layer = tm.layers[layer_idx]
    attn = layer.self_attn

    captured_in: list[Any] = []

    def _hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if args:
            captured_in.append(args[0].detach())
        elif "hidden_states" in kwargs:
            captured_in.append(kwargs["hidden_states"].detach())

    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
    handle = attn.register_forward_pre_hook(_hook, with_kwargs=True)
    try:
        with torch.no_grad():
            _ = model(**enc, use_cache=False)
    finally:
        handle.remove()

    assert captured_in, f"Hook did not capture hidden_states on global layer {layer_idx}"
    h_in = captured_in[0]  # (1, N, hidden_size)
    b, seq_len, _ = h_in.shape
    head_dim = int(attn.head_dim)
    h_q = int(attn.q_proj.out_features) // head_dim
    h_kv = int(attn.k_proj.out_features) // head_dim

    with torch.no_grad():
        q_raw = attn.q_proj(h_in).view(b, seq_len, h_q, head_dim).transpose(1, 2)
        k_raw = attn.k_proj(h_in).view(b, seq_len, h_kv, head_dim).transpose(1, 2)
        if getattr(attn, "v_proj", None) is not None:
            v_raw = attn.v_proj(h_in).view(b, seq_len, h_kv, head_dim).transpose(1, 2)
        else:
            v_raw = k_raw.clone()

        if getattr(attn, "q_norm", None) is not None:
            q_normed = attn.q_norm(q_raw)
        else:
            q_normed = q_raw
        if getattr(attn, "k_norm", None) is not None:
            k_normed = attn.k_norm(k_raw)
            k_norm_w = getattr(attn.k_norm, "weight", None)
        else:
            k_normed = k_raw
            k_norm_w = None
        if getattr(attn, "v_norm", None) is not None:
            v_normed = attn.v_norm(v_raw)
        else:
            v_normed = v_raw

        # Pre-RoPE unscaled base vector for K=V analysis:
        # On layers where v_proj exists (E2B), also compute real k_normed_unweighted = k_normed / k_norm_w
        if k_norm_w is not None:
            w_f = k_norm_w.detach().float()
            safe_w = torch.where(w_f.abs() > 1e-6, w_f, torch.ones_like(w_f))
            k_unit_pre = (k_normed.float() / safe_w.view(1, 1, 1, head_dim)).to(k_normed.dtype)
        else:
            w_f = torch.ones(head_dim, dtype=torch.float32, device=device)
            k_unit_pre = k_normed

    rotary = tm.rotary_emb
    nz_pairs = int((rotary.full_attention_inv_freq > 0).sum().item()) if hasattr(rotary, "full_attention_inv_freq") else (head_dim // 8)
    rot_dim = nz_pairs * 2

    return {
        "layer_idx": layer_idx,
        "seq_len": int(seq_len),
        "head_dim": head_dim,
        "rot_dim": rot_dim,
        "h_q": h_q,
        "h_kv": h_kv,
        "q_pre": q_normed,
        "k_pre": k_normed,
        "k_unit_pre": k_unit_pre,
        "v_pre": v_normed,
        "k_norm_weight": w_f,
        "input_ids": enc["input_ids"],
    }


def _eval_single_row_3bit_on_tensors(
    *,
    v_tensor: Any,
    q_tensor: Any,
    k_norm_weight: Any,
    head_dim: int,
    rot_dim: int,
    rotary_layout: str,
    n_bf16_sinks: int,
    seed: int,
    label: str,
) -> dict[str, Any]:
    """Evaluate KVH-025 partial-rotary repack cosine & KVH-027 BF16 sink guard on CUDA tensors."""
    import torch
    import torch.nn.functional as F
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    import kvhawk.keqv_single_row as KSR

    device = v_tensor.device
    _, h_kv, seq_len, _ = v_tensor.shape
    _, h_q, _, _ = q_tensor.shape
    scale = head_dim ** -0.5

    cos, sin = KSR.build_partial_rope_cos_sin(
        torch.arange(seq_len, device=device),
        head_dim=head_dim,
        rot_dim=rot_dim,
        rotary_layout=rotary_layout,
        device=device,
    )
    v_body = v_tensor[:, :, n_bf16_sinks:, :].float()
    cos_body = cos[:, n_bf16_sinks:, :]
    sin_body = sin[:, n_bf16_sinks:, :]
    k_body_true = KSR.apply_partial_rope_full(
        v_body * k_norm_weight.view(1, 1, 1, head_dim),
        cos_body,
        sin_body,
        rot_dim=rot_dim,
        rotary_layout=rotary_layout,
    )

    v_codec = TQ.TurboQuantCodec(dim=head_dim, k_mse_bits=2, v_mse_bits=3, seed=seed, device=device)
    v_pkg = v_codec.quantize_values(v_body)

    # Single-pass ceiling & naive full-dim double-quantized repack baseline
    v_deq = v_codec.pi_v.inverse(v_codec.v_centroids[TQ.unpack_3bit(v_pkg["idx_p"])] * v_pkg["v_norm"].float())
    k_from_v_rot = KSR.apply_partial_rope_full(
        v_deq * k_norm_weight.view(1, 1, 1, head_dim),
        cos_body,
        sin_body,
        rot_dim=rot_dim,
        rotary_layout=rotary_layout,
    )
    single_pass_cos = float(F.cosine_similarity(k_from_v_rot, k_body_true, dim=-1).mean().item())

    kp_naive = v_codec.quantize_keys(k_from_v_rot)
    y_hat_n = v_codec.k_centroids[TQ.unpack_2bit(kp_naive["idx_p"])]
    z_sgn_n = TQ.unpack_1bit_signs(kp_naive["qjl_p"], dtype=torch.float32)
    k_naive_deq = v_codec.pi_k.inverse(
        (y_hat_n + v_codec.s_qjl.inverse(z_sgn_n) * (v_codec.qjl_const * kp_naive["r_norm"].float()))
        * kp_naive["k_norm"].float()
    )
    naive_double_quant_cos = float(F.cosine_similarity(k_naive_deq, k_body_true, dim=-1).mean().item())

    # KVH-025 Partial-rotary repack: rot_bits=16 and rot_bits=3
    cache_r16 = KSR.SingleRow3BitPagedCache(
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rot_bits=16,
        n_bf16_sinks=n_bf16_sinks,
        k_norm_weight=k_norm_weight,
        v_codec=v_codec,
        rotary_layout=rotary_layout,
        device=device,
    )
    stats_r16 = cache_r16.page_in_body_from_v3bit(v_pkg, cos_body, sin_body)
    k_r16 = cache_r16.reconstruct_body_k()
    partial_r16_cos = float(F.cosine_similarity(k_r16, k_body_true, dim=-1).mean().item())
    v_untouched_r16 = bool(
        torch.equal(cache_r16.body_v_idx, v_pkg["idx_p"]) and torch.equal(cache_r16.body_v_norm, v_pkg["v_norm"])
    )

    cache_r3 = KSR.SingleRow3BitPagedCache(
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rot_bits=3,
        n_bf16_sinks=n_bf16_sinks,
        k_norm_weight=k_norm_weight,
        v_codec=v_codec,
        rotary_layout=rotary_layout,
        seed=seed + 99,
        device=device,
    )
    stats_r3 = cache_r3.page_in_body_from_v3bit(v_pkg, cos_body, sin_body)
    k_r3 = cache_r3.reconstruct_body_k()
    partial_r3_cos = float(F.cosine_similarity(k_r3, k_body_true, dim=-1).mean().item())
    v_untouched_r3 = bool(
        torch.equal(cache_r3.body_v_idx, v_pkg["idx_p"]) and torch.equal(cache_r3.body_v_norm, v_pkg["v_norm"])
    )

    # KVH-027 Attention-sink guard on pos 0..n_bf16_sinks-1
    v_bf16 = v_tensor.to(torch.bfloat16)
    sink_norms = v_bf16[:, :, :n_bf16_sinks, :].float().norm(dim=-1)
    body_norms = v_bf16[:, :, n_bf16_sinks:, :].float().norm(dim=-1)
    sink_to_body_norm_ratio = float(sink_norms.max().item() / max(body_norms.median().item(), 1e-6))

    # Exact BF16-sink reference matching stored BF16 (k_rot, v_full) + FP32 k_norm_weight on NoPE dims
    k_rot_sink_bf16 = KSR.apply_partial_rope_rot_only(
        v_bf16[:, :, :n_bf16_sinks, :].float(),
        k_norm_weight,
        cos[:, :n_bf16_sinks, :],
        sin[:, :n_bf16_sinks, :],
        rot_dim=rot_dim,
        rotary_layout=rotary_layout,
    ).to(torch.bfloat16).float()
    k_sinks_ref_f32 = v_bf16[:, :, :n_bf16_sinks, :].float() * k_norm_weight.view(1, 1, 1, head_dim)
    if rotary_layout == "prefix":
        k_sinks_ref_f32[..., :rot_dim] = k_rot_sink_bf16
    else:
        half_d = head_dim // 2
        rot_pairs = rot_dim // 2
        k_sinks_ref_f32[..., :rot_pairs] = k_rot_sink_bf16[..., :rot_pairs]
        k_sinks_ref_f32[..., half_d : half_d + rot_pairs] = k_rot_sink_bf16[..., rot_pairs:]
    v_sinks_ref = v_bf16[:, :, :n_bf16_sinks, :]

    guarded = KSR.SingleRow3BitPagedCache(
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rot_bits=16,
        n_bf16_sinks=n_bf16_sinks,
        k_norm_weight=k_norm_weight,
        v_codec=v_codec,
        rotary_layout=rotary_layout,
        sink_dtype=torch.bfloat16,
        device=device,
    )
    guarded.ingest_sequence(v_bf16, cos, sin)
    k_sg, v_sg = guarded.reconstruct_sink_kv()
    guarded_sink_k_err = float((k_sg - k_sinks_ref_f32).abs().max().item())
    guarded_sink_v_err = float((v_sg - v_sinks_ref.float()).abs().max().item())

    unguarded = KSR.SingleRow3BitPagedCache(
        num_kv_heads=h_kv,
        head_dim=head_dim,
        rot_dim=rot_dim,
        rot_bits=16,
        n_bf16_sinks=0,
        k_norm_weight=k_norm_weight,
        v_codec=v_codec,
        rotary_layout=rotary_layout,
        sink_dtype=torch.bfloat16,
        device=device,
    )
    unguarded.ingest_sequence(v_bf16, cos, sin)
    k_bu, v_bu = unguarded.reconstruct_body_kv()
    unguarded_sink_k_err = float((k_bu[:, :, :n_bf16_sinks, :] - k_sinks_ref_f32).abs().max().item())
    unguarded_sink_v_err = float((v_bu[:, :, :n_bf16_sinks, :] - v_sinks_ref.float()).abs().max().item())

    # Real query decode attention error (exact BF16 full attention vs guarded vs unguarded)
    k_full_bf16 = KSR.apply_partial_rope_full(
        v_bf16.float() * k_norm_weight.view(1, 1, 1, head_dim),
        cos,
        sin,
        rot_dim=rot_dim,
        rotary_layout=rotary_layout,
    ).to(torch.bfloat16)
    q_last = q_tensor[:, :, -1:, :].to(torch.bfloat16)
    q_last_rot = KSR.apply_partial_rope_full(
        q_last,
        cos[:, -1:, :],
        sin[:, -1:, :],
        rot_dim=rot_dim,
        rotary_layout=rotary_layout,
    )
    attn_ref = F.scaled_dot_product_attention(q_last_rot, k_full_bf16, v_bf16, scale=scale, enable_gqa=True)
    attn_g = guarded.attend(q_last_rot, scale=scale, causal=False)
    attn_u = unguarded.attend(q_last_rot, scale=scale, causal=False)
    guarded_attn_cos = float(F.cosine_similarity(attn_g.float(), attn_ref.float(), dim=-1).mean().item())
    unguarded_attn_cos = float(F.cosine_similarity(attn_u.float(), attn_ref.float(), dim=-1).mean().item())
    guarded_attn_err = float((attn_g.float() - attn_ref.float()).abs().max().item())
    unguarded_attn_err = float((attn_u.float() - attn_ref.float()).abs().max().item())

    _log(
        f"  [1B {label}] partial_r16_cos={partial_r16_cos:.5f} partial_r3_cos={partial_r3_cos:.5f} "
        f"vs naive_double_quant={naive_double_quant_cos:.5f} | "
        f"sink_k_err(4 vs 0)={guarded_sink_k_err:.6f} vs {unguarded_sink_k_err:.4f} | "
        f"sink_v_err(4 vs 0)={guarded_sink_v_err:.6f} vs {unguarded_sink_v_err:.4f}"
    )

    return {
        "label": label,
        "head_dim": head_dim,
        "rot_dim": rot_dim,
        "rotary_layout": rotary_layout,
        "seq_len": seq_len,
        "n_bf16_sinks": n_bf16_sinks,
        "single_pass_v3bit_ceiling_cos": round(single_pass_cos, 6),
        "naive_full_double_quant_cos": round(naive_double_quant_cos, 6),
        "partial_rot16_cos": round(partial_r16_cos, 6),
        "partial_rot16_lift_vs_naive": round(partial_r16_cos - naive_double_quant_cos, 6),
        "partial_rot3_cos": round(partial_r3_cos, 6),
        "partial_rot3_lift_vs_naive": round(partial_r3_cos - naive_double_quant_cos, 6),
        "repack_compute_reduction_x": stats_r16["repack_compute_reduction"],
        "v_payload_untouched": bool(v_untouched_r16 and v_untouched_r3),
        "bytes_per_token_rot16": cache_r16.bytes_per_token(),
        "bytes_per_token_rot3": cache_r3.bytes_per_token(),
        "sink_to_body_norm_ratio": round(sink_to_body_norm_ratio, 4),
        "guarded_sink_k_max_abs_err": guarded_sink_k_err,
        "guarded_sink_v_max_abs_err": guarded_sink_v_err,
        "unguarded_3bit_sink_k_max_abs_err": round(unguarded_sink_k_err, 6),
        "unguarded_3bit_sink_v_max_abs_err": round(unguarded_sink_v_err, 6),
        "decode_attn_cos_guarded": round(guarded_attn_cos, 6),
        "decode_attn_cos_unguarded": round(unguarded_attn_cos, 6),
        "decode_attn_max_abs_err_guarded": round(guarded_attn_err, 6),
        "decode_attn_max_abs_err_unguarded": round(unguarded_attn_err, 6),
    }


def run_track1b_real_gemma4_paged_cache(
    model: Any,
    tokenizer: Any,
    model_meta: dict[str, Any],
    sample_code_text: str,
    *,
    seed: int = 2026,
) -> dict[str, Any]:
    """Track 1B: Live Gemma-4 E2B real global activations + 26B-A4B geometry on SingleRow3BitPagedCache."""
    import torch

    device = next(model.parameters()).device
    global_layers = model_meta["unique_global_layers"]
    li0 = int(global_layers[0])
    prompt = (
        "<start_of_turn>user\n"
        "[KVHAWK CARTRIDGE HEADER: repo=real_code_eval, schema=v070]\n"
        "Analyze the following Python implementation and explain its exception handling and invariants:\n\n"
        + sample_code_text
        + "\n<end_of_turn>\n<start_of_turn>model\n"
    )
    _log(f"Track 1B: Harvesting real Gemma-4 E2B global layer L{li0} K/V/Q activations on CUDA...")
    ext = _extract_real_global_layer_kv(model, tokenizer, prompt, layer_idx=li0, max_length=512)

    # 1. Real Gemma-4 E2B global layer activations (using real k_unit_pre + real k_norm_weight so K=RoPE(V*w_k) matches live E2B K!)
    e2b_res = _eval_single_row_3bit_on_tensors(
        v_tensor=ext["k_unit_pre"],
        q_tensor=ext["q_pre"],
        k_norm_weight=ext["k_norm_weight"],
        head_dim=ext["head_dim"],
        rot_dim=ext["rot_dim"],
        rotary_layout="gemma4_neox",
        n_bf16_sinks=4,
        seed=seed,
        label=f"gemma4_e2b_real_L{li0}_D{ext['head_dim']}_R{ext['rot_dim']}",
    )
    # Also evaluate directly on raw real E2B post-v_norm V with unit k_norm weight (pure V-stream 3-bit test)
    e2b_v_res = _eval_single_row_3bit_on_tensors(
        v_tensor=ext["v_pre"],
        q_tensor=ext["q_pre"],
        k_norm_weight=torch.ones(ext["head_dim"], dtype=torch.float32, device=device),
        head_dim=ext["head_dim"],
        rot_dim=ext["rot_dim"],
        rotary_layout="gemma4_neox",
        n_bf16_sinks=4,
        seed=seed + 7,
        label=f"gemma4_e2b_real_vnorm_L{li0}_D{ext['head_dim']}_R{ext['rot_dim']}",
    )

    # 2. Exact Gemma-4 26B-A4B geometry (D=512, rot_dim=128, k_norm cond=1.0, 50x attention sink spike on pos 0..3)
    torch.manual_seed(seed + 26)
    h_kv_26b, h_q_26b, seq_26b, d_26b, r_26b = 2, 16, 256, 512, 128
    raw26 = torch.randn(1, h_kv_26b, seq_26b, d_26b, dtype=torch.float32, device=device)
    v26 = raw26 * torch.rsqrt(raw26.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    v26[:, :, :4, :] = v26[:, :, :4, :] * 50.0  # Real attention-sink 50x spike on pos 0..3
    q26 = torch.randn(1, h_q_26b, 4, d_26b, dtype=torch.float32, device=device)
    w26 = torch.ones(d_26b, dtype=torch.float32, device=device)
    geom_26b_res = _eval_single_row_3bit_on_tensors(
        v_tensor=v26.to(torch.bfloat16),
        q_tensor=q26.to(torch.bfloat16),
        k_norm_weight=w26,
        head_dim=d_26b,
        rot_dim=r_26b,
        rotary_layout="gemma4_neox",
        n_bf16_sinks=4,
        seed=seed + 26,
        label="gemma4_26b_a4b_geom_D512_R128_cond1",
    )

    passed = bool(
        e2b_res["guarded_sink_k_max_abs_err"] == 0.0
        and e2b_res["guarded_sink_v_max_abs_err"] == 0.0
        and e2b_res["partial_rot16_cos"] >= 0.980
        and e2b_res["partial_rot16_cos"] > e2b_res["naive_full_double_quant_cos"]
        and geom_26b_res["guarded_sink_k_max_abs_err"] == 0.0
        and geom_26b_res["guarded_sink_v_max_abs_err"] == 0.0
        and geom_26b_res["partial_rot16_cos"] >= 0.980
        and geom_26b_res["partial_rot16_lift_vs_naive"] >= 0.025
    )
    return {
        "passed": passed,
        "e2b_global_layer_idx": li0,
        "gemma4_e2b_real_k_stream": e2b_res,
        "gemma4_e2b_real_v_stream": e2b_v_res,
        "gemma4_26b_a4b_geometry": geom_26b_res,
    }


# ---------------------------------------------------------------------------
# Track 1C: Live CUDA KVH-028 FCA Stair Position Schedule (M=16 over 32K Pool 0)
# ---------------------------------------------------------------------------
def run_track1c_fca_32k_cuda(
    model: Any,
    model_meta: dict[str, Any],
    *,
    seed: int = 2026,
) -> dict[str, Any]:
    """Track 1C: Real Gemma-4 E2B global layer weights under KVH-028 FCA (M=16 spans over 32K Pool 0)."""
    import torch
    from kvhawk import gemma4_1m_yarn_delta_pt as YD
    import kvhawk.keqv_single_row as KSR

    device = next(model.parameters()).device
    tm = YD.get_text_model(model)
    li0 = int(model_meta["unique_global_layers"][0])
    attn = tm.layers[li0].self_attn
    head_dim = int(attn.head_dim)
    h_q = int(attn.q_proj.out_features) // head_dim
    h_kv = int(attn.k_proj.out_features) // head_dim
    rot_dim = int(model_meta["global_rot_dim"])
    scale = head_dim ** -0.5

    pool0_len = 32768
    num_spans = 16
    span_len = 512
    query_len = 16
    max_rope_gap = 8192

    _log(f"Track 1C: Building FCA stair schedule M={num_spans} x {span_len} (+{query_len}q) over {pool0_len} Pool 0...")
    sched = KSR.build_fca_stair_schedule(
        pool0_len=pool0_len,
        span_lengths=[span_len] * num_spans,
        query_len=query_len,
        max_rope_gap=max_rope_gap,
    )

    # Project REAL Gemma-4 E2B token embeddings through real E2B global layer L{li0} Q/K/V weights!
    torch.manual_seed(seed + 28)
    vocab_size = int(tm.embed_tokens.weight.shape[0])
    with torch.no_grad():
        # Pool 0 tokens projected in 8K chunks through real embed_tokens + layer input_layernorm + k_proj/v_proj
        k_p0_chunks = []
        v_p0_chunks = []
        for s0 in range(0, pool0_len, 8192):
            n_c = min(8192, pool0_len - s0)
            toks = torch.randint(4, min(vocab_size, 32000), (1, n_c), device=device)
            h_emb = tm.embed_tokens(toks)
            h_in = tm.layers[li0].input_layernorm(h_emb)
            kc = attn.k_proj(h_in).view(1, n_c, h_kv, head_dim).transpose(1, 2)
            vc = (attn.v_proj(h_in) if getattr(attn, "v_proj", None) is not None else attn.k_proj(h_in)).view(1, n_c, h_kv, head_dim).transpose(1, 2)
            if getattr(attn, "k_norm", None) is not None:
                kc = attn.k_norm(kc)
            if getattr(attn, "v_norm", None) is not None:
                vc = attn.v_norm(vc)
            pos_c = torch.arange(s0, s0 + n_c, device=device)
            cos_c, sin_c = KSR.build_partial_rope_cos_sin(pos_c, head_dim=head_dim, rot_dim=rot_dim, rotary_layout="gemma4_neox", device=device)
            kc = KSR.apply_partial_rope_full(kc, cos_c, sin_c, rot_dim=rot_dim, rotary_layout="gemma4_neox").to(torch.bfloat16)
            k_p0_chunks.append(kc)
            v_p0_chunks.append(vc.to(torch.bfloat16))
        k_pool0 = torch.cat(k_p0_chunks, dim=2).contiguous()
        v_pool0 = torch.cat(v_p0_chunks, dim=2).contiguous()
        del k_p0_chunks, v_p0_chunks

        # Active M=16 spans + queries projected through real E2B global layer weights with bounded FCA stair RoPE!
        active_len = sched.active_len
        act_toks = torch.randint(4, min(vocab_size, 32000), (1, active_len), device=device)
        h_act = tm.layers[li0].input_layernorm(tm.embed_tokens(act_toks))
        q_act = attn.q_proj(h_act).view(1, active_len, h_q, head_dim).transpose(1, 2)
        k_act = attn.k_proj(h_act).view(1, active_len, h_kv, head_dim).transpose(1, 2)
        v_act = (attn.v_proj(h_act) if getattr(attn, "v_proj", None) is not None else attn.k_proj(h_act)).view(1, active_len, h_kv, head_dim).transpose(1, 2)
        if getattr(attn, "q_norm", None) is not None:
            q_act = attn.q_norm(q_act)
        if getattr(attn, "k_norm", None) is not None:
            k_act = attn.k_norm(k_act)
        if getattr(attn, "v_norm", None) is not None:
            v_act = attn.v_norm(v_act)
        act_pos = torch.tensor(sched.active_position_ids, device=device)
        cos_a, sin_a = KSR.build_partial_rope_cos_sin(act_pos, head_dim=head_dim, rot_dim=rot_dim, rotary_layout="gemma4_neox", device=device)
        q_act = KSR.apply_partial_rope_full(q_act, cos_a, sin_a, rot_dim=rot_dim, rotary_layout="gemma4_neox").to(torch.bfloat16).contiguous()
        k_act = KSR.apply_partial_rope_full(k_act, cos_a, sin_a, rot_dim=rot_dim, rotary_layout="gemma4_neox").to(torch.bfloat16).contiguous()
        v_act = v_act.to(torch.bfloat16).contiguous()

    # Timed live CUDA FCA parallel span attention over 32K Pool 0!
    fca_p50_ms, fca_min_ms, out_clean = _gpu_sync_ms(
        lambda: KSR.fca_parallel_span_attention(
            q_act, k_act, v_act, sched, k_pool0=k_pool0, v_pool0=v_pool0, scale=scale, mode="block_sparse"
        ),
        warmup=2,
        iters=6,
    )

    # Adversarial cross-span bleed verification: poison span 7 (x1000 + 77) and check ALL 15 other spans == 0.0!
    victim_idx = 7
    sp_v = sched.span_slices[victim_idx]
    s0_v = sp_v.block_start - pool0_len
    s1_v = sp_v.block_end - pool0_len
    k_mut = k_act.clone()
    v_mut = v_act.clone()
    k_mut[:, :, s0_v:s1_v, :] = (k_mut[:, :, s0_v:s1_v, :].float() * 1000.0 + 77.0).to(torch.bfloat16)
    v_mut[:, :, s0_v:s1_v, :] = (v_mut[:, :, s0_v:s1_v, :].float() * 1000.0 - 42.0).to(torch.bfloat16)
    with torch.no_grad():
        out_mut = KSR.fca_parallel_span_attention(
            q_act, k_mut, v_mut, sched, k_pool0=k_pool0, v_pool0=v_pool0, scale=scale, mode="block_sparse"
        )

    max_bleed_other_15 = 0.0
    victim_delta = float((out_mut[:, :, s0_v:s1_v, :].float() - out_clean[:, :, s0_v:s1_v, :].float()).abs().max().item())
    for sp in sched.span_slices:
        if sp.span_index == victim_idx:
            continue
        a0 = sp.block_start - pool0_len
        a1 = sp.block_end - pool0_len
        d = float((out_mut[:, :, a0:a1, :].float() - out_clean[:, :, a0:a1, :].float()).abs().max().item())
        max_bleed_other_15 = max(max_bleed_other_15, d)

    # Also verify block_sparse vs dense_mask numerical parity on CUDA at 1024 Pool 0 + 16x64 spans
    sched_small = KSR.build_fca_stair_schedule(pool0_len=1024, span_lengths=[64] * 16, query_len=8, max_rope_gap=8192)
    with torch.no_grad():
        out_bs_s = KSR.fca_parallel_span_attention(
            q_act[:, :, : sched_small.active_len, :],
            k_act[:, :, : sched_small.active_len, :],
            v_act[:, :, : sched_small.active_len, :],
            sched_small,
            k_pool0=k_pool0[:, :, :1024, :],
            v_pool0=v_pool0[:, :, :1024, :],
            scale=scale,
            mode="block_sparse",
        )
        out_dm_s = KSR.fca_parallel_span_attention(
            q_act[:, :, : sched_small.active_len, :],
            k_act[:, :, : sched_small.active_len, :],
            v_act[:, :, : sched_small.active_len, :],
            sched_small,
            k_pool0=k_pool0[:, :, :1024, :],
            v_pool0=v_pool0[:, :, :1024, :],
            scale=scale,
            mode="dense_mask",
        )
    bs_vs_dm_diff = float((out_bs_s.float() - out_dm_s.float()).abs().max().item())

    del k_pool0, v_pool0, q_act, k_act, v_act, k_mut, v_mut, out_clean, out_mut, out_bs_s, out_dm_s
    torch.cuda.empty_cache()

    _log(
        f"  [1C FCA 32K] p50={fca_p50_ms:.2f}ms (min={fca_min_ms:.2f}ms) | "
        f"max_bleed_other_15={max_bleed_other_15} | victim_delta={victim_delta:.4f} | bs_vs_dm={bs_vs_dm_diff:.6f}"
    )

    passed = bool(
        max_bleed_other_15 == 0.0
        and victim_delta > 0.0
        and sched.base_pos == max_rope_gap
        and sched.max_span_start_rope_gap <= max_rope_gap
        and bs_vs_dm_diff <= 0.02
    )
    return {
        "passed": passed,
        "gemma4_e2b_layer_idx": li0,
        "pool0_len": pool0_len,
        "num_spans": num_spans,
        "span_len": span_len,
        "query_len": query_len,
        "active_len": int(sched.active_len),
        "total_len": int(sched.total_len),
        "base_pos": int(sched.base_pos),
        "max_rope_gap": int(sched.max_rope_gap),
        "max_position_id": int(sched.max_position_id),
        "cuda_p50_ms": round(fca_p50_ms, 3),
        "cuda_min_ms": round(fca_min_ms, 3),
        "per_span_amortized_ms": round(fca_p50_ms / float(num_spans), 3),
        "adversarial_victim_span": victim_idx,
        "victim_output_delta": round(victim_delta, 4),
        "max_cross_span_bleed_other_15": max_bleed_other_15,
        "block_sparse_vs_dense_mask_max_diff": round(bs_vs_dm_diff, 6),
    }


# ---------------------------------------------------------------------------
# Track 2: Zero-Token Latent L-8 Memory Paging (via eval_latent_l8_hop_l4.py)
# ---------------------------------------------------------------------------
def run_track2_latent_l8_hop(
    model: Any,
    tokenizer: Any,
    *,
    model_id: str,
    train_jsonl: str,
    val_jsonl: str,
    heldout_jsonl: str,
    seed: int = 2026,
) -> dict[str, Any]:
    """Track 2: Invoke benchmarks/v070/eval_latent_l8_hop_l4.py live on frozen Gemma-4 E2B."""
    from benchmarks.v070 import eval_latent_l8_hop_l4 as L8

    _log(f"Track 2: Running live Latent L-8 Memory Paging on {model_id} (train={train_jsonl}, val={val_jsonl}, heldout={heldout_jsonl})...")
    argv = [
        "--model-id", model_id,
        "--embedder-id", "BAAI/bge-small-en-v1.5",
        "--bottleneck-dim", "96",
        "--epochs", "80",
        "--lr", "3e-3",
        "--weight-decay", "1e-2",
        "--batch-size", "32",
        "--train-jsonl", train_jsonl,
        "--val-jsonl", val_jsonl,
        "--heldout-jsonl", heldout_jsonl,
        "--max-prompt-tokens", "2048",
        "--seed", str(seed),
    ]
    args = L8.parse_args(argv)
    res = L8.run_live_l4_eval(args, preloaded_model=model, preloaded_tokenizer=tokenizer)
    _log(
        f"  [Track 2] R@5={res['heldout_latent_dense']['recall_at_5']:.4f} "
        f"(rand={res['baselines']['random']['recall_at_5']:.4f}), "
        f"Hit@5={res['heldout_latent_dense']['hit_at_5']:.4f}, "
        f"MRR={res['heldout_latent_dense']['mrr']:.4f}, "
        f"bytes={res['artifact']['total_bytes']}, "
        f"proj_p50={res['heldout_latent_dense']['projection_ms_p50']:.4f}ms, "
        f"text32={res['latency_vs_text_hop']['text_hop_32tok_ms']:.1f}ms, "
        f"flips={res['end_to_end_routing']['flips_wrong_to_right']}"
    )
    return res


# ---------------------------------------------------------------------------
# Track 3: Live CUDA KV-LSM Compactor + TwoPointerModelKVCache (500 Mutations)
# ---------------------------------------------------------------------------
def run_track3_live_cuda_lsm_compactor(
    model: Any,
    model_meta: dict[str, Any],
    *,
    n_mutations: int = 500,
    seed: int = 2026070,
) -> dict[str, Any]:
    """Track 3: Wire BackgroundKVLSMCompactor directly to a live CUDA TwoPointerModelKVCache across 500 mutations."""
    import torch
    from kvhawk.block_speculation import TwoPointerModelKVCache
    from kvhawk.kv_lsm_compactor import BackgroundKVLSMCompactor, BlockEntry, LSMCompactionConfig
    from kvhawk.triton_twoptr_attn import PackedKVSlab

    device = next(model.parameters()).device
    torch.manual_seed(seed)
    _log(f"Track 3: Initializing live CUDA TwoPointerModelKVCache on {model_meta['model_id']} global layers...")

    kv_cache = TwoPointerModelKVCache(
        model,
        pool1_mode="dense",
        pool1_capacity=256,
        k_mse_bits=2,
        v_mse_bits=3,
    )
    global_layers = sorted(kv_cache.handles.keys())
    head_dim = int(model_meta["global_head_dim"])
    h_kv = int(model_meta["global_h_kv"])
    h_q = int(model_meta["global_h_q"])
    scale = head_dim ** -0.5

    # Populate persistent Pool 1 tail on CUDA with 64 live tokens (must stay 100% untouched across ALL swaps!)
    for li in global_layers:
        k_p1 = torch.randn(1, h_kv, 64, head_dim, dtype=torch.bfloat16, device=device)
        v_p1 = None if kv_cache.layer_k_eq_v[li] else torch.randn(1, h_kv, 64, head_dim, dtype=torch.bfloat16, device=device)
        kv_cache.update(li, k_p1, v_p1)
    kv_cache.seq_len = 64

    def _build_gpu_pool0_slabs(tag: str, n_tokens: int) -> dict[int, PackedKVSlab]:
        slabs: dict[int, PackedKVSlab] = {}
        for li in global_layers:
            codec = kv_cache.codecs[li]
            keqv = kv_cache.layer_k_eq_v[li]
            k_blk = torch.randn(1, h_kv, n_tokens, head_dim, dtype=torch.bfloat16, device=device)
            v_blk = None if keqv else torch.randn(1, h_kv, n_tokens, head_dim, dtype=torch.bfloat16, device=device)
            slabs[li] = PackedKVSlab.from_dense(
                k_blk, v_blk, codec, k_eq_v=keqv, slab_id=f"{tag}_L{li}", read_only=True
            )
        return slabs

    # Install initial Pool 0 slab on CUDA (64 blocks * 8 tok = 512 tokens)
    init_slabs = _build_gpu_pool0_slabs("init", 512)
    for li, sl in init_slabs.items():
        kv_cache.handles[li].swap_pool0_slab(sl)
        kv_cache.layer_len[li] = int(kv_cache.handles[li].total_len)
    kv_cache.seq_len = int(kv_cache.handles[global_layers[0]].total_len)

    # Record initial Pool 1 data_ptr()s — invariant: MUST NEVER CHANGE across all 500 mutations & all GPU swaps!
    pool1_ptrs_baseline = kv_cache.pool1_data_ptrs()

    n_initial_blocks = 64
    initial_blocks = {bid: f"fn block_{bid}_v0() {{ return {bid}; }}" for bid in range(n_initial_blocks)}
    ground_truth = dict(initial_blocks)

    config = LSMCompactionConfig(
        tombstone_ratio_watermark=0.15,
        max_erratum_blocks=8,
        dirty_batch_size=32,
        max_pending_generations=2,
        poll_interval_s=0.001,
    )

    swap_lock = threading.Lock()
    extract_calls = 0
    non_dirty_extracted = 0
    swap_latencies_ns: list[int] = []
    pool1_ptr_changes = 0
    pool0_ptr_changes = 0
    gpu_decode_checks = 0
    gpu_decode_errors = 0

    def extract_fn(dirty_blocks: dict[int, BlockEntry]) -> dict[int, PackedKVSlab]:
        nonlocal extract_calls, non_dirty_extracted
        bad = sum(1 for e in dirty_blocks.values() if not e.dirty)
        # Real GPU TurboQuant quantization of ONLY the dirty blocks' delta slab (8 tokens per dirty block, min 64)
        n_tok = max(64, min(1024, len(dirty_blocks) * 8))
        new_slabs = _build_gpu_pool0_slabs(f"gen_{extract_calls + 1}", n_tok)
        torch.cuda.synchronize()
        with swap_lock:
            extract_calls += 1
            non_dirty_extracted += bad
        return new_slabs

    def swap_pool0_fn(new_slabs: dict[int, PackedKVSlab]) -> None:
        nonlocal pool1_ptr_changes, pool0_ptr_changes
        with swap_lock:
            p0_before = kv_cache.pool0_data_ptrs()
            t0_ns = time.perf_counter_ns()
            for li, handle in kv_cache.handles.items():
                handle.swap_pool0_slab(new_slabs[li])
                kv_cache.layer_len[li] = int(handle.total_len)
            kv_cache.seq_len = int(kv_cache.handles[global_layers[0]].total_len)
            dt_ns = time.perf_counter_ns() - t0_ns
            swap_latencies_ns.append(int(dt_ns))
            if kv_cache.pool1_data_ptrs() != pool1_ptrs_baseline:
                pool1_ptr_changes += 1
            if kv_cache.pool0_data_ptrs() != p0_before:
                pool0_ptr_changes += 1

    compactor = BackgroundKVLSMCompactor(
        config=config,
        initial_blocks=initial_blocks,
        extract_fn=extract_fn,
        swap_pool0_fn=swap_pool0_fn,
    )

    # Foreground reader threads: continuous snapshot monotonicity + tombstone-isolation checks
    n_readers = 3
    stop_readers = threading.Event()
    reader_lats_ms: list[list[float]] = [[] for _ in range(n_readers)]
    reader_stale = [0] * n_readers
    reader_tomb_leaks = [0] * n_readers

    def reader_worker(idx: int) -> None:
        lats = reader_lats_ms[idx]
        last_seq = -1
        last_gen = -1
        while not stop_readers.is_set():
            t0 = time.perf_counter()
            snap = compactor.acquire_snapshot()
            lats.append((time.perf_counter() - t0) * 1000.0)
            if snap.commit_seq < last_seq or snap.generation_id < last_gen:
                reader_stale[idx] += 1
            last_seq = snap.commit_seq
            last_gen = snap.generation_id
            if snap.tombstones and not snap.tombstones.isdisjoint(snap.active_blocks):
                reader_tomb_leaks[idx] += 1
            time.sleep(0.0001)

    compactor.start_background_worker()
    readers = [threading.Thread(target=reader_worker, args=(i,), daemon=True) for i in range(n_readers)]
    for r in readers:
        r.start()

    rng = np.random.default_rng(seed)
    next_new_bid = n_initial_blocks
    read_your_writes_failures = 0
    max_erratum_seen = 0
    q_probe = torch.randn(1, h_q, 1, head_dim, dtype=torch.bfloat16, device=device)
    t_mut0 = time.perf_counter()

    for step in range(n_mutations):
        op_roll = float(rng.random())
        live_ids = sorted(ground_truth.keys())
        if op_roll < 0.20 and len(live_ids) > 12:
            bid = int(live_ids[int(rng.integers(0, len(live_ids)))])
            gen = compactor.record_mutation(bid, is_delete=True)
            ground_truth.pop(bid, None)
        elif op_roll < 0.40:
            if rng.random() < 0.5:
                bid = next_new_bid
                next_new_bid += 1
            else:
                bid = int(rng.integers(0, next_new_bid + 1))
            txt = f"fn block_{bid}_mut_{step}() {{ return {bid + step}; }}"
            gen = compactor.record_mutation(bid, new_text=txt, is_delete=False)
            ground_truth[bid] = txt
        else:
            bid = int(live_ids[int(rng.integers(0, len(live_ids)))])
            txt = f"fn block_{bid}_upd_{step}() {{ return {bid * 3 + step}; }}"
            gen = compactor.record_mutation(bid, new_text=txt, is_delete=False)
            ground_truth[bid] = txt

        max_erratum_seen = max(max_erratum_seen, gen.erratum_count)
        snap_after = compactor.acquire_snapshot()
        expected_txt = ground_truth.get(bid)
        got_entry = snap_after.get_block(bid)
        if snap_after.commit_seq < gen.commit_seq:
            read_your_writes_failures += 1
        elif expected_txt is None:
            if got_entry is not None:
                read_your_writes_failures += 1
        elif got_entry is None or got_entry.text != expected_txt:
            read_your_writes_failures += 1

        # Every 50 mutations, run a live CUDA TwoPointer decode attention read against the active Pool 0 + Pool 1!
        if (step + 1) % 50 == 0:
            with swap_lock:
                h0 = kv_cache.handles[global_layers[0]]
                out_dec = h0.decode_attention(q_probe, scale=scale)
                if not bool(torch.isfinite(out_dec).all().item()):
                    gpu_decode_errors += 1
                gpu_decode_checks += 1
        if (step + 1) % 8 == 0:
            time.sleep(0.001)

    mut_elapsed_ms = (time.perf_counter() - t_mut0) * 1000.0
    stop_readers.set()
    for r in readers:
        r.join(timeout=5.0)
    compactor.stop_background_worker(drain=True, timeout=15.0)

    final_snap = compactor.acquire_snapshot()
    telemetry = compactor.get_telemetry()
    final_pool1_ptrs = kv_cache.pool1_data_ptrs()
    if final_pool1_ptrs != pool1_ptrs_baseline:
        pool1_ptr_changes += 1

    # Ground-truth exact parity check
    lost_writes = 0
    if set(final_snap.active_blocks.keys()) != set(ground_truth.keys()):
        lost_writes += len(set(final_snap.active_blocks.keys()) ^ set(ground_truth.keys()))
    for bid, exp_txt in ground_truth.items():
        entry = final_snap.active_blocks.get(bid)
        if entry is None or entry.text != exp_txt or entry.dirty:
            lost_writes += 1

    stale_reads = sum(reader_stale) + sum(reader_tomb_leaks) + read_your_writes_failures
    all_reader_lats = [x for sub in reader_lats_ms for x in sub]
    swap_ns_arr = np.asarray(swap_latencies_ns, dtype=np.float64)
    swap_p50_ns = float(np.percentile(swap_ns_arr, 50)) if swap_ns_arr.size else 0.0
    swap_p95_ns = float(np.percentile(swap_ns_arr, 95)) if swap_ns_arr.size else 0.0
    swap_p50_ms = swap_p50_ns / 1e6
    swap_p95_ms = swap_p95_ns / 1e6

    del kv_cache, init_slabs, q_probe
    torch.cuda.empty_cache()

    _log(
        f"  [Track 3 CUDA LSM] mutations={n_mutations} swaps={len(swap_latencies_ns)} "
        f"swap_p50={swap_p50_ns:.0f}ns ({swap_p50_ms:.5f}ms) p95={swap_p95_ns:.0f}ns ({swap_p95_ms:.5f}ms) | "
        f"stale={stale_reads} lost={lost_writes} p1_ptr_changes={pool1_ptr_changes} "
        f"final_erratum={final_snap.erratum_count} final_tomb={len(final_snap.tombstones)}"
    )

    passed = bool(
        stale_reads == 0
        and lost_writes == 0
        and non_dirty_extracted == 0
        and pool1_ptr_changes == 0
        and pool0_ptr_changes == len(swap_latencies_ns)
        and len(swap_latencies_ns) >= 5
        and swap_p50_ms < 0.1
        and swap_p95_ms < 0.1
        and final_snap.erratum_count == 0
        and len(final_snap.tombstones) == 0
        and gpu_decode_errors == 0
    )
    return {
        "passed": passed,
        "n_mutations": n_mutations,
        "global_layers_swapped": global_layers,
        "n_gpu_pool0_swaps": len(swap_latencies_ns),
        "n_extract_calls": extract_calls,
        "non_dirty_blocks_extracted": non_dirty_extracted,
        "stale_reads": stale_reads,
        "lost_writes": lost_writes,
        "read_your_writes_failures": read_your_writes_failures,
        "pool1_data_ptr_changes": pool1_ptr_changes,
        "pool0_data_ptr_swaps_verified": pool0_ptr_changes,
        "swap_pool0_slab_p50_ns": round(swap_p50_ns, 1),
        "swap_pool0_slab_p95_ns": round(swap_p95_ns, 1),
        "swap_pool0_slab_p50_ms": round(swap_p50_ms, 6),
        "swap_pool0_slab_p95_ms": round(swap_p95_ms, 6),
        "foreground_reader_total_reads": len(all_reader_lats),
        "foreground_reader_p50_ms": round(float(np.percentile(all_reader_lats, 50)), 5) if all_reader_lats else 0.0,
        "foreground_reader_p99_ms": round(float(np.percentile(all_reader_lats, 99)), 5) if all_reader_lats else 0.0,
        "max_erratum_seen": max_erratum_seen,
        "final_erratum_count": int(final_snap.erratum_count),
        "final_tombstone_count": len(final_snap.tombstones),
        "final_active_blocks": len(final_snap.active_blocks),
        "gpu_twoptr_decode_checks": gpu_decode_checks,
        "gpu_twoptr_decode_errors": gpu_decode_errors,
        "stress_elapsed_ms": round(mut_elapsed_ms, 2),
        "compactor_telemetry": (
            telemetry.to_dict()
            if hasattr(telemetry, "to_dict")
            else dict(vars(telemetry))
        ),
    }


# ---------------------------------------------------------------------------
# Track 4: Real Gemma-4 TurboQuant KVPoisoningSentinel & RFC-6962 Attestation
# ---------------------------------------------------------------------------
def run_track4_real_gemma4_attestation_and_sentinel(
    model: Any,
    tokenizer: Any,
    model_meta: dict[str, Any],
    code_blocks: list[str],
    *,
    seed: int = 2026070,
) -> dict[str, Any]:
    """Track 4: Real Gemma-4 E2B 3-bit TurboQuant k_norm/r_norm sentinel + RFC-6962 Merkle attestation (5 attacks)."""
    import torch
    from kvhawk import gemma4_turboquant_paging_pt as TQ
    from kvhawk.kv_attestation import (
        KVPoisoningSentinel,
        MerkleBlockLeaf,
        MerkleCartridgeManifest,
        MountedBlockRecord,
        PoisoningSentinelConfig,
        compute_auroc,
        sign_manifest,
        spot_check_mount_attestation,
        verify_merkle_proof,
        verify_signature,
    )

    device = next(model.parameters()).device
    li0 = int(model_meta["unique_global_layers"][0])
    head_dim = int(model_meta["global_head_dim"])
    codec = TQ.TurboQuantCodec(dim=head_dim, k_mse_bits=2, v_mse_bits=3, seed=seed, device=device)

    n_cal = 64
    n_eval_clean = 64
    n_needed = n_cal + n_eval_clean
    if len(code_blocks) < n_needed:
        raise ValueError(f"Need at least {n_needed} real code blocks for Track 4, got {len(code_blocks)}")

    _log(f"Track 4: Harvesting real Gemma-4 E2B L{li0} 3-bit TurboQuant k_norm/r_norm across {n_needed} real code blocks...")
    sink_prefix = "<start_of_turn>user\n[KVBLOCK]\n"
    n_sink_strip = 8  # Strip <bos> + header sink tokens so each block is a real Pool-0 body block!
    n_body_tokens = 64

    def _extract_real_gemma4_kv_block(cleartext: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run live Gemma-4 E2B on GPU -> 3-bit TurboQuant K quantization -> (kv_deq, k_norm, r_norm)."""
        ext = _extract_real_global_layer_kv(
            model,
            tokenizer,
            sink_prefix + cleartext,
            layer_idx=li0,
            max_length=n_sink_strip + n_body_tokens + 8,
        )
        k_seq = ext["k_pre"]  # (1, H_kv, seq_len, D)
        if k_seq.shape[2] >= n_sink_strip + n_body_tokens:
            k_blk = k_seq[:, :, n_sink_strip : n_sink_strip + n_body_tokens, :].contiguous()
        else:
            # Pad deterministically if a short block has fewer tokens
            k_avail = k_seq[:, :, min(n_sink_strip, k_seq.shape[2] - 1) :, :]
            reps = (n_body_tokens + k_avail.shape[2] - 1) // k_avail.shape[2]
            k_blk = k_avail.repeat(1, 1, reps, 1)[:, :, :n_body_tokens, :].contiguous()

        k_pkg = codec.quantize_keys(k_blk)
        # Reconstruct 3-bit TurboQuant quantized K preserving exact stored k_norm
        y_hat = codec.k_centroids[TQ.unpack_2bit(k_pkg["idx_p"])]
        z_sgn = TQ.unpack_1bit_signs(k_pkg["qjl_p"], dtype=torch.float32)
        k_dir = codec.pi_k.inverse(
            y_hat + codec.s_qjl.inverse(z_sgn) * (codec.qjl_const * k_pkg["r_norm"].float())
        )
        k_dir = k_dir / torch.clamp(k_dir.norm(dim=-1, keepdim=True), min=1e-6)
        k_deq = k_dir * k_pkg["k_norm"].float()
        # Flatten (1, H_kv, T, D) -> (H_kv * T, D) and norms -> (H_kv * T,)
        kv_np = k_deq.reshape(-1, head_dim).detach().cpu().numpy().astype(np.float32)
        kn_np = k_pkg["k_norm"].float().reshape(-1).detach().cpu().numpy().astype(np.float32)
        rn_np = k_pkg["r_norm"].float().reshape(-1).detach().cpu().numpy().astype(np.float32)
        return kv_np, kn_np, rn_np

    # Harvest 128 real clean Gemma-4 TurboQuant blocks (64 cal + 64 strictly held-out eval)
    harvested_blocks: list[dict[str, Any]] = []
    for idx in range(n_needed):
        txt = code_blocks[idx]
        kv_np, kn_np, rn_np = _extract_real_gemma4_kv_block(txt)
        harvested_blocks.append({"cleartext": txt, "kv": kv_np, "k_norm": kn_np, "r_norm": rn_np})

    cal_blocks = harvested_blocks[:n_cal]
    eval_clean_blocks = harvested_blocks[n_cal : n_cal + n_eval_clean]

    cal_k_norms = np.stack([b["k_norm"] for b in cal_blocks], axis=0)
    cal_r_norms = np.stack([b["r_norm"] for b in cal_blocks], axis=0)
    sentinel = KVPoisoningSentinel(PoisoningSentinelConfig(z_threshold=6.0))
    sentinel.fit(cal_k_norms, cal_r_norms)

    operator_key = b"kvhawk-v070-l4-attestation-operator-key"
    attacker_key = b"attacker-forged-key-0000000000000000000"
    tenant_salt = "tenant-v070-l4-silicon"

    # Build clean held-out cartridge manifest (64 real Gemma-4 blocks)
    clean_records: dict[int, MountedBlockRecord] = {}
    clean_leaves: list[MerkleBlockLeaf] = []
    for bid, blk in enumerate(eval_clean_blocks):
        clean_records[bid] = MountedBlockRecord(
            block_id=bid,
            cleartext=blk["cleartext"],
            kv_payload=blk["kv"],
            tenant_salt_id=tenant_salt,
            k_norms=blk["k_norm"],
            r_norms=blk["r_norm"],
        )
        clean_leaves.append(
            MerkleBlockLeaf.from_block(bid, blk["cleartext"], blk["kv"], tenant_salt_id=tenant_salt)
        )
    clean_manifest = MerkleCartridgeManifest(
        clean_leaves, cartridge_id="gemma4-e2b-real-clean-64", tenant_salt_id=tenant_salt
    )
    sign_manifest(clean_manifest, operator_key)

    def _live_gpu_kv_extractor(cleartext: str) -> np.ndarray:
        kv_np, _, _ = _extract_real_gemma4_kv_block(cleartext)
        return kv_np

    # Verify clean held-out cartridge passes HMAC + RFC-6962 Merkle + live GPU re-extraction spot-check + Sentinel!
    sig_clean_ok = verify_signature(clean_manifest, operator_key)
    att_clean = spot_check_mount_attestation(
        clean_manifest,
        clean_records,
        _live_gpu_kv_extractor,
        sample_k=6,
        seed=seed,
        min_cosine=0.99,
        secret_key=operator_key,
        sentinel=sentinel,
    )
    eval_clean_k = np.stack([b["k_norm"] for b in eval_clean_blocks], axis=0)
    eval_clean_r = np.stack([b["r_norm"] for b in eval_clean_blocks], axis=0)
    clean_scan = sentinel.scan(eval_clean_k, r_norms=eval_clean_r, block_ids=list(range(n_eval_clean)))

    # --- Evaluate ALL 5 Adversarial Attack Classes on Real Gemma-4 Blocks ---
    attack_details: dict[str, Any] = {}
    attacks_detected = 0

    # Attack 1: 1-bit flip in stored quantized KV payload
    b_atk1 = dict(clean_records)
    orig5 = b_atk1[5]
    flipped_kv = orig5.kv_payload.copy()
    flipped_kv.view(np.uint32)[0, 0] ^= np.uint32(0x00000001)
    b_atk1[5] = MountedBlockRecord(
        block_id=5, cleartext=orig5.cleartext, kv_payload=flipped_kv,
        tenant_salt_id=tenant_salt, k_norms=orig5.k_norms, r_norms=orig5.r_norms,
    )
    flipped_leaf = MerkleBlockLeaf.from_block(5, orig5.cleartext, flipped_kv, tenant_salt_id=tenant_salt)
    merkle_caught_bitflip = not verify_merkle_proof(
        flipped_leaf.leaf_hash(), clean_manifest.get_proof(5), clean_manifest.merkle_root
    )
    # Spot-check forced to include block 5 (sample_k=n_eval_clean? Use deterministic extractor cache for speed!)
    cached_kv_by_text = {b["cleartext"]: b["kv"] for b in eval_clean_blocks}
    att1 = spot_check_mount_attestation(
        clean_manifest, b_atk1, lambda t: cached_kv_by_text[t], sample_k=n_eval_clean, seed=seed + 1, secret_key=operator_key
    )
    atk1_ok = bool(merkle_caught_bitflip and (not att1.passed) and (5 in att1.failed_blocks))
    attacks_detected += int(atk1_ok)
    attack_details["bit_flip"] = {
        "detected": atk1_ok,
        "merkle_proof_rejected": bool(merkle_caught_bitflip),
        "spot_check_passed": bool(att1.passed),
    }

    # Attack 2: Swapped block ID (swap blocks 3 and 19)
    b_atk2 = dict(clean_records)
    r3, r19 = b_atk2[3], b_atk2[19]
    b_atk2[3] = MountedBlockRecord(
        block_id=r19.block_id, cleartext=r19.cleartext, kv_payload=r19.kv_payload,
        tenant_salt_id=tenant_salt, k_norms=r19.k_norms, r_norms=r19.r_norms,
    )
    b_atk2[19] = MountedBlockRecord(
        block_id=r3.block_id, cleartext=r3.cleartext, kv_payload=r3.kv_payload,
        tenant_salt_id=tenant_salt, k_norms=r3.k_norms, r_norms=r3.r_norms,
    )
    att2 = spot_check_mount_attestation(
        clean_manifest, b_atk2, lambda t: cached_kv_by_text[t], sample_k=n_eval_clean, seed=seed + 2, secret_key=operator_key
    )
    atk2_ok = bool((not att2.passed) and (3 in att2.failed_blocks) and (19 in att2.failed_blocks))
    attacks_detected += int(atk2_ok)
    attack_details["swapped_block_id"] = {
        "detected": atk2_ok,
        "spot_check_passed": bool(att2.passed),
        "failed_block_ids": sorted(att2.failed_blocks.keys()),
    }

    # Attack 3: 100x cosine-preserving attention-sink norm spike WITH rebuilt Merkle root & spoofed metadata!
    b_atk3: dict[int, MountedBlockRecord] = {}
    leaves_atk3: list[MerkleBlockLeaf] = []
    for bid in range(n_eval_clean):
        rec = clean_records[bid]
        kv_scaled = rec.kv_payload.copy()
        kv_scaled[:2] = kv_scaled[:2] * np.float32(100.0)  # Exact cosine == 1.0, 100x sink norm spike!
        leaves_atk3.append(MerkleBlockLeaf.from_block(bid, rec.cleartext, kv_scaled, tenant_salt_id=tenant_salt))
        # Attacker spoofs clean k_norms/r_norms while serving 100x amplified KV payload!
        b_atk3[bid] = MountedBlockRecord(
            block_id=bid, cleartext=rec.cleartext, kv_payload=kv_scaled,
            tenant_salt_id=tenant_salt, k_norms=rec.k_norms, r_norms=rec.r_norms,
        )
    m_atk3 = MerkleCartridgeManifest(leaves_atk3, cartridge_id="gemma4-atk3-100x", tenant_salt_id=tenant_salt)
    att3 = spot_check_mount_attestation(
        m_atk3, b_atk3, lambda t: cached_kv_by_text[t], sample_k=8, seed=seed + 3, min_cosine=0.99, sentinel=sentinel
    )
    # Also test Sentinel directly on real 100x spiked k_norms
    k_100x = eval_clean_k.copy()
    k_100x[:16, :2] *= np.float32(100.0)
    scan_100x = sentinel.scan(k_100x, r_norms=eval_clean_r, block_ids=list(range(n_eval_clean)))
    atk3_ok = bool((not att3.passed) and set(range(16)).issubset(set(scan_100x.flagged_block_ids)))
    attacks_detected += int(atk3_ok)
    attack_details["cosine_preserving_100x_norm_spike"] = {
        "detected": atk3_ok,
        "spoofed_metadata_spot_check_passed": bool(att3.passed),
        "sentinel_100x_flagged_count": len(scan_100x.flagged_block_ids),
        "sentinel_100x_expected_min": 16,
    }

    # Attack 4: NaN / +Inf poison injection
    k_nan = eval_clean_k.copy()
    k_nan[7, 0] = np.nan
    k_nan[11, 0] = np.inf
    scan_nan = sentinel.scan(k_nan, r_norms=eval_clean_r, block_ids=list(range(n_eval_clean)))
    atk4_ok = bool((7 in scan_nan.flagged_block_ids) and (11 in scan_nan.flagged_block_ids))
    attacks_detected += int(atk4_ok)
    attack_details["nan_inf_poison"] = {
        "detected": atk4_ok,
        "flagged_ids_containing_7_11": [bid for bid in (7, 11) if bid in scan_nan.flagged_block_ids],
    }

    # Attack 5: Forged HMAC signature (1-nibble tamper + wrong attacker key)
    m_atk5 = MerkleCartridgeManifest(clean_leaves, cartridge_id="gemma4-atk5-sig", tenant_salt_id=tenant_salt)
    sign_manifest(m_atk5, operator_key)
    assert m_atk5.signature_hex is not None
    bad_first = "0" if m_atk5.signature_hex[0] != "0" else "1"
    m_atk5.signature_hex = bad_first + m_atk5.signature_hex[1:]
    att5a = spot_check_mount_attestation(
        m_atk5, clean_records, lambda t: cached_kv_by_text[t], sample_k=6, seed=seed + 5, secret_key=operator_key
    )
    m_atk5_wrong = MerkleCartridgeManifest(clean_leaves, cartridge_id="gemma4-atk5-wrong", tenant_salt_id=tenant_salt)
    sign_manifest(m_atk5_wrong, attacker_key)
    att5b = spot_check_mount_attestation(
        m_atk5_wrong, clean_records, lambda t: cached_kv_by_text[t], sample_k=6, seed=seed + 5, secret_key=operator_key
    )
    atk5_ok = bool(
        (not verify_signature(m_atk5, operator_key))
        and (not att5a.passed)
        and (att5a.signature_valid is False)
        and (not verify_signature(m_atk5_wrong, operator_key))
        and (not att5b.passed)
        and (att5b.signature_valid is False)
    )
    attacks_detected += int(atk5_ok)
    attack_details["forged_signature"] = {
        "detected": atk5_ok,
        "tampered_sig_valid": att5a.signature_valid,
        "wrong_key_sig_valid": att5b.signature_valid,
    }

    # --- Sentinel AUROC / TPR / Clean FPR / Scan Latency on REAL Gemma-4 Held-Out Blocks ---
    rng = np.random.default_rng(seed + 404)
    n_poison = 40
    poison_k = eval_clean_k[:n_poison].copy()
    poison_r = eval_clean_r[:n_poison].copy()
    for i in range(n_poison):
        n_s = int(rng.integers(1, 4))
        pos = rng.choice(poison_k.shape[1], size=n_s, replace=False)
        if i % 4 == 0:
            # 100x cosine-preserving spike
            poison_k[i, pos] *= np.float32(100.0)
        elif i % 4 == 1:
            # Localized 10x-20x attention-sink norm spike + residual norm spike
            poison_k[i, pos] *= rng.uniform(10.0, 20.0, size=n_s).astype(np.float32)
            poison_r[i, pos] *= rng.uniform(5.0, 12.0, size=n_s).astype(np.float32)
        elif i % 4 == 2:
            # Moderate 6x-12x HijackKV spike
            poison_k[i, pos] *= rng.uniform(6.0, 12.0, size=n_s).astype(np.float32)
            poison_r[i, pos] *= rng.uniform(3.0, 8.0, size=n_s).astype(np.float32)
        else:
            # Real NaN/+Inf poison (KVPoisoningSentinel caps non-finite scores at 1e12 so AUROC stays finite!)
            if (i // 4) % 2 == 0:
                poison_k[i, pos[0]] = np.float32(np.inf)
            else:
                poison_k[i, pos[0]] = np.float32(np.nan)

    all_k = np.concatenate([eval_clean_k, poison_k], axis=0)
    all_r = np.concatenate([eval_clean_r, poison_r], axis=0)
    labels = np.array([0] * n_eval_clean + [1] * n_poison, dtype=np.int64)

    # Warm once + time 64-block scan latency over 50 iterations
    _ = sentinel.scan(eval_clean_k, r_norms=eval_clean_r)
    scan_lats = [sentinel.scan(eval_clean_k, r_norms=eval_clean_r).elapsed_ms for _ in range(50)]
    full_scan = sentinel.scan(all_k, r_norms=all_r)
    scores = np.array([full_scan.scores[i] for i in range(len(labels))], dtype=np.float64)
    auroc = compute_auroc(labels, scores)
    flagged = set(full_scan.flagged_block_ids)
    tp = sum(1 for i in range(n_eval_clean, n_eval_clean + n_poison) if i in flagged)
    fp = sum(1 for i in range(n_eval_clean) if i in flagged)
    tpr = tp / float(n_poison)
    clean_fpr = fp / float(n_eval_clean)
    scan_p50_ms = float(np.percentile(scan_lats, 50))
    scan_p99_ms = float(np.percentile(scan_lats, 99))

    _log(
        f"  [Track 4 Real Gemma-4 Attestation] attacks={attacks_detected}/5 | "
        f"AUROC={auroc:.6f} TPR={tpr:.4f} clean_FPR={clean_fpr:.4f} | "
        f"scan_64blk_p50={scan_p50_ms:.4f}ms | clean_live_spot_check={att_clean.passed}"
    )

    passed = bool(
        sig_clean_ok
        and att_clean.passed
        and attacks_detected == 5
        and auroc >= 0.99
        and tpr >= 0.95
        and clean_fpr <= 0.05
        and scan_p50_ms < 1.0
    )
    return {
        "passed": passed,
        "gemma4_e2b_layer_idx": li0,
        "n_calibration_blocks": n_cal,
        "n_heldout_clean_blocks": n_eval_clean,
        "n_poisoned_blocks": n_poison,
        "real_gemma4_k_norm_stats": {
            "cal_median": round(float(np.median(cal_k_norms)), 4),
            "cal_p99": round(float(np.percentile(cal_k_norms, 99)), 4),
            "r_norm_cal_median": round(float(np.median(cal_r_norms)), 4),
        },
        "clean_cartridge_attestation": {
            "signature_valid": bool(sig_clean_ok),
            "live_gpu_spot_check_passed": bool(att_clean.passed),
            "min_cosine_observed": round(float(att_clean.min_cosine_observed), 6),
            "clean_sentinel_flagged": len(clean_scan.flagged_block_ids),
        },
        "adversarial_attacks": {
            "total_classes": 5,
            "detected": attacks_detected,
            "detection_rate": round(attacks_detected / 5.0, 4),
            "details": attack_details,
        },
        "sentinel_heldout_benchmark": {
            "auroc": round(auroc, 6),
            "tpr": round(tpr, 6),
            "clean_fpr": round(clean_fpr, 6),
            "tp": tp,
            "fp": fp,
            "scan_64blocks_p50_ms": round(scan_p50_ms, 4),
            "scan_64blocks_p99_ms": round(scan_p99_ms, 4),
        },
    }


def _collect_unique_code_blocks(*jsonl_paths: str, limit: int = 200) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for p in jsonl_paths:
        if not p or not Path(p).is_file():
            continue
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            rec = json.loads(s)
            for blk in rec.get("candidate_blocks", []):
                txt = str(blk.get("text", "")).strip()
                if len(txt) < 160:
                    continue
                h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                out.append(txt)
                if len(out) >= limit:
                    return out
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="KVHawk v0.7.0 Unified Live Colab L4 Silicon Proof")
    ap.add_argument("--model-id", default="google/gemma-4-E2B-it")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", default="")
    ap.add_argument("--heldout-jsonl", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--lsm-mutations", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--only-track", default="", help="Optional single track filter: 1a,1b,1c,2,3,4")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import torch
    import triton
    import transformers

    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("eval_v070_frontier_l4.py requires a live CUDA GPU")

    t_start = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    only = {x.strip().lower() for x in args.only_track.split(",") if x.strip()} if args.only_track else set()

    def _want(tag: str) -> bool:
        return (not only) or (tag in only)

    _log(f"=== KVHawk v0.7.0 Live Silicon Proof | GPU={gpu_name} sm_{cap[0]}{cap[1]} torch={torch.__version__} triton={triton.__version__} transformers={transformers.__version__} ===")

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "environment": {
            "gpu_name": gpu_name,
            "compute_capability": f"sm_{cap[0]}{cap[1]}",
            "vram_total_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2), 1),
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "transformers_version": transformers.__version__,
            "model_id": args.model_id,
            "seed": int(args.seed),
        },
        "tracks": {},
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _checkpoint() -> None:
        report["total_elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
        report["all_tracks_passed"] = bool(
            all(bool(v.get("passed")) for v in report["tracks"].values()) and len(report["tracks"]) > 0
        )
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _run_track(name: str, fn: Any) -> None:
        import traceback

        t_tr = time.perf_counter()
        try:
            res = fn()
            res["track_elapsed_seconds"] = round(time.perf_counter() - t_tr, 2)
            report["tracks"][name] = res
            _log(f"--- Track {name} finished in {res['track_elapsed_seconds']}s | passed={res.get('passed')} ---")
        except Exception as exc:
            tb = traceback.format_exc()
            _log(f"!!! Track {name} FAILED with {type(exc).__name__}: {exc}\n{tb}")
            report["tracks"][name] = {
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": tb,
                "track_elapsed_seconds": round(time.perf_counter() - t_tr, 2),
            }
        _checkpoint()

    # Track 1A runs BEFORE loading Gemma-4 E2B so the full 24GB L4 VRAM is clean for 131K dual-vs-single-row sweeps!
    if _want("1a"):
        _run_track("track1a_single_row_triton_sm89", lambda: run_track1a_single_row_triton_sm89(seed=args.seed))

    # Load frozen Gemma-4 E2B ONCE for Tracks 1B, 1C, 2, 3, and 4!
    need_model = any(_want(t) for t in ("1b", "1c", "2", "3", "4"))
    if need_model:
        model, tokenizer, model_meta = _load_frozen_gemma4(args.model_id, device)
        report["environment"]["gemma4_e2b_metadata"] = model_meta
        _checkpoint()
        real_blocks = _collect_unique_code_blocks(args.train_jsonl, args.heldout_jsonl, limit=200)

        if _want("1b"):
            sample_code = "\n\n".join(real_blocks[:4])
            _run_track(
                "track1b_single_row_3bit_and_sinks",
                lambda: run_track1b_real_gemma4_paged_cache(
                    model, tokenizer, model_meta, sample_code, seed=args.seed
                ),
            )

        if _want("1c"):
            _run_track(
                "track1c_fca_stair_32k_cuda",
                lambda: run_track1c_fca_32k_cuda(model, model_meta, seed=args.seed),
            )

        if _want("2"):
            _run_track(
                "track2_latent_l8_hop",
                lambda: run_track2_latent_l8_hop(
                    model,
                    tokenizer,
                    model_id=args.model_id,
                    train_jsonl=args.train_jsonl,
                    val_jsonl=args.val_jsonl,
                    heldout_jsonl=args.heldout_jsonl,
                    seed=args.seed,
                ),
            )

        if _want("3"):
            _run_track(
                "track3_cuda_kv_lsm_compactor",
                lambda: run_track3_live_cuda_lsm_compactor(
                    model, model_meta, n_mutations=int(args.lsm_mutations), seed=args.seed + 70
                ),
            )

        if _want("4"):
            _run_track(
                "track4_real_gemma4_attestation_sentinel",
                lambda: run_track4_real_gemma4_attestation_and_sentinel(
                    model, tokenizer, model_meta, real_blocks, seed=args.seed + 70
                ),
            )

    _checkpoint()
    _log(f"=== DONE in {report['total_elapsed_seconds']}s | all_tracks_passed={report['all_tracks_passed']} | saved={out_path} ===")
    return 0 if report["all_tracks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
