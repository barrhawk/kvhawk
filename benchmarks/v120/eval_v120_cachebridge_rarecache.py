#!/usr/bin/env python3
"""KVHawk v1.2.0 Live GPU Benchmark — CacheBridge (KVH-292) + RaReCache (KVH-291).

Evaluates Cross-Model Teleportation 2.0 across a >=13x parameter gap
(default: `Qwen/Qwen3-0.6B` [0.60B] -> `Qwen/Qwen3-8B` [8.19B], 13.7x gap)
on >=16 long-context (4K-8K) coding/needle QA tasks across 4 arms:
  - Arm 1: Full target-model BF16 prefill (gold accuracy, full TTFT).
  - Arm 2: Dense global linear ridge mapper (Play 2 baseline, 0% recompute).
  - Arm 3: CacheBridge Head-Local Fused-Fit + Attn-Repair (0% recompute).
  - Arm 4: CacheBridge + RaReCache Rank-Disagreement Selective Recompute
           (15%-25% tokens) + 3-Bit `.kvimage` quantization.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

# Ensure kvhawk is importable
SCRIPT_DIR = Path(__file__).resolve().parent
_cands = [Path("/tmp/kvhawk_src")]
if len(SCRIPT_DIR.parents) > 1:
    _cands.append(SCRIPT_DIR.parents[1] / "src")
for cand in _cands:
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from kvhawk.cachebridge_rarecache import (
    CacheBridgeSpec,
    HeadLocalFusedFitMapper,
    RaReCacheConfig,
    RaReCacheSelector,
    proportional_layer_map,
)


# ---------------------------------------------------------------------------
# Cache Compatibility Helpers (transformers 4.4x - 5.x)
# ---------------------------------------------------------------------------
def extract_kv_from_cache(past_kv: Any) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Return `(keys, values)` lists of `[B, H_kv, T, D]` tensors across transformers versions."""
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        return list(past_kv.key_cache), list(past_kv.value_cache)
    if hasattr(past_kv, "layers"):
        ks = [layer.keys for layer in past_kv.layers]
        vs = [layer.values for layer in past_kv.layers]
        return ks, vs
    # Legacy tuple of (k, v)
    return [kv[0] for kv in past_kv], [kv[1] for kv in past_kv]


def build_dynamic_cache(keys: list[torch.Tensor], values: list[torch.Tensor]) -> DynamicCache:
    """Construct a DynamicCache compatible with transformers 4.4x and 5.x."""
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(zip(keys, values)):
        cache.update(k, v, layer_idx)
    return cache


def get_rope_theta(model: Any) -> float:
    cfg = model.config
    if hasattr(cfg, "rope_theta") and cfg.rope_theta is not None:
        return float(cfg.rope_theta)
    if hasattr(cfg, "rope_parameters") and isinstance(cfg.rope_parameters, dict):
        if "rope_theta" in cfg.rope_parameters:
            return float(cfg.rope_parameters["rope_theta"])
    return 1_000_000.0


# ---------------------------------------------------------------------------
# GPU RoPE & 3-Bit Groupwise Quantization
# ---------------------------------------------------------------------------
def build_rope_cos_sin_torch(
    positions: torch.Tensor, head_dim: int, rope_theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = positions.to(device=device, dtype=torch.float32).reshape(-1)
    inv_freq = 1.0 / (
        float(rope_theta)
        ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim))
    )
    angles = torch.outer(pos, inv_freq)  # [T, D/2]
    return torch.cos(angles), torch.sin(angles)


def rotate_half_rope_torch(
    keys: torch.Tensor,  # [T, H, D] or [B, H, T, D]
    positions: torch.Tensor,
    rope_theta: float,
    *,
    inverse: bool,
    cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    orig_dtype = keys.dtype
    x = keys.float()
    d = x.shape[-1]
    half = d // 2
    if cos_sin is None:
        cos, sin = build_rope_cos_sin_torch(positions, d, rope_theta, x.device)
    else:
        cos, sin = cos_sin
    if x.ndim == 3:
        cos_b = cos.unsqueeze(1)
        sin_b = sin.unsqueeze(1)
    elif x.ndim == 4:
        cos_b = cos.unsqueeze(0).unsqueeze(0)
        sin_b = sin.unsqueeze(0).unsqueeze(0)
    else:
        raise ValueError(f"Unsupported key shape {tuple(x.shape)}")
    x1, x2 = x[..., :half], x[..., half:]
    if not inverse:
        y1 = x1 * cos_b - x2 * sin_b
        y2 = x2 * cos_b + x1 * sin_b
    else:
        y1 = x1 * cos_b + x2 * sin_b
        y2 = x2 * cos_b - x1 * sin_b
    return torch.cat([y1, y2], dim=-1).to(orig_dtype)


def roundtrip_3bit_groupwise_torch(x: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Exact groupwise asymmetric 3-bit (levels 0..7) quantization roundtrip on GPU."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    flat = x.float().reshape(-1, orig_shape[-1])
    # Reshape into groups of group_size along last dim (head_dim=128 -> 2 groups of 64)
    n_rows, d = flat.shape
    g = min(group_size, d)
    if d % g != 0:
        g = d
    grouped = flat.reshape(n_rows, d // g, g)
    mn = grouped.amin(dim=-1, keepdim=True)
    mx = grouped.amax(dim=-1, keepdim=True)
    scale = torch.clamp((mx - mn) / 7.0, min=1e-8)
    q = torch.clamp(torch.round((grouped - mn) / scale), 0.0, 7.0)
    deq = q * scale + mn
    return deq.reshape(orig_shape).to(orig_dtype)


# ---------------------------------------------------------------------------
# Dense Global Ridge Baseline on GPU (Arm 2)
# ---------------------------------------------------------------------------
class DenseRidgeGPU:
    """Arm 2: Play 2 dense global ridge baseline `(H_src*d_src) -> (H_dst*d_dst)` on GPU."""

    def __init__(self, spec: CacheBridgeSpec, lambda_grid: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0)):
        self.spec = spec
        self.lambda_grid = lambda_grid
        self.src_map = proportional_layer_map(spec.src_num_layers, spec.dst_num_layers, k_src_layers=1)
        self.w_k: list[torch.Tensor] = []
        self.b_k: list[torch.Tensor] = []
        self.w_v: list[torch.Tensor] = []
        self.b_v: list[torch.Tensor] = []
        self.calibration_seconds: float = 0.0

    def parameter_count(self) -> int:
        return self.spec.dense_baseline_param_count(dense_k_src_layers=1)

    def vram_bytes(self, dtype_bytes: int = 2) -> int:
        return self.spec.dense_baseline_vram_bytes(dtype_bytes=dtype_bytes, dense_k_src_layers=1)

    @torch.no_grad()
    def fit_all_layers(
        self,
        src_k_pre: list[torch.Tensor],  # each [T, H_src, d_src]
        src_v: list[torch.Tensor],
        dst_k_pre: list[torch.Tensor],  # each [T, H_dst, d_dst]
        dst_v: list[torch.Tensor],
        val_fraction: float = 0.2,
    ) -> dict[str, float]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        t_len = dst_k_pre[0].shape[0]
        n_va = max(8, int(round(t_len * val_fraction)))
        n_tr = t_len - n_va
        device = dst_k_pre[0].device

        cos_ks, cos_vs = [], []
        self.w_k.clear()
        self.b_k.clear()
        self.w_v.clear()
        self.b_v.clear()

        def _fit_one(x_all: torch.Tensor, y_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
            x_tr, y_tr = x_all[:n_tr], y_all[:n_tr]
            x_va, y_va = x_all[n_tr:], y_all[n_tr:]
            xm = x_tr.mean(dim=0, keepdim=True)
            ym = y_tr.mean(dim=0, keepdim=True)
            xc = x_tr - xm
            yc = y_tr - ym
            gram = xc.T @ xc
            xty = xc.T @ yc
            d_in = gram.shape[0]
            eye = torch.eye(d_in, device=device, dtype=torch.float32)
            trace_scale = max(float(torch.diagonal(gram).mean().item()), 1e-6)

            best_err = float("inf")
            best_w = None
            best_b = None
            for lam in self.lambda_grid:
                w = torch.linalg.solve(gram + (float(lam) * trace_scale) * eye, xty)
                b = ym.squeeze(0) - (xm.squeeze(0) @ w)
                pred = x_va @ w + b
                err = float(((pred - y_va) ** 2).mean().item())
                if err < best_err:
                    best_err = err
                    best_w = w
                    best_b = b
            pred = x_va @ best_w + best_b
            cos = float(F.cosine_similarity(pred, y_va, dim=-1).mean().item())
            return best_w.to(torch.bfloat16), best_b.to(torch.bfloat16), cos

        for l_dst in range(self.spec.dst_num_layers):
            s_idx = int(self.src_map[l_dst, 0])
            xk = src_k_pre[s_idx].float().reshape(t_len, -1)
            xv = src_v[s_idx].float().reshape(t_len, -1)
            yk = dst_k_pre[l_dst].float().reshape(t_len, -1)
            yv = dst_v[l_dst].float().reshape(t_len, -1)
            wk, bk, ck = _fit_one(xk, yk)
            wv, bv, cv = _fit_one(xv, yv)
            self.w_k.append(wk)
            self.b_k.append(bk)
            self.w_v.append(wv)
            self.b_v.append(bv)
            cos_ks.append(ck)
            cos_vs.append(cv)

        torch.cuda.synchronize()
        self.calibration_seconds = time.perf_counter() - t0
        return {
            "calibration_seconds": self.calibration_seconds,
            "mean_val_cos_k": float(np.mean(cos_ks)),
            "mean_val_cos_v": float(np.mean(cos_vs)),
        }

    @torch.no_grad()
    def project_all_layers(
        self,
        src_k_pre: list[torch.Tensor],
        src_v: list[torch.Tensor],
        positions: torch.Tensor,
        dst_rope_theta: float,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        t_len = src_k_pre[0].shape[0]
        h_dst, d_dst = self.spec.dst_num_kv_heads, self.spec.dst_head_dim
        cos_sin = build_rope_cos_sin_torch(positions, d_dst, dst_rope_theta, positions.device)
        ks_out, vs_out = [], []
        for l_dst in range(self.spec.dst_num_layers):
            s_idx = int(self.src_map[l_dst, 0])
            xk = src_k_pre[s_idx].to(torch.bfloat16).reshape(t_len, -1)
            xv = src_v[s_idx].to(torch.bfloat16).reshape(t_len, -1)
            kh = (xk @ self.w_k[l_dst] + self.b_k[l_dst]).reshape(t_len, h_dst, d_dst)
            vh = (xv @ self.w_v[l_dst] + self.b_v[l_dst]).reshape(t_len, h_dst, d_dst)
            kh_rot = rotate_half_rope_torch(kh, positions, dst_rope_theta, inverse=False, cos_sin=cos_sin)
            ks_out.append(kh_rot.permute(1, 0, 2).unsqueeze(0).contiguous())
            vs_out.append(vh.permute(1, 0, 2).unsqueeze(0).contiguous())
        return ks_out, vs_out


# ---------------------------------------------------------------------------
# Fast GPU CacheBridge Projection Cache (pre-resident BF16 weights on GPU)
# ---------------------------------------------------------------------------
class CacheBridgeGPUExecutor:
    """Holds fitted `HeadLocalFusedFitMapper` weights in BF16 on GPU for fast projection."""

    def __init__(self, mapper: HeadLocalFusedFitMapper, device: torch.device):
        self.mapper = mapper
        self.spec = mapper.spec
        self.device = device
        self.src_indices: list[int] = []
        self.head_align: list[torch.Tensor] = []
        self.w_k: list[torch.Tensor] = []
        self.b_k: list[torch.Tensor] = []
        self.w_v: list[torch.Tensor] = []
        self.b_v: list[torch.Tensor] = []
        self.alpha_k: list[torch.Tensor] = []
        self.beta_v: list[torch.Tensor] = []
        for l_dst in range(self.spec.dst_num_layers):
            blk = mapper.layers[l_dst]
            self.src_indices.append(int(blk.src_layer_indices[0]))
            self.head_align.append(torch.as_tensor(blk.head_alignment, dtype=torch.long, device=device))
            self.w_k.append(torch.as_tensor(blk.w_k, dtype=torch.bfloat16, device=device))
            self.b_k.append(torch.as_tensor(blk.b_k, dtype=torch.bfloat16, device=device))
            self.w_v.append(torch.as_tensor(blk.w_v, dtype=torch.bfloat16, device=device))
            self.b_v.append(torch.as_tensor(blk.b_v, dtype=torch.bfloat16, device=device))
            self.alpha_k.append(torch.as_tensor(blk.alpha_k, dtype=torch.bfloat16, device=device)[:, None, None])
            self.beta_v.append(torch.as_tensor(blk.beta_v, dtype=torch.bfloat16, device=device)[:, None, None])

    @torch.no_grad()
    def project_all_layers(
        self,
        src_k_pre: list[torch.Tensor],
        src_v: list[torch.Tensor],
        positions: torch.Tensor,
        dst_rope_theta: float,
        *,
        apply_attn_repair: bool = True,
        quantize_3bit: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        cos_sin = build_rope_cos_sin_torch(
            positions, self.spec.dst_head_dim, dst_rope_theta, positions.device
        )
        ks_out, vs_out = [], []
        for l_dst in range(self.spec.dst_num_layers):
            s_idx = self.src_indices[l_dst]
            ha = self.head_align[l_dst]
            xk = src_k_pre[s_idx][:, ha, :].to(torch.bfloat16).permute(1, 0, 2)  # [H, T, d_in]
            xv = src_v[s_idx][:, ha, :].to(torch.bfloat16).permute(1, 0, 2)
            kh = torch.bmm(xk, self.w_k[l_dst]) + self.b_k[l_dst].unsqueeze(1)
            vh = torch.bmm(xv, self.w_v[l_dst]) + self.b_v[l_dst].unsqueeze(1)
            if apply_attn_repair:
                kh = kh * self.alpha_k[l_dst]
                vh = vh * self.beta_v[l_dst]
            if quantize_3bit:
                kh = roundtrip_3bit_groupwise_torch(kh, group_size=self.spec.quant_group_size)
                vh = roundtrip_3bit_groupwise_torch(vh, group_size=self.spec.quant_group_size)
            # [H, T, D] -> [T, H, D] -> RoPE -> [1, H, T, D]
            kh_rot = rotate_half_rope_torch(
                kh.permute(1, 0, 2), positions, dst_rope_theta, inverse=False, cos_sin=cos_sin
            )
            ks_out.append(kh_rot.permute(1, 0, 2).unsqueeze(0).contiguous())
            vs_out.append(vh.unsqueeze(0).contiguous())
        return ks_out, vs_out


# ---------------------------------------------------------------------------
# Query-Probe Attention Score Extraction (Draft & Target Proxy)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_query_attention_scores(
    model: Any,
    query_ids: torch.Tensor,
    ctx_keys_post_rope: list[torch.Tensor],  # each [1, H_kv, T_ctx, D]
    ctx_values: list[torch.Tensor],  # each [1, H_kv, T_ctx, D]
    query_positions: torch.Tensor,
    probe_layers: list[int],
    rope_theta: float,
    sink_mask_len: int = 8,
) -> np.ndarray:
    """Compute retrieval-head per-context-token attention score `[T_ctx]` conditioned on KV cache."""
    captured_q: dict[int, torch.Tensor] = {}
    handles = []
    q_win = min(16, int(query_ids.shape[1]))
    q_pos_win = query_positions[-q_win:]
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))
    q_cos_sin = build_rope_cos_sin_torch(q_pos_win, head_dim, rope_theta, query_ids.device)

    def _make_hook(l_idx: int, attn_mod: Any):
        def _hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any] | None = None):
            hidden = args[0] if len(args) > 0 else kwargs["hidden_states"]
            h_win = hidden[:, -q_win:, :]  # [1, q_win, hidden_dim]
            q = attn_mod.q_proj(h_win)
            h_dim = getattr(attn_mod, "head_dim", head_dim)
            num_q_heads = q.shape[-1] // h_dim
            q = q.view(1, q_win, num_q_heads, h_dim)
            if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                q = attn_mod.q_norm(q)
            q = q.transpose(1, 2)  # [1, H_q, q_win, D]
            q_rot = rotate_half_rope_torch(q, q_pos_win, rope_theta, inverse=False, cos_sin=q_cos_sin)
            captured_q[l_idx] = q_rot.detach()
        return _hook

    for l_idx in probe_layers:
        attn_mod = model.model.layers[l_idx].self_attn
        handles.append(
            attn_mod.register_forward_pre_hook(_make_hook(l_idx, attn_mod), with_kwargs=True)
        )

    probe_cache = build_dynamic_cache(ctx_keys_post_rope, ctx_values)
    try:
        _ = model(
            input_ids=query_ids,
            position_ids=query_positions.unsqueeze(0),
            past_key_values=probe_cache,
            use_cache=False,
        )
    finally:
        for h in handles:
            h.remove()
        del probe_cache

    t_ctx = ctx_keys_post_rope[0].shape[2]
    acc = torch.zeros((t_ctx,), device=query_ids.device, dtype=torch.float32)
    for l_idx in probe_layers:
        q = captured_q[l_idx].float()  # [1, H_q, q_win, D]
        k = ctx_keys_post_rope[l_idx].float()  # [1, H_kv, T_ctx, D]
        h_q = q.shape[1]
        h_kv = k.shape[1]
        rep = h_q // h_kv
        k_exp = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        scale = 1.0 / math.sqrt(float(q.shape[-1]))
        logits = torch.matmul(q, k_exp.transpose(-2, -1)).squeeze(0) * scale  # [H_q, q_win, T_ctx]
        probs = torch.softmax(logits, dim=-1)
        # Mask sinks so sink-dominated heads don't drown out retrieval heads
        if sink_mask_len > 0 and t_ctx > sink_mask_len:
            probs[:, :, :sink_mask_len] = 0.0
        # Max across query tokens (captures both fn_name and answer prompt), top-4 retrieval heads
        head_max = probs.amax(dim=1)  # [H_q, T_ctx]
        top_k_h = min(4, h_q)
        top_vals, _ = torch.topk(head_max, k=top_k_h, dim=0)
        acc += top_vals.mean(dim=0)

    acc /= float(max(1, len(probe_layers)))
    return acc.detach().cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Calibration Corpus & 16 Long-Context (4K-8K) Coding/Needle QA Tasks
# ---------------------------------------------------------------------------
def build_calibration_texts() -> list[str]:
    """Disjoint Python/systems code calibration corpus (~4K tokens total)."""
    blocks = []
    for idx in range(8):
        blocks.append(
            f'''"""Telemetry ring buffer & scheduler module {idx}."""
from dataclasses import dataclass
from typing import Dict, List, Optional
import math
import time

@dataclass
class FrameStat{idx}:
    frame_id: int
    latency_us: float
    queue_depth: int
    dropped: bool = False

class RingScheduler{idx}:
    def __init__(self, capacity: int = {64 * (idx + 1)}, alpha: float = {0.1 + 0.05 * idx:.2f}):
        self.capacity = capacity
        self.alpha = alpha
        self.ewma_us = 0.0
        self.buffer: List[FrameStat{idx}] = []

    def push(self, stat: FrameStat{idx}) -> float:
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append(stat)
        self.ewma_us = self.alpha * stat.latency_us + (1.0 - self.alpha) * self.ewma_us
        return self.ewma_us

    def percentile(self, p: float) -> float:
        if not self.buffer:
            return 0.0
        vals = sorted(x.latency_us for x in self.buffer)
        k = min(len(vals) - 1, max(0, int(math.ceil(p * len(vals))) - 1))
        return vals[k]
'''
        )
    return blocks


def _filler_module_code(mod_idx: int) -> str:
    return f'''# --- Module worker_{mod_idx:03d}.py ---
class PartitionWorker_{mod_idx:03d}:
    """Handles shard compaction and CRC verification for bucket {mod_idx}."""
    BUCKET_ID = {mod_idx}
    DEFAULT_WATERMARK = {1024 + (mod_idx * 37) % 4096}
    RETRY_BACKOFF_MS = {15 + (mod_idx * 13) % 120}

    def __init__(self, node_name: str, max_batch: int = {16 + (mod_idx % 8) * 8}):
        self.node_name = node_name
        self.max_batch = max_batch
        self.processed = 0
        self.checksum_acc = {0x1000 + mod_idx * 17}

    def compact_segment(self, records: list[tuple[int, bytes]]) -> dict[str, int]:
        total_bytes = 0
        for rec_id, payload in records[: self.max_batch]:
            total_bytes += len(payload)
            self.checksum_acc = (self.checksum_acc * 31 + rec_id + len(payload)) & 0xFFFFFFFF
            self.processed += 1
        return {{"bucket": self.BUCKET_ID, "bytes": total_bytes, "crc": self.checksum_acc}}

    def health_report(self) -> str:
        return f"worker={{self.node_name}} bucket={{self.BUCKET_ID}} processed={{self.processed}}"
'''


def build_eval_tasks(
    tokenizer: Any,
    num_tasks: int = 16,
    min_tokens: int = 4096,
    max_tokens: int = 6144,
) -> list[dict[str, Any]]:
    """Build >=16 exact-match long-context (4K-8K) Python coding/needle QA tasks."""
    specs = [
        ("get_vault_key_id", "VLT-94A2-77E1", "vault key identifier"),
        ("get_raft_quorum_port", "29417", "Raft quorum TCP port"),
        ("get_shard_routing_token", "SHD-3C8F-19B4", "shard routing token"),
        ("get_checkpoint_magic_hex", "0xD4F8A19C", "checkpoint magic hex"),
        ("get_fallback_region_code", "ap-west-7b", "fallback region code"),
        ("get_watchdog_timeout_ms", "47850", "watchdog timeout in ms"),
        ("get_cipher_suite_tag", "AEGIS-256-GCM-V4", "cipher suite tag"),
        ("get_snapshot_epoch_id", "EP-2026-8841", "snapshot epoch ID"),
        ("get_telemetry_sink_uri", "grpc://10.42.9.18:7331", "telemetry sink URI"),
        ("get_compaction_guard_hash", "C91E-44B0-FA72", "compaction guard hash"),
        ("get_kernel_abi_version", "ABI-6.14.9-KVH", "kernel ABI version"),
        ("get_ring_buffer_stride", "19456", "ring buffer stride"),
        ("get_auth_issuer_slug", "sovereign-mesh-09", "auth issuer slug"),
        ("get_nvme_namespace_uuid", "NS-71F0-3B29-E8", "NVMe namespace UUID"),
        ("get_scheduler_policy_id", "EDF-PREEMPT-42", "scheduler policy ID"),
        ("get_replica_fence_token", "FNC-55D2-809A", "replica fence token"),
    ]
    depths = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    tasks: list[dict[str, Any]] = []

    # Measure tokens per filler module once
    sample_filler = _filler_module_code(1)
    toks_per_mod = max(1, len(tokenizer.encode(sample_filler, add_special_tokens=False)))

    for i in range(num_tasks):
        fn_name, answer, desc = specs[i % len(specs)]
        depth = depths[i % len(depths)]
        # Alternate between 4K tier and max_tokens (6K-8K) tier
        target_ctx_tokens = min_tokens if (i % 2 == 0) else max_tokens
        n_mods = max(12, int(target_ctx_tokens // toks_per_mod))
        insert_at = max(1, min(n_mods - 1, int(round(depth * n_mods))))

        needle_block = f'''# --- Critical Runtime Configuration Module ---
def {fn_name}() -> str:
    """Return the exact {desc} for production deployment."""
    return "{answer}"
'''
        parts = ["# Repository Snapshot: distributed_kv_engine\n"]
        needle_char_start = 0
        needle_char_end = 0
        for m in range(n_mods):
            if m == insert_at:
                needle_char_start = sum(len(p) for p in parts)
                parts.append(needle_block + "\n")
                needle_char_end = sum(len(p) for p in parts)
            parts.append(_filler_module_code(i * 100 + m) + "\n")

        ctx_text = "".join(parts)
        query_text = (
            f"\n# Code QA Query\n"
            f"# Question: Based strictly on the code above, what exact string literal does `{fn_name}()` return?\n"
            f"# Answer: \""
        )
        ctx_ids = tokenizer.encode(ctx_text, add_special_tokens=False)
        # Approximate needle token span for RaReCache needle-capture diagnostic
        prefix_ids = tokenizer.encode(ctx_text[:needle_char_start], add_special_tokens=False)
        needle_ids = tokenizer.encode(ctx_text[needle_char_start:needle_char_end], add_special_tokens=False)
        query_ids = tokenizer.encode(query_text, add_special_tokens=False)

        tasks.append(
            {
                "task_id": i,
                "fn_name": fn_name,
                "expected": answer,
                "depth": depth,
                "ctx_ids": ctx_ids,
                "query_ids": query_ids,
                "ctx_len": len(ctx_ids),
                "query_len": len(query_ids),
                "needle_tok_start": len(prefix_ids),
                "needle_tok_end": len(prefix_ids) + len(needle_ids),
            }
        )
    return tasks


@torch.no_grad()
def greedy_generate_from_cache(
    model: Any,
    tokenizer: Any,
    first_logits: torch.Tensor,  # [1, vocab]
    past_kv: DynamicCache,
    start_pos: int,
    max_new_tokens: int = 24,
) -> str:
    """Greedy decode up to `max_new_tokens` stopping at quote `\"` or newline."""
    gen_ids: list[int] = []
    next_tok = int(torch.argmax(first_logits, dim=-1).item())
    gen_ids.append(next_tok)
    cur_pos = start_pos

    for _ in range(max_new_tokens - 1):
        piece = tokenizer.decode(gen_ids, skip_special_tokens=True)
        if '"' in piece or "\n" in piece:
            break
        inp = torch.tensor([[next_tok]], device=first_logits.device, dtype=torch.long)
        pos = torch.tensor([[cur_pos]], device=first_logits.device, dtype=torch.long)
        out = model(input_ids=inp, position_ids=pos, past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values
        next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        gen_ids.append(next_tok)
        cur_pos += 1

    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    if '"' in text:
        text = text.split('"', 1)[0]
    return text.strip().splitlines()[0].strip() if text.strip() else ""


def kl_divergence_from_logits(gold_logits: torch.Tensor, approx_logits: torch.Tensor) -> float:
    """Compute exact KL(P_gold || P_approx) in nats for the first answer token."""
    log_p = F.log_softmax(gold_logits.float(), dim=-1)
    log_q = F.log_softmax(approx_logits.float(), dim=-1)
    p = torch.exp(log_p)
    kl = torch.sum(p * (log_p - log_q), dim=-1).mean().item()
    return float(max(0.0, kl))


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v1.2.0 CacheBridge + RaReCache GPU Eval")
    parser.add_argument("--src-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--dst-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--num-tasks", type=int, default=16)
    parser.add_argument("--min-tokens", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--recompute-ratio", type=float, default=0.20)
    parser.add_argument("--out-json", default="/tmp/v120_cachebridge_rarecache_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"[INFO] Device: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)

    # Cap max_tokens safely on 24GB L4 so 0.6B+8B BF16 never OOMs
    if vram_gb > 0 and vram_gb < 28.0 and args.max_tokens > 6144:
        print(f"[INFO] 24GB GPU detected; adjusting max_tokens {args.max_tokens} -> 6144 for safety", flush=True)
        args.max_tokens = 6144

    print(f"[INFO] Loading tokenizer + draft ({args.src_model}) + target ({args.dst_model})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.dst_model, trust_remote_code=True)
    src_model = AutoModelForCausalLM.from_pretrained(
        args.src_model, dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()
    dst_model = AutoModelForCausalLM.from_pretrained(
        args.dst_model, dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()

    src_params = sum(p.numel() for p in src_model.parameters())
    dst_params = sum(p.numel() for p in dst_model.parameters())
    param_gap = float(dst_params / max(1, src_params))
    src_rope = get_rope_theta(src_model)
    dst_rope = get_rope_theta(dst_model)

    spec = CacheBridgeSpec(
        src_model_id=args.src_model,
        dst_model_id=args.dst_model,
        src_num_layers=int(src_model.config.num_hidden_layers),
        dst_num_layers=int(dst_model.config.num_hidden_layers),
        src_num_kv_heads=int(src_model.config.num_key_value_heads),
        dst_num_kv_heads=int(dst_model.config.num_key_value_heads),
        src_head_dim=int(getattr(src_model.config, "head_dim", src_model.config.hidden_size // src_model.config.num_attention_heads)),
        dst_head_dim=int(getattr(dst_model.config, "head_dim", dst_model.config.hidden_size // dst_model.config.num_attention_heads)),
        src_rope_theta=src_rope,
        dst_rope_theta=dst_rope,
        k_src_layers=1,
        quant_bits=3,
        quant_group_size=64,
        param_gap_ratio=round(param_gap, 2),
    )
    print(
        f"[INFO] Param gap: {src_params/1e9:.3f}B -> {dst_params/1e9:.3f}B ({param_gap:.2f}x) | "
        f"H_kv: {spec.src_num_kv_heads}->{spec.dst_num_kv_heads}, d_h: {spec.src_head_dim}->{spec.dst_head_dim}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 1: Calibration (Disjoint Code Corpus)
    # ------------------------------------------------------------------
    cal_texts = build_calibration_texts()
    cal_text = "\n\n".join(cal_texts)
    cal_ids_list = tokenizer.encode(cal_text, add_special_tokens=False)[:2048]
    cal_ids = torch.tensor([cal_ids_list], device=device, dtype=torch.long)
    cal_pos = torch.arange(cal_ids.shape[1], device=device, dtype=torch.long)
    print(f"[INFO] Collecting calibration KV on {cal_ids.shape[1]} disjoint code tokens...", flush=True)

    with torch.no_grad():
        src_out = src_model(input_ids=cal_ids, position_ids=cal_pos.unsqueeze(0), use_cache=True)
        dst_out = dst_model(input_ids=cal_ids, position_ids=cal_pos.unsqueeze(0), use_cache=True)
        sk_raw, sv_raw = extract_kv_from_cache(src_out.past_key_values)
        dk_raw, dv_raw = extract_kv_from_cache(dst_out.past_key_values)
        # Convert to [T, H, D] Pre-RoPE
        src_k_pre_cal = [
            rotate_half_rope_torch(k.squeeze(0).permute(1, 0, 2), cal_pos, src_rope, inverse=True)
            for k in sk_raw
        ]
        src_v_cal = [v.squeeze(0).permute(1, 0, 2) for v in sv_raw]
        dst_k_pre_cal = [
            rotate_half_rope_torch(k.squeeze(0).permute(1, 0, 2), cal_pos, dst_rope, inverse=True)
            for k in dk_raw
        ]
        dst_v_cal = [v.squeeze(0).permute(1, 0, 2) for v in dv_raw]
    del src_out, dst_out, sk_raw, sv_raw, dk_raw, dv_raw
    torch.cuda.empty_cache()

    # Arm 2 calibration: Dense Global Ridge
    print("[INFO] Fitting Arm 2 (Dense Global Ridge baseline)...", flush=True)
    dense_mapper = DenseRidgeGPU(spec)
    dense_cal_stats = dense_mapper.fit_all_layers(src_k_pre_cal, src_v_cal, dst_k_pre_cal, dst_v_cal)
    print(
        f"[INFO] Arm 2 Dense Ridge: cal={dense_cal_stats['calibration_seconds']:.2f}s | "
        f"VRAM={dense_mapper.vram_bytes()/1e6:.2f} MB | "
        f"val_cos K={dense_cal_stats['mean_val_cos_k']:.4f}, V={dense_cal_stats['mean_val_cos_v']:.4f}",
        flush=True,
    )

    # Arm 3/4 calibration: CacheBridge Head-Local Fused-Fit + Attn-Repair
    print("[INFO] Fitting Arm 3/4 (CacheBridge Head-Local Fused-Fit + Attn-Repair)...", flush=True)
    cb_mapper = HeadLocalFusedFitMapper(spec)
    lmap = proportional_layer_map(spec.src_num_layers, spec.dst_num_layers, k_src_layers=1)
    torch.cuda.synchronize()
    t_cb0 = time.perf_counter()
    for l_dst in range(spec.dst_num_layers):
        cb_mapper.fit_layer_fused_torch(
            l_dst,
            src_k_pre_cal,
            src_v_cal,
            dst_k_pre_cal[l_dst],
            dst_v_cal[l_dst],
            src_layer_indices=lmap[l_dst],
        )
    torch.cuda.synchronize()
    cb_cal_seconds = time.perf_counter() - t_cb0
    cb_val_cos_k = float(np.mean([cb_mapper.layers[l].val_cos_k for l in range(spec.dst_num_layers)]))
    cb_val_cos_v = float(np.mean([cb_mapper.layers[l].val_cos_v for l in range(spec.dst_num_layers)]))
    cb_mean_alpha_k = float(np.mean([float(np.mean(cb_mapper.layers[l].alpha_k)) for l in range(spec.dst_num_layers)]))
    cb_mean_beta_v = float(np.mean([float(np.mean(cb_mapper.layers[l].beta_v)) for l in range(spec.dst_num_layers)]))
    cb_exec = CacheBridgeGPUExecutor(cb_mapper, device)

    vram_cut_vs_dense = dense_mapper.vram_bytes() / max(1, cb_mapper.memory_footprint_bytes())
    cal_speedup_vs_dense = dense_cal_stats["calibration_seconds"] / max(1e-6, cb_cal_seconds)
    print(
        f"[INFO] Arm 3/4 CacheBridge: cal={cb_cal_seconds:.2f}s ({cal_speedup_vs_dense:.2f}x faster) | "
        f"VRAM={cb_mapper.memory_footprint_bytes()/1e6:.2f} MB ({vram_cut_vs_dense:.2f}x smaller) | "
        f"val_cos K={cb_val_cos_k:.4f}, V={cb_val_cos_v:.4f} | alpha_k={cb_mean_alpha_k:.3f}, beta_v={cb_mean_beta_v:.3f}",
        flush=True,
    )

    del src_k_pre_cal, src_v_cal, dst_k_pre_cal, dst_v_cal
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Step 2: Evaluate 16 Long-Context (4K-8K) Coding/Needle QA Tasks
    # ------------------------------------------------------------------
    tasks = build_eval_tasks(
        tokenizer, num_tasks=args.num_tasks, min_tokens=args.min_tokens, max_tokens=args.max_tokens
    )
    src_probe_layers = sorted(
        list({int(round(f * (spec.src_num_layers - 1))) for f in (0.25, 0.40, 0.55, 0.70, 0.85)})
    )
    dst_probe_layers = sorted(
        list({int(round(f * (spec.dst_num_layers - 1))) for f in (0.25, 0.40, 0.55, 0.70, 0.85)})
    )
    rare_selector = RaReCacheSelector(
        RaReCacheConfig(
            recompute_ratio=args.recompute_ratio,
            rank_disagreement_weight=0.55,
            target_mass_weight=0.45,
            sink_tokens=8,
            local_tail_tokens=32,
            span_dilation_radius=24,
        )
    )

    task_records: list[dict[str, Any]] = []
    for t in tasks:
        tid = t["task_id"]
        expected = t["expected"]
        ctx_ids = torch.tensor([t["ctx_ids"]], device=device, dtype=torch.long)
        query_ids = torch.tensor([t["query_ids"]], device=device, dtype=torch.long)
        t_ctx = ctx_ids.shape[1]
        t_q = query_ids.shape[1]
        ctx_pos = torch.arange(t_ctx, device=device, dtype=torch.long)
        query_pos = torch.arange(t_ctx, t_ctx + t_q, device=device, dtype=torch.long)
        full_ids = torch.cat([ctx_ids, query_ids], dim=1)
        full_pos = torch.arange(t_ctx + t_q, device=device, dtype=torch.long)

        # ---- Pre-escalation Draft KV (assumed already resident on edge/draft node) ----
        with torch.no_grad():
            torch.cuda.synchronize()
            t_d0 = time.perf_counter()
            d_out = src_model(input_ids=ctx_ids, position_ids=ctx_pos.unsqueeze(0), use_cache=True)
            torch.cuda.synchronize()
            draft_prefill_ms = (time.perf_counter() - t_d0) * 1000.0
            sk_post, sv_post = extract_kv_from_cache(d_out.past_key_values)
            s_draft = compute_query_attention_scores(
                src_model, query_ids, sk_post, sv_post, query_pos, src_probe_layers, src_rope
            )
            src_k_pre = [
                rotate_half_rope_torch(k.squeeze(0).permute(1, 0, 2), ctx_pos, src_rope, inverse=True)
                for k in sk_post
            ]
            src_v = [v.squeeze(0).permute(1, 0, 2) for v in sv_post]
            del d_out, sk_post, sv_post

        # ---- Arm 1: Full Target BF16 Prefill (Gold) ----
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out1 = dst_model(input_ids=full_ids, position_ids=full_pos.unsqueeze(0), use_cache=True)
            torch.cuda.synchronize()
            arm1_ttft_ms = (time.perf_counter() - t0) * 1000.0
            gold_logits = out1.logits[:, -1, :].detach()
            arm1_pred = greedy_generate_from_cache(
                dst_model, tokenizer, gold_logits, out1.past_key_values, t_ctx + t_q
            )
            arm1_em = int(expected in arm1_pred)
            del out1

        # ---- Arm 2: Dense Global Ridge (0% recompute) ----
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            k2, v2 = dense_mapper.project_all_layers(src_k_pre, src_v, ctx_pos, dst_rope)
            cache2 = build_dynamic_cache(k2, v2)
            out2 = dst_model(input_ids=query_ids, position_ids=query_pos.unsqueeze(0), past_key_values=cache2, use_cache=True)
            torch.cuda.synchronize()
            arm2_ttft_ms = (time.perf_counter() - t0) * 1000.0
            logits2 = out2.logits[:, -1, :].detach()
            arm2_kl = kl_divergence_from_logits(gold_logits, logits2)
            arm2_pred = greedy_generate_from_cache(
                dst_model, tokenizer, logits2, out2.past_key_values, t_ctx + t_q
            )
            arm2_em = int(expected in arm2_pred)
            del out2, cache2, k2, v2

        # ---- Arm 3: CacheBridge Head-Local Fused-Fit + Attn-Repair (0% recompute) ----
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            k3, v3 = cb_exec.project_all_layers(
                src_k_pre, src_v, ctx_pos, dst_rope, apply_attn_repair=True, quantize_3bit=False
            )
            cache3 = build_dynamic_cache(k3, v3)
            out3 = dst_model(input_ids=query_ids, position_ids=query_pos.unsqueeze(0), past_key_values=cache3, use_cache=True)
            torch.cuda.synchronize()
            arm3_ttft_ms = (time.perf_counter() - t0) * 1000.0
            logits3 = out3.logits[:, -1, :].detach()
            arm3_kl = kl_divergence_from_logits(gold_logits, logits3)
            arm3_pred = greedy_generate_from_cache(
                dst_model, tokenizer, logits3, out3.past_key_values, t_ctx + t_q
            )
            arm3_em = int(expected in arm3_pred)
            del out3, cache3, k3, v3

        # ---- Arm 4: CacheBridge + RaReCache Selective Recompute + 3-Bit .kvimage ----
        with torch.no_grad():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            # 4a. Head-Local projection + Attn-Repair + 3-Bit .kvimage quantization
            k4, v4 = cb_exec.project_all_layers(
                src_k_pre, src_v, ctx_pos, dst_rope, apply_attn_repair=True, quantize_3bit=True
            )
            # 4b. Target-proxy query attention scores on 3-bit .kvimage teleported Keys
            s_target_proxy = compute_query_attention_scores(
                dst_model, query_ids, k4, v4, query_pos, dst_probe_layers, dst_rope
            )
            # 4c. RaReCache Rank-Disagreement selection
            sel = rare_selector.select(s_draft, s_target_proxy)
            sel_idx_t = torch.as_tensor(sel.selected_indices.astype(np.int64), device=device, dtype=torch.long)
            # 4d. Single-pass target selective recompute ONLY on selected tokens + query with exact original position_ids
            sel_input_ids = ctx_ids[:, sel_idx_t]
            fused_ids = torch.cat([sel_input_ids, query_ids], dim=1)
            fused_pos = torch.cat([sel_idx_t, query_pos], dim=0).unsqueeze(0)
            out4 = dst_model(
                input_ids=fused_ids,
                position_ids=fused_pos,
                use_cache=True,
            )
            torch.cuda.synchronize()
            arm4_ttft_ms = (time.perf_counter() - t0) * 1000.0
            logits4 = out4.logits[:, -1, :].detach()
            arm4_kl = kl_divergence_from_logits(gold_logits, logits4)
            arm4_pred = greedy_generate_from_cache(
                dst_model, tokenizer, logits4, out4.past_key_values, t_ctx + t_q
            )
            arm4_em = int(expected in arm4_pred)

            # 4b-ablation: Full-length Hybrid Damped Splice (20% target BF16 + 80% confidence-damped 3-bit .kvimage)
            rk_full, rv_full = extract_kv_from_cache(out4.past_key_values)
            m_sel = sel_idx_t.numel()
            for l_dst in range(spec.dst_num_layers):
                k4[l_dst].mul_(0.5)  # attenuate noisy 80% teleported background keys
                k4[l_dst][:, :, sel_idx_t, :] = rk_full[l_dst][:, :, :m_sel, :]
                v4[l_dst][:, :, sel_idx_t, :] = rv_full[l_dst][:, :, :m_sel, :]
            cache4b = build_dynamic_cache(k4, v4)
            out4b = dst_model(
                input_ids=query_ids,
                position_ids=query_pos.unsqueeze(0),
                past_key_values=cache4b,
                use_cache=True,
            )
            logits4b = out4b.logits[:, -1, :].detach()
            arm4b_kl = kl_divergence_from_logits(gold_logits, logits4b)
            arm4b_pred = greedy_generate_from_cache(
                dst_model, tokenizer, logits4b, out4b.past_key_values, t_ctx + t_q
            )
            arm4b_em = int(expected in arm4b_pred)

            # Check needle token overlap
            sel_set = set(sel.selected_indices.tolist())
            n_start, n_end = t["needle_tok_start"], t["needle_tok_end"]
            needle_overlap = sum(1 for p in range(n_start, n_end) if p in sel_set) / max(1, n_end - n_start)
            del out4, out4b, cache4b, k4, v4, rk_full, rv_full, src_k_pre, src_v

        rec = {
            "task_id": tid,
            "fn_name": t["fn_name"],
            "expected": expected,
            "ctx_len": t_ctx,
            "depth": t["depth"],
            "draft_prefill_ms": round(draft_prefill_ms, 2),
            "arm1_em": arm1_em,
            "arm1_ttft_ms": round(arm1_ttft_ms, 2),
            "arm1_pred": arm1_pred,
            "arm2_em": arm2_em,
            "arm2_kl": round(arm2_kl, 4),
            "arm2_ttft_ms": round(arm2_ttft_ms, 2),
            "arm2_pred": arm2_pred,
            "arm3_em": arm3_em,
            "arm3_kl": round(arm3_kl, 4),
            "arm3_ttft_ms": round(arm3_ttft_ms, 2),
            "arm3_pred": arm3_pred,
            "arm4_em": arm4_em,
            "arm4_kl": round(arm4_kl, 4),
            "arm4_ttft_ms": round(arm4_ttft_ms, 2),
            "arm4_speedup_vs_arm1": round(arm1_ttft_ms / max(1e-3, arm4_ttft_ms), 2),
            "arm4_pred": arm4_pred,
            "arm4b_damped_hybrid_em": arm4b_em,
            "arm4b_damped_hybrid_kl": round(arm4b_kl, 4),
            "arm4b_damped_hybrid_pred": arm4b_pred,
            "rarecache_recompute_frac": round(sel.recompute_fraction, 4),
            "rarecache_spearman_rho": round(sel.spearman_rho, 4),
            "rarecache_topk_jaccard": round(sel.topk_jaccard, 4),
            "rarecache_kendall_disagreement": round(sel.kendall_disagreement, 4),
            "rarecache_needle_overlap": round(needle_overlap, 4),
        }
        task_records.append(rec)
        print(
            f"[TASK {tid:02d}/{len(tasks)}] ctx={t_ctx} depth={t['depth']:.2f} | "
            f"EM: A1={arm1_em} A2={arm2_em} A3={arm3_em} A4={arm4_em} | "
            f"KL: A2={arm2_kl:.3f} A3={arm3_kl:.3f} A4={arm4_kl:.3f} | "
            f"TTFT: A1={arm1_ttft_ms:.1f}ms A4={arm4_ttft_ms:.1f}ms ({rec['arm4_speedup_vs_arm1']:.2f}x) | "
            f"needle_cov={needle_overlap*100:.0f}%",
            flush=True,
        )
        torch.cuda.empty_cache()

    # Aggregate summary
    def _mean(key: str) -> float:
        return float(np.mean([r[key] for r in task_records]))

    summary = {
        "schema": "kvhawk.v120.cachebridge_rarecache_eval/v1",
        "hardware": {"gpu_name": gpu_name, "vram_gb": round(vram_gb, 2)},
        "models": {
            "src_model": args.src_model,
            "dst_model": args.dst_model,
            "src_params_b": round(src_params / 1e9, 3),
            "dst_params_b": round(dst_params / 1e9, 3),
            "param_gap_ratio": round(param_gap, 2),
            "src_kv_heads": spec.src_num_kv_heads,
            "dst_kv_heads": spec.dst_num_kv_heads,
            "head_dim": spec.dst_head_dim,
        },
        "calibration": {
            "cal_tokens": int(cal_ids.shape[1]),
            "arm2_dense_cal_seconds": round(dense_cal_stats["calibration_seconds"], 3),
            "arm2_dense_vram_mb": round(dense_mapper.vram_bytes() / 1e6, 2),
            "arm2_dense_val_cos_k": round(dense_cal_stats["mean_val_cos_k"], 4),
            "arm2_dense_val_cos_v": round(dense_cal_stats["mean_val_cos_v"], 4),
            "arm34_cachebridge_cal_seconds": round(cb_cal_seconds, 3),
            "arm34_cachebridge_vram_mb": round(cb_mapper.memory_footprint_bytes() / 1e6, 2),
            "arm34_cachebridge_val_cos_k": round(cb_val_cos_k, 4),
            "arm34_cachebridge_val_cos_v": round(cb_val_cos_v, 4),
            "arm34_attn_repair_alpha_k": round(cb_mean_alpha_k, 4),
            "arm34_attn_repair_beta_v": round(cb_mean_beta_v, 4),
            "mapper_vram_cut_vs_dense_1layer": round(vram_cut_vs_dense, 2),
            "mapper_vram_cut_vs_play2_6layer": round(spec.vram_reduction_ratio(dense_k_src_layers=6), 2),
            "calibration_speedup_vs_dense": round(cal_speedup_vs_dense, 2),
        },
        "eval_config": {
            "num_tasks": len(task_records),
            "mean_ctx_len": round(_mean("ctx_len"), 1),
            "min_ctx_len": min(r["ctx_len"] for r in task_records),
            "max_ctx_len": max(r["ctx_len"] for r in task_records),
            "rarecache_recompute_ratio": args.recompute_ratio,
            "quant_bits": 3,
        },
        "arms": {
            "arm1_gold_bf16": {
                "em_accuracy": round(_mean("arm1_em") * 100.0, 2),
                "mean_ttft_ms": round(_mean("arm1_ttft_ms"), 2),
            },
            "arm2_dense_ridge_0pct": {
                "em_accuracy": round(_mean("arm2_em") * 100.0, 2),
                "mean_kl_vs_gold": round(_mean("arm2_kl"), 4),
                "mean_ttft_ms": round(_mean("arm2_ttft_ms"), 2),
                "speedup_vs_arm1": round(_mean("arm1_ttft_ms") / max(1e-3, _mean("arm2_ttft_ms")), 2),
            },
            "arm3_cachebridge_0pct": {
                "em_accuracy": round(_mean("arm3_em") * 100.0, 2),
                "mean_kl_vs_gold": round(_mean("arm3_kl"), 4),
                "mean_ttft_ms": round(_mean("arm3_ttft_ms"), 2),
                "speedup_vs_arm1": round(_mean("arm1_ttft_ms") / max(1e-3, _mean("arm3_ttft_ms")), 2),
            },
            "arm4_cachebridge_rarecache_3bit": {
                "em_accuracy": round(_mean("arm4_em") * 100.0, 2),
                "mean_kl_vs_gold": round(_mean("arm4_kl"), 4),
                "mean_ttft_ms": round(_mean("arm4_ttft_ms"), 2),
                "speedup_vs_arm1": round(_mean("arm1_ttft_ms") / max(1e-3, _mean("arm4_ttft_ms")), 2),
                "mean_recompute_frac": round(_mean("rarecache_recompute_frac") * 100.0, 2),
                "mean_spearman_rho": round(_mean("rarecache_spearman_rho"), 4),
                "mean_topk_jaccard": round(_mean("rarecache_topk_jaccard"), 4),
                "mean_kendall_disagreement": round(_mean("rarecache_kendall_disagreement"), 4),
                "mean_needle_overlap_pct": round(_mean("rarecache_needle_overlap") * 100.0, 2),
            },
            "arm4b_damped_hybrid_splice_ablation": {
                "em_accuracy": round(_mean("arm4b_damped_hybrid_em") * 100.0, 2),
                "mean_kl_vs_gold": round(_mean("arm4b_damped_hybrid_kl"), 4),
            },
        },
        "tasks": task_records,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2), flush=True)
    print(f"[DONE] Saved report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
