#!/usr/bin/env python3
"""KVHawk v1.2.0 Play 4 Live GPU Benchmark: TRQ-2Bit + GaugeRoPE + KroneckerAttn.

Evaluates 4 primary arms (+ 1 diagnostic hybrid arm) on a real open 7B model
(`Qwen/Qwen2.5-Coder-7B-Instruct` by default) over a 16-task long-context (~10K token)
codebase needle/code-QA suite:

  - Arm 1 (`bf16_lossless`): Lossless BF16 KV cache baseline (KL=0, 57,344 B/tok).
  - Arm 2 (`kvhawk_3bit_wht_g128`): KVHawk v1.0.0 per-channel centered FWHT + 3-bit Lloyd-Max (g=128).
  - Arm 3 (`naive_2bit_control`): Naive 2-bit Lloyd-Max without centering/TRQ/GaugeRoPE (cliff control).
  - Arm 4 (`trq2bit_gaugerope`): KVHawk v1.2.0 TRQ-2Bit + GaugeRoPE centered 2-bit (g=128).
  - Arm 4b (`hybrid_3bitK_2bitV_trq`): Diagnostic hybrid (3-bit centered WHT+GaugeRoPE K, TRQ-2Bit V).

Usage (on Colab GPU):
    python3 eval_v120_sub3bit_trq.py --output /tmp/v120_sub3bit_trq_report.json
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Allow importing kvhawk.sub3bit_trq if PYTHONPATH is set or repo src/ is adjacent
_HERE = Path(__file__).resolve()
_CANDS = [Path("/tmp/kvhawk_src")]
if len(_HERE.parents) > 2:
    _CANDS.insert(0, _HERE.parents[2] / "src")
for _cand in _CANDS:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.sub3bit_trq import (
    LLOYD_MAX_2BIT_CENTROIDS,
    LLOYD_MAX_2BIT_THRESHOLDS,
    LLOYD_MAX_3BIT_CENTROIDS,
    LLOYD_MAX_3BIT_THRESHOLDS,
    TRQ_GIVENS_COS,
    TRQ_GIVENS_SIN,
    GaugeRoPEProjector,
    TRQ2BitQuantizer,
    pack_2bit_uint32,
    quantization_metrics,
    unpack_2bit_uint32,
)


# ---------------------------------------------------------------------------
# 1. Realistic 10K-Token Codebase Needle / Code-QA Benchmark Suite (16 Tasks)
# ---------------------------------------------------------------------------

def _filler_module(repo_idx: int, mod_idx: int) -> str:
    """Deterministic realistic Python service module filler (~260 tokens each)."""
    return f"""
# --- file: services/repo_{repo_idx}/worker_{mod_idx:03d}.py ---
from dataclasses import dataclass
from typing import Dict, List, Optional

DEFAULT_TIMEOUT_MS_{mod_idx:03d} = {120 + (mod_idx * 17) % 400}
RETRY_BACKOFF_FACTOR_{mod_idx:03d} = {round(1.1 + (mod_idx % 7) * 0.15, 2)}

@dataclass
class BatchTelemetry_{mod_idx:03d}:
    shard_id: int
    processed_rows: int
    dropped_rows: int
    checksum_hex: str

class PipelineWorker_{mod_idx:03d}:
    def __init__(self, shard_id: int, max_inflight: int = {8 + (mod_idx % 16)}) -> None:
        self.shard_id = shard_id
        self.max_inflight = max_inflight
        self.watermark = 0
        self.metrics: Dict[str, int] = {{"ok": 0, "err": 0, "retries": 0}}

    def dispatch_batch(self, records: List[Dict[str, str]], dry_run: bool = False) -> BatchTelemetry_{mod_idx:03d}:
        accepted = 0
        dropped = 0
        for rec in records:
            if not rec.get("tenant_id") or len(rec.get("payload", "")) == 0:
                dropped += 1
                continue
            accepted += 1
        if not dry_run:
            self.watermark += accepted
            self.metrics["ok"] += accepted
            self.metrics["err"] += dropped
        tag = f"r{repo_idx}m{mod_idx:03d}s{{self.shard_id:02d}}"
        return BatchTelemetry_{mod_idx:03d}(
            shard_id=self.shard_id,
            processed_rows=accepted,
            dropped_rows=dropped,
            checksum_hex=tag,
        )
"""


def build_code_qa_suite(n_repos: int = 4, modules_per_repo: int = 38) -> list[dict[str, Any]]:
    """Build 4 long-context (~10K token) Python repos x 4 needle code-QA tasks = 16 tasks."""
    repo_specs = [
        {
            "repo_id": "atlas_scheduler",
            "needles": [
                (
                    3,
                    "10%",
                    """
# --- file: services/repo_0/quorum_lease.py ---
QUORUM_FAILOVER_TOKEN = "QRM-7492-DELTA"
LEASE_EPOCH_WINDOW_SEC = 47

def compute_quorum_epoch(node_rank: int) -> str:
    # Active failover credential for primary scheduler ring
    return f"{QUORUM_FAILOVER_TOKEN}:{node_rank}"
""",
                    "In `services/repo_0/quorum_lease.py`, what is the exact string value of `QUORUM_FAILOVER_TOKEN`? Answer with ONLY the exact string value.",
                    "QRM-7492-DELTA",
                ),
                (
                    13,
                    "35%",
                    """
# --- file: services/repo_0/gpu_quota.py ---
MAX_PREEMPTIBLE_SLOTS = 318
EMERGENCY_DRAIN_CODE = "DRAIN-8841-NORTH"

def get_drain_policy() -> dict:
    return {"slots": MAX_PREEMPTIBLE_SLOTS, "code": EMERGENCY_DRAIN_CODE}
""",
                    "In `services/repo_0/gpu_quota.py`, what is the exact string value of `EMERGENCY_DRAIN_CODE`? Answer with ONLY the exact string value.",
                    "DRAIN-8841-NORTH",
                ),
                (
                    24,
                    "65%",
                    """
# --- file: services/repo_0/checkpoint_ring.py ---
SNAPSHOT_MAGIC_HEADER = "SNAP-5519-OMEGA"
CRC_POLYNOMIAL_ID = 0x1EDC6F41

def format_snapshot_banner() -> str:
    return SNAPSHOT_MAGIC_HEADER
""",
                    "In `services/repo_0/checkpoint_ring.py`, what is the exact string value of `SNAPSHOT_MAGIC_HEADER`? Answer with ONLY the exact string value.",
                    "SNAP-5519-OMEGA",
                ),
                (
                    35,
                    "92%",
                    """
# --- file: services/repo_0/audit_sink.py ---
AUDIT_SIGNING_KEY_ID = "KEY-9034-SIGMA"
FLUSH_INTERVAL_MS = 250

def active_audit_key() -> str:
    return AUDIT_SIGNING_KEY_ID
""",
                    "In `services/repo_0/audit_sink.py`, what is the exact string value of `AUDIT_SIGNING_KEY_ID`? Answer with ONLY the exact string value.",
                    "KEY-9034-SIGMA",
                ),
            ],
        },
        {
            "repo_id": "vortex_storage",
            "needles": [
                (
                    4,
                    "12%",
                    """
# --- file: services/repo_1/nvme_tier.py ---
NVME_STRIPE_SENTINEL = "NVME-6128-ALPHA"
BLOCK_ALIGNMENT_BYTES = 4096

def verify_stripe_header(tag: str) -> bool:
    return tag == NVME_STRIPE_SENTINEL
""",
                    "In `services/repo_1/nvme_tier.py`, what is the exact string value of `NVME_STRIPE_SENTINEL`? Answer with ONLY the exact string value.",
                    "NVME-6128-ALPHA",
                ),
                (
                    14,
                    "37%",
                    """
# --- file: services/repo_1/compactor.py ---
COMPACTION_FENCE_TOKEN = "CMP-3907-GAMMA"
MAX_SST_LEVELS = 6

def current_fence_token() -> str:
    return COMPACTION_FENCE_TOKEN
""",
                    "In `services/repo_1/compactor.py`, what is the exact string value of `COMPACTION_FENCE_TOKEN`? Answer with ONLY the exact string value.",
                    "CMP-3907-GAMMA",
                ),
                (
                    25,
                    "67%",
                    """
# --- file: services/repo_1/wal_replay.py ---
WAL_RECOVERY_MARKER = "WAL-2745-KAPPA"
MAX_REPLAY_SEGMENTS = 128

def get_wal_marker() -> str:
    return WAL_RECOVERY_MARKER
""",
                    "In `services/repo_1/wal_replay.py`, what is the exact string value of `WAL_RECOVERY_MARKER`? Answer with ONLY the exact string value.",
                    "WAL-2745-KAPPA",
                ),
                (
                    34,
                    "90%",
                    """
# --- file: services/repo_1/erasure_codec.py ---
PARITY_MATRIX_TAG = "RS-8163-ZETA"
DATA_SHARDS = 10
PARITY_SHARDS = 4
""",
                    "In `services/repo_1/erasure_codec.py`, what is the exact string value of `PARITY_MATRIX_TAG`? Answer with ONLY the exact string value.",
                    "RS-8163-ZETA",
                ),
            ],
        },
        {
            "repo_id": "helios_router",
            "needles": [
                (
                    2,
                    "8%",
                    """
# --- file: services/repo_2/ingress_gate.py ---
CIRCUIT_BREAKER_CODE = "CBK-4821-THETA"
BURST_LIMIT_RPS = 9500

def breaker_identifier() -> str:
    return CIRCUIT_BREAKER_CODE
""",
                    "In `services/repo_2/ingress_gate.py`, what is the exact string value of `CIRCUIT_BREAKER_CODE`? Answer with ONLY the exact string value.",
                    "CBK-4821-THETA",
                ),
                (
                    15,
                    "40%",
                    """
# --- file: services/repo_2/canary_split.py ---
CANARY_COHORT_LABEL = "CNR-1956-LAMBDA"
DEFAULT_CANARY_PCT = 5

def active_canary_label() -> str:
    return CANARY_COHORT_LABEL
""",
                    "In `services/repo_2/canary_split.py`, what is the exact string value of `CANARY_COHORT_LABEL`? Answer with ONLY the exact string value.",
                    "CNR-1956-LAMBDA",
                ),
                (
                    23,
                    "62%",
                    """
# --- file: services/repo_2/tls_pinning.py ---
ROOT_CERT_FINGERPRINT = "TLS-7304-EPSILON"
ROTATION_GRACE_HOURS = 72
""",
                    "In `services/repo_2/tls_pinning.py`, what is the exact string value of `ROOT_CERT_FINGERPRINT`? Answer with ONLY the exact string value.",
                    "TLS-7304-EPSILON",
                ),
                (
                    36,
                    "95%",
                    """
# --- file: services/repo_2/trace_exporter.py ---
OTEL_SAMPLER_TAG = "OTL-6490-UPSILON"
EXPORT_BATCH_SIZE = 512
""",
                    "In `services/repo_2/trace_exporter.py`, what is the exact string value of `OTEL_SAMPLER_TAG`? Answer with ONLY the exact string value.",
                    "OTL-6490-UPSILON",
                ),
            ],
        },
        {
            "repo_id": "cobalt_compiler",
            "needles": [
                (
                    5,
                    "14%",
                    """
# --- file: services/repo_3/ir_pass.py ---
IR_VERIFIER_SENTINEL = "IRV-5283-BETA"
MAX_INLINE_DEPTH = 9
""",
                    "In `services/repo_3/ir_pass.py`, what is the exact string value of `IR_VERIFIER_SENTINEL`? Answer with ONLY the exact string value.",
                    "IRV-5283-BETA",
                ),
                (
                    16,
                    "42%",
                    """
# --- file: services/repo_3/regalloc.py ---
SPILL_SLOT_SIGNATURE = "REG-8614-OMICRON"
CALLEE_SAVED_COUNT = 12
""",
                    "In `services/repo_3/regalloc.py`, what is the exact string value of `SPILL_SLOT_SIGNATURE`? Answer with ONLY the exact string value.",
                    "SPILL_SLOT_SIGNATURE" if False else "REG-8614-OMICRON",
                ),
                (
                    26,
                    "69%",
                    """
# --- file: services/repo_3/linker_map.py ---
SYMBOL_TABLE_MAGIC = "SYM-3179-TAU"
ALIGNMENT_GRANULE = 64
""",
                    "In `services/repo_3/linker_map.py`, what is the exact string value of `SYMBOL_TABLE_MAGIC`? Answer with ONLY the exact string value.",
                    "SYM-3179-TAU",
                ),
                (
                    33,
                    "88%",
                    """
# --- file: services/repo_3/codegen_emit.py ---
ABI_TARGET_STAMP = "ABI-9420-CHI"
VECTOR_LANE_WIDTH = 256
""",
                    "In `services/repo_3/codegen_emit.py`, what is the exact string value of `ABI_TARGET_STAMP`? Answer with ONLY the exact string value.",
                    "ABI-9420-CHI",
                ),
            ],
        },
    ]

    contexts = []
    for r_idx, spec in enumerate(repo_specs[:n_repos]):
        needle_map = {pos: code for (pos, _depth, code, _q, _a) in spec["needles"]}
        chunks = [
            f"# Repository: {spec['repo_id']}\n"
            "# Read all source files carefully. You will be asked exact questions about constants in specific files.\n"
        ]
        for m_idx in range(modules_per_repo):
            chunks.append(_filler_module(r_idx, m_idx))
            if m_idx in needle_map:
                chunks.append(needle_map[m_idx])
        context_text = "\n".join(chunks)
        questions = [
            {
                "task_id": f"{spec['repo_id']}_q{q_i}",
                "depth_label": depth,
                "question": q_txt,
                "answer": ans,
            }
            for q_i, (_pos, depth, _code, q_txt, ans) in enumerate(spec["needles"])
        ]
        contexts.append(
            {
                "repo_id": spec["repo_id"],
                "context_text": context_text,
                "questions": questions,
            }
        )
    return contexts


# ---------------------------------------------------------------------------
# 2. GPU-Accelerated Quantizers Matching Exact KVHawk Algorithms
# ---------------------------------------------------------------------------

def _fwht_torch(x):
    """In-place-equivalent orthonormal Fast Walsh-Hadamard Transform on last dim (power of 2)."""
    import torch

    orig_shape = x.shape
    d = orig_shape[-1]
    y = x.reshape(-1, d).float()
    h = 1
    while h < d:
        y = y.view(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(-1, d)
        h *= 2
    y = y / math.sqrt(d)
    return y.reshape(orig_shape)


def _quantize_dequantize_3bit_wht_torch(x, seed: int = 20260501):
    """KVHawk v1.0.0 Arm 2: per-channel mean-centered + randomized FWHT + 3-bit Lloyd-Max (g=128)."""
    import torch

    # x: (B, H, T, D)
    orig_dtype = x.dtype
    xf = x.float()
    # 1. Per-channel mean centering across T
    mean = xf.mean(dim=-2, keepdim=True).half().float()
    xc = xf - mean

    # 2. Deterministic random sign flip + FWHT (2-stage randomized FWHT)
    d = xc.shape[-1]
    gen = torch.Generator(device=xc.device)
    gen.manual_seed(seed)
    signs1 = (torch.randint(0, 2, (d,), generator=gen, device=xc.device, dtype=torch.float32) * 2.0 - 1.0)
    signs2 = (torch.randint(0, 2, (d,), generator=gen, device=xc.device, dtype=torch.float32) * 2.0 - 1.0)
    xr = _fwht_torch(_fwht_torch(xc * signs1) * signs2)

    # 3. 3-bit Gaussian Lloyd-Max (g=128 = head_dim)
    centroids = torch.tensor(LLOYD_MAX_3BIT_CENTROIDS, device=xc.device, dtype=torch.float32)
    thresholds = torch.tensor(LLOYD_MAX_3BIT_THRESHOLDS, device=xc.device, dtype=torch.float32)
    rms = torch.sqrt(torch.mean(xr * xr, dim=-1, keepdim=True) + 1e-12).clamp(min=1e-6).half().float()
    normed = xr / rms
    idx = torch.bucketize(normed, thresholds)
    xr_hat = centroids[idx] * rms

    # 4. Inverse FWHT + sign flip + add back mean
    xc_hat = _fwht_torch(_fwht_torch(xr_hat) * signs2) * signs1
    x_hat = xc_hat + mean
    return x_hat.to(orig_dtype)


def _quantize_dequantize_naive_2bit_torch(x):
    """Arm 3 (Control): Naive 2-bit Gaussian Lloyd-Max WITHOUT centering, TRQ, or GaugeRoPE."""
    import torch

    orig_dtype = x.dtype
    xf = x.float()
    centroids = torch.tensor(LLOYD_MAX_2BIT_CENTROIDS, device=xf.device, dtype=torch.float32)
    thresholds = torch.tensor(LLOYD_MAX_2BIT_THRESHOLDS, device=xf.device, dtype=torch.float32)
    rms = torch.sqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + 1e-12).clamp(min=1e-6).half().float()
    normed = xf / rms
    idx = torch.bucketize(normed, thresholds)
    x_hat = centroids[idx] * rms
    return x_hat.to(orig_dtype)


def _apply_gaugerope_torch(k, inverse: bool = False, phi=None):
    """SO(2) frequency-pair GaugeRoPE alignment for half-split RoPE keys (Qwen2.5 layout)."""
    import torch

    # k: (B, H, T, D)
    d = k.shape[-1]
    half = d // 2
    a = k[..., :half]
    b = k[..., half:]

    if phi is None:
        # Fit per-head, per-frequency-pair principal angle across T
        cxx = torch.mean(a * a, dim=-2)
        cyy = torch.mean(b * b, dim=-2)
        cxy = torch.mean(a * b, dim=-2)
        alpha = 0.5 * torch.atan2(2.0 * cxy, cxx - cyy)
        phi = alpha - (math.pi / 4.0)  # align principal axis to pi/4 (equal pair variance)

    angle = phi if inverse else -phi
    cos_a = torch.cos(angle).unsqueeze(-2)
    sin_a = torch.sin(angle).unsqueeze(-2)
    a_rot = cos_a * a - sin_a * b
    b_rot = sin_a * a + cos_a * b
    return torch.cat([a_rot, b_rot], dim=-1), phi


def _quantize_dequantize_trq2bit_torch(x, use_gaugerope: bool = False):
    """Arm 4: KVHawk v1.2.0 TRQ-2Bit (centered + online 2-bit Givens tree + 2-bit Lloyd-Max) + optional GaugeRoPE."""
    import torch

    orig_dtype = x.dtype
    xf = x.float()
    B, H, T, D = xf.shape

    # Optional GaugeRoPE frequency-pair SO(2) alignment (for K)
    phi = None
    if use_gaugerope:
        xf, phi = _apply_gaugerope_torch(xf, inverse=False, phi=None)

    # 1. Per-channel mean centering across T
    mean = xf.mean(dim=-2, keepdim=True).half().float()
    y = (xf - mean).clone()

    # 2. Online 2-bit Givens rotation tree (per head, vectorized across B*H)
    n_stages = int(round(math.log2(D)))
    cos_tbl = torch.tensor(TRQ_GIVENS_COS, device=y.device, dtype=torch.float32)
    sin_tbl = torch.tensor(TRQ_GIVENS_SIN, device=y.device, dtype=torch.float32)
    tie_eps = (3e-7, 4e-7, 2e-7, 0.0)

    y_bh = y.reshape(B * H, T, D)
    fit_stride = max(1, T // 2048)
    angle_codes_all = []

    for s in range(n_stages):
        stride = 1 << s
        block = stride * 2
        n_blocks = D // block

        v = y_bh.reshape(B * H, T, n_blocks, 2, stride)
        a = v[:, :, :, 0, :].reshape(B * H, T, D // 2)
        b = v[:, :, :, 1, :].reshape(B * H, T, D // 2)

        a_sub = a[:, ::fit_stride, :]
        b_sub = b[:, ::fit_stride, :]

        best_score = torch.full((B * H, D // 2), float("inf"), device=y.device, dtype=torch.float32)
        best_code = torch.full((B * H, D // 2), 3, device=y.device, dtype=torch.long)

        for code in range(4):
            c = cos_tbl[code]
            sn = sin_tbl[code]
            ap = c * a_sub + sn * b_sub
            bp = -sn * a_sub + c * b_sub
            ap2 = ap * ap
            bp2 = bp * bp
            score = torch.mean(ap2 * ap2 + bp2 * bp2, dim=1) * (1.0 + tie_eps[code])
            better = score < best_score
            best_score = torch.where(better, score, best_score)
            best_code = torch.where(better, torch.full_like(best_code, code), best_code)

        angle_codes_all.append(best_code)
        c_sel = cos_tbl[best_code].unsqueeze(1)
        s_sel = sin_tbl[best_code].unsqueeze(1)
        a_new = c_sel * a + s_sel * b
        b_new = -s_sel * a + c_sel * b
        v[:, :, :, 0, :] = a_new.reshape(B * H, T, n_blocks, stride)
        v[:, :, :, 1, :] = b_new.reshape(B * H, T, n_blocks, stride)

    # 3. 2-bit Gaussian Lloyd-Max quantization (g=128 = head_dim)
    centroids = torch.tensor(LLOYD_MAX_2BIT_CENTROIDS, device=y.device, dtype=torch.float32)
    thresholds = torch.tensor(LLOYD_MAX_2BIT_THRESHOLDS, device=y.device, dtype=torch.float32)
    rms = torch.sqrt(torch.mean(y_bh * y_bh, dim=-1, keepdim=True) + 1e-12).clamp(min=1e-6).half().float()
    normed = y_bh / rms
    idx = torch.bucketize(normed, thresholds)
    rec = centroids[idx] * rms

    # 4. Inverse Givens rotation tree
    for s in range(n_stages - 1, -1, -1):
        stride = 1 << s
        block = stride * 2
        n_blocks = D // block
        v = rec.reshape(B * H, T, n_blocks, 2, stride)
        ap = v[:, :, :, 0, :].reshape(B * H, T, D // 2)
        bp = v[:, :, :, 1, :].reshape(B * H, T, D // 2)
        code_s = angle_codes_all[s]
        c_sel = cos_tbl[code_s].unsqueeze(1)
        s_sel = sin_tbl[code_s].unsqueeze(1)
        a_rec = c_sel * ap - s_sel * bp
        b_rec = s_sel * ap + c_sel * bp
        v[:, :, :, 0, :] = a_rec.reshape(B * H, T, n_blocks, stride)
        v[:, :, :, 1, :] = b_rec.reshape(B * H, T, n_blocks, stride)

    x_hat = rec.reshape(B, H, T, D) + mean
    if use_gaugerope and phi is not None:
        x_hat, _ = _apply_gaugerope_torch(x_hat, inverse=True, phi=phi)

    return x_hat.to(orig_dtype)


def _quantize_dequantize_3bit_wht_gaugerope_torch(x, seed: int = 20260501):
    """3-bit WHT + GaugeRoPE for K in the diagnostic hybrid arm."""
    orig_dtype = x.dtype
    xf, phi = _apply_gaugerope_torch(x.float(), inverse=False, phi=None)
    xh = _quantize_dequantize_3bit_wht_torch(xf, seed=seed)
    xh, _ = _apply_gaugerope_torch(xh.float(), inverse=True, phi=phi)
    return xh.to(orig_dtype)


# ---------------------------------------------------------------------------
# 3. DynamicCache Helpers & Chunked Prefill + Cached Evaluation
# ---------------------------------------------------------------------------

def _get_kv_lists(cache):
    """Support both transformers v4 (`key_cache`/`value_cache`) and v5 (`layers[i].keys`)."""
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return cache.key_cache, cache.value_cache
    if hasattr(cache, "layers"):
        return [l.keys for l in cache.layers], [l.values for l in cache.layers]
    raise RuntimeError(f"Unsupported cache object: {type(cache)}")


def _clone_cache_from_kv(k_list, v_list):
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(zip(k_list, v_list)):
        cache.update(k.clone(), v.clone(), layer_idx)
    return cache


def _prefill_chunked(model, input_ids, chunk_size: int = 2048):
    """Chunked prefill to keep peak VRAM low on L4 24GB."""
    import torch
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    seq_len = input_ids.shape[1]
    with torch.no_grad():
        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            chunk = input_ids[:, start:end]
            out = model(input_ids=chunk, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
    k_list, v_list = _get_kv_lists(cache)
    return [k.clone() for k in k_list], [v.clone() for v in v_list]


def _eval_question_with_kv(
    model,
    tokenizer,
    k_list,
    v_list,
    question_prompt_ids,
    max_new_tokens: int = 24,
):
    """Feed question tokens against cached prefix KV, return (first_token_logits, generated_text)."""
    import torch

    cache = _clone_cache_from_kv(k_list, v_list)
    with torch.no_grad():
        out = model(input_ids=question_prompt_ids, past_key_values=cache, use_cache=True)
        first_logits = out.logits[:, -1, :].float().clone()
        next_tok = torch.argmax(first_logits, dim=-1, keepdim=True)
        generated = [int(next_tok.item())]
        cache = out.past_key_values

        eos_ids = set()
        if tokenizer.eos_token_id is not None:
            eos_ids.add(int(tokenizer.eos_token_id))
        if hasattr(model.config, "eos_token_id") and model.config.eos_token_id is not None:
            if isinstance(model.config.eos_token_id, (list, tuple)):
                eos_ids.update(int(x) for x in model.config.eos_token_id)
            else:
                eos_ids.add(int(model.config.eos_token_id))

        for _ in range(max_new_tokens - 1):
            if generated[-1] in eos_ids:
                break
            out = model(input_ids=next_tok, past_key_values=cache, use_cache=True)
            logits = out.logits[:, -1, :]
            next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            generated.append(int(next_tok.item()))
            cache = out.past_key_values

    del cache
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return first_logits, text


def _kl_divergence(ref_logits, test_logits) -> float:
    import torch
    import torch.nn.functional as F

    log_p = F.log_softmax(ref_logits.float(), dim=-1)
    log_q = F.log_softmax(test_logits.float(), dim=-1)
    p = log_p.exp()
    kl = torch.sum(p * (log_p - log_q), dim=-1)
    return float(kl.mean().item())


# ---------------------------------------------------------------------------
# 4. Main Benchmark Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--modules-per-repo", type=int, default=38)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--output", default="/tmp/v120_sub3bit_trq_report.json")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[v1.2.0 Play 4] Device: {gpu_name} | Model: {args.model}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    n_layers = int(model.config.num_hidden_layers)
    n_kv_heads = int(getattr(model.config, "num_key_value_heads", model.config.num_attention_heads))
    head_dim = int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads))
    print(f"[v1.2.0 Play 4] Geometry: L={n_layers}, H_kv={n_kv_heads}, D={head_dim}", flush=True)

    # Exact bytes/token per arm for this model
    bf16_bpt = 2 * n_layers * n_kv_heads * (head_dim * 2)
    b3_bpt = 2 * n_layers * n_kv_heads * ((head_dim * 3) // 8 + 2)
    b2_bpt = 2 * n_layers * n_kv_heads * ((head_dim * 2) // 8 + 2)
    hybrid_bpt = n_layers * n_kv_heads * (((head_dim * 3) // 8 + 2) + ((head_dim * 2) // 8 + 2))

    arm_specs = [
        {"name": "bf16_lossless", "label": "Arm 1: Lossless BF16 KV", "bytes_per_tok": bf16_bpt},
        {"name": "kvhawk_3bit_wht_g128", "label": "Arm 2: KVHawk v1.0.0 3-bit WHT (g=128)", "bytes_per_tok": b3_bpt},
        {"name": "naive_2bit_control", "label": "Arm 3: Naive 2-bit Control (no TRQ/center)", "bytes_per_tok": b2_bpt},
        {"name": "trq2bit_gaugerope", "label": "Arm 4: KVHawk TRQ-2Bit + GaugeRoPE (2-bit)", "bytes_per_tok": b2_bpt},
        {"name": "hybrid_3bitK_2bitV_trq", "label": "Arm 4b: Hybrid 3-bit K (WHT+Gauge) / 2-bit V (TRQ)", "bytes_per_tok": hybrid_bpt},
    ]

    contexts = build_code_qa_suite(n_repos=4, modules_per_repo=args.modules_per_repo)

    arm_results: dict[str, dict[str, Any]] = {
        spec["name"]: {
            "label": spec["label"],
            "bytes_per_tok": spec["bytes_per_tok"],
            "compression_vs_bf16": round(bf16_bpt / spec["bytes_per_tok"], 4),
            "compression_vs_3bit": round(b3_bpt / spec["bytes_per_tok"], 4),
            "correct": 0,
            "total": 0,
            "kl_list": [],
            "quant_ms_list": [],
            "k_cos_list": [],
            "v_cos_list": [],
            "k_snr_list": [],
            "v_snr_list": [],
            "tasks": [],
        }
        for spec in arm_specs
    }

    context_lengths = []
    cpu_pack_benchmark: dict[str, Any] = {}
    kronecker_kpe_real_metrics: dict[str, Any] = {}

    for ctx_idx, ctx in enumerate(contexts):
        prefix_text = (
            "<|im_start|>system\nYou are a precise code analysis assistant. "
            "Answer with ONLY the exact constant value requested.<|im_end|>\n"
            f"<|im_start|>user\n{ctx['context_text']}\n"
        )
        prefix_ids = tokenizer(prefix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        seq_len = int(prefix_ids.shape[1])
        context_lengths.append(seq_len)
        print(f"\n[Context {ctx_idx+1}/{len(contexts)}] {ctx['repo_id']} | tokens={seq_len}", flush=True)

        k_bf16, v_bf16 = _prefill_chunked(model, prefix_ids, chunk_size=args.chunk_size)

        # On first context, measure real CPU pack/unpack latency + real Kronecker k_pe on layer 0 & 14 keys
        if ctx_idx == 0:
            k0_np = k_bf16[0][0].float().cpu().numpy()  # (H_kv, T, D)
            trq_cpu = TRQ2BitQuantizer(group_size=128, quant_mode="lloyd_max", center_mean=True, use_trq=True)
            t0 = time.perf_counter()
            p0 = trq_cpu.quantize(k0_np)
            t1 = time.perf_counter()
            _ = trq_cpu.dequantize(p0)
            t2 = time.perf_counter()
            # Scale 1-layer K CPU pack/unpack time to full cache (28 layers x K+V = 56 tensors)
            one_tensor_pack_ms = (t1 - t0) * 1000.0
            one_tensor_unpack_ms = (t2 - t1) * 1000.0
            cpu_pack_benchmark = {
                "seq_len": seq_len,
                "single_layer_k_pack_ms": round(one_tensor_pack_ms, 2),
                "single_layer_k_unpack_ms": round(one_tensor_unpack_ms, 2),
                "estimated_full_28L_kv_cpu_pack_ms": round(one_tensor_pack_ms * n_layers * 2, 2),
                "estimated_full_28L_kv_cpu_unpack_ms": round(one_tensor_unpack_ms * n_layers * 2, 2),
                "packed_bytes_per_vec": p0.payload_bytes_per_vector(),
                "metadata_bytes_per_layer_k": p0.metadata_bytes(),
            }

            # Real Kronecker-separable k_pe reconstruction test on first 64 dims of real Qwen keys (L=0, L=14)
            proj = GaugeRoPEProjector(rope_layout="half")
            k_sample = k_bf16[n_layers // 2][0, 0, :512, :64].float().cpu().numpy()  # (512, 64)
            p_r1 = proj.compress_k_pe_kronecker(k_sample, p=8, q=8, rank=1, factor_bits=8)
            p_r2 = proj.compress_k_pe_kronecker(k_sample, p=8, q=8, rank=2, factor_bits=8)
            m_r1 = quantization_metrics(k_sample, proj.decompress_k_pe_kronecker(p_r1))
            m_r2 = quantization_metrics(k_sample, proj.decompress_k_pe_kronecker(p_r2))
            mla_trq = GaugeRoPEProjector.estimate_mla_compression(k_pe_mode="trq2bit")
            mla_k1 = GaugeRoPEProjector.estimate_mla_compression(k_pe_mode="kronecker_r1_int8")
            mla_k2 = GaugeRoPEProjector.estimate_mla_compression(k_pe_mode="kronecker_r2_int8")
            kronecker_kpe_real_metrics = {
                "real_64d_key_rank1_int8": {"bytes_per_tok": p_r1.bytes_per_token(), **m_r1},
                "real_64d_key_rank2_int8": {"bytes_per_tok": p_r2.bytes_per_token(), **m_r2},
                "mla_estimate_trq2bit": mla_trq.to_dict(),
                "mla_estimate_kronecker_r1_int8": mla_k1.to_dict(),
                "mla_estimate_kronecker_r2_int8": mla_k2.to_dict(),
            }

        # Pre-tokenize the 4 questions for this context
        q_tokens = []
        for q_item in ctx["questions"]:
            q_str = f"\nQuestion: {q_item['question']}<|im_end|>\n<|im_start|>assistant\n"
            q_ids = tokenizer(q_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            q_tokens.append((q_item, q_ids))

        # First run Arm 1 (BF16) to capture reference logits
        ref_logits_map: dict[str, Any] = {}

        for spec in arm_specs:
            arm_name = spec["name"]
            torch.cuda.synchronize()
            t_q0 = time.perf_counter()

            if arm_name == "bf16_lossless":
                k_arm, v_arm = k_bf16, v_bf16
            elif arm_name == "kvhawk_3bit_wht_g128":
                k_arm = [_quantize_dequantize_3bit_wht_torch(k, seed=20260501 + i) for i, k in enumerate(k_bf16)]
                v_arm = [_quantize_dequantize_3bit_wht_torch(v, seed=30260501 + i) for i, v in enumerate(v_bf16)]
            elif arm_name == "naive_2bit_control":
                k_arm = [_quantize_dequantize_naive_2bit_torch(k) for k in k_bf16]
                v_arm = [_quantize_dequantize_naive_2bit_torch(v) for v in v_bf16]
            elif arm_name == "trq2bit_gaugerope":
                k_arm = [_quantize_dequantize_trq2bit_torch(k, use_gaugerope=True) for k in k_bf16]
                v_arm = [_quantize_dequantize_trq2bit_torch(v, use_gaugerope=False) for v in v_bf16]
            elif arm_name == "hybrid_3bitK_2bitV_trq":
                k_arm = [_quantize_dequantize_3bit_wht_gaugerope_torch(k, seed=20260501 + i) for i, k in enumerate(k_bf16)]
                v_arm = [_quantize_dequantize_trq2bit_torch(v, use_gaugerope=False) for v in v_bf16]
            else:
                raise ValueError(arm_name)

            torch.cuda.synchronize()
            quant_ms = (time.perf_counter() - t_q0) * 1000.0
            arm_results[arm_name]["quant_ms_list"].append(quant_ms)

            # Measure K & V cosine/SNR on middle layer (L // 2)
            mid = n_layers // 2
            km = quantization_metrics(
                k_bf16[mid][0, :, :512, :].float().cpu().numpy(),
                k_arm[mid][0, :, :512, :].float().cpu().numpy(),
            )
            vm = quantization_metrics(
                v_bf16[mid][0, :, :512, :].float().cpu().numpy(),
                v_arm[mid][0, :, :512, :].float().cpu().numpy(),
            )
            arm_results[arm_name]["k_cos_list"].append(km["mean_cosine"])
            arm_results[arm_name]["v_cos_list"].append(vm["mean_cosine"])
            arm_results[arm_name]["k_snr_list"].append(km["snr_db"])
            arm_results[arm_name]["v_snr_list"].append(vm["snr_db"])

            # Evaluate all 4 questions on this context
            for q_item, q_ids in q_tokens:
                logits, pred_text = _eval_question_with_kv(model, tokenizer, k_arm, v_arm, q_ids, max_new_tokens=24)
                tid = q_item["task_id"]
                if arm_name == "bf16_lossless":
                    ref_logits_map[tid] = logits
                    kl_val = 0.0
                else:
                    kl_val = _kl_divergence(ref_logits_map[tid], logits)

                is_ok = q_item["answer"] in pred_text
                arm_results[arm_name]["correct"] += int(is_ok)
                arm_results[arm_name]["total"] += 1
                arm_results[arm_name]["kl_list"].append(kl_val)
                arm_results[arm_name]["tasks"].append(
                    {
                        "task_id": tid,
                        "depth": q_item["depth_label"],
                        "expected": q_item["answer"],
                        "predicted": pred_text,
                        "correct": is_ok,
                        "kl": round(kl_val, 6),
                    }
                )

            print(
                f"  [{arm_name:24s}] running acc={arm_results[arm_name]['correct']}/{arm_results[arm_name]['total']} "
                f"| mean_KL={np.mean(arm_results[arm_name]['kl_list']):.5f} "
                f"| K_cos={km['mean_cosine']:.4f} V_cos={vm['mean_cosine']:.4f} "
                f"| gpu_q+dq={quant_ms:.1f}ms",
                flush=True,
            )

            if arm_name != "bf16_lossless":
                del k_arm, v_arm
                torch.cuda.empty_cache()

        del k_bf16, v_bf16, ref_logits_map
        gc.collect()
        torch.cuda.empty_cache()

    # Aggregate final summary
    summary_arms = {}
    for spec in arm_specs:
        name = spec["name"]
        r = arm_results[name]
        summary_arms[name] = {
            "label": r["label"],
            "bytes_per_tok": r["bytes_per_tok"],
            "compression_vs_bf16": r["compression_vs_bf16"],
            "compression_vs_3bit": r["compression_vs_3bit"],
            "correct": r["correct"],
            "total": r["total"],
            "accuracy_pct": round(100.0 * r["correct"] / max(1, r["total"]), 2),
            "mean_kl": round(float(np.mean(r["kl_list"])), 6),
            "median_kl": round(float(np.median(r["kl_list"])), 6),
            "max_kl": round(float(np.max(r["kl_list"])), 6),
            "mean_k_cosine": round(float(np.mean(r["k_cos_list"])), 5),
            "mean_v_cosine": round(float(np.mean(r["v_cos_list"])), 5),
            "mean_k_snr_db": round(float(np.mean(r["k_snr_list"])), 2),
            "mean_v_snr_db": round(float(np.mean(r["v_snr_list"])), 2),
            "mean_gpu_quant_dequant_ms": round(float(np.mean(r["quant_ms_list"])), 2),
            "tasks": r["tasks"],
        }

    report = {
        "schema": "kvhawk.v120_sub3bit_trq_eval/v1",
        "model": args.model,
        "gpu": gpu_name,
        "geometry": {
            "num_layers": n_layers,
            "num_kv_heads": n_kv_heads,
            "head_dim": head_dim,
        },
        "context_lengths": context_lengths,
        "mean_context_tokens": int(round(float(np.mean(context_lengths)))),
        "total_tasks": 16,
        "wall_seconds": round(time.time() - t_start, 2),
        "cpu_pack_unpack_benchmark": cpu_pack_benchmark,
        "kronecker_kpe_and_mla_budget": kronecker_kpe_real_metrics,
        "arms": summary_arms,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Wrote report to {out_path} in {report['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
