#!/usr/bin/env python3
"""Single-GPU AirLLM-Style Shard-Streaming 64-Layer 1.1T Amazon-FMR/Ergo LongBench-v2 Evaluator.

Streams Amazon-FMR/Ergo (1.1T total / 55B active MoE, 64 layers: 1 dense + 63 MXFP4 MoE,
48 SWA-512 RoPE + 16 Global NoPE) 1 safetensors shard (~9.04 GiB) at a time with double-buffered
1-shard prefetch (`queue.Queue(maxsize=1)`) and immediate disk deletion (`os.remove`).

Runs BOTH arms through the EXACT same 64 loaded layers in a single streaming pass:
  - Arm A: Lossless BF16 KV on all 64 layers (48 SWA-512 + 16 Global NoPE).
  - Arm B: KVHawk 3-Bit Centered Global NoPE KV (`g=128`, 4 FP16/BF16 sinks, zero RoPE rotation)
           on the 16 Global NoPE layers (`layer_idx in {3, 7, ..., 63}`), BF16 on the 48 SWA-512 layers.

Also logs zero-overhead Layer-Lookahead Router Recall (top-8 / top-16) and Active-Expert DMA
bandwidth (B=1 vs B=8 speculative batch) for single-GPU PCIe Gen4/Gen5 tok/s projection.

Usage:
  Smoke test (Stage 1, shards 1..3 only, ~2 min):
    python3 eval_ergo_1t_airllm_longbench.py --mode smoke --output-json /tmp/ergo_smoke.json

  Full 64-layer 1.1T LongBench-v2 shootout (Stage 2, all 65 shards):
    python3 eval_ergo_1t_airllm_longbench.py --mode full --num-tasks 16 --max-seq-len 4096 \
      --output-json /tmp/v090_ergo_1t_airllm_longbench_report.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import queue
import shutil
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Enable HuggingFace Xet high-performance transfer for maximum GCP download bandwidth
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

ERGO_REPO_ID = "Amazon-FMR/Ergo"
LONGBENCH_V2_URL = "https://huggingface.co/datasets/zai-org/LongBench-v2/resolve/main/data.json"

VOCAB_SIZE = 262_144
HIDDEN_SIZE = 8_192
NUM_LAYERS = 64
NUM_DENSE_BLOCKS = 1
NUM_ATTN_HEADS = 64
NUM_KV_HEADS = 8
HEAD_DIM = 128
MOE_INTERMEDIATE_SIZE = 4_096
NUM_EXPERTS = 256
NUM_EXPERTS_PER_TOK = 8
MOE_ROUTED_SCALING_FACTOR = 2.8284271247461903  # sqrt(8)
LOCAL_ATTN_WINDOW = 512
GLOBAL_EVERY_N = 4
ROPE_THETA = 1_000_000.0
RMS_NORM_EPS = 1e-12
NUM_SHARDS = 65

MXFP4_E2M1_LUT = (
    +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def is_global_layer(layer_idx: int) -> bool:
    """Every 4th layer (1-indexed: 3, 7, 11, ..., 63) is Global NoPE full attention."""
    return (layer_idx + 1) % GLOBAL_EVERY_N == 0


def shard_filename(shard_idx_1based: int) -> str:
    return f"model-{shard_idx_1based:05d}-of-{NUM_SHARDS:05d}.safetensors"


def get_disk_used_gib(path: str = "/tmp") -> float:
    usage = shutil.disk_usage(path)
    return round(usage.used / (1024**3), 3)


def get_dir_size_gib(path: str) -> float:
    total = 0
    if os.path.exists(path):
        for root, _, files in os.walk(path):
            for fn in files:
                fp = os.path.join(root, fn)
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
    return round(total / (1024**3), 3)


def download_shard_to_dir(shard_idx: int, cache_dir: str) -> tuple[str, float, float]:
    """Download one safetensors shard into cache_dir; return (path, size_gib, elapsed_s)."""
    from huggingface_hub import hf_hub_download

    fname = shard_filename(shard_idx)
    t0 = time.perf_counter()
    path = hf_hub_download(
        repo_id=ERGO_REPO_ID,
        filename=fname,
        local_dir=cache_dir,
    )
    elapsed = time.perf_counter() - t0
    size_gib = os.path.getsize(path) / (1024**3)
    return path, size_gib, elapsed


class DoubleBufferedShardStreamer:
    """Prefetches shard i+1 while shard i executes, deleting shard i immediately on release."""

    def __init__(self, shard_ids: list[int], cache_dir: str) -> None:
        self._shard_ids = list(shard_ids)
        self._cache_dir = cache_dir
        self._q: queue.Queue[Any] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _worker(self) -> None:
        try:
            for sid in self._shard_ids:
                if self._stop.is_set():
                    break
                path, size_gib, dl_s = download_shard_to_dir(sid, self._cache_dir)
                if self._stop.is_set():
                    self._rm(path)
                    break
                self._q.put((sid, path, size_gib, dl_s))
            self._q.put(None)
        except BaseException as exc:
            self._q.put(exc)

    @staticmethod
    def _rm(path: str) -> None:
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except OSError:
            pass

    def __iter__(self):
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                sid, path, size_gib, dl_s = item
                try:
                    yield sid, path, size_gib, dl_s
                finally:
                    self._rm(path)
        finally:
            self._stop.set()
            while True:
                try:
                    leftover = self._q.get_nowait()
                except queue.Empty:
                    break
                if isinstance(leftover, tuple):
                    self._rm(leftover[1])
            if self._thread is not None:
                self._thread.join(timeout=10.0)


def load_longbench_v2_tasks(
    num_tasks: int,
    cache_path: str = "/tmp/longbench_v2_data.json",
    domain_filter: str = "mixed",
) -> list[dict[str, Any]]:
    """Download and select N real zai-org/LongBench-v2 tasks (Code Repo or mixed Code+Doc QA)."""
    if not os.path.exists(cache_path):
        print(f"[DATA] Downloading LongBench-v2 data.json -> {cache_path} ...", flush=True)
        urllib.request.urlretrieve(LONGBENCH_V2_URL, cache_path)
    with open(cache_path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    # Prioritize Code Repository Understanding & Single-Document QA with shortest contexts
    # so 4K-8K token budget preserves maximum real evidence.
    def sort_key(r: dict[str, Any]) -> tuple[int, int, str]:
        dom = r.get("domain", "")
        if "Code Repository" in dom:
            prio = 0
        elif "Single-Document" in dom:
            prio = 1
        elif "Multi-Document" in dom:
            prio = 2
        else:
            prio = 3
        return (prio, len(r.get("context", "")), r.get("_id", ""))

    code_rows = sorted(
        [r for r in rows if "Code Repository" in r.get("domain", "") and r.get("answer") in ("A", "B", "C", "D")],
        key=lambda r: (len(r.get("context", "")), r.get("_id", "")),
    )
    if domain_filter == "code":
        return code_rows[:num_tasks]

    doc_rows = sorted(
        [r for r in rows if "Document QA" in r.get("domain", "") and r.get("answer") in ("A", "B", "C", "D")],
        key=lambda r: (len(r.get("context", "")), r.get("_id", "")),
    )
    other_rows = sorted(
        [r for r in rows if r.get("answer") in ("A", "B", "C", "D")],
        key=sort_key,
    )

    n_code = min(len(code_rows), num_tasks // 2)
    n_doc = min(len(doc_rows), num_tasks - n_code)
    selected = code_rows[:n_code] + doc_rows[:n_doc]
    seen_ids = {r["_id"] for r in selected}
    for r in other_rows:
        if len(selected) >= num_tasks:
            break
        if r["_id"] not in seen_ids:
            selected.append(r)
            seen_ids.add(r["_id"])
    return selected[:num_tasks]


def format_ergo_mcq_tokens(tokenizer: Any, task: dict[str, Any], max_seq_len: int) -> list[int]:
    """Build exact Ergo chat-template MCQ prompt ending right before A/B/C/D answer letter."""
    sys_prefix = (
        "System<ctrl0>You are Ergo, a model built by Amazon. You are a helpful agent that is good "
        "at everything. Do not present yourself as a real human being; act as a helpful assistant.<ctrl100>"
        "\nUser<ctrl0>Read the following document carefully and answer the multiple-choice question.\n\n"
        "<document>\n"
    )
    user_suffix = (
        "\n</document>\n\n"
        f"Question: {task['question']}\n\n"
        "Choices:\n"
        f"(A) {task['choice_A']}\n"
        f"(B) {task['choice_B']}\n"
        f"(C) {task['choice_C']}\n"
        f"(D) {task['choice_D']}\n\n"
        "Answer with only the single letter A, B, C, or D.<ctrl100>"
        "\nAssistant<ctrl0><ctrl1><ctrl2>The correct answer is ("
    )
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    prefix_ids = bos + tokenizer.encode(sys_prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(user_suffix, add_special_tokens=False)
    budget = max_seq_len - len(prefix_ids) - len(suffix_ids)
    if budget < 256:
        # Fallback: truncate choices slightly if question+choices are huge
        suffix_ids = suffix_ids[-(max_seq_len - len(prefix_ids) - 256):]
        budget = max_seq_len - len(prefix_ids) - len(suffix_ids)

    ctx_ids = tokenizer.encode(task["context"], add_special_tokens=False)
    if len(ctx_ids) > budget:
        # Head + tail preservation (70% head, 30% tail)
        head_n = int(budget * 0.70)
        tail_n = budget - head_n
        ctx_ids = ctx_ids[:head_n] + ctx_ids[-tail_n:]
    return prefix_ids + ctx_ids + suffix_ids


def resolve_abcd_token_ids(tokenizer: Any) -> dict[str, int]:
    """Verify single-token IDs for 'A', 'B', 'C', 'D' after 'The correct answer is ('."""
    out: dict[str, int] = {}
    for ch in ("A", "B", "C", "D"):
        ids = tokenizer.encode(ch, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"Expected single token for '{ch}', got {ids}")
        out[ch] = int(ids[0])
    return out


# ---------------------------------------------------------------------------
# Bit-exact PyTorch Ergo Layer Kernels (matches transformers modeling_ergo.py)
# ---------------------------------------------------------------------------

def _run_torch_eval(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for Ergo 1.1T streaming eval"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[INIT] Device={gpu_name} ({gpu_total_gib:.2f} GiB VRAM) | mode={args.mode}", flush=True)

    torch.set_grad_enabled(False)
    lut_bf16 = torch.tensor(MXFP4_E2M1_LUT, dtype=torch.bfloat16, device=device)

    def ergo_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
        out = F.rms_norm(x.float(), (weight.shape[0],), weight.float(), eps)
        return out.to(x.dtype)

    def ergo_residual_gate(branch_fp32: torch.Tensor, residual_fp32: torch.Tensor, gate_weight: torch.Tensor) -> torch.Tensor:
        w = gate_weight.float()
        branch_gate = w.sigmoid()
        residual_gate = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * F.softplus(w))
        return branch_gate * branch_fp32 + residual_gate * residual_fp32

    def build_rope_cache(max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32, device=device) / HEAD_DIM))
        pos = torch.arange(max_len, dtype=torch.float64, device=device)
        freqs = pos[:, None] * inv_freq.double()[None, :]
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        return emb.cos().float(), emb.sin().float()  # [max_len, 128] FP32

    def apply_gptj_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # q: [1, 64, S, 128], k: [1, 8, S, 128], cos/sin: [S, 128] FP32
        dtype = q.dtype
        qf = q.float()
        kf = k.float()
        c = cos[None, None, :, :]
        s = sin[None, None, :, :]

        def rot_half(x: torch.Tensor) -> torch.Tensor:
            x1 = x[..., ::2]
            x2 = x[..., 1::2]
            return torch.stack((-x2, x1), dim=-1).flatten(-2)

        return ((qf * c) + (rot_half(qf) * s)).to(dtype), ((kf * c) + (rot_half(kf) * s)).to(dtype)

    def chunked_swa_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        window: int = LOCAL_ATTN_WINDOW,
    ) -> torch.Tensor:
        """Exact causal sliding-window attention (window=512) in O(S * W) memory."""
        seq_len = q.shape[2]
        out = torch.empty_like(q)
        for q0 in range(0, seq_len, window):
            q1 = min(q0 + window, seq_len)
            k0 = max(0, q0 - (window - 1))
            k1 = q1
            q_pos = torch.arange(q0, q1, device=q.device)[:, None]
            k_pos = torch.arange(k0, k1, device=q.device)[None, :]
            mask = (k_pos <= q_pos) & ((q_pos - k_pos) < window)
            out[:, :, q0:q1, :] = F.scaled_dot_product_attention(
                q[:, :, q0:q1, :],
                k[:, :, k0:k1, :],
                v[:, :, k0:k1, :],
                attn_mask=mask,
                enable_gqa=True,
            )
        return out

    def kvhawk_centered_3bit_global_nope(
        x: torch.Tensor,
        num_sinks: int = 4,
    ) -> torch.Tensor:
        """KVHawk 3-bit Centered Global NoPE KV fake-quant (g=128, 4 BF16 sinks, zero RoPE)."""
        seq_len = x.shape[2]
        if seq_len <= num_sinks:
            return x
        body = x[:, :, num_sinks:, :].float()  # [1, 8, S-4, 128]
        mu = body.mean(dim=2, keepdim=True)  # per-head per-channel mean [1, 8, 1, 128]
        centered = body - mu
        # Group size g=128 == head_dim (exact 1 group per head-token)
        lo = centered.amin(dim=-1, keepdim=True)
        hi = centered.amax(dim=-1, keepdim=True)
        scale = (hi - lo).clamp(min=1e-8) / 7.0
        q = torch.round((centered - lo) / scale).clamp_(0.0, 7.0)
        deq = (q * scale + lo + mu).to(x.dtype)
        return torch.cat((x[:, :, :num_sinks, :], deq), dim=2)

    def dequant_mxfp4_expert(blk_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
        """Dequantize one routed expert matrix from packed U8 MXFP4 + E8M0 scales to BF16."""
        out_dim, in_half = blk_u8.shape
        n_groups = scale_u8.shape[1]
        blk_g = blk_u8.view(out_dim, n_groups, 16)
        lo = lut_bf16[(blk_g & 0x0F).to(torch.int32)]
        hi = lut_bf16[(blk_g >> 4).to(torch.int32)]
        w = torch.stack((lo, hi), dim=-1).reshape(out_dim, n_groups, 32)
        exp = (scale_u8.to(torch.int32) - 127).unsqueeze(-1)
        torch.ldexp(w, exp, out=w)
        return w.reshape(out_dim, in_half * 2)

    # 1. Load tokenizer & prepare prompts
    print(f"[TOKENIZER] Loading {ERGO_REPO_ID} tokenizer ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(ERGO_REPO_ID)
    abcd_ids = resolve_abcd_token_ids(tokenizer)
    print(f"[TOKENIZER] Verified A/B/C/D token IDs: {abcd_ids}", flush=True)

    if args.mode == "smoke":
        smoke_prompt = (
            "System<ctrl0>You are Ergo, a model built by Amazon.<ctrl100>"
            "\nUser<ctrl0>What is 2 + 2? (A) 3 (B) 4 (C) 5 (D) 6<ctrl100>"
            "\nAssistant<ctrl0><ctrl1><ctrl2>The correct answer is ("
        )
        bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        prompt_ids_list = [bos + tokenizer.encode(smoke_prompt, add_special_tokens=False)]
        tasks_meta = [{"_id": "smoke_0", "domain": "smoke", "answer": "B", "seq_len": len(prompt_ids_list[0])}]
        shard_ids = [1, 2, 3]
    else:
        tasks = load_longbench_v2_tasks(args.num_tasks, domain_filter=args.domain_filter)
        prompt_ids_list = []
        tasks_meta = []
        for t in tasks:
            ids = format_ergo_mcq_tokens(tokenizer, t, args.max_seq_len)
            prompt_ids_list.append(ids)
            tasks_meta.append({
                "_id": t["_id"],
                "domain": t.get("domain", ""),
                "sub_domain": t.get("sub_domain", ""),
                "difficulty": t.get("difficulty", ""),
                "length": t.get("length", ""),
                "answer": t["answer"],
                "seq_len": len(ids),
            })
        shard_ids = list(range(1, NUM_SHARDS + 1))

    n_tasks = len(prompt_ids_list)
    max_s = max(len(ids) for ids in prompt_ids_list)
    print(
        f"[PROMPTS] N={n_tasks} | seq_len min={min(len(x) for x in prompt_ids_list)}, "
        f"max={max_s}, total_tokens={sum(len(x) for x in prompt_ids_list):,}",
        flush=True,
    )

    cos_cache, sin_cache = build_rope_cache(max_s)

    cache_dir = args.cache_dir
    os.makedirs(cache_dir, exist_ok=True)
    head_path = os.path.join(args.head_dir, "ergo_head.safetensors")
    os.makedirs(args.head_dir, exist_ok=True)

    # Host-RAM FP32 residual streams for Arm A (BF16 KV) and Arm B (KVHawk 3-bit Global NoPE KV)
    hidden_a: list[torch.Tensor] = []
    hidden_b: list[torch.Tensor] = []
    prev_layer_h_tail: torch.Tensor | None = None  # [N * 64, 8192] FP32 for router lookahead

    t_wall_start = time.perf_counter()
    peak_vram_gib = 0.0
    peak_cache_disk_gib = 0.0
    total_downloaded_gib = 0.0
    total_download_s = 0.0
    layer_logs: list[dict[str, Any]] = []
    global_attn_cosines: list[float] = []
    global_cum_cosines: list[float] = []
    lookahead_top8_recalls: list[float] = []
    lookahead_top16_recalls: list[float] = []
    unique_experts_b1_list: list[float] = []
    unique_experts_b8_list: list[float] = []
    mxfp4_dequant_ms_list: list[float] = []

    streamer = DoubleBufferedShardStreamer(shard_ids, cache_dir)
    for sid, spath, size_gib, dl_s in streamer:
        total_downloaded_gib += size_gib
        total_download_s += dl_s
        cache_gib = get_dir_size_gib(cache_dir) + (os.path.getsize(head_path) / (1024**3) if os.path.exists(head_path) else 0.0)
        peak_cache_disk_gib = max(peak_cache_disk_gib, cache_gib)
        mbps = (size_gib * 1024.0) / max(dl_s, 1e-6)

        if sid == 1:
            t0 = time.perf_counter()
            with safe_open(spath, framework="pt", device="cpu") as f:
                emb_w = f.get_tensor("tok_embeddings.weight")  # [262144, 8192] FP32
                for ids in prompt_ids_list:
                    idx_t = torch.tensor(ids, dtype=torch.long)
                    h0 = emb_w.index_select(0, idx_t).float().contiguous()  # [S, 8192] FP32
                    hidden_a.append(h0)
                    hidden_b.append(h0.clone())
                del emb_w
                # Persist final norm + lm_head so shard 1 (12 GiB) can be deleted immediately
                norm_w = f.get_tensor("norm.weight").contiguous()
                out_w = f.get_tensor("output.weight").contiguous()
                save_file({"norm.weight": norm_w, "output.weight": out_w}, head_path)
                del norm_w, out_w
            gc.collect()
            print(
                f"[SHARD 01/65] Embed + save lm_head ({os.path.getsize(head_path)/(1024**3):.2f} GiB) | "
                f"dl={dl_s:.1f}s ({mbps:.0f} MiB/s) | exec={time.perf_counter()-t0:.2f}s | "
                f"emb_norm={hidden_a[0].norm(dim=-1).mean().item():.4f}",
                flush=True,
            )
            continue

        layer_idx = sid - 2
        is_global = is_global_layer(layer_idx)
        is_dense = layer_idx < NUM_DENSE_BLOCKS
        t_layer_start = time.perf_counter()

        # Load entire 1-layer shard onto GPU (~9.06 GiB for MoE, ~1.28 GiB for L0)
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(spath, framework="pt", device="cuda") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

        p = f"layers.{layer_idx}."
        attn_norm_w = tensors[p + "attention_norm.weight"]
        q_norm_w = tensors[p + "attention.q_norm.weight"]
        k_norm_w = tensors[p + "attention.k_norm.weight"]
        wqkv = tensors[p + "attention.wqkv.weight"]
        wo = tensors[p + "attention.wo.weight"]
        post_attn_norm_w = tensors[p + "post_attention_norm.weight"]
        post_attn_res_w = tensors[p + "post_attention_residual.scale"]
        ffn_norm_w = tensors[p + "ffn_norm.weight"]
        post_ffn_norm_w = tensors[p + "post_ffn_norm.weight"]
        post_ffn_res_w = tensors[p + "post_ffn_residual.scale"]

        # Snapshot pre-layer tail of Arm A for NEXT layer's lookahead router metric
        curr_pre_layer_tail = torch.cat(
            [h[-min(64, h.shape[0]):].to(device) for h in hidden_a], dim=0
        )

        # ---- Phase A: Attention per example for both arms ----
        post_attn_a: list[torch.Tensor] = []
        post_attn_b: list[torch.Tensor] = []
        single_layer_cos_samples: list[float] = []

        def run_attn_for_example(h_cpu: torch.Tensor, quantize_global_kv: bool, measure_single_layer: bool = False) -> torch.Tensor:
            h = h_cpu.to(device, non_blocking=True).unsqueeze(0)  # [1, S, 8192] FP32
            s_len = h.shape[1]
            h_in = ergo_rms_norm(h, attn_norm_w).to(torch.bfloat16)
            qkv = F.linear(h_in, wqkv).view(1, s_len, NUM_ATTN_HEADS + 2 * NUM_KV_HEADS, HEAD_DIM)
            q, k, v = qkv.split((NUM_ATTN_HEADS, NUM_KV_HEADS, NUM_KV_HEADS), dim=-2)
            q = ergo_rms_norm(q, q_norm_w).transpose(1, 2)  # [1, 64, S, 128] BF16
            k = ergo_rms_norm(k, k_norm_w).transpose(1, 2)  # [1, 8, S, 128] BF16
            v = v.transpose(1, 2)  # [1, 8, S, 128] BF16

            if not is_global:
                q, k = apply_gptj_rope(q, k, cos_cache[:s_len], sin_cache[:s_len])
                attn_out = chunked_swa_attention(q, k, v, LOCAL_ATTN_WINDOW)
            else:
                if quantize_global_kv:
                    k_use = kvhawk_centered_3bit_global_nope(k, num_sinks=4)
                    v_use = kvhawk_centered_3bit_global_nope(v, num_sinks=4)
                else:
                    k_use, v_use = k, v
                attn_out = F.scaled_dot_product_attention(q, k_use, v_use, is_causal=True, enable_gqa=True)
                if measure_single_layer:
                    k_q = kvhawk_centered_3bit_global_nope(k, num_sinks=4)
                    v_q = kvhawk_centered_3bit_global_nope(v, num_sinks=4)
                    attn_q = F.scaled_dot_product_attention(q, k_q, v_q, is_causal=True, enable_gqa=True)
                    cos_v = F.cosine_similarity(
                        attn_out[:, :, -1, :].reshape(1, -1).float(),
                        attn_q[:, :, -1, :].reshape(1, -1).float(),
                        dim=-1,
                    ).item()
                    single_layer_cos_samples.append(cos_v)
                    del k_q, v_q, attn_q

            attn_out = F.linear(attn_out.transpose(1, 2).reshape(1, s_len, HIDDEN_SIZE), wo)
            attn_out = ergo_rms_norm(attn_out.float(), post_attn_norm_w)
            h_after = ergo_residual_gate(attn_out, h, post_attn_res_w).squeeze(0)  # [S, 8192] FP32
            return h_after.cpu()

        for i in range(n_tasks):
            post_attn_a.append(run_attn_for_example(hidden_a[i], quantize_global_kv=False, measure_single_layer=is_global))
            if args.mode == "full":
                post_attn_b.append(run_attn_for_example(hidden_b[i], quantize_global_kv=True, measure_single_layer=False))

        # ---- Phase B: Dense MLP (L0) or Batched MXFP4 MoE (L1..63) ----
        layer_top8_rec = None
        layer_top16_rec = None
        layer_uniq_b8 = None
        layer_dequant_ms = 0.0

        if is_dense:
            up_w = tensors[p + "feed_forward.up.weight"]
            down_w = tensors[p + "feed_forward.down.weight"]

            def run_dense_ffn(post_attn_list: list[torch.Tensor]) -> list[torch.Tensor]:
                out_cpu: list[torch.Tensor] = []
                for h_cpu in post_attn_list:
                    h_gpu = h_cpu.to(device, non_blocking=True)
                    h_in = ergo_rms_norm(h_gpu, ffn_norm_w).to(torch.bfloat16)
                    mlp_out = F.linear(F.relu(F.linear(h_in, up_w)).square(), down_w)
                    mlp_out = ergo_rms_norm(mlp_out.float(), post_ffn_norm_w)
                    h_next = ergo_residual_gate(mlp_out, h_gpu, post_ffn_res_w)
                    out_cpu.append(h_next.cpu())
                    del h_gpu, h_in, mlp_out, h_next
                return out_cpu

            hidden_a = run_dense_ffn(post_attn_a)
            if args.mode == "full":
                hidden_b = run_dense_ffn(post_attn_b)
        else:
            gate_kernel = tensors[p + "feed_forward.gate_kernel"]  # [8192, 256] BF16
            router_bias = tensors[p + "feed_forward.router_bias"].float()  # [256] FP32
            shared_up = tensors[p + "feed_forward.shared_up_proj"]  # [8192, 8192] BF16 (in, out)
            shared_down = tensors[p + "feed_forward.shared_down_proj"]  # [8192, 8192] BF16 (in, out)
            shared_norm_w = tensors[p + "feed_forward.shared_expert_output_norm.scale"]  # [8192] FP32
            expert_norm_w = tensors[p + "feed_forward.expert_output_norm.scale"]  # [256, 8192] FP32
            up_proj_u8 = tensors[p + "feed_forward.up_proj"]  # [256, 4096, 4096] U8
            up_scale_u8 = tensors[p + "feed_forward.up_proj_scale"]  # [256, 4096, 256] U8
            down_proj_u8 = tensors[p + "feed_forward.down_proj"]  # [256, 8192, 2048] U8
            down_scale_u8 = tensors[p + "feed_forward.down_proj_scale"]  # [256, 8192, 128] U8

            gate_w_fp32 = gate_kernel.float()  # [8192, 256]

            def route_tokens(h_in_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                logits = h_in_bf16.float() @ gate_w_fp32  # [T, 256] FP32
                scores = logits.sigmoid()
                biased = scores + router_bias
                topk_idx = biased.topk(NUM_EXPERTS_PER_TOK, dim=-1, sorted=False).indices
                topk_w = scores.gather(1, topk_idx)
                topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * MOE_ROUTED_SCALING_FACTOR)
                topk_w = topk_w.to(torch.bfloat16).float()
                return topk_idx, topk_w, biased

            # Free bonus metric: layer-lookahead router recall (l >= 2)
            if layer_idx >= 2 and prev_layer_h_tail is not None:
                prev_in = ergo_rms_norm(prev_layer_h_tail, ffn_norm_w).to(torch.bfloat16)
                curr_tail = torch.cat([h[-min(64, h.shape[0]):].to(device) for h in post_attn_a], dim=0)
                curr_in = ergo_rms_norm(curr_tail, ffn_norm_w).to(torch.bfloat16)
                _, _, prev_biased = route_tokens(prev_in)
                true_top8, _, _ = route_tokens(curr_in)
                pred_top8 = prev_biased.topk(8, dim=-1, sorted=False).indices
                pred_top16 = prev_biased.topk(16, dim=-1, sorted=False).indices
                # Vectorized set intersection recall
                match8 = (pred_top8.unsqueeze(2) == true_top8.unsqueeze(1)).any(dim=1).float().mean().item()
                match16 = (pred_top16.unsqueeze(2) == true_top8.unsqueeze(1)).any(dim=1).float().mean().item()
                layer_top8_rec = round(match8, 5)
                layer_top16_rec = round(match16, 5)
                lookahead_top8_recalls.append(match8)
                lookahead_top16_recalls.append(match16)
                del prev_in, curr_tail, curr_in, prev_biased, true_top8, pred_top8, pred_top16

            def run_moe_ffn(post_attn_list: list[torch.Tensor], collect_dma_stats: bool = False) -> list[torch.Tensor]:
                nonlocal layer_uniq_b8, layer_dequant_ms
                lengths = [h.shape[0] for h in post_attn_list]
                # Process in chunks of up to 8 examples (~32K tokens, ~14 GiB peak VRAM on L4
                # since post_attn_* lives on CPU) to minimize MXFP4 expert dequant passes.
                chunk_size = 8 if n_tasks > 8 else n_tasks
                out_cpu: list[torch.Tensor] = []
                b8_counts: list[float] = []
                t_deq_total = 0.0

                for c0 in range(0, n_tasks, chunk_size):
                    c1 = min(c0 + chunk_size, n_tasks)
                    sub_list = post_attn_list[c0:c1]
                    sub_lens = lengths[c0:c1]
                    h_cat = torch.cat(sub_list, dim=0).to(device, non_blocking=True)  # [T, 8192] FP32
                    t_tot = h_cat.shape[0]
                    h_in = ergo_rms_norm(h_cat, ffn_norm_w).to(torch.bfloat16)  # [T, 8192] BF16

                    topk_idx, topk_w, _ = route_tokens(h_in)

                    if collect_dma_stats:
                        # B=1 unique experts per token is always exact 8
                        # B=8 contiguous speculative batch unique experts
                        n_b8 = t_tot // 8
                        if n_b8 > 0:
                            idx_b8 = topk_idx[: n_b8 * 8].view(n_b8, 64)
                            # Count unique experts per 8-token batch via bitmask/sort
                            s_idx, _ = torch.sort(idx_b8, dim=1)
                            uniq = 1 + (s_idx[:, 1:] != s_idx[:, :-1]).sum(dim=1)
                            b8_counts.append(uniq.float().mean().item())

                    # Shared expert (stored as (in, out))
                    sh = F.relu(h_in @ shared_up).square() @ shared_down
                    sh = ergo_rms_norm(sh, shared_norm_w)  # [T, 8192] BF16

                    # Routed experts: sort (token, k) by expert_id so each expert is dequantized ONCE
                    flat_exp = topk_idx.reshape(-1)  # [T*8]
                    flat_tok = torch.arange(t_tot, device=device).repeat_interleave(NUM_EXPERTS_PER_TOK)
                    flat_w = topk_w.reshape(-1)  # [T*8] FP32

                    order = torch.argsort(flat_exp)
                    sorted_tok = flat_tok[order]
                    sorted_w = flat_w[order]
                    counts = torch.bincount(flat_exp, minlength=NUM_EXPERTS).tolist()

                    routed_out = torch.zeros(t_tot, HIDDEN_SIZE, dtype=torch.float32, device=device)
                    offset = 0
                    for e_id, cnt in enumerate(counts):
                        if cnt == 0:
                            continue
                        e_tok = sorted_tok[offset : offset + cnt]
                        e_w = sorted_w[offset : offset + cnt]
                        offset += cnt

                        t_dq0 = time.perf_counter()
                        w_up_e = dequant_mxfp4_expert(up_proj_u8[e_id], up_scale_u8[e_id])
                        w_dn_e = dequant_mxfp4_expert(down_proj_u8[e_id], down_scale_u8[e_id])
                        t_deq_total += (time.perf_counter() - t_dq0) * 1000.0

                        x_e = h_in.index_select(0, e_tok)
                        y_e = F.linear(F.relu(F.linear(x_e, w_up_e)).square(), w_dn_e)
                        # Per-expert output RMSNorm before weighted sum
                        y_e = F.rms_norm(y_e.float(), (HIDDEN_SIZE,), eps=RMS_NORM_EPS) * expert_norm_w[e_id].float()
                        routed_out.index_add_(0, e_tok, y_e * e_w.unsqueeze(-1))
                        del w_up_e, w_dn_e, x_e, y_e

                    mlp_out = routed_out.to(torch.bfloat16) + sh
                    del routed_out, sh, h_in, topk_idx, topk_w, flat_exp, flat_tok, flat_w, order, sorted_tok, sorted_w
                    mlp_out = ergo_rms_norm(mlp_out.float(), post_ffn_norm_w)
                    h_next = ergo_residual_gate(mlp_out, h_cat, post_ffn_res_w)
                    del mlp_out, h_cat

                    pos = 0
                    for sl in sub_lens:
                        out_cpu.append(h_next[pos : pos + sl].cpu())
                        pos += sl

                    del h_next

                if collect_dma_stats and b8_counts:
                    layer_uniq_b8 = round(float(np.mean(b8_counts)), 3)
                    unique_experts_b1_list.append(float(NUM_EXPERTS_PER_TOK))
                    unique_experts_b8_list.append(float(np.mean(b8_counts)))
                    layer_dequant_ms = round(t_deq_total, 2)
                    mxfp4_dequant_ms_list.append(t_deq_total)
                return out_cpu

            hidden_a = run_moe_ffn(post_attn_a, collect_dma_stats=True)
            if args.mode == "full":
                hidden_b = run_moe_ffn(post_attn_b, collect_dma_stats=False)

        prev_layer_h_tail = curr_pre_layer_tail
        del post_attn_a, post_attn_b, tensors
        gc.collect()

        # Track VRAM, residual sanity, and Global-layer cosine
        cur_peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3)
        peak_vram_gib = max(peak_vram_gib, cur_peak_vram)
        torch.cuda.empty_cache()

        res_norm_a = float(hidden_a[0].norm(dim=-1).mean().item())
        has_nan = bool(torch.isnan(hidden_a[0]).any().item() or torch.isinf(hidden_a[0]).any().item())
        if has_nan:
            raise RuntimeError(f"NaN/Inf detected at layer {layer_idx}!")

        single_cos = round(float(np.mean(single_layer_cos_samples)), 6) if single_layer_cos_samples else None
        cum_cos = None
        if is_global and args.mode == "full":
            c_vals = [
                F.cosine_similarity(hidden_a[i][-1:].float(), hidden_b[i][-1:].float(), dim=-1).item()
                for i in range(n_tasks)
            ]
            cum_cos = round(float(np.mean(c_vals)), 6)
            global_cum_cosines.append(float(np.mean(c_vals)))
            if single_cos is not None:
                global_attn_cosines.append(float(np.mean(single_layer_cos_samples)))

        layer_exec_s = time.perf_counter() - t_layer_start
        layer_logs.append({
            "layer_idx": layer_idx,
            "type": "global_nope" if is_global else "swa512_rope",
            "mlp": "dense" if is_dense else "moe_mxfp4",
            "download_s": round(dl_s, 2),
            "download_mib_s": round(mbps, 1),
            "exec_s": round(layer_exec_s, 2),
            "mxfp4_dequant_ms": layer_dequant_ms,
            "peak_vram_gib": round(cur_peak_vram, 2),
            "res_norm_a": round(res_norm_a, 4),
            "global_single_layer_attn_cos": single_cos,
            "global_cum_hidden_cos": cum_cos,
            "router_lookahead_top8_recall": layer_top8_rec,
            "router_lookahead_top16_recall": layer_top16_rec,
            "unique_experts_b8": layer_uniq_b8,
        })

        elapsed_total = time.perf_counter() - t_wall_start
        done_shards = sid
        eta_s = (elapsed_total / done_shards) * (len(shard_ids) - done_shards)
        extra = ""
        if is_global:
            extra += f" | GLOBAL_NoPE single_cos={single_cos} cum_cos={cum_cos}"
        if layer_top8_rec is not None:
            extra += f" | rtr_r8={layer_top8_rec:.3f} r16={layer_top16_rec:.3f} uniqB8={layer_uniq_b8}"
        print(
            f"[L{layer_idx:02d}/63] {'GLOB' if is_global else 'SWA '} | dl={dl_s:5.1f}s ({mbps:5.0f} MiB/s) | "
            f"exec={layer_exec_s:5.2f}s | vram={cur_peak_vram:5.2f}G | norm={res_norm_a:6.2f} | "
            f"ETA={eta_s/60.0:4.1f}m{extra}",
            flush=True,
        )

    # ---- Final RMSNorm + 262K-vocab lm_head ----
    print("[HEAD] Applying final RMSNorm + 262K-vocab lm_head ...", flush=True)
    with safe_open(head_path, framework="pt", device="cuda") as f:
        final_norm_w = f.get_tensor("norm.weight")  # [8192] FP32
        lm_head_w = f.get_tensor("output.weight")  # [262144, 8192] BF16

    def compute_last_logits(hidden_list: list[torch.Tensor]) -> torch.Tensor:
        h_last = torch.stack([h[-1] for h in hidden_list], dim=0).to(device)  # [N, 8192] FP32
        h_last = ergo_rms_norm(h_last, final_norm_w).to(torch.bfloat16)
        # Compute exact FP32 logits in chunks to stay memory-light
        logits_chunks = []
        for c0 in range(0, VOCAB_SIZE, 32768):
            c1 = min(c0 + 32768, VOCAB_SIZE)
            logits_chunks.append(F.linear(h_last.float(), lm_head_w[c0:c1].float()))
        return torch.cat(logits_chunks, dim=-1).cpu()  # [N, 262144] FP32

    logits_a = compute_last_logits(hidden_a)
    logits_b = compute_last_logits(hidden_b) if args.mode == "full" else logits_a.clone()

    del final_norm_w, lm_head_w
    torch.cuda.empty_cache()
    if os.path.exists(head_path):
        os.remove(head_path)

    # ---- Compute Exact Metrics ----
    letters = ["A", "B", "C", "D"]
    letter_ids = [abcd_ids[ch] for ch in letters]

    task_results: list[dict[str, Any]] = []
    kls: list[float] = []
    top1_agrees = 0
    mcq_agrees = 0
    correct_a = 0
    correct_b = 0

    for i in range(n_tasks):
        la = logits_a[i]
        lb = logits_b[i]
        if torch.isnan(la).any() or torch.isnan(lb).any():
            raise RuntimeError(f"NaN in final logits for task {i}")

        log_pa = F.log_softmax(la, dim=-1)
        log_pb = F.log_softmax(lb, dim=-1)
        pa = log_pa.exp()
        kl_val = float((pa * (log_pa - log_pb)).sum().item())
        kls.append(kl_val)

        top1_a = int(la.argmax().item())
        top1_b = int(lb.argmax().item())
        if top1_a == top1_b:
            top1_agrees += 1

        abcd_a = la[letter_ids]
        abcd_b = lb[letter_ids]
        pred_a = letters[int(abcd_a.argmax().item())]
        pred_b = letters[int(abcd_b.argmax().item())]
        gold = tasks_meta[i]["answer"]

        if pred_a == pred_b:
            mcq_agrees += 1
        if pred_a == gold:
            correct_a += 1
        if pred_b == gold:
            correct_b += 1

        task_results.append({
            **tasks_meta[i],
            "pred_arm_a_bf16": pred_a,
            "pred_arm_b_kvhawk3bit": pred_b,
            "correct_arm_a": pred_a == gold,
            "correct_arm_b": pred_b == gold,
            "mcq_agree": pred_a == pred_b,
            "top1_vocab_agree": top1_a == top1_b,
            "top1_token_a": tokenizer.decode([top1_a]),
            "top1_token_b": tokenizer.decode([top1_b]),
            "kl_262k_bf16_to_3bit": round(kl_val, 6),
            "abcd_logits_a": {ch: round(float(abcd_a[j].item()), 4) for j, ch in enumerate(letters)},
            "abcd_logits_b": {ch: round(float(abcd_b[j].item()), 4) for j, ch in enumerate(letters)},
        })

    wall_s = time.perf_counter() - t_wall_start
    mean_dl_mib_s = (total_downloaded_gib * 1024.0) / max(total_download_s, 1e-6)

    # Active-expert DMA bandwidth projection
    expert_bytes = (
        MOE_INTERMEDIATE_SIZE * (HIDDEN_SIZE // 2)
        + MOE_INTERMEDIATE_SIZE * (HIDDEN_SIZE // 32)
        + HIDDEN_SIZE * (MOE_INTERMEDIATE_SIZE // 2)
        + HIDDEN_SIZE * (MOE_INTERMEDIATE_SIZE // 32)
        + HIDDEN_SIZE * 4
    )
    mean_u_b1 = float(np.mean(unique_experts_b1_list)) if unique_experts_b1_list else 8.0
    mean_u_b8 = float(np.mean(unique_experts_b8_list)) if unique_experts_b8_list else 0.0
    b1_layer_bytes = mean_u_b1 * expert_bytes
    b8_layer_bytes = mean_u_b8 * expert_bytes
    b1_total_gb = (b1_layer_bytes * 63) / 1e9
    b8_total_gb = (b8_layer_bytes * 63) / 1e9

    report = {
        "benchmark": "v090_ergo_1t_airllm_longbench",
        "mode": args.mode,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "repo_id": ERGO_REPO_ID,
            "total_params": "1.1T",
            "active_params": "55B",
            "num_layers": NUM_LAYERS,
            "layers_executed": len(layer_logs),
            "swa_layers": 48,
            "global_nope_layers": 16,
            "num_experts": NUM_EXPERTS,
            "num_experts_per_tok": NUM_EXPERTS_PER_TOK,
            "quantization": "MXFP4 (routed experts) + BF16 (attn/shared)",
            "vocab_size": VOCAB_SIZE,
            "hidden_size": HIDDEN_SIZE,
        },
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_total_vram_gib": round(gpu_total_gib, 2),
            "peak_vram_gib": round(peak_vram_gib, 2),
            "peak_shard_disk_gib": round(peak_cache_disk_gib, 2),
            "total_downloaded_gib": round(total_downloaded_gib, 2),
            "mean_download_mib_s": round(mean_dl_mib_s, 1),
            "wall_time_s": round(wall_s, 2),
            "wall_time_min": round(wall_s / 60.0, 2),
            "mean_mxfp4_dequant_ms_per_layer": round(float(np.mean(mxfp4_dequant_ms_list)), 2) if mxfp4_dequant_ms_list else 0.0,
        },
        "kvhawk_3bit_global_nope_spec": {
            "group_size": 128,
            "fp16_sinks": 4,
            "rope_rotation": False,
            "bf16_bytes_per_tok_16global": 16 * 2 * NUM_KV_HEADS * HEAD_DIM * 2,
            "kvhawk_3bit_bytes_per_tok_16global": 16 * 2 * NUM_KV_HEADS * ((HEAD_DIM * 3) // 8 + 4),
            "global_kv_compression_ratio": round((HEAD_DIM * 2) / ((HEAD_DIM * 3) // 8 + 4), 4),
        },
        "summary": {
            "num_tasks": n_tasks,
            "max_seq_len": args.max_seq_len,
            "arm_a_bf16_correct": correct_a,
            "arm_a_bf16_accuracy": round(correct_a / max(n_tasks, 1), 4),
            "arm_b_kvhawk3bit_correct": correct_b,
            "arm_b_kvhawk3bit_accuracy": round(correct_b / max(n_tasks, 1), 4),
            "mcq_decision_agreement_count": mcq_agrees,
            "mcq_decision_agreement_rate": round(mcq_agrees / max(n_tasks, 1), 4),
            "top1_262k_vocab_agreement_count": top1_agrees,
            "top1_262k_vocab_agreement_rate": round(top1_agrees / max(n_tasks, 1), 4),
            "mean_kl_262k_bf16_to_3bit": round(float(np.mean(kls)), 6),
            "max_kl_262k_bf16_to_3bit": round(float(np.max(kls)), 6),
            "mean_global_single_layer_attn_cos": round(float(np.mean(global_attn_cosines)), 6) if global_attn_cosines else None,
            "mean_global_cum_hidden_cos": round(float(np.mean(global_cum_cosines)), 6) if global_cum_cosines else None,
            "zero_nan_inf": True,
        },
        "router_lookahead_and_dma": {
            "layers_measured": len(lookahead_top8_recalls),
            "mean_lookahead_top8_exact_recall": round(float(np.mean(lookahead_top8_recalls)), 5) if lookahead_top8_recalls else None,
            "mean_lookahead_top16_prefetch_recall": round(float(np.mean(lookahead_top16_recalls)), 5) if lookahead_top16_recalls else None,
            "single_expert_mxfp4_bytes": expert_bytes,
            "single_expert_mxfp4_mib": round(expert_bytes / (1024**2), 3),
            "mean_unique_experts_b1": round(mean_u_b1, 3),
            "mean_unique_experts_b8": round(mean_u_b8, 3),
            "b1_dma_mib_per_layer": round(b1_layer_bytes / (1024**2), 2),
            "b1_vs_full_904gib_shard_reduction": round((9.04 * 1024**3) / max(b1_layer_bytes, 1.0), 2),
            "b1_total_63_moe_layers_gb": round(b1_total_gb, 3),
            "b1_pcie_gen4_25gbs_tok_s": round(25.0 / max(b1_total_gb, 1e-9), 3),
            "b1_pcie_gen5_50gbs_tok_s": round(50.0 / max(b1_total_gb, 1e-9), 3),
            "b8_dma_mib_per_layer": round(b8_layer_bytes / (1024**2), 2) if mean_u_b8 > 0 else None,
            "b8_vs_full_904gib_shard_reduction": round((9.04 * 1024**3) / max(b8_layer_bytes, 1.0), 2) if mean_u_b8 > 0 else None,
            "b8_total_63_moe_layers_gb": round(b8_total_gb, 3) if mean_u_b8 > 0 else None,
            "b8_pcie_gen4_25gbs_tok_s": round((8.0 * 25.0) / max(b8_total_gb, 1e-9), 3) if mean_u_b8 > 0 else None,
            "b8_pcie_gen5_50gbs_tok_s": round((8.0 * 50.0) / max(b8_total_gb, 1e-9), 3) if mean_u_b8 > 0 else None,
        },
        "tasks": task_results,
        "layers": layer_logs,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[DONE] Saved report -> {args.output_json}", flush=True)
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(json.dumps(report["hardware"], indent=2), flush=True)
    print(json.dumps(report["router_lookahead_and_dma"], indent=2), flush=True)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-GPU 64-layer 1.1T Amazon-FMR/Ergo AirLLM LongBench-v2 eval")
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--num-tasks", type=int, default=8)
    p.add_argument("--domain-filter", choices=["mixed", "code"], default="code")
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--cache-dir", type=str, default="/tmp/ergo_shards")
    p.add_argument("--head-dir", type=str, default="/tmp/ergo_head")
    p.add_argument("--output-json", type=str, default="/tmp/v090_ergo_1t_airllm_longbench_report.json")
    return p.parse_args()


if __name__ == "__main__":
    _run_torch_eval(parse_args())
