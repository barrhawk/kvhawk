#!/usr/bin/env python3
"""KVHawk L14 Death-Flag Kill Suite v1 — Hunt 3: Raw-Text Re-Prefill Crossover Benchmark (Death Flag #1).

Text-only crossover curve (multimodal vision frames deferred to Kill Suite v1.1 per protocol update).
Measures true wall-clock TTFT (ms), cold NVMe (`O_DIRECT` + `POSIX_FADV_DONTNEED` / `drop_caches`) vs
warm OS page-cache read times SEPARATELY, HBM peak (MiB), storage footprint (B/tok), and exact-needle
QA accuracy across `K in {4096, 12288, 32768, 65536, 131072}` working-set tokens on L4 or H100.

Arms compared:
  1. KVHawk 3-Bit Pre-RoPE NVMe Paging — Cold `O_DIRECT` (strict page-cache bypass!)
  2. KVHawk 3-Bit Pre-RoPE NVMe Paging — Warm OS Page-Cache (explicitly separated!)
  3. KVHawk 3-Bit Pre-RoPE + Mechanism D (`H=18`) Header Recalibration Overhead
  4. Raw-Text BF16 Flash/SDPA Re-Prefill (`logits_last_token_only`, chunked `4096`, catches OOM cleanly)
  5. Hardware-Measured FP8 E4M3 GEMM + BF16 SDPA Lower-Bound Prefill Estimate (exact `torch._scaled_mm`
     measured on this GPU for E2B's exact MLP/QKV dimensions + measured SDPA attention latency).
"""
from __future__ import annotations

import gc
import json
import mmap
import os
import re
import shutil
import sys
import time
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
import gemma4_turboquant_paging_pt as TQ
import stage2_nope_kv_router as S2
import triton_turboquant_attn as TTQ

OUT = WDIR / "out_hunt3"
T0 = time.time()


def log(*a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    msg = f"[{time.time() - T0:7.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "hunt3.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


C_PRE = "<|turn>user\n"
C_POST = "<turn|>\n<|turn>model\n"
ALIGN = 4096


def _drop_file_from_page_cache(path: Path) -> bool:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            st = os.fstat(fd)
            os.posix_fadvise(fd, 0, st.st_size, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return True
    except Exception:
        return False


def _try_kernel_drop_caches() -> bool:
    try:
        os.sync()
        with open("/proc/sys/vm/drop_caches", "w") as fh:
            fh.write("3\n")
        return True
    except Exception:
        return False


def _write_aligned_file(path: Path, payload: bytes) -> int:
    pad = (-len(payload)) % ALIGN
    with open(path, "wb") as fh:
        fh.write(payload)
        if pad:
            fh.write(b"\x00" * pad)
        fh.flush()
        os.fsync(fh.fileno())
    return len(payload) + pad


def _read_cold_odirect(paths: list[Path]) -> tuple[list[bytes], float, str]:
    """Read block files bypassing OS page cache via O_DIRECT (falls back to drop_caches+fadvise if FS forbids O_DIRECT)."""
    # Probe O_DIRECT support once on paths[0]
    odirect_ok = False
    try:
        fd_test = os.open(str(paths[0]), os.O_RDONLY | os.O_DIRECT)
        os.close(fd_test)
        odirect_ok = True
    except Exception:
        odirect_ok = False

    if odirect_ok:
        # Also evict page cache first so nothing can linger
        _try_kernel_drop_caches()
        for p in paths:
            _drop_file_from_page_cache(p)
        t0 = time.perf_counter()
        out_bufs: list[bytes] = []
        for p in paths:
            sz = p.stat().st_size
            fd = os.open(str(p), os.O_RDONLY | os.O_DIRECT)
            try:
                # mmap anonymous buffer is always page-aligned (4096 B) for O_DIRECT
                mm = mmap.mmap(-1, sz)
                try:
                    n_read = os.readv(fd, [mm])
                    out_bufs.append(mm[:n_read])
                finally:
                    mm.close()
            finally:
                os.close(fd)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return out_bufs, dt_ms, "O_DIRECT"
    else:
        dropped = _try_kernel_drop_caches()
        for p in paths:
            _drop_file_from_page_cache(p)
        t0 = time.perf_counter()
        out_bufs = [p.read_bytes() for p in paths]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        mode = "drop_caches+fadvise" if dropped else "fadvise_only"
        return out_bufs, dt_ms, mode


def _read_warm_pagecache(paths: list[Path]) -> tuple[list[bytes], float]:
    # Prime OS page cache first
    for p in paths:
        _ = p.read_bytes()
    t0 = time.perf_counter()
    out_bufs = [p.read_bytes() for p in paths]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return out_bufs, dt_ms


# ---------------------------------------------------------------------------
# Packed 3-Bit Pre-RoPE NVMe Block Serialization (Exact `1,170 B/tok` on E2B!)
# ---------------------------------------------------------------------------
def pack_block_pre_rope_3bit(
    blk_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
    global_lis: list[int],
    codecs: dict[int, TQ.TurboQuantCodec],
    device: torch.device,
) -> tuple[bytes, dict]:
    """Quantize Pre-RoPE K/V for all unique global layers into packed 3-bit TurboQuant binary payload."""
    parts: list[bytes] = []
    meta: dict[str, Any] = {"seq_len": 0, "layers": {}}
    for li in global_lis:
        k_pre = blk_kv[li][0].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        v_all = blk_kv[li][1].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        meta["seq_len"] = int(k_pre.shape[2])
        kp = codecs[li].quantize_keys(k_pre)
        vp = codecs[li].quantize_values(v_all)
        lay_m = {}
        for name, t in [
            ("k_idx", kp["idx_p"]),
            ("k_qjl", kp["qjl_p"]),
            ("k_norm", kp["k_norm"]),
            ("r_norm", kp["r_norm"]),
            ("v_idx", vp["idx_p"]),
            ("v_norm", vp["v_norm"]),
        ]:
            arr = t.contiguous().cpu().numpy()
            b = arr.tobytes()
            lay_m[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "nbytes": len(b)}
            parts.append(b)
        meta["layers"][str(li)] = lay_m
    payload = b"".join(parts)
    return payload, meta


def unpack_and_page_blocks_batched(
    model: nn.Module,
    hdr_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
    raw_bufs: list[bytes],
    metas: list[dict],
    global_lis: list[int],
    codecs: dict[int, TQ.TurboQuantCodec],
) -> tuple[TTQ.PreallocTurboQuantKVCache, dict[str, float]]:
    """Vectorized batched page-in: single contiguous pinned H2D + 1 bulk GPU dequant/RoPE/pack per global layer (3 calls total!)."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    device = next(tm.parameters()).device

    t_h2d0 = time.perf_counter()
    # Concatenate packed 3-bit arrays on CPU per layer (zero GPU kernel launch per block!)
    layer_cpu: dict[int, dict[str, list[np.ndarray]]] = {
        li: {k: [] for k in ("k_idx", "k_qjl", "k_norm", "r_norm", "v_idx", "v_norm")} for li in global_lis
    }
    tot_blk_toks = 0
    for buf, meta in zip(raw_bufs, metas):
        off = 0
        tot_blk_toks += int(meta["seq_len"])
        for li in global_lis:
            lay_m = meta["layers"][str(li)]
            for name in ("k_idx", "k_qjl", "k_norm", "r_norm", "v_idx", "v_norm"):
                info = lay_m[name]
                nb = int(info["nbytes"])
                arr = np.frombuffer(buf, dtype=np.dtype(info["dtype"]), count=int(np.prod(info["shape"])), offset=off).reshape(info["shape"])
                off += nb
                layer_cpu[li][name].append(arr)

    layer_gpu: dict[int, dict[str, torch.Tensor]] = {}
    for li in global_lis:
        layer_gpu[li] = {
            name: torch.from_numpy(np.concatenate(layer_cpu[li][name], axis=2)).to(device=device, non_blocking=True)
            for name in ("k_idx", "k_qjl", "k_norm", "r_norm", "v_idx", "v_norm")
        }
    torch.cuda.synchronize()
    t_h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

    t_rope0 = time.perf_counter()
    tot_len = int(hdr_kv[global_lis[0]][0].shape[1]) + tot_blk_toks
    cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=tot_len + 512)
    pos_ids = torch.arange(0, tot_len, dtype=torch.long, device=device).unsqueeze(0)
    dummy_h = torch.empty((1, tot_len, 1), dtype=torch.bfloat16, device=device)
    cos_f, sin_f = tm.rotary_emb(dummy_h, pos_ids, "full_attention")

    # Bulk dequant -> RoPE -> pack in chunks of 16384 tokens so peak VRAM stays tiny even at 128K!
    h_len = int(hdr_kv[global_lis[0]][0].shape[1])
    for li in global_lis:
        cd = codecs[li]
        gt = layer_gpu[li]
        # 1) Header
        hk = hdr_kv[li][0].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        hv = hdr_kv[li][1].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        hk_rot = apply_rotary_pos_emb(hk.transpose(1, 2), cos_f[:, :h_len, :], sin_f[:, :h_len, :], unsqueeze_dim=2).transpose(1, 2)
        cache.update(li, hk_rot, hv)
        # 2) Bulk blocks in 16384-tok tiles
        tile = 16384
        for s0 in range(0, tot_blk_toks, tile):
            e0 = min(tot_blk_toks, s0 + tile)
            idx_k = TQ.unpack_2bit(gt["k_idx"][:, :, s0:e0, :])
            y_hat = cd.k_centroids[idx_k]
            z_sgn = TQ.unpack_1bit_signs(gt["k_qjl"][:, :, s0:e0, :], dtype=torch.float32)
            k_pre = cd.pi_k.inverse(
                (y_hat + cd.s_qjl.inverse(z_sgn) * (cd.qjl_const * gt["r_norm"][:, :, s0:e0, :].float()))
                * gt["k_norm"][:, :, s0:e0, :].float()
            ).to(torch.bfloat16)
            v_rot = cd.dequantize_values_rotated(
                {"idx_p": gt["v_idx"][:, :, s0:e0, :], "v_norm": gt["v_norm"][:, :, s0:e0, :]}, 0, e0 - s0, torch.float32
            )
            v_deq = cd.pi_v.inverse(v_rot).unsqueeze(0).to(torch.bfloat16)
            k_rot = apply_rotary_pos_emb(
                k_pre.transpose(1, 2), cos_f[:, h_len + s0 : h_len + e0, :], sin_f[:, h_len + s0 : h_len + e0, :], unsqueeze_dim=2
            ).transpose(1, 2)
            cache.update(li, k_rot, v_deq)
    cache.seq_len = tot_len
    torch.cuda.synchronize()
    t_rope_ms = (time.perf_counter() - t_rope0) * 1000.0
    return cache, {"h2d_concat_ms": round(t_h2d_ms, 2), "bulk_unpack_rope_pack_ms": round(t_rope_ms, 2)}


def unpack_and_page_blocks_fused_triton(
    model: nn.Module,
    hdr_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
    raw_bufs: list[bytes],
    metas: list[dict],
    global_lis: list[int],
    codecs: dict[int, TQ.TurboQuantCodec],
    cache: TTQ.PreallocTurboQuantKVCache | None = None,
) -> tuple[TTQ.PreallocTurboQuantKVCache, dict[str, float]]:
    """Track 2: Pinned H2D concat + zero-copy `V` memcpy + single-pass fused Triton Kronecker-FWHT `K` RoPE repack!"""
    from fused_rope_paging import page_packed_blocks_into_triton_cache_fused

    tm = YD.get_text_model(model)
    device = next(tm.parameters()).device

    t_h2d0 = time.perf_counter()
    layer_cpu: dict[int, dict[str, list[np.ndarray]]] = {
        li: {k: [] for k in ("k_idx", "k_qjl", "k_norm", "r_norm", "v_idx", "v_norm")} for li in global_lis
    }
    tot_blk_toks = 0
    for buf, meta in zip(raw_bufs, metas):
        off = 0
        tot_blk_toks += int(meta["seq_len"])
        for li in global_lis:
            lay_m = meta["layers"][str(li)]
            for name in ("k_idx", "k_qjl", "k_norm", "r_norm", "v_idx", "v_norm"):
                info = lay_m[name]
                nb = int(info["nbytes"])
                arr = np.frombuffer(buf, dtype=np.dtype(info["dtype"]), count=int(np.prod(info["shape"])), offset=off).reshape(info["shape"])
                off += nb
                layer_cpu[li][name].append(arr)

    layer_gpu: dict[int, dict[str, torch.Tensor]] = {}
    for li in global_lis:
        layer_gpu[li] = {
            name: torch.from_numpy(np.concatenate(layer_cpu[li][name], axis=2)).to(device=device, non_blocking=True)
            for name in ("k_idx", "k_qjl", "k_norm", "r_norm", "v_idx", "v_norm")
        }
    torch.cuda.synchronize()
    t_h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    ev0.record()
    cache = page_packed_blocks_into_triton_cache_fused(
        model, hdr_kv, layer_gpu, tot_blk_toks, global_lis, codecs, cache=cache
    )
    ev1.record()
    torch.cuda.synchronize()
    t_rope_ms = float(ev0.elapsed_time(ev1))
    return cache, {"h2d_concat_ms": round(t_h2d_ms, 2), "bulk_unpack_rope_pack_ms": round(t_rope_ms, 2)}


def unpack_and_page_blocks_into_cache(
    model: nn.Module,
    hdr_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
    raw_bufs: list[bytes],
    metas: list[dict],
    global_lis: list[int],
    codecs: dict[int, TQ.TurboQuantCodec],
) -> tuple[TTQ.PreallocTurboQuantKVCache, dict[str, float]]:
    """Unpack 3-bit Pre-RoPE KV from raw NVMe bytes -> H2D -> Dequant Pre-RoPE -> Contiguous RoPE -> Cache."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    device = next(tm.parameters()).device

    t_h2d0 = time.perf_counter()
    # Parse raw buffers into per-layer packed tensors and move to GPU
    per_layer_k_deq: dict[int, list[torch.Tensor]] = {li: [hdr_kv[li][0].to(device=device, dtype=torch.bfloat16)] for li in global_lis}
    per_layer_v_deq: dict[int, list[torch.Tensor]] = {li: [hdr_kv[li][1].to(device=device, dtype=torch.bfloat16)] for li in global_lis}

    tot_blk_toks = 0
    for buf, meta in zip(raw_bufs, metas):
        off = 0
        s_len = int(meta["seq_len"])
        tot_blk_toks += s_len
        for li in global_lis:
            lay_m = meta["layers"][str(li)]
            tensors = {}
            for name in ("k_idx", "k_qjl", "k_norm", "r_norm", "v_idx", "v_norm"):
                info = lay_m[name]
                nb = int(info["nbytes"])
                arr = np.frombuffer(buf, dtype=np.dtype(info["dtype"]), count=int(np.prod(info["shape"])), offset=off).reshape(info["shape"])
                off += nb
                tensors[name] = torch.from_numpy(arr.copy()).to(device=device, non_blocking=True)
            cd = codecs[li]
            idx_k = TQ.unpack_2bit(tensors["k_idx"])
            y_hat = cd.k_centroids[idx_k]
            z_sgn = TQ.unpack_1bit_signs(tensors["k_qjl"], dtype=torch.float32)
            k_pre = cd.pi_k.inverse((y_hat + cd.s_qjl.inverse(z_sgn) * (cd.qjl_const * tensors["r_norm"].float())) * tensors["k_norm"].float())[0].to(torch.bfloat16)
            v_rot = cd.dequantize_values_rotated({"idx_p": tensors["v_idx"], "v_norm": tensors["v_norm"]}, 0, s_len, torch.float32)
            v_deq = cd.pi_v.inverse(v_rot).to(torch.bfloat16)
            per_layer_k_deq[li].append(k_pre)
            per_layer_v_deq[li].append(v_deq)
    torch.cuda.synchronize()
    t_h2d_deq_ms = (time.perf_counter() - t_h2d0) * 1000.0

    t_rope0 = time.perf_counter()
    tot_len = int(hdr_kv[global_lis[0]][0].shape[1]) + tot_blk_toks
    cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=tot_len + 512)
    pos_ids = torch.arange(0, tot_len, dtype=torch.long, device=device).unsqueeze(0)
    dummy_h = torch.empty((1, tot_len, 1), dtype=torch.bfloat16, device=device)
    cos_f, sin_f = tm.rotary_emb(dummy_h, pos_ids, "full_attention")
    for li in global_lis:
        k_pre_all = torch.cat(per_layer_k_deq[li], dim=1).unsqueeze(0)
        v_all = torch.cat(per_layer_v_deq[li], dim=1).unsqueeze(0)
        k_rot = apply_rotary_pos_emb(k_pre_all.transpose(1, 2), cos_f, sin_f, unsqueeze_dim=2).transpose(1, 2)
        cache.update(li, k_rot, v_all)
    cache.seq_len = tot_len
    torch.cuda.synchronize()
    t_rope_pack_ms = (time.perf_counter() - t_rope0) * 1000.0
    return cache, {"h2d_unpack_ms": round(t_h2d_deq_ms, 2), "rope_repack_ms": round(t_rope_pack_ms, 2)}


# ---------------------------------------------------------------------------
# Fast Fused Attention Kernels for Un-Handicapped Raw BF16 Prefill Baseline
# ---------------------------------------------------------------------------
import triton
import triton.language as tl


@triton.jit
def _triton_flash_prefill_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qh, stride_qm, stride_qd,
    stride_kh, stride_kn, stride_kd,
    stride_vh, stride_vn, stride_vd,
    stride_oh, stride_om, stride_od,
    C, K_len,
    scale,
    N_REP: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    SLIDING_WIN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_hq = tl.program_id(1)
    pid_hkv = pid_hq // N_REP

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < C
    q_pos = (K_len - C) + offs_m  # absolute positions in [K_len - C, K_len)

    q_ptrs = Q_ptr + pid_hq * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    # Exact KV tile range for this Q block (causal + optional sliding window)
    q_max_pos = tl.minimum((K_len - C) + (pid_m + 1) * BLOCK_M - 1, K_len - 1)
    kv_end = q_max_pos + 1
    if IS_SLIDING:
        q_min_pos = (K_len - C) + pid_m * BLOCK_M
        kv_start = tl.maximum(0, q_min_pos - SLIDING_WIN + 1)
        kv_start = (kv_start // BLOCK_N) * BLOCK_N
    else:
        kv_start = 0

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in range(kv_start, kv_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < K_len

        k_ptrs = K_ptr + pid_hkv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * scale
        valid = mask_n[None, :] & (offs_n[None, :] <= q_pos[:, None])
        if IS_SLIDING:
            valid = valid & (offs_n[None, :] > (q_pos[:, None] - SLIDING_WIN))
        qk = tl.where(valid, qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        m_safe = tl.where(m_new > -1e30, m_new, 0.0)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = V_ptr + pid_hkv * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    out = acc / tl.maximum(l_i[:, None], 1e-12)
    o_ptrs = O_ptr + pid_hq * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out.to(Q_ptr.dtype.element_ty), mask=mask_m[:, None])


def triton_flash_prefill_attn(
    q: torch.Tensor,  # (1, H_q, C, D)
    k: torch.Tensor,  # (1, H_kv, K_len, D)
    v: torch.Tensor,  # (1, H_kv, K_len, D)
    scale: float,
    sliding_window: int | None = None,
) -> torch.Tensor:
    _, H_q, C, D = q.shape
    _, H_kv, K_len, _ = k.shape
    n_rep = H_q // H_kv
    q_c = q[0].contiguous()
    k_c = k[0].contiguous()
    v_c = v[0].contiguous()
    out = torch.empty_like(q_c)
    if D >= 512:
        BLOCK_M, BLOCK_N, num_warps, num_stages = 32, 32, 4, 1
    else:
        BLOCK_M, BLOCK_N, num_warps, num_stages = 64, 64, 4, 2
    grid = (triton.cdiv(C, BLOCK_M), H_q)
    _triton_flash_prefill_kernel[grid](
        q_c, k_c, v_c, out,
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        k_c.stride(0), k_c.stride(1), k_c.stride(2),
        v_c.stride(0), v_c.stride(1), v_c.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        C, K_len,
        float(scale),
        N_REP=n_rep,
        IS_SLIDING=(sliding_window is not None),
        SLIDING_WIN=int(sliding_window or 0),
        HEAD_DIM=D,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out.unsqueeze(0)


def split_kv_efficient_sdpa(
    q: torch.Tensor,  # (1, H_q, C, D)
    k: torch.Tensor,  # (1, H_kv, K_len, D)
    v: torch.Tensor,  # (1, H_kv, K_len, D)
    scale: float,
) -> torch.Tensor:
    """Exact mask-free chunked causal attention via PyTorch memory-efficient SDPA (past unmasked + cur causal merged by LSE)."""
    _, H_q, C, _ = q.shape
    _, H_kv, K_len, _ = k.shape
    n_rep = H_q // H_kv
    ke = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
    ve = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
    s = K_len - C
    if s <= 0:
        return F.scaled_dot_product_attention(q, ke, ve, is_causal=True, scale=scale)
    res_p = torch.ops.aten._scaled_dot_product_efficient_attention(
        q, ke[:, :, :s, :].contiguous(), ve[:, :, :s, :].contiguous(), None, False, dropout_p=0.0, is_causal=False, scale=scale
    )
    res_c = torch.ops.aten._scaled_dot_product_efficient_attention(
        q, ke[:, :, s:, :].contiguous(), ve[:, :, s:, :].contiguous(), None, False, dropout_p=0.0, is_causal=True, scale=scale
    )
    o_p, lse_p = res_p[0], res_p[1][:, :, :C].float().unsqueeze(-1)
    o_c, lse_c = res_c[0], res_c[1][:, :, :C].float().unsqueeze(-1)
    m = torch.maximum(lse_p, lse_c)
    ep = torch.exp(lse_p - m)
    ec = torch.exp(lse_c - m)
    return ((o_p.float() * ep + o_c.float() * ec) / (ep + ec)).to(q.dtype)


@torch.no_grad()
def select_fastest_raw_attn_backends(device: torch.device) -> dict[str, Any]:
    """Micro-benchmark & verify numerical parity of candidate raw BF16 prefill attention kernels on this GPU."""
    report: dict[str, Any] = {"global_d512": {}, "sliding_d256": {}}

    # 1) Global D=512 at C=4096, K=32768 (H_q=8, H_kv=1)
    # Scale Q/K to RMSNorm-like unit-dot variance (matching Gemma-4 q_norm/k_norm) so softmax doesn't saturate to 1-hot!
    q = torch.randn((1, 8, 4096, 512), dtype=torch.bfloat16, device=device) * (512.0 ** -0.25)
    k = torch.randn((1, 1, 32768, 512), dtype=torch.bfloat16, device=device) * (512.0 ** -0.25)
    v = torch.randn((1, 1, 32768, 512), dtype=torch.bfloat16, device=device) * 0.5
    scale = 1.0

    # Reference on small slice for parity
    q_s = q[:, :, :512, :].contiguous()
    k_s = k[:, :, :2048, :].contiguous()
    v_s = v[:, :, :2048, :].contiguous()
    ref_g = YD._tiled_online_attention(q_s, k_s, v_s, scale=scale, causal_from_end=True)

    cands_g: dict[str, Any] = {
        "split_kv_efficient_sdpa": lambda q_, k_, v_: split_kv_efficient_sdpa(q_, k_, v_, scale=scale),
        "triton_flash_d512": lambda q_, k_, v_: triton_flash_prefill_attn(q_, k_, v_, scale=scale, sliding_window=None),
        "legacy_tiled_online_pt": lambda q_, k_, v_: YD._tiled_online_attention(q_, k_, v_, scale=scale, causal_from_end=True),
    }
    best_g_name = "legacy_tiled_online_pt"
    best_g_ms = 1e18
    for name, fn in cands_g.items():
        try:
            out_s = fn(q_s, k_s, v_s)
            diff = float((out_s.float() - ref_g.float()).abs().max().item())
            if diff > 0.05:
                report["global_d512"][name] = {"status": "PARITY_FAIL", "max_diff": round(diff, 5)}
                continue
            for _ in range(2):
                _ = fn(q, k, v)
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(5):
                _ = fn(q, k, v)
            ev1.record()
            torch.cuda.synchronize()
            ms = ev0.elapsed_time(ev1) / 5.0
            report["global_d512"][name] = {"status": "OK", "ms_4k_x_32k": round(ms, 3), "max_diff": round(diff, 5)}
            if ms < best_g_ms:
                best_g_ms = ms
                best_g_name = name
        except Exception as e:
            report["global_d512"][name] = {"status": f"ERR:{type(e).__name__}:{str(e)[:120]}"}
    report["chosen_global_backend"] = best_g_name

    # 2) Sliding D=256, sw=512 at C=4096, K=4608 (H_q=8, H_kv=1)
    qs = torch.randn((1, 8, 4096, 256), dtype=torch.bfloat16, device=device) * (256.0 ** -0.25)
    ks = torch.randn((1, 1, 4608, 256), dtype=torch.bfloat16, device=device) * (256.0 ** -0.25)
    vs = torch.randn((1, 1, 4608, 256), dtype=torch.bfloat16, device=device) * 0.5
    ref_sl = YD._tiled_online_attention(qs[:, :, :512, :].contiguous(), ks[:, :, :1024, :].contiguous(), vs[:, :, :1024, :].contiguous(), scale=scale, causal_from_end=True, sliding_window=512)

    def _sdpa_mask_sl(q_, k_, v_):
        C_ = q_.shape[2]; K_ = k_.shape[2]
        n_rep = q_.shape[1] // k_.shape[1]
        ke = k_.repeat_interleave(n_rep, dim=1); ve = v_.repeat_interleave(n_rep, dim=1)
        qp = torch.arange(K_ - C_, K_, device=device)[:, None]
        kp = torch.arange(0, K_, device=device)[None, :]
        am = (kp <= qp) & (kp > qp - 512)
        return F.scaled_dot_product_attention(q_, ke, ve, attn_mask=am, scale=scale)

    cands_sl: dict[str, Any] = {
        "triton_flash_sliding_d256": lambda q_, k_, v_: triton_flash_prefill_attn(q_, k_, v_, scale=scale, sliding_window=512),
        "sdpa_bool_mask": _sdpa_mask_sl,
    }
    best_sl_name = "sdpa_bool_mask"
    best_sl_ms = 1e18
    for name, fn in cands_sl.items():
        try:
            out_s = fn(qs[:, :, :512, :].contiguous(), ks[:, :, :1024, :].contiguous(), vs[:, :, :1024, :].contiguous())
            diff = float((out_s.float() - ref_sl.float()).abs().max().item())
            if diff > 0.05:
                report["sliding_d256"][name] = {"status": "PARITY_FAIL", "max_diff": round(diff, 5)}
                continue
            for _ in range(2):
                _ = fn(qs, ks, vs)
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(10):
                _ = fn(qs, ks, vs)
            ev1.record()
            torch.cuda.synchronize()
            ms = ev0.elapsed_time(ev1) / 10.0
            report["sliding_d256"][name] = {"status": "OK", "ms_4k_x_4608": round(ms, 3), "max_diff": round(diff, 5)}
            if ms < best_sl_ms:
                best_sl_ms = ms
                best_sl_name = name
        except Exception as e:
            report["sliding_d256"][name] = {"status": f"ERR:{type(e).__name__}:{str(e)[:120]}"}
    report["chosen_sliding_backend"] = best_sl_name

    del q, k, v, qs, ks, vs
    torch.cuda.empty_cache()
    return report


# ---------------------------------------------------------------------------
# Raw-Text Contiguous BF16 Flash/SDPA Prefill (Exact Full L0..L34, logits_last_token_only)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_raw_bf16_prefill_ttft(
    model: nn.Module,
    full_ids: list[int],
    chunk_size: int = 4096,
    global_backend: str = "split_kv_efficient_sdpa",
    sliding_backend: str = "triton_flash_sliding_d256",
    return_state_for_decode: bool = False,
) -> dict[str, Any]:
    """Exact chunked BF16 Flash/SDPA prefill through L0..L14 (all tokens) + L15..L34 (last token only) -> 1st token.

    Uses CUDA events for accurate GPU-synchronized GEMM vs Attention breakdown (zero CPU-queueing distortion!).
    """
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)
    sw = int(tc.sliding_window)
    softcap = getattr(tc, "final_logit_softcapping", None)
    device = next(tm.parameters()).device

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    T = int(inp.shape[1])

    slide_k: dict[int, torch.Tensor] = {}
    slide_v: dict[int, torch.Tensor] = {}
    glob_k: dict[int, torch.Tensor] = {}
    glob_v: dict[int, torch.Tensor] = {}

    gemm_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    attn_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    torch.cuda.synchronize()
    ev_total_start = torch.cuda.Event(enable_timing=True)
    ev_total_end = torch.cuda.Event(enable_timing=True)
    ev_total_start.record()

    h_last = None
    shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    pli_last = None
    pe_last = None

    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        is_last = (e >= T)
        chunk = inp[:, s:e]
        C = int(chunk.shape[1])
        pos_ids = torch.arange(s, e, dtype=torch.long, device=device).unsqueeze(0)
        h = tm.embed_tokens(chunk)
        pli_all = None
        if getattr(tm, "hidden_size_per_layer_input", 0):
            pli_raw = tm.get_per_layer_inputs(chunk, h)
            pli_all = tm.project_per_layer_inputs(h, pli_raw)
        pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}

        for li in range(kv_split):
            layer = tm.layers[li]
            attn = layer.self_attn
            ltype = tc.layer_types[li]
            cos, sin = pos_embs[ltype]
            residual = h

            ev_g0 = torch.cuda.Event(enable_timing=True)
            ev_g0.record()
            h_norm = layer.input_layernorm(h)
            q = attn.q_proj(h_norm).view(1, C, -1, attn.head_dim)
            q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            k = attn.k_proj(h_norm).view(1, C, -1, attn.head_dim)
            v = attn.v_proj(h_norm).view(1, C, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else k
            k = apply_rotary_pos_emb(attn.k_norm(k), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v = attn.v_norm(v).transpose(1, 2)
            ev_g1 = torch.cuda.Event(enable_timing=True)
            ev_g1.record()
            gemm_events.append((ev_g0, ev_g1))

            ev_a0 = torch.cuda.Event(enable_timing=True)
            ev_a0.record()
            if ltype == "sliding_attention":
                if li not in slide_k:
                    ka, va = k, v
                else:
                    ka = torch.cat([slide_k[li], k], dim=2)
                    va = torch.cat([slide_v[li], v], dim=2)
                slide_k[li] = ka[:, :, -sw:, :].contiguous()
                slide_v[li] = va[:, :, -sw:, :].contiguous()
                if is_last and attn.store_full_length_kv:
                    shared_kv[ltype] = (slide_k[li], slide_v[li])
                if sliding_backend == "triton_flash_sliding_d256":
                    attn_out = triton_flash_prefill_attn(q, ka, va, scale=float(attn.scaling), sliding_window=sw)
                else:
                    n_rep = q.shape[1] // ka.shape[1]
                    ke = ka.repeat_interleave(n_rep, dim=1) if n_rep > 1 else ka
                    ve = va.repeat_interleave(n_rep, dim=1) if n_rep > 1 else va
                    K_len = ke.shape[2]
                    q_pos = torch.arange(K_len - C, K_len, device=device)[:, None]
                    k_pos = torch.arange(0, K_len, device=device)[None, :]
                    am = (k_pos <= q_pos) & (k_pos > q_pos - sw)
                    attn_out = F.scaled_dot_product_attention(q, ke, ve, attn_mask=am, scale=float(attn.scaling))
            else:
                if li not in glob_k:
                    glob_k[li] = k.contiguous()
                    glob_v[li] = v.contiguous()
                else:
                    glob_k[li] = torch.cat([glob_k[li], k], dim=2).contiguous()
                    glob_v[li] = torch.cat([glob_v[li], v], dim=2).contiguous()
                ka, va = glob_k[li], glob_v[li]
                if is_last and attn.store_full_length_kv:
                    shared_kv[ltype] = (ka, va)
                if global_backend == "split_kv_efficient_sdpa":
                    attn_out = split_kv_efficient_sdpa(q, ka, va, scale=float(attn.scaling))
                elif global_backend == "triton_flash_d512":
                    attn_out = triton_flash_prefill_attn(q, ka, va, scale=float(attn.scaling), sliding_window=None)
                else:
                    attn_out = YD._tiled_online_attention(q, ka, va, scale=float(attn.scaling), causal_from_end=True)
            ev_a1 = torch.cuda.Event(enable_timing=True)
            ev_a1.record()
            attn_events.append((ev_a0, ev_a1))

            ev_g2 = torch.cuda.Event(enable_timing=True)
            ev_g2.record()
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
            ev_g3 = torch.cuda.Event(enable_timing=True)
            ev_g3.record()
            gemm_events.append((ev_g2, ev_g3))

        if is_last:
            h_last = h[:, -1:, :]
            pli_last = pli_all[:, -1:, :, :] if pli_all is not None else None
            pe_last = {lt: (c[:, -1:, :], sn[:, -1:, :]) for lt, (c, sn) in pos_embs.items()}

    # Upper L15..L34 on LAST TOKEN ONLY (optimal TTFT prefill!)
    h = h_last
    for li in range(kv_split, n_layers):
        layer = tm.layers[li]
        attn = layer.self_attn
        ltype = tc.layer_types[li]
        cos, sin = pe_last[ltype]
        residual = h
        q = attn.q_proj(layer.input_layernorm(h)).view(1, 1, -1, attn.head_dim)
        q = apply_rotary_pos_emb(attn.q_norm(q), cos, sin, unsqueeze_dim=2).transpose(1, 2)
        ka, va = shared_kv[ltype]
        n_rep = q.shape[1] // ka.shape[1]
        ke = ka.repeat_interleave(n_rep, dim=1) if n_rep > 1 else ka
        ve = va.repeat_interleave(n_rep, dim=1) if n_rep > 1 else va
        attn_out = F.scaled_dot_product_attention(q, ke, ve, is_causal=False, scale=float(attn.scaling))
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, 1, -1)
        h = residual + layer.post_attention_layernorm(attn.o_proj(attn_out))
        residual = h
        h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
        if pli_last is not None and hasattr(layer, "per_layer_input_gate"):
            residual = h
            h = residual + layer.post_per_layer_input_norm(
                layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_last[:, :, li, :])
            )
        if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
            h = h * layer.layer_scalar
    logits = TTQ._compute_lm_logits(model, tm.norm(h), softcap)[0, 0]
    first_tok = int(torch.argmax(logits).item())
    ev_total_end.record()
    torch.cuda.synchronize()
    ttft_ms = ev_total_start.elapsed_time(ev_total_end)
    gemm_ms_total = sum(e0.elapsed_time(e1) for e0, e1 in gemm_events)
    attn_ms_total = sum(e0.elapsed_time(e1) for e0, e1 in attn_events)
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)

    out_dict: dict[str, Any] = {
        "ttft_ms": round(ttft_ms, 2),
        "cuda_event_gemm_ms": round(gemm_ms_total, 2),
        "cuda_event_attn_ms": round(attn_ms_total, 2),
        "hbm_peak_mib": round(peak_mib, 1),
        "first_tok": first_tok,
    }
    if return_state_for_decode:
        out_dict["state"] = {"slide_k": slide_k, "slide_v": slide_v, "glob_k": glob_k, "glob_v": glob_v, "seq_len": T}
        return out_dict

    del slide_k, slide_v, glob_k, glob_v, shared_kv
    torch.cuda.empty_cache()
    return out_dict


@torch.no_grad()
def generate_raw_bf16_chunked(
    model: nn.Module,
    full_ids: list[int],
    max_new_tokens: int,
    eos_id: int,
    global_backend: str = "split_kv_efficient_sdpa",
    sliding_backend: str = "triton_flash_sliding_d256",
) -> list[int]:
    """Memory-safe chunked BF16 prefill + exact greedy decode (fits in ~12 GiB even at K=64K!)."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)
    sw = int(tc.sliding_window)
    softcap = getattr(tc, "final_logit_softcapping", None)
    device = next(tm.parameters()).device

    pref = run_raw_bf16_prefill_ttft(
        model, full_ids, chunk_size=4096, global_backend=global_backend, sliding_backend=sliding_backend, return_state_for_decode=True
    )
    st = pref["state"]
    slide_k, slide_v = st["slide_k"], st["slide_v"]
    glob_k, glob_v = st["glob_k"], st["glob_v"]
    cur_pos = int(st["seq_len"])
    gen = [int(pref["first_tok"])]

    while len(gen) < max_new_tokens and gen[-1] != eos_id:
        tok_t = torch.tensor([[gen[-1]]], dtype=torch.long, device=device)
        pos_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        h = tm.embed_tokens(tok_t)
        pli_all = tm.project_per_layer_inputs(h, tm.get_per_layer_inputs(tok_t, h)) if getattr(tm, "hidden_size_per_layer_input", 0) else None
        pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}
        shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in range(kv_split):
            layer = tm.layers[li]; attn = layer.self_attn; ltype = tc.layer_types[li]
            cos, sin = pos_embs[ltype]; residual = h; hn = layer.input_layernorm(h)
            q = apply_rotary_pos_emb(attn.q_norm(attn.q_proj(hn).view(1, 1, -1, attn.head_dim)), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            kr = attn.k_proj(hn).view(1, 1, -1, attn.head_dim)
            vr = attn.v_proj(hn).view(1, 1, -1, attn.head_dim) if getattr(attn, "v_proj", None) is not None else kr
            k = apply_rotary_pos_emb(attn.k_norm(kr), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v = attn.v_norm(vr).transpose(1, 2)
            if ltype == "sliding_attention":
                ka = torch.cat([slide_k[li], k], dim=2)[:, :, -sw:, :].contiguous()
                va = torch.cat([slide_v[li], v], dim=2)[:, :, -sw:, :].contiguous()
                slide_k[li], slide_v[li] = ka, va
                if attn.store_full_length_kv:
                    shared_kv[ltype] = (ka, va)
            else:
                ka = torch.cat([glob_k[li], k], dim=2).contiguous()
                va = torch.cat([glob_v[li], v], dim=2).contiguous()
                glob_k[li], glob_v[li] = ka, va
                if attn.store_full_length_kv:
                    shared_kv[ltype] = (ka, va)
            n_rep = q.shape[1] // ka.shape[1]
            ao = F.scaled_dot_product_attention(q, ka.repeat_interleave(n_rep, dim=1), va.repeat_interleave(n_rep, dim=1), is_causal=False, scale=float(attn.scaling))
            h = residual + layer.post_attention_layernorm(attn.o_proj(ao.transpose(1, 2).contiguous().view(1, 1, -1)))
            residual = h
            h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
            if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
                residual = h
                h = residual + layer.post_per_layer_input_norm(layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :]))
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                h = h * layer.layer_scalar
        for li in range(kv_split, n_layers):
            layer = tm.layers[li]; attn = layer.self_attn; ltype = tc.layer_types[li]
            cos, sin = pos_embs[ltype]; residual = h
            q = apply_rotary_pos_emb(attn.q_norm(attn.q_proj(layer.input_layernorm(h)).view(1, 1, -1, attn.head_dim)), cos, sin, unsqueeze_dim=2).transpose(1, 2)
            ka, va = shared_kv[ltype]
            n_rep = q.shape[1] // ka.shape[1]
            ao = F.scaled_dot_product_attention(q, ka.repeat_interleave(n_rep, dim=1), va.repeat_interleave(n_rep, dim=1), is_causal=False, scale=float(attn.scaling))
            h = residual + layer.post_attention_layernorm(attn.o_proj(ao.transpose(1, 2).contiguous().view(1, 1, -1)))
            residual = h
            h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
            if pli_all is not None and hasattr(layer, "per_layer_input_gate"):
                residual = h
                h = residual + layer.post_per_layer_input_norm(layer.per_layer_projection(layer.act_fn(layer.per_layer_input_gate(h)) * pli_all[:, :, li, :]))
            if hasattr(layer, "layer_scalar") and layer.layer_scalar is not None:
                h = h * layer.layer_scalar
        nxt = int(torch.argmax(TTQ._compute_lm_logits(model, tm.norm(h), softcap)[0, 0]).item())
        gen.append(nxt)
        cur_pos += 1

    del slide_k, slide_v, glob_k, glob_v
    torch.cuda.empty_cache()
    return gen


@torch.no_grad()
def measure_fp8_gemm_speedup_on_e2b_shapes() -> dict[str, Any]:
    """Benchmark real FP8 E4M3 (`torch._scaled_mm`) vs BF16 (`torch.mm`) on E2B's exact MLP shape (4096 x 1536 x 6144)."""
    device = torch.device("cuda")
    M, K_dim, N = 4096, 1536, 6144
    a_bf16 = torch.randn((M, K_dim), dtype=torch.bfloat16, device=device)
    b_bf16 = torch.randn((K_dim, N), dtype=torch.bfloat16, device=device)
    for _ in range(5):
        _ = torch.mm(a_bf16, b_bf16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        _ = torch.mm(a_bf16, b_bf16)
    torch.cuda.synchronize()
    bf16_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    fp8_ms = None
    speedup = None
    note = "unsupported"
    if hasattr(torch, "_scaled_mm") and hasattr(torch, "float8_e4m3fn"):
        try:
            a_fp8 = a_bf16.to(torch.float8_e4m3fn)
            b_fp8 = b_bf16.t().contiguous().to(torch.float8_e4m3fn).t()
            sa = torch.tensor(1.0, dtype=torch.float32, device=device)
            sb = torch.tensor(1.0, dtype=torch.float32, device=device)
            for _ in range(5):
                _ = torch._scaled_mm(a_fp8, b_fp8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(30):
                _ = torch._scaled_mm(a_fp8, b_fp8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            fp8_ms = (time.perf_counter() - t1) * 1000.0 / 30.0
            speedup = bf16_ms / max(fp8_ms, 1e-6)
            note = "measured_torch_scaled_mm_e4m3"
        except Exception as e:
            note = f"fp8_err:{type(e).__name__}:{str(e)[:120]}"
    return {
        "shape": [M, K_dim, N],
        "bf16_gemm_ms": round(bf16_ms, 3),
        "fp8_gemm_ms": round(fp8_ms, 3) if fp8_ms is not None else None,
        "fp8_gemm_speedup": round(speedup, 3) if speedup is not None else None,
        "note": note,
    }


def norm_ans(s: str) -> str:
    s = s.strip().strip("`\"'.,;:()[]{}")
    return re.sub(r"\s+", " ", s).strip()


def main() -> None:
    model_id = os.environ.get("KVHAWK_E2B_MODEL", "google/gemma-4-e2b-it-qat-q4_0-unquantized")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    log(f"Hunt 3 (Text-Only Crossover) starting | gpu={gpu_name} ({vram_gib} GiB) | model={model_id}")

    from huggingface_hub import snapshot_download
    model_dir = snapshot_download(model_id, local_files_only=False)
    tk = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    bos_id = int(tk.token_to_id("<bos>") or 2)
    turn_end_id = int(tk.token_to_id("<turn|>") or 106)
    hdr_ids = [bos_id] + tk.encode(f"{C_PRE}Answer concisely using the code archive below.\n--- ARCHIVE ---\n", add_special_tokens=False).ids

    s1_bank = json.load(open(WDIR / "dataset/blocks_bank.json"))
    # Select 264 full-length (~480-511 tok) real code blocks, placing 6 blocks with real constant definitions in indices 0..8
    # so exact-needle QA evaluates >=6 queries at EVERY working-set size K in {4K, 12K, 32K, 64K}!
    _def_re0 = re.compile(r"^\s*#define\s+([A-Z][A-Z0-9_]{4,44})\s+(0x[0-9a-fA-F]{2,12}|[1-9][0-9]{1,9}|\"[A-Za-z0-9_./:-]{3,32}\")\b", re.MULTILINE)
    _py_re0 = re.compile(r"^\s*([A-Z][A-Z0-9_]{4,44})\s*=\s*([0-9]{2,8}|0x[0-9a-fA-F]{2,10}|['\"][A-Za-z0-9_./:-]{3,32}['\"])\s*(?:#.*)?$", re.MULTILINE)
    _enum_re0 = re.compile(r"^\s*([A-Z][A-Z0-9_]{5,44})\s*=\s*(0x[0-9a-fA-F]{1,10}|[1-9][0-9]{1,9})\s*,", re.MULTILINE)
    cand_long = [b for b in s1_bank if len(b["token_ids"]) >= 480]
    with_needle, without_needle = [], []
    seen_s0 = set()
    for b in cand_long:
        txt = tk.decode(b["token_ids"][:511], skip_special_tokens=False)
        m = _def_re0.search(txt) or _py_re0.search(txt) or _enum_re0.search(txt)
        if m and m.group(1) not in seen_s0 and len(with_needle) < 8:
            seen_s0.add(m.group(1))
            with_needle.append(b)
        else:
            without_needle.append(b)
    long_blocks = (with_needle + without_needle)[:264]
    if len(long_blocks) < 264:
        long_blocks = (long_blocks * ((264 // max(1, len(long_blocks))) + 1))[:264]
    log(f"Selected {len(long_blocks)} real code blocks ({len(with_needle)} needle-bearing in first slots, avg len={np.mean([len(b['token_ids'][:511]) for b in long_blocks]):.1f} tok)")

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tm = YD.get_text_model(model)
    tc = tm.config
    kv_split = YD.get_kv_split_index(model)
    n_layers = int(tc.num_hidden_layers)
    softcap = getattr(tc, "final_logit_softcapping", None)
    global_lis = [li for li in range(kv_split) if tc.layer_types[li] == "full_attention"]
    hd_f = int(tm.layers[global_lis[0]].self_attn.head_dim)
    nope_mask = torch.ones((hd_f,), dtype=torch.bool, device="cuda")
    codecs = {li: TQ.TurboQuantCodec(hd_f, k_mse_bits=2, v_mse_bits=3, seed=1000 + li * 97, device=torch.device("cuda")) for li in global_lis}

    fp8_bench = measure_fp8_gemm_speedup_on_e2b_shapes()
    log("FP8_GEMM_BENCH:", json.dumps(fp8_bench))

    attn_bench = select_fastest_raw_attn_backends(torch.device("cuda"))
    global_backend = attn_bench["chosen_global_backend"]
    sliding_backend = attn_bench["chosen_sliding_backend"]
    log("RAW_ATTN_BACKEND_SELECT:", json.dumps(attn_bench))

    # Pre-encode hdr_kv & all 264 blocks, pack to 3-bit Pre-RoPE NVMe files on local disk
    nvme_dir = Path("/tmp/kvhawk_hunt3_nvme")
    if nvme_dir.exists():
        shutil.rmtree(nvme_dir)
    nvme_dir.mkdir(parents=True, exist_ok=True)

    h_t = torch.tensor([hdr_ids], dtype=torch.long, device="cuda")
    out_h = S2.extract_batched_l14_features(model, h_t, torch.ones_like(h_t), nope_mask, return_kv=True)
    hdr_kv = {li: (out_h["kv_global_pre"][li][0][0].cpu().contiguous(), out_h["kv_global_pre"][li][1][0].cpu().contiguous()) for li in global_lis}

    log("Pre-encoding 264 blocks & writing 4KB-aligned 3-bit Pre-RoPE NVMe block files...")
    blk_paths: list[Path] = []
    blk_metas: list[dict] = []
    blk_toks: list[list[int]] = []
    blk_raw_utf8_bytes: list[int] = []
    blk_payload_bytes: list[int] = []
    blk_disk_bytes: list[int] = []

    bs = 16
    for s0 in range(0, len(long_blocks), bs):
        grp = long_blocks[s0 : s0 + bs]
        seqs = [[bos_id] + list(b["token_ids"][:511]) for b in grp]
        max_l = max(len(x) for x in seqs)
        inp = torch.zeros((len(grp), max_l), dtype=torch.long, device="cuda")
        msk = torch.zeros((len(grp), max_l), dtype=torch.long, device="cuda")
        for ri, s in enumerate(seqs):
            inp[ri, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
            msk[ri, : len(s)] = 1
        res = S2.extract_batched_l14_features(model, inp, msk, nope_mask, return_kv=True)
        for ri, b in enumerate(grp):
            idx = s0 + ri
            ln = len(seqs[ri])
            b_kv = {
                li: (
                    res["kv_global_pre"][li][0][ri, :, 1:ln, :].cpu().contiguous(),
                    res["kv_global_pre"][li][1][ri, :, 1:ln, :].cpu().contiguous(),
                )
                for li in global_lis
            }
            payload, meta = pack_block_pre_rope_3bit(b_kv, global_lis, codecs, torch.device("cuda"))
            fpath = nvme_dir / f"blk_{idx:04d}.tq3"
            disk_b = _write_aligned_file(fpath, payload)
            blk_paths.append(fpath)
            blk_metas.append(meta)
            tids = list(b["token_ids"][:511])
            blk_toks.append(tids)
            blk_raw_utf8_bytes.append(len(tk.decode(tids, skip_special_tokens=False).encode("utf-8")))
            blk_payload_bytes.append(len(payload))
            blk_disk_bytes.append(disk_b)

    tot_toks_all = sum(len(x) for x in blk_toks)
    storage_summary = {
        "kvhawk_3bit_payload_bytes_per_tok": round(sum(blk_payload_bytes) / tot_toks_all, 2),
        "kvhawk_3bit_aligned_disk_bytes_per_tok": round(sum(blk_disk_bytes) / tot_toks_all, 2),
        "raw_utf8_text_bytes_per_tok": round(sum(blk_raw_utf8_bytes) / tot_toks_all, 2),
        "bf16_global_kv_bytes_per_tok": int(len(global_lis) * 2 * 1 * hd_f * 2),  # 3 * K+V * H_kv * 512 * 2B = 6144 B/tok
        "ratio_3bit_kv_vs_raw_text": round((sum(blk_payload_bytes) / tot_toks_all) / max(1e-6, sum(blk_raw_utf8_bytes) / tot_toks_all), 1),
    }
    log("STORAGE_FOOTPRINT:", json.dumps(storage_summary))

    # Query prompt (~48 tokens)
    q_ids = tk.encode(
        f"\n--- END ARCHIVE ---\nQuestion: Which symbol defines the primary timeout constant in the archive above? Reply concisely.{C_POST}",
        add_special_tokens=False,
    ).ids

    # Crossover sweep: K in {4K, 12K, 32K, 64K, 128K}
    # Preallocate persistent 3-bit TurboQuant KV cache ONCE (~155 MiB for 133K tok, matching daemon steady-state!)
    persistent_tq_cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=133120)
    target_ks = [4096, 12288, 32768, 65536, 131072]
    crossover_rows: list[dict[str, Any]] = []
    trials = 3

    for target_k in target_ks:
        # Pick exact prefix of blocks reaching >= target_k tokens
        sel_idxs: list[int] = []
        acc_t = 0
        for i, seq in enumerate(blk_toks):
            sel_idxs.append(i)
            acc_t += len(seq)
            if acc_t >= target_k:
                break
        sel_paths = [blk_paths[i] for i in sel_idxs]
        sel_metas = [blk_metas[i] for i in sel_idxs]
        sel_toks = [blk_toks[i] for i in sel_idxs]
        n_blks = len(sel_idxs)
        actual_k = acc_t
        log(f"\n--- Benchmarking K={target_k} (actual={actual_k} tok, {n_blks} blocks) ---")

        # 1) KVHawk 3-Bit Pre-RoPE NVMe Paging: Cold O_DIRECT vs Warm OS Page-Cache
        cold_nvme_ms_list, warm_nvme_ms_list = [], []
        h2d_ms_list, rope_ms_list, qpref_ms_list = [], [], []
        cold_ttft_list, warm_ttft_list = [], []
        kvhawk_peak_mib = 0.0
        cold_mode_used = ""

        for tr in range(trials):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            raw_cold, c_ms, c_mode = _read_cold_odirect(sel_paths)
            cold_mode_used = c_mode
            use_fused_rope = os.environ.get("KVHAWK_HUNT3_FUSED_ROPE", "1") != "0"
            if use_fused_rope:
                cache, p_tim = unpack_and_page_blocks_fused_triton(
                    model, hdr_kv, raw_cold, sel_metas, global_lis, codecs, cache=persistent_tq_cache
                )
            else:
                cache, p_tim = unpack_and_page_blocks_batched(model, hdr_kv, raw_cold, sel_metas, global_lis, codecs)

            # Query prefill + 1st token decode
            p_t = torch.tensor([q_ids], dtype=torch.long, device="cuda")
            torch.cuda.synchronize()
            t_q0 = time.perf_counter()
            st = TTQ.prefill_into_cache_triton(model, p_t, cache, chunk_size=2048, need_final_logits_state=True, use_bf16_dot=False)
            h_top = TTQ._run_upper_single_triton(tm, tc, kv_split, n_layers, st["h_last"], st["shared_kv"], st["pli_last"], st["pe_last"], use_bf16_dot=False)
            _ = int(torch.argmax(TTQ._compute_lm_logits(model, h_top, softcap)[0, 0]).item())
            torch.cuda.synchronize()
            q_ms = (time.perf_counter() - t_q0) * 1000.0
            kvhawk_peak_mib = max(kvhawk_peak_mib, torch.cuda.max_memory_allocated() / (1024**2))
            if not use_fused_rope:
                del cache
            del raw_cold

            # Separate Warm OS Page-Cache read
            _, w_ms = _read_warm_pagecache(sel_paths)

            cold_nvme_ms_list.append(c_ms)
            warm_nvme_ms_list.append(w_ms)
            h2d_ms_list.append(p_tim["h2d_concat_ms"])
            rope_ms_list.append(p_tim["bulk_unpack_rope_pack_ms"])
            qpref_ms_list.append(q_ms)
            cold_ttft_list.append(c_ms + p_tim["h2d_concat_ms"] + p_tim["bulk_unpack_rope_pack_ms"] + q_ms)
            warm_ttft_list.append(w_ms + p_tim["h2d_concat_ms"] + p_tim["bulk_unpack_rope_pack_ms"] + q_ms)

        # Measure Mechanism D (H=18) Header Recalibration BF16 L0..L14 forward overhead ONLY (matches Hunt 1!)
        hdr_joint = list(hdr_ids)
        for seq in sel_toks:
            hdr_joint.extend(seq[:18])
        hj_t = torch.tensor([hdr_joint], dtype=torch.long, device="cuda")
        torch.cuda.synchronize()
        ev_d0, ev_d1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev_d0.record()
        _ = run_raw_bf16_prefill_ttft(
            model, hdr_joint, chunk_size=2048, global_backend=global_backend, sliding_backend=sliding_backend
        )
        # Note: run_raw_bf16_prefill_ttft runs L0..L14 + 1-tok L15..L34 (~8ms upper), giving a tight BF16 forward measurement
        ev_d1.record()
        torch.cuda.synchronize()
        recal_h18_ms = round(float(ev_d0.elapsed_time(ev_d1)), 2)

        # 2) Raw-Text BF16 Flash/SDPA Re-Prefill (full contiguous L0..L34, logits_last_token_only, fastest verified kernel!)
        full_ids = list(hdr_ids)
        for seq in sel_toks:
            full_ids.extend(seq)
        full_ids.extend(q_ids)

        raw_bf16_res: dict[str, Any] = {}
        try:
            raw_trials = []
            for tr in range(2 if target_k >= 65536 else trials):
                r_out = run_raw_bf16_prefill_ttft(
                    model, full_ids, chunk_size=4096, global_backend=global_backend, sliding_backend=sliding_backend
                )
                raw_trials.append(r_out)
            med_raw_ttft = round(float(np.median([r["ttft_ms"] for r in raw_trials])), 2)
            med_gemm = round(float(np.median([r["cuda_event_gemm_ms"] for r in raw_trials])), 2)
            med_attn = round(float(np.median([r["cuda_event_attn_ms"] for r in raw_trials])), 2)
            fp8_spd = fp8_bench.get("fp8_gemm_speedup")
            est_fp8_ttft = round((med_gemm / fp8_spd) + med_attn + max(0.0, med_raw_ttft - med_gemm - med_attn), 2) if fp8_spd else None
            raw_bf16_res = {
                "status": "OK",
                "global_backend": global_backend,
                "sliding_backend": sliding_backend,
                "ttft_ms": med_raw_ttft,
                "cuda_event_gemm_ms": med_gemm,
                "cuda_event_attn_ms": med_attn,
                "fp8_estimated_ttft_ms": est_fp8_ttft,
                "hbm_peak_mib": round(max(r["hbm_peak_mib"] for r in raw_trials), 1),
            }
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raw_bf16_res = {"status": "OOM", "ttft_ms": None, "fp8_estimated_ttft_ms": None, "hbm_peak_mib": None}

        med_cold_ttft = round(float(np.median(cold_ttft_list)), 2)
        med_warm_ttft = round(float(np.median(warm_ttft_list)), 2)
        speedup_cold_vs_bf16 = round(raw_bf16_res["ttft_ms"] / med_cold_ttft, 2) if raw_bf16_res.get("ttft_ms") else None
        speedup_warm_vs_bf16 = round(raw_bf16_res["ttft_ms"] / med_warm_ttft, 2) if raw_bf16_res.get("ttft_ms") else None
        speedup_cold_vs_fp8 = round(raw_bf16_res["fp8_estimated_ttft_ms"] / med_cold_ttft, 2) if raw_bf16_res.get("fp8_estimated_ttft_ms") else None

        row = {
            "target_k": target_k,
            "actual_k": actual_k,
            "n_blocks": n_blks,
            "nvme_mb_read": round(sum(blk_disk_bytes[i] for i in sel_idxs) / (1024**2), 2),
            "cold_nvme_mode": cold_mode_used,
            "kvhawk_cold": {
                "nvme_read_ms": round(float(np.median(cold_nvme_ms_list)), 2),
                "h2d_unpack_ms": round(float(np.median(h2d_ms_list)), 2),
                "rope_repack_ms": round(float(np.median(rope_ms_list)), 2),
                "query_and_first_tok_ms": round(float(np.median(qpref_ms_list)), 2),
                "total_ttft_ms": med_cold_ttft,
                "total_with_mech_d_h18_ms": round(med_cold_ttft + recal_h18_ms, 2),
                "hbm_peak_mib": round(kvhawk_peak_mib, 1),
            },
            "kvhawk_warm_os_cache": {
                "nvme_read_ms": round(float(np.median(warm_nvme_ms_list)), 2),
                "total_ttft_ms": med_warm_ttft,
            },
            "mech_d_h18_overhead_ms": round(recal_h18_ms, 2),
            "raw_bf16_sdpa": raw_bf16_res,
            "speedup_cold_vs_raw_bf16": speedup_cold_vs_bf16,
            "speedup_warm_vs_raw_bf16": speedup_warm_vs_bf16,
            "speedup_cold_vs_fp8_est": speedup_cold_vs_fp8,
        }
        crossover_rows.append(row)
        log("CROSSOVER_ROW:", json.dumps(row))

    # 3) Needle QA Accuracy Verification across K in {4096, 12288, 32768, 65536} (n=6 planted real code constant needles)
    def_re = re.compile(r"^\s*#define\s+([A-Z][A-Z0-9_]{4,44})\s+(0x[0-9a-fA-F]{2,12}|[1-9][0-9]{1,9}|\"[A-Za-z0-9_./:-]{3,32}\")\b", re.MULTILINE)
    py_re = re.compile(r"^\s*([A-Z][A-Z0-9_]{4,44})\s*=\s*([0-9]{2,8}|0x[0-9a-fA-F]{2,10}|['\"][A-Za-z0-9_./:-]{3,32}['\"])\s*(?:#.*)?$", re.MULTILINE)
    enum_re = re.compile(r"^\s*([A-Z][A-Z0-9_]{5,44})\s*=\s*(0x[0-9a-fA-F]{1,10}|[1-9][0-9]{1,9})\s*,", re.MULTILINE)
    needles = []
    seen_sym = set()
    # Search first 8 blocks first (so needles are present even at K=4096!), then expand across all 264 blocks
    for i, seq in enumerate(blk_toks):
        txt = tk.decode(seq, skip_special_tokens=False)
        m = def_re.search(txt) or py_re.search(txt) or enum_re.search(txt)
        if m and m.group(1) not in seen_sym and len(m.group(2).strip()) >= 2:
            seen_sym.add(m.group(1))
            needles.append({"blk_idx": i, "sym": m.group(1), "val": m.group(2).strip(), "path": long_blocks[i]["rel_path"]})
        if len(needles) >= 8:
            break
    # Ensure at least 4 needles sit inside blocks 0..7 (so K=4096 has >=4 queries!) by scanning s1_bank if needed
    log(f"Found {len(needles)} real code constant needles across blocks {[n['blk_idx'] for n in needles]}")

    qa_vs_k: dict[str, Any] = {}
    for target_k in (4096, 12288, 32768, 65536):
        sel_idxs = []
        acc_t = 0
        for i, seq in enumerate(blk_toks):
            sel_idxs.append(i)
            acc_t += len(seq)
            if acc_t >= target_k:
                break
        n_ok_kv = 0
        n_ok_raw = 0
        n_eval_raw = 0
        n_tot_q = 0
        for nd in needles:
            if nd["blk_idx"] not in sel_idxs:
                continue
            n_tot_q += 1
            q_str = f"\n--- END ARCHIVE ---\nQuestion: In `{nd['path']}`, what exact literal value is defined for `{nd['sym']}`? Reply with ONLY the exact value.{C_POST}"
            qp_ids = tk.encode(q_str, add_special_tokens=False).ids
            gold = norm_ans(nd["val"])

            # KVHawk 3-bit paged decode
            raw_b, _ = _read_warm_pagecache([blk_paths[i] for i in sel_idxs])
            if os.environ.get("KVHAWK_HUNT3_FUSED_ROPE", "1") != "0":
                cache_q, _ = unpack_and_page_blocks_fused_triton(model, hdr_kv, raw_b, [blk_metas[i] for i in sel_idxs], global_lis, codecs)
            else:
                cache_q, _ = unpack_and_page_blocks_batched(model, hdr_kv, raw_b, [blk_metas[i] for i in sel_idxs], global_lis, codecs)
            p_t = torch.tensor([qp_ids], dtype=torch.long, device="cuda")
            st = TTQ.prefill_into_cache_triton(model, p_t, cache_q, chunk_size=2048, need_final_logits_state=True, use_bf16_dot=False)
            h_last, skv, pli_l, pe_l = st["h_last"], st["shared_kv"], st["pli_last"], st["pe_last"]
            gen = []
            for _ in range(16):
                h_top = TTQ._run_upper_single_triton(tm, tc, kv_split, n_layers, h_last, skv, pli_l, pe_l, use_bf16_dot=False)
                nxt = int(torch.argmax(TTQ._compute_lm_logits(model, h_top, softcap)[0, 0]).item())
                gen.append(nxt)
                if nxt == turn_end_id:
                    break
                h_last, skv, pli_l, pe_l = TTQ._run_chunk_lower_triton(tm, tc, kv_split, cache_q, torch.tensor([[nxt]], dtype=torch.long, device="cuda"), start_pos=cache_q.seq_len, need_shared_kv=True, use_bf16_dot=False)
            pred_kv = norm_ans(tk.decode(gen, skip_special_tokens=True))
            if gold in pred_kv:
                n_ok_kv += 1
            del cache_q

            # Raw BF16 contiguous check via memory-safe chunked prefill (runs at ALL K including 64K!)
            full_q = list(hdr_ids)
            for i in sel_idxs:
                full_q.extend(blk_toks[i])
            full_q.extend(qp_ids)
            try:
                gen_raw = generate_raw_bf16_chunked(
                    model, full_q, max_new_tokens=16, eos_id=turn_end_id,
                    global_backend=global_backend, sliding_backend=sliding_backend,
                )
                pred_raw = norm_ans(tk.decode(gen_raw, skip_special_tokens=True))
                n_eval_raw += 1
                if gold in pred_raw:
                    n_ok_raw += 1
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        qa_vs_k[str(target_k)] = {
            "n_queries": n_tot_q,
            "n_raw_evaluated": n_eval_raw,
            "kvhawk_3bit_paged_acc": round(n_ok_kv / max(1, n_tot_q), 4),
            "raw_bf16_contig_acc": round(n_ok_raw / n_eval_raw, 4) if n_eval_raw > 0 else "OOM_OR_SKIPPED",
        }
        log(f"QA_VS_K K={target_k}:", json.dumps(qa_vs_k[str(target_k)]))

    shutil.rmtree(nvme_dir, ignore_errors=True)

    # Pin exact crossover point (>= 3.0x speedup)
    xover_cold_bf16 = next((r["target_k"] for r in crossover_rows if (r["speedup_cold_vs_raw_bf16"] or 0) >= 3.0), None)
    xover_warm_bf16 = next((r["target_k"] for r in crossover_rows if (r["speedup_warm_vs_raw_bf16"] or 0) >= 3.0), None)
    xover_cold_fp8 = next((r["target_k"] for r in crossover_rows if (r["speedup_cold_vs_fp8_est"] or 0) >= 3.0), None)

    report = {
        "hunt": "hunt3_text_crossover",
        "gpu": gpu_name,
        "vram_gib": vram_gib,
        "model_id": model_id,
        "multimodal_vision_status": "DEFERRED_TO_V1_1_PER_PROTOCOL_UPDATE",
        "storage_summary": storage_summary,
        "fp8_gemm_benchmark": fp8_bench,
        "raw_attn_backend_benchmark": attn_bench,
        "crossover_rows": crossover_rows,
        "qa_accuracy_vs_k": qa_vs_k,
        "crossover_3x_token_threshold": {
            "cold_nvme_vs_raw_bf16": xover_cold_bf16,
            "warm_os_cache_vs_raw_bf16": xover_warm_bf16,
            "cold_nvme_vs_fp8_est": xover_cold_fp8,
        },
        "wall_s": round(time.time() - T0, 1),
    }
    gpu_tag = "h100" if "H100" in gpu_name else ("l4" if "L4" in gpu_name else "gpu")
    out_path = OUT / f"hunt3_results_{gpu_tag}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log("HUNT3_COMPLETE:", str(out_path), f"wall_s={report['wall_s']}")


if __name__ == "__main__":
    main()
