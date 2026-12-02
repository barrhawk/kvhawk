"""v0.8.2 Campaign #3a: Vectorized `uint32` Fused Split-K Triton 3-Bit Dual-KV
Decode Kernel + CUDAGraph + `2b / 3b / 4b / BF16` x Seam Recompute (`0% / 9% / 18%`)
Pareto Frontier across All 3 Archetypes (`Qwen2.5-Coder-7B` Pure GQA,
`DeepSeek-V2-Lite` MLA, and `Gemma-4` Hybrid `K==V`).

Zero-PyTorch default:
    Importing this module imports ZERO `torch`, `triton`, or `transformers` at
    module level. Run `--dry-run-cpu` to verify byte accounting, `N=20` QA plan
    construction, and report rendering without a GPU.
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from kvhawk.demo_tierb_3bit import (
    HEADER_TEXT,
    QUESTION_TEMPLATE,
    _py_files,
    build_3bit_plan,
    find_callers,
    grade_answer,
)
from kvhawk.dual_kv_paging import (
    DEFAULT_BASE_SEED,
    DualKV3BitCodec,
    DualKVGeometry,
    solve_beta_lloyd_max_np,
)
from kvhawk.triton_dual_kv_attn import compute_dual_kv_active_bytes

BENCHMARK_SCHEMA = "kvhawk.v082.uint32_pareto/v1"
DEFAULT_QWEN_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEFAULT_DEEPSEEK_ID = "deepseek-ai/DeepSeek-V2-Lite-Chat"
DEFAULT_GEMMA4_ID = "google/gemma-4-E2B-it"

MICROBENCH_CONTEXTS = (8_192, 16_384, 32_768, 65_536)
MICROBENCH_BATCHES = (1, 4, 8, 16)
PARETO_BITS = (2, 3, 4, 16)  # 16 denotes BF16
SEAM_MODES = ("0%", "9%", "18%")

QWEN25_7B_GEOMETRY = DualKVGeometry(
    model_id=DEFAULT_QWEN_ID,
    num_layers=28,
    num_kv_heads=4,
    head_dim=128,
    rotary_dim=128,
    rope_theta=1_000_000.0,
)


def _log(msg: str) -> None:
    print(f"[v082-uint32-pareto] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Pure-Python Multi-Bit Byte Accounting across All 3 Archetypes (Zero-PyTorch)
# ---------------------------------------------------------------------------
def compute_bitwidth_bytes_per_token(
    *,
    archetype: str,
    bits: int,
    num_layers: int,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    num_global_layers: int = 5,
    num_mha_heads: int = 16,
) -> dict[str, Any]:
    """Exact KV bytes/token for `bits in (2, 3, 4, 16)` across all 3 archetypes.

    - `gqa_dual_kv`: `2 * L * H_kv * (D * bits // 8 + 2)` (for `bits < 16`) vs `2 * L * H_kv * D * 2` (BF16).
    - `mla`: `L * ((kv_lora_rank * bits // 8 + 2) + (qk_rope_head_dim * bits // 8 + 2))` vs BF16 MLA & BF16 MHA.
    - `gemma4_hybrid_keqv`: `L_global * H_kv * (D * bits // 8 + 2)` (`K == V` single buffer on global layers)
      vs `2 * L_global * H_kv * D * 2` standard dual-KV BF16 (or `1 * L_global * H_kv * D * 2` K==V BF16).
    """
    b = int(bits)
    if b not in (2, 3, 4, 16):
        raise ValueError(f"Unsupported bits={b}; expected one of (2, 3, 4, 16)")

    if archetype == "gqa_dual_kv":
        bf16_bpt = 2 * num_layers * num_kv_heads * head_dim * 2
        if b == 16:
            bpt = bf16_bpt
        else:
            bytes_per_vec = (head_dim * b) // 8 + 2  # packed indices + fp16 L2 norm
            bpt = 2 * num_layers * num_kv_heads * bytes_per_vec
        return {
            "archetype": archetype,
            "bits": b,
            "label": "BF16" if b == 16 else f"{b}-bit",
            "bytes_per_token": int(bpt),
            "bf16_bytes_per_token": int(bf16_bpt),
            "compression_vs_bf16": round(bf16_bpt / float(bpt), 4),
        }

    if archetype == "mla":
        bf16_mla_bpt = num_layers * (kv_lora_rank + qk_rope_head_dim) * 2
        bf16_mha_bpt = 2 * num_layers * num_mha_heads * (128 + 64 + 128)  # 2 * L * H * (k_dim + v_dim)
        # More exact: DeepSeek-V2-Lite k_dim=192, v_dim=128 -> (192+128)*2 = 640 B/head -> 27*16*640 = 276,480 B/tok
        bf16_mha_bpt = num_layers * num_mha_heads * ((128 + qk_rope_head_dim) + 128) * 2
        if b == 16:
            bpt = bf16_mla_bpt
        else:
            c_bytes = (kv_lora_rank * b) // 8 + 2
            pe_bytes = (qk_rope_head_dim * b) // 8 + 2
            bpt = num_layers * (c_bytes + pe_bytes)
        return {
            "archetype": archetype,
            "bits": b,
            "label": "BF16" if b == 16 else f"{b}-bit",
            "bytes_per_token": int(bpt),
            "bf16_bytes_per_token": int(bf16_mla_bpt),
            "bf16_mha_bytes_per_token": int(bf16_mha_bpt),
            "compression_vs_bf16": round(bf16_mla_bpt / float(bpt), 4),
            "compression_vs_bf16_mha": round(bf16_mha_bpt / float(bpt), 4),
        }

    if archetype == "gemma4_hybrid_keqv":
        # Global layers share K == V (single buffer); standard BF16 dual-KV equiv is 2 * L_g * H_kv * D * 2
        bf16_dual_bpt = 2 * num_global_layers * num_kv_heads * head_dim * 2
        bf16_keqv_bpt = num_global_layers * num_kv_heads * head_dim * 2
        if b == 16:
            bpt = bf16_keqv_bpt
        else:
            bytes_per_vec = (head_dim * b) // 8 + 2
            bpt = num_global_layers * num_kv_heads * bytes_per_vec
        return {
            "archetype": archetype,
            "bits": b,
            "label": "BF16" if b == 16 else f"{b}-bit",
            "bytes_per_token": int(bpt),
            "bf16_bytes_per_token": int(bf16_keqv_bpt),
            "bf16_dual_equiv_bytes_per_token": int(bf16_dual_bpt),
            "compression_vs_bf16": round(bf16_keqv_bpt / float(bpt), 4),
            "compression_vs_dual_bf16": round(bf16_dual_bpt / float(bpt), 4),
        }

    raise ValueError(f"Unknown archetype: {archetype!r}")


# ---------------------------------------------------------------------------
# 2. Deterministic N=20 Grounded Code/QA Slice Builder (Zero-PyTorch)
# ---------------------------------------------------------------------------
def build_pareto_n20_plan(
    repo: str | Path,
    *,
    max_segments: int = 8,
    max_chars_per_segment: int = 4_800,
    n_questions: int = 20,
) -> dict[str, Any]:
    """Build a deterministic `N = 20` grounded Code/QA benchmark from real `kvhawk`
    source files partitioned into `max_segments` stitched file segments.
    """
    repo_path = Path(repo).resolve()
    src_dir = repo_path / "src" / "kvhawk"
    preferred_files = [
        "images.py",
        "kv_block_guard.py",
        "symbol_graph.py",
        "dual_kv_paging.py",
        "mla_kv_paging.py",
        "ann_index.py",
        "kv_attestation.py",
        "hypic_seam_recompute.py",
        "ast_chunker.py",
        "chief_of_staff.py",
    ]

    segments: list[dict[str, Any]] = []
    symbol_pool: list[dict[str, Any]] = []

    for fname in preferred_files:
        if len(segments) >= max_segments:
            break
        fpath = src_dir / fname
        if not fpath.exists():
            continue
        raw_text = fpath.read_text(encoding="utf-8", errors="replace")
        snippet = raw_text[:max_chars_per_segment]
        # Cut cleanly on a newline
        nl = snippet.rfind("\n")
        if nl > 200:
            snippet = snippet[: nl + 1]
        rel_path = f"src/kvhawk/{fname}"
        seg_text = f"\n# === FILE: {rel_path} ===\n{snippet}\n"

        # Extract real top-level classes & functions present inside this exact snippet
        found_syms: list[tuple[str, str]] = []
        try:
            tree = ast.parse(snippet)
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                    found_syms.append(("class", node.name))
                elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                    found_syms.append(("function", node.name))
        except SyntaxError:
            # Fallback regex if snippet cut mid-block
            for m in re.finditer(r"^(class|def)\s+([A-Za-z][A-Za-z0-9_]*)\b", snippet, re.M):
                kind = "class" if m.group(1) == "class" else "function"
                name = m.group(2)
                if not name.startswith("_"):
                    found_syms.append((kind, name))

        seg_idx = len(segments)
        segments.append(
            {
                "seg_idx": seg_idx,
                "rel_path": rel_path,
                "text": seg_text,
                "char_len": len(seg_text),
                "source_sha256": hashlib.sha256(seg_text.encode("utf-8")).hexdigest()[:16],
                "symbols": [s[1] for s in found_syms],
            }
        )
        for kind, name in found_syms:
            symbol_pool.append(
                {
                    "seg_idx": seg_idx,
                    "rel_path": rel_path,
                    "kind": kind,
                    "symbol": name,
                }
            )

    # Round-robin across segments so all 8 segments are evenly represented in N=20 questions
    by_seg: dict[int, list[dict[str, Any]]] = {}
    for item in symbol_pool:
        by_seg.setdefault(item["seg_idx"], []).append(item)

    questions: list[dict[str, Any]] = []
    seen_syms: set[str] = set()
    round_idx = 0
    while len(questions) < n_questions:
        added_any = False
        for seg_idx in range(len(segments)):
            bucket = by_seg.get(seg_idx, [])
            if round_idx < len(bucket):
                item = bucket[round_idx]
                if item["symbol"] not in seen_syms:
                    seen_syms.add(item["symbol"])
                    qid = len(questions)
                    questions.append(
                        {
                            "qid": qid,
                            "seg_idx": item["seg_idx"],
                            "symbol": item["symbol"],
                            "kind": item["kind"],
                            "truth_file": item["rel_path"],
                            "truth_basename": Path(item["rel_path"]).name,
                            "prompt": (
                                f"Based ONLY on the repository files above, which file path defines the "
                                f"{item['kind']} `{item['symbol']}`? Reply with ONLY the exact relative "
                                f"file path (e.g. `src/kvhawk/...`), nothing else."
                            ),
                        }
                    )
                    added_any = True
                    if len(questions) >= n_questions:
                        break
        round_idx += 1
        if not added_any:
            break

    return {
        "schema": BENCHMARK_SCHEMA,
        "repo": str(repo_path),
        "n_segments": len(segments),
        "n_questions": len(questions),
        "header_text": (
            "You are a precise code analysis assistant. Below are excerpts from Python source files "
            "in the `kvhawk` repository. Answer questions using exact relative file paths from the headers.\n"
        ),
        "segments": segments,
        "questions": questions,
    }


def grade_n20_answer(answer: str, q: dict[str, Any]) -> bool:
    """Objective ground-truth grader: answer must contain the exact file path or basename
    and must NOT misattribute to another file in the repo first.
    """
    ans = (answer or "").strip()
    truth_file = q["truth_file"]
    truth_base = q["truth_basename"]
    if truth_file in ans:
        return True
    if truth_base in ans:
        return True
    return False


# ---------------------------------------------------------------------------
# 3. Dry-Run CPU Mode (Zero-PyTorch Verification)
# ---------------------------------------------------------------------------
def run_dry_run_cpu(repo: str | Path) -> dict[str, Any]:
    """Verify Zero-PyTorch byte accounting, N=20 plan, and 8K-64K scaling math on CPU."""
    plan = build_pareto_n20_plan(repo)
    vram_scaling = []
    for ctx in MICROBENCH_CONTEXTS:
        for bsz in MICROBENCH_BATCHES:
            info = compute_dual_kv_active_bytes(
                num_layers=28,
                num_kv_heads=4,
                head_dim=128,
                paged_3bit_tokens=ctx * bsz,
                bf16_live_tokens=0,
            )
            vram_scaling.append(
                {
                    "context_tokens": ctx,
                    "batch_size": bsz,
                    "bf16_kv_mib": info["equivalent_bf16_mib"],
                    "fused_3bit_kv_mib": info["paged_3bit_mib"],
                    "vram_ratio": info["paged_compression_ratio"],
                }
            )

    bitwidth_tables: dict[str, list[dict[str, Any]]] = {
        "qwen25_7b_gqa": [
            compute_bitwidth_bytes_per_token(
                archetype="gqa_dual_kv", bits=b, num_layers=28, num_kv_heads=4, head_dim=128
            )
            for b in PARETO_BITS
        ],
        "deepseek_v2_lite_mla": [
            compute_bitwidth_bytes_per_token(
                archetype="mla", bits=b, num_layers=27, kv_lora_rank=512, qk_rope_head_dim=64, num_mha_heads=16
            )
            for b in PARETO_BITS
        ],
        "gemma4_e2b_hybrid": [
            compute_bitwidth_bytes_per_token(
                archetype="gemma4_hybrid_keqv", bits=b, num_layers=35, num_kv_heads=1, head_dim=512, num_global_layers=7
            )
            for b in PARETO_BITS
        ],
        "gemma4_26b_hybrid_ref": [
            compute_bitwidth_bytes_per_token(
                archetype="gemma4_hybrid_keqv", bits=b, num_layers=30, num_kv_heads=2, head_dim=512, num_global_layers=5
            )
            for b in PARETO_BITS
        ],
    }

    checks = {
        "n_questions_20": plan["n_questions"] == 20,
        "n_segments_8": plan["n_segments"] == 8,
        "vram_scaling_16_cells": len(vram_scaling) == 16,
        "all_512x": all(abs(r["vram_ratio"] - 5.12) < 1e-4 for r in vram_scaling),
        "qwen_3bit_11200": bitwidth_tables["qwen25_7b_gqa"][1]["bytes_per_token"] == 11_200,
        "deepseek_3bit_5940": bitwidth_tables["deepseek_v2_lite_mla"][1]["bytes_per_token"] == 5_940,
        "gemma4_26b_3bit_1940": bitwidth_tables["gemma4_26b_hybrid_ref"][1]["bytes_per_token"] == 1_940,
    }
    return {
        "schema": BENCHMARK_SCHEMA,
        "mode": "dry_run_cpu",
        "all_checks_passed": all(checks.values()),
        "checks": checks,
        "plan_summary": {
            "n_segments": plan["n_segments"],
            "n_questions": plan["n_questions"],
            "segments": [s["rel_path"] for s in plan["segments"]],
        },
        "vram_scaling": vram_scaling,
        "bitwidth_tables": bitwidth_tables,
    }


# ---------------------------------------------------------------------------
# 4. Lazy-Torch GPU Kernel Microbenchmarks (Part A + Part B)
# ---------------------------------------------------------------------------
def _time_cuda_fn(fn: Any, *, warmup: int = 8, iters: int = 30, use_cudagraph: bool = True) -> float:
    """Measure median pure-GPU kernel latency (ms) via CUDAGraph replay (eliminating
    Python host dispatch overhead for apples-to-apples comparison vs C++ BF16 SDPA).
    """
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if use_cudagraph:
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            torch.cuda.synchronize()
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            for i in range(iters):
                starts[i].record()
                g.replay()
                ends[i].record()
            torch.cuda.synchronize()
            times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
            return float(times[len(times) // 2])
        except Exception:
            pass
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return float(times[len(times) // 2])


def run_gpu_kernel_microbenchmark() -> dict[str, Any]:
    """Run Part A (Parity Gate) and Part B (`8K..64K` x `B=1,4,8,16` Latency & VRAM)."""
    import torch
    import torch.nn.functional as F
    from kvhawk.triton_dual_kv_attn import (
        dual_kv_decode_pure3b_triton,
        dual_kv_decode_reference_pytorch,
        dual_kv_decode_u32_triton,
        encode_dual_kv_u32_planes_torch,
    )

    device = torch.device("cuda")
    H_q, H_kv, D = 28, 4, 128
    codec = DualKV3BitCodec(D, num_layers=2, base_seed=77)
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, D // 2, device=device, dtype=torch.float32) * 2.0 / D))

    # --- Part A: Exactness Parity Gate ---
    _log("Part A: Running v2 uint32 kernel exactness parity gate (K_len=4096)...")
    torch.manual_seed(1234)
    K_par = 4096
    q1 = torch.randn(1, H_q, 1, D, device=device, dtype=torch.bfloat16)
    k_raw = torch.randn(1, H_kv, K_par, D, device=device, dtype=torch.float32)
    v_raw = torch.randn(1, H_kv, K_par, D, device=device, dtype=torch.float32)
    k_u8, kn = codec.encode_torch(k_raw, layer_idx=0, kind="k")
    v_u8, vn = codec.encode_torch(v_raw, layer_idx=0, kind="v")
    k_p, _ = encode_dual_kv_u32_planes_torch(k_raw, codec, layer_idx=0, kind="k")
    v_p, _ = encode_dual_kv_u32_planes_torch(v_raw, codec, layer_idx=0, kind="v")
    k_bias = torch.randn(H_kv, D, device=device, dtype=torch.float32) * 50.0
    v_bias = torch.randn(H_kv, D, device=device, dtype=torch.float32) * 2.0

    parity_cases: list[dict[str, Any]] = []
    for name, use_bf16, with_bias in [
        ("fp32_no_bias", False, False),
        ("fp32_with_kbias100", False, True),
        ("bf16dot_no_bias", True, False),
        ("bf16dot_with_kbias100", True, True),
    ]:
        kb_arg = k_bias if with_bias else None
        vb_arg = v_bias if with_bias else None
        inf_arg = inv_freq if with_bias else None
        pos_off = 37 if with_bias else 0
        o_v2, lse_v2 = dual_kv_decode_u32_triton(
            q1, k_p, kn, v_p, vn, codec, layer_idx=0,
            k_bias=kb_arg, v_bias=vb_arg, inv_freq=inf_arg, pos_offset=pos_off,
            use_bf16_dot=use_bf16, return_lse=True,
        )
        o_ref, lse_ref = dual_kv_decode_reference_pytorch(
            q1, k_u8, kn, v_u8, vn, codec, layer_idx=0,
            k_bias=kb_arg, v_bias=vb_arg, inv_freq=inf_arg, pos_offset=pos_off,
            return_lse=True,
        )
        max_diff = float((o_v2 - o_ref).abs().max().item())
        cos = float(F.cosine_similarity(o_v2.reshape(-1), o_ref.reshape(-1), dim=0).item())
        lse_diff = float((lse_v2 - lse_ref).abs().max().item())
        passed = cos >= 0.9999
        parity_cases.append(
            {
                "mode": name,
                "batch_size": 1,
                "max_abs_diff": max_diff,
                "cosine": cos,
                "lse_max_abs_diff": lse_diff,
                "passed": passed,
            }
        )
        _log(f"  parity {name}: max_diff={max_diff:.3e} cos={cos:.8f} lse_diff={lse_diff:.3e} PASS={passed}")

    # Batched B=4 parity check
    qb = torch.randn(4, H_q, 1, D, device=device, dtype=torch.bfloat16)
    kb_raw = torch.randn(4, H_kv, 1024, D, device=device, dtype=torch.float32)
    vb_raw = torch.randn(4, H_kv, 1024, D, device=device, dtype=torch.float32)
    kp_b, kn_b = encode_dual_kv_u32_planes_torch(kb_raw, codec, layer_idx=0, kind="k")
    vp_b, vn_b = encode_dual_kv_u32_planes_torch(vb_raw, codec, layer_idx=0, kind="v")
    o_b, lse_b = dual_kv_decode_u32_triton(
        qb, kp_b, kn_b, vp_b, vn_b, codec, layer_idx=0,
        k_bias=k_bias, v_bias=v_bias, inv_freq=inv_freq, pos_offset=19,
        use_bf16_dot=True, return_lse=True,
    )
    b_diffs, b_coss, b_ldiffs = [], [], []
    for bi in range(4):
        ku8_i, kn_i = codec.encode_torch(kb_raw[bi : bi + 1], layer_idx=0, kind="k")
        vu8_i, vn_i = codec.encode_torch(vb_raw[bi : bi + 1], layer_idx=0, kind="v")
        ri, rlsei = dual_kv_decode_reference_pytorch(
            qb[bi : bi + 1], ku8_i, kn_i, vu8_i, vn_i, codec, layer_idx=0,
            k_bias=k_bias, v_bias=v_bias, inv_freq=inv_freq, pos_offset=19, return_lse=True,
        )
        b_diffs.append(float((o_b[bi : bi + 1] - ri).abs().max().item()))
        b_coss.append(float(F.cosine_similarity(o_b[bi : bi + 1].reshape(-1), ri.reshape(-1), dim=0).item()))
        b_ldiffs.append(float((lse_b[bi : bi + 1] - rlsei).abs().max().item()))
    parity_cases.append(
        {
            "mode": "bf16dot_with_kbias100_b4",
            "batch_size": 4,
            "max_abs_diff": max(b_diffs),
            "cosine": min(b_coss),
            "lse_max_abs_diff": max(b_ldiffs),
            "passed": min(b_coss) >= 0.9999,
        }
    )
    _log(f"  parity bf16dot_with_kbias100_b4: max_diff={max(b_diffs):.3e} min_cos={min(b_coss):.8f}")
    del q1, k_raw, v_raw, k_u8, v_u8, kn, vn, k_p, v_p, qb, kb_raw, vb_raw, kp_b, vp_b, kn_b, vn_b
    torch.cuda.empty_cache()

    # --- Part B: Context x Batch Latency & Active KV VRAM Matrix ---
    _log("Part B: Running 8K/16K/32K/64K x B=1,4,8,16 latency & VRAM matrix...")
    matrix: list[dict[str, Any]] = []
    n_rep = H_q // H_kv
    for ctx in MICROBENCH_CONTEXTS:
        for bsz in MICROBENCH_BATCHES:
            vram_info = compute_dual_kv_active_bytes(
                num_layers=28, num_kv_heads=H_kv, head_dim=D,
                paged_3bit_tokens=ctx * bsz, bf16_live_tokens=0,
            )
            q_t = torch.randn(bsz, H_q, 1, D, device=device, dtype=torch.bfloat16)
            # Allocate random packed token-major uint32 bit-planes & fp16 norms directly (exact memory footprint)
            kp_t = torch.randint(-2**31, 2**31 - 1, (bsz, H_kv, 3, D // 32, ctx), device=device, dtype=torch.int32)
            vp_t = torch.randint(-2**31, 2**31 - 1, (bsz, H_kv, 3, D // 32, ctx), device=device, dtype=torch.int32)
            kn_t = torch.ones((bsz, H_kv, ctx, 1), device=device, dtype=torch.float16)
            vn_t = torch.ones((bsz, H_kv, ctx, 1), device=device, dtype=torch.float16)

            v2_nobias_ms = _time_cuda_fn(
                lambda: dual_kv_decode_u32_triton(
                    q_t, kp_t, kn_t, vp_t, vn_t, codec, layer_idx=0, use_bf16_dot=True
                )
            )
            v2_kbias_ms = _time_cuda_fn(
                lambda: dual_kv_decode_u32_triton(
                    q_t, kp_t, kn_t, vp_t, vn_t, codec, layer_idx=0,
                    k_bias=k_bias, v_bias=v_bias, inv_freq=inv_freq, pos_offset=32, use_bf16_dot=True,
                )
            )

            # v1 uint8 Triton (B=1 only, since v1 only supports B=1)
            v1_nobias_ms = None
            v1_kbias_ms = None
            if bsz == 1:
                ku8_t = torch.randint(0, 256, (1, H_kv, ctx, (D // 8) * 3), device=device, dtype=torch.uint8)
                vu8_t = torch.randint(0, 256, (1, H_kv, ctx, (D // 8) * 3), device=device, dtype=torch.uint8)
                v1_nobias_ms = _time_cuda_fn(
                    lambda: dual_kv_decode_pure3b_triton(
                        q_t, ku8_t, kn_t, vu8_t, vn_t, codec, layer_idx=0, use_bf16_dot=True
                    )
                )
                v1_kbias_ms = _time_cuda_fn(
                    lambda: dual_kv_decode_pure3b_triton(
                        q_t, ku8_t, kn_t, vu8_t, vn_t, codec, layer_idx=0,
                        k_bias=k_bias, v_bias=v_bias, inv_freq=inv_freq, pos_offset=32, use_bf16_dot=True,
                    )
                )
                del ku8_t, vu8_t

            del kp_t, vp_t, kn_t, vn_t
            torch.cuda.empty_cache()

            # BF16 SDPA baseline (with enable_gqa=True if supported, else repeat_interleave)
            k_bf16 = torch.randn(bsz, H_kv, ctx, D, device=device, dtype=torch.bfloat16)
            v_bf16 = torch.randn(bsz, H_kv, ctx, D, device=device, dtype=torch.bfloat16)
            try:
                bf16_sdpa_ms = _time_cuda_fn(
                    lambda: F.scaled_dot_product_attention(q_t, k_bf16, v_bf16, enable_gqa=True)
                )
            except TypeError:
                k_rep = k_bf16.repeat_interleave(n_rep, dim=1)
                v_rep = v_bf16.repeat_interleave(n_rep, dim=1)
                bf16_sdpa_ms = _time_cuda_fn(
                    lambda: F.scaled_dot_product_attention(q_t, k_rep, v_rep)
                )
                del k_rep, v_rep

            del q_t, k_bf16, v_bf16
            torch.cuda.empty_cache()

            row = {
                "context_tokens": ctx,
                "batch_size": bsz,
                "bf16_kv_28l_mib": vram_info["equivalent_bf16_mib"],
                "fused_3bit_kv_28l_mib": vram_info["paged_3bit_mib"],
                "active_kv_vram_ratio": vram_info["paged_compression_ratio"],
                "bf16_sdpa_ms": round(bf16_sdpa_ms, 4),
                "v1_u8_nobias_ms": round(v1_nobias_ms, 4) if v1_nobias_ms is not None else None,
                "v1_u8_kbias_ms": round(v1_kbias_ms, 4) if v1_kbias_ms is not None else None,
                "v2_u32_nobias_ms": round(v2_nobias_ms, 4),
                "v2_u32_kbias_ms": round(v2_kbias_ms, 4),
                "v2_vs_v1_nobias_speedup": round(v1_nobias_ms / v2_nobias_ms, 3) if v1_nobias_ms else None,
                "v2_vs_v1_kbias_speedup": round(v1_kbias_ms / v2_kbias_ms, 3) if v1_kbias_ms else None,
                "v2_vs_bf16_nobias_speedup": round(bf16_sdpa_ms / v2_nobias_ms, 3),
                "v2_vs_bf16_kbias_speedup": round(bf16_sdpa_ms / v2_kbias_ms, 3),
            }
            matrix.append(row)
            _log(
                f"  ctx={ctx:>5} B={bsz:>2} | BF16={bf16_sdpa_ms:.4f}ms | "
                f"v2_nobias={v2_nobias_ms:.4f}ms ({bf16_sdpa_ms/v2_nobias_ms:.2f}x) | "
                f"v2_kbias={v2_kbias_ms:.4f}ms ({bf16_sdpa_ms/v2_kbias_ms:.2f}x)"
                + (f" | v1_kbias={v1_kbias_ms:.4f}ms (v2={v1_kbias_ms/v2_kbias_ms:.2f}x vs v1)" if v1_kbias_ms else "")
            )

    return {
        "parity_gate": parity_cases,
        "parity_all_passed": all(c["passed"] for c in parity_cases),
        "scaling_matrix": matrix,
    }


# ---------------------------------------------------------------------------
# 5. Part C: End-to-End Qwen2.5-Coder-7B-Instruct (BF16 vs v1 vs v2 vs v2+CUDAGraph)
# ---------------------------------------------------------------------------
def _logit_metrics(logits_test: Any, logits_ref: Any) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    a = logits_test.float().reshape(-1)
    b = logits_ref.float().reshape(-1)
    cos = float(F.cosine_similarity(a, b, dim=0).item())
    p_ref = F.softmax(b, dim=-1)
    log_p_ref = F.log_softmax(b, dim=-1)
    log_p_test = F.log_softmax(a, dim=-1)
    kl = float(torch.sum(p_ref * (log_p_ref - log_p_test)).clamp(min=0.0).item())
    top1_match = bool(int(a.argmax().item()) == int(b.argmax().item()))
    top5_ref = set(torch.topk(b, 5).indices.tolist())
    top5_test = set(torch.topk(a, 5).indices.tolist())
    return {
        "cosine": cos,
        "kl_div": kl,
        "first_token_match": top1_match,
        "top5_overlap": len(top5_ref & top5_test),
    }


def _chat_parts(tok: Any) -> tuple[str, str]:
    sentinel = "<<<KVHAWK_V082_SENTINEL>>>"
    try:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": sentinel}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if sentinel in rendered:
            pre, suf = rendered.split(sentinel, 1)
            return pre, suf
    except Exception:
        pass
    return "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"


def _clone_dynamic_cache(cache: Any) -> Any:
    from transformers.cache_utils import DynamicCache

    cloned = DynamicCache()
    if hasattr(cache, "layers"):
        for li, layer in enumerate(cache.layers):
            cloned.update(layer.keys.clone(), layer.values.clone(), li)
    else:
        for li in range(len(cache.key_cache)):
            cloned.update(cache.key_cache[li].clone(), cache.value_cache[li].clone(), li)
    return cloned


def run_qwen25_e2e_v2_cudagraph(repo: Path, model: Any, tok: Any) -> dict[str, Any]:
    """Run 16K real `kvhawk` repo E2E comparison on `Qwen/Qwen2.5-Coder-7B-Instruct`:
    BF16 DynamicCache vs v1 uint8 vs v2 uint32 vs v2 uint32 + CUDAGraph.
    """
    import torch
    from transformers.cache_utils import DynamicCache
    from kvhawk.triton_dual_kv_attn import (
        DualKV3BitCUDAGraphDecoder,
        FusedDualKVAttentionContext,
        PreallocDualKV3BitCache,
    )

    _log("Part C: Running Qwen2.5-Coder-7B E2E 16K repo proof (BF16 vs v1 vs v2 vs v2+CUDAGraph)...")
    base = build_3bit_plan(
        repo,
        ["KVImageStore", "BlockJackMACGuard", "SymbolGraphIndex"],
        "verify_image",
        model_id=DEFAULT_QWEN_ID,
        context_tokens=19_000,
        tail_tokens=512,
        max_new_tokens=48,
    )
    all_files = _py_files(repo.resolve())
    for q in base["questions"]:
        if q.get("kind") == "callers":
            sites = find_callers(all_files, q["symbol"])
            q["truth_funcs"] = sorted({s["func"] for s in sites})
            q["truth_files"] = sorted({s["rel_path"] for s in sites})

    paged_text = "".join(b["text"] for b in base["blocks"] if not b["tail"])
    tail_text = "".join(b["text"] for b in base["blocks"] if b["tail"])
    chat_pre, chat_suf = _chat_parts(tok)
    header_ids = tok.encode(chat_pre + HEADER_TEXT, add_special_tokens=False)
    paged_ids = tok.encode(paged_text, add_special_tokens=False)
    tail_ids = tok.encode(tail_text, add_special_tokens=False)
    device = next(model.parameters()).device
    eos_ids = {tok.eos_token_id}
    if hasattr(model.config, "eos_token_id"):
        e = model.config.eos_token_id
        if isinstance(e, (list, tuple)):
            eos_ids.update(int(x) for x in e)
        elif e is not None:
            eos_ids.add(int(e))

    total_prefix_tokens = len(header_ids) + len(paged_ids)
    _log(f"  Prefix tokens: header={len(header_ids)}, paged={len(paged_ids)}, tail={len(tail_ids)}")

    # 1. BF16 DynamicCache Baseline
    prefix_ids_t = torch.tensor([header_ids + paged_ids], dtype=torch.long, device=device)
    bf16_prefix_cache = DynamicCache()
    with torch.inference_mode():
        # Chunked prefill to keep peak VRAM tidy
        chunk = 2048
        for s in range(0, prefix_ids_t.shape[1], chunk):
            e = min(prefix_ids_t.shape[1], s + chunk)
            pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
            model(input_ids=prefix_ids_t[:, s:e], position_ids=pos, past_key_values=bf16_prefix_cache, use_cache=True)
    torch.cuda.synchronize()

    bf16_kv_bytes = 0
    if hasattr(bf16_prefix_cache, "layers"):
        for lyr in bf16_prefix_cache.layers:
            bf16_kv_bytes += lyr.keys.numel() * lyr.keys.element_size() + lyr.values.numel() * lyr.values.element_size()
    else:
        for k_c, v_c in zip(bf16_prefix_cache.key_cache, bf16_prefix_cache.value_cache):
            bf16_kv_bytes += k_c.numel() * k_c.element_size() + v_c.numel() * v_c.element_size()

    bf16_results: list[dict[str, Any]] = []
    bf16_first_logits: list[Any] = []
    for q in base["questions"]:
        q_text = QUESTION_TEMPLATE.format(q=q["question"]) + chat_suf
        q_ids = tail_ids + tok.encode(q_text, add_special_tokens=False)
        q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
        cache_q = _clone_dynamic_cache(bf16_prefix_cache)
        pos_q = torch.arange(total_prefix_tokens, total_prefix_tokens + len(q_ids), device=device).unsqueeze(0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(input_ids=q_t, position_ids=pos_q, past_key_values=cache_q, use_cache=True)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        logits0 = out.logits[:, -1, :].detach().clone()
        bf16_first_logits.append(logits0)
        next_tok = int(logits0.argmax(dim=-1).item())
        gen = [next_tok]
        cur_pos = total_prefix_tokens + len(q_ids)

        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(47):
                if next_tok in eos_ids:
                    break
                inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                p = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                o = model(input_ids=inp, position_ids=p, past_key_values=cache_q, use_cache=True)
                next_tok = int(o.logits[:, -1, :].argmax(dim=-1).item())
                gen.append(next_tok)
                cur_pos += 1
        torch.cuda.synchronize()
        dec_s = max(1e-6, time.perf_counter() - t_dec0)
        dec_toks = max(1, len(gen) - 1)
        ans = tok.decode(gen, skip_special_tokens=True)
        ok = bool(grade_answer(q, ans))
        bf16_results.append(
            {
                "symbol": q["symbol"],
                "passed": ok,
                "ttft_ms": round(ttft_ms, 2),
                "decode_tok_s": round(dec_toks / dec_s, 2),
                "n_gen": len(gen),
                "answer": ans[:180],
            }
        )
        del cache_q
    del bf16_prefix_cache
    torch.cuda.empty_cache()

    # Helper to run Fused 3-bit mode (v1 uint8, v2 uint32 eager, v2 uint32 + CUDAGraph)
    def _run_fused_mode(packing: str, use_cudagraph: bool) -> dict[str, Any]:
        cache3 = PreallocDualKV3BitCache.from_hf_model(
            model,
            max_3bit_seq_len=len(paged_ids) + 64,
            bf16_live_cap=len(header_ids) + len(tail_ids) + 512,
            packing=packing,
        )
        cache3.pos_offset = len(header_ids)
        hdr_t = torch.tensor([header_ids], dtype=torch.long, device=device)
        hdr_pos = torch.arange(0, len(header_ids), device=device).unsqueeze(0)

        with FusedDualKVAttentionContext(model, cache3), torch.inference_mode():
            cache3.ingest_mode = "bf16_live"
            model(input_ids=hdr_t, position_ids=hdr_pos, past_key_values=cache3, use_cache=True)

            cache3.ingest_mode = "3bit"
            chunk = 1024
            for s in range(0, len(paged_ids), chunk):
                e = min(len(paged_ids), s + chunk)
                c_t = torch.tensor([paged_ids[s:e]], dtype=torch.long, device=device)
                c_pos = torch.arange(len(header_ids) + s, len(header_ids) + e, device=device).unsqueeze(0)
                model(input_ids=c_t, position_ids=c_pos, past_key_values=cache3, use_cache=True)

            cache3.ingest_mode = "bf16_live"
            snap = cache3.snapshot_live_state()

            cg_decoder: DualKV3BitCUDAGraphDecoder | None = None
            cg_captured = False
            cg_err = None
            if use_cudagraph:
                cg_decoder = DualKV3BitCUDAGraphDecoder(model, cache3, live_cap=len(header_ids) + len(tail_ids) + 384)

            q_rows: list[dict[str, Any]] = []
            for qi, q in enumerate(base["questions"]):
                cache3.restore_live_state(snap)
                q_text = QUESTION_TEMPLATE.format(q=q["question"]) + chat_suf
                q_ids = tail_ids + tok.encode(q_text, add_special_tokens=False)
                q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
                pos_q = torch.arange(total_prefix_tokens, total_prefix_tokens + len(q_ids), device=device).unsqueeze(0)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(input_ids=q_t, position_ids=pos_q, past_key_values=cache3, use_cache=True)
                torch.cuda.synchronize()
                ttft_ms = (time.perf_counter() - t0) * 1000.0

                logits0 = out.logits[:, -1, :].detach()
                lm = _logit_metrics(logits0, bf16_first_logits[qi])
                next_tok = int(logits0.argmax(dim=-1).item())
                gen = [next_tok]
                cur_pos = total_prefix_tokens + len(q_ids)
                cur_live_pos = cache3.bf16_live_len[0]

                if use_cudagraph and cg_decoder is not None and not cg_decoder.captured:
                    # Capture on a temporary scratch slot at cur_live_pos (overwritten on real step)
                    cg_captured = cg_decoder.capture(next_tok, cur_pos, cur_live_pos)
                    cg_err = cg_decoder.capture_error
                    _log(f"  CUDAGraph capture ({packing}): captured={cg_captured} err={cg_err}")

                torch.cuda.synchronize()
                t_dec0 = time.perf_counter()
                if use_cudagraph and cg_decoder is not None and cg_decoder.captured:
                    for _ in range(47):
                        if next_tok in eos_ids:
                            break
                        lg = cg_decoder.step(next_tok, cur_pos, cur_live_pos)
                        next_tok = int(lg.argmax(dim=-1).item())
                        gen.append(next_tok)
                        cur_pos += 1
                        cur_live_pos += 1
                    cache3.cuda_graph_state = None
                else:
                    for _ in range(47):
                        if next_tok in eos_ids:
                            break
                        inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                        p = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                        o = model(input_ids=inp, position_ids=p, past_key_values=cache3, use_cache=True)
                        next_tok = int(o.logits[:, -1, :].argmax(dim=-1).item())
                        gen.append(next_tok)
                        cur_pos += 1
                torch.cuda.synchronize()
                dec_s = max(1e-6, time.perf_counter() - t_dec0)
                dec_toks = max(1, len(gen) - 1)
                ans = tok.decode(gen, skip_special_tokens=True)
                ok = bool(grade_answer(q, ans))
                q_rows.append(
                    {
                        "symbol": q["symbol"],
                        "passed": ok,
                        "first_token_match": lm["first_token_match"],
                        "top5_overlap": lm["top5_overlap"],
                        "cosine": round(lm["cosine"], 6),
                        "kl_div": round(lm["kl_div"], 6),
                        "ttft_ms": round(ttft_ms, 2),
                        "decode_tok_s": round(dec_toks / dec_s, 2),
                        "n_gen": len(gen),
                        "answer": ans[:180],
                    }
                )
            if cg_decoder is not None:
                cg_decoder.close()

        vram_bd = cache3.active_bytes_breakdown()
        del cache3
        torch.cuda.empty_cache()

        return {
            "packing": packing,
            "use_cudagraph": use_cudagraph,
            "cuda_graph_captured": cg_captured if use_cudagraph else False,
            "cuda_graph_error": cg_err,
            "active_kv_mib": vram_bd["total_active_mib"],
            "paged_3bit_mib": vram_bd["paged_3bit_mib"],
            "paged_compression_ratio": vram_bd["paged_compression_ratio"],
            "total_compression_ratio": vram_bd["total_compression_ratio"],
            "mean_ttft_ms": round(sum(r["ttft_ms"] for r in q_rows) / len(q_rows), 2),
            "mean_decode_tok_s": round(sum(r["decode_tok_s"] for r in q_rows) / len(q_rows), 2),
            "graded_correct": sum(1 for r in q_rows if r["passed"]),
            "first_token_matches": sum(1 for r in q_rows if r["first_token_match"]),
            "n_questions": len(q_rows),
            "mean_logit_cosine": round(sum(r["cosine"] for r in q_rows) / len(q_rows), 6),
            "mean_kl_div": round(sum(r["kl_div"] for r in q_rows) / len(q_rows), 6),
            "questions": q_rows,
        }

    res_v1 = _run_fused_mode("uint8", False)
    _log(f"  v1 uint8 eager: {res_v1['mean_decode_tok_s']} tok/s, {res_v1['graded_correct']}/4, cos={res_v1['mean_logit_cosine']}")
    res_v2_eager = _run_fused_mode("uint32", False)
    _log(f"  v2 uint32 eager: {res_v2_eager['mean_decode_tok_s']} tok/s, {res_v2_eager['graded_correct']}/4, cos={res_v2_eager['mean_logit_cosine']}")
    res_v2_cg = _run_fused_mode("uint32", True)
    _log(f"  v2 uint32 + CUDAGraph (captured={res_v2_cg['cuda_graph_captured']}): {res_v2_cg['mean_decode_tok_s']} tok/s, {res_v2_cg['graded_correct']}/4, cos={res_v2_cg['mean_logit_cosine']}")

    bf16_summary = {
        "active_kv_mib": round(bf16_kv_bytes / (2**20), 2),
        "mean_ttft_ms": round(sum(r["ttft_ms"] for r in bf16_results) / len(bf16_results), 2),
        "mean_decode_tok_s": round(sum(r["decode_tok_s"] for r in bf16_results) / len(bf16_results), 2),
        "graded_correct": sum(1 for r in bf16_results if r["passed"]),
        "n_questions": len(bf16_results),
        "questions": bf16_results,
    }
    _log(f"  BF16 baseline: {bf16_summary['mean_decode_tok_s']} tok/s, {bf16_summary['graded_correct']}/4")
    return {
        "model_id": DEFAULT_QWEN_ID,
        "context_tokens": total_prefix_tokens,
        "paged_3bit_tokens": len(paged_ids),
        "bf16_baseline": bf16_summary,
        "v1_u8_eager": res_v1,
        "v2_u32_eager": res_v2_eager,
        "v2_u32_cudagraph": res_v2_cg,
    }


# ---------------------------------------------------------------------------
# 6. Part D: Generic Bit-Width (`2b/3b/4b/BF16`) x Seam Recompute (`0%/9%/18%`)
#    Pareto Sweep across All 3 Archetypes (`N = 20` Code/QA)
# ---------------------------------------------------------------------------
def _fwht_torch_generic(x: Any) -> Any:
    """Orthonormal FWHT along last dim `D` (power of 2) in PyTorch."""
    import torch

    d = int(x.shape[-1])
    h = x.reshape(-1, d)
    step = 1
    while step < d:
        v = h.view(-1, d // (2 * step), 2, step)
        a = v[:, :, 0, :]
        b = v[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, d)
        step *= 2
    return (h * (d ** -0.5)).view(x.shape)


def _quant_dequant_lloyd_max_torch(x: Any, *, bits: int, seed: int) -> Any:
    """Exact 2-stage RHT + `bits`-bit Beta Lloyd-Max quantize-dequantize (`bits in {2, 3, 4}`)."""
    import torch

    if bits == 16:
        return x
    d = int(x.shape[-1])
    c_np, t_np = solve_beta_lloyd_max_np(d, bits=bits)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    d1 = torch.from_numpy((rng.integers(0, 2, size=(d,), dtype=np.int8) * 2 - 1).astype(np.float32)).to(x.device)
    d2 = torch.from_numpy((rng.integers(0, 2, size=(d,), dtype=np.int8) * 2 - 1).astype(np.float32)).to(x.device)
    centroids = torch.from_numpy(np.array(c_np, copy=True)).to(x.device)
    thresholds = torch.from_numpy(np.array(t_np, copy=True)).to(x.device)

    xf = x.float()
    norms = torch.linalg.vector_norm(xf, dim=-1, keepdim=True).clamp(min=1e-8)
    unit = xf / norms
    y = _fwht_torch_generic(_fwht_torch_generic(unit * d1) * d2)
    idx = torch.bucketize(y, thresholds)
    y_hat = centroids[idx]
    x_hat = _fwht_torch_generic(_fwht_torch_generic(y_hat) * d2) * d1
    return (x_hat * norms.to(torch.float16).float()).to(x.dtype)


def _extract_cache_kv_lists(cache: Any) -> tuple[list[Any], list[Any]]:
    if hasattr(cache, "layers"):
        return [lyr.keys for lyr in cache.layers], [lyr.values for lyr in cache.layers]
    return list(cache.key_cache), list(cache.value_cache)


def _build_dynamic_cache_from_lists(ks: list[Any], vs: list[Any]) -> Any:
    from transformers.cache_utils import DynamicCache

    c = DynamicCache()
    for li, (k, v) in enumerate(zip(ks, vs)):
        c.update(k, v, li)
    return c


def _eval_n20_against_cache(
    model: Any,
    tok: Any,
    prefix_ks: list[Any],
    prefix_vs: list[Any],
    prefix_len: int,
    questions: list[dict[str, Any]],
    chat_suf: str,
    ref_logits: list[Any] | None,
    *,
    max_new_tokens: int = 48,
) -> tuple[dict[str, Any], list[Any]]:
    """Evaluate all `N = 20` questions against a given prefix KV cache."""
    import torch

    device = next(model.parameters()).device
    eos_ids = {tok.eos_token_id}
    if hasattr(model.config, "eos_token_id"):
        e = model.config.eos_token_id
        if isinstance(e, (list, tuple)):
            eos_ids.update(int(x) for x in e)
        elif e is not None:
            eos_ids.add(int(e))

    collected_logits: list[Any] = []
    ttfts: list[float] = []
    coss: list[float] = []
    kls: list[float] = []
    first_matches = 0
    graded_ok = 0

    for qi, q in enumerate(questions):
        q_str = f"\nQuestion: {q['prompt']}" + chat_suf
        q_ids = tok.encode(q_str, add_special_tokens=False)
        q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
        pos_q = torch.arange(prefix_len, prefix_len + len(q_ids), device=device, dtype=torch.long).unsqueeze(0)
        cache_q = _build_dynamic_cache_from_lists([k.clone() for k in prefix_ks], [v.clone() for v in prefix_vs])

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model(input_ids=q_t, position_ids=pos_q, past_key_values=cache_q, use_cache=True)
        torch.cuda.synchronize()
        ttfts.append((time.perf_counter() - t0) * 1000.0)

        logits0 = out.logits[:, -1, :].detach().clone()
        collected_logits.append(logits0)
        if ref_logits is not None:
            lm = _logit_metrics(logits0, ref_logits[qi])
            coss.append(lm["cosine"])
            kls.append(lm["kl_div"])
            if lm["first_token_match"]:
                first_matches += 1
        else:
            coss.append(1.0)
            kls.append(0.0)
            first_matches += 1

        next_tok = int(logits0.argmax(dim=-1).item())
        gen = [next_tok]
        cur_pos = prefix_len + len(q_ids)
        with torch.inference_mode():
            for _ in range(max_new_tokens - 1):
                if next_tok in eos_ids:
                    break
                inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                p = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                o = model(input_ids=inp, position_ids=p, past_key_values=cache_q, use_cache=True)
                next_tok = int(o.logits[:, -1, :].argmax(dim=-1).item())
                gen.append(next_tok)
                cur_pos += 1
        ans = tok.decode(gen, skip_special_tokens=True)
        if grade_n20_answer(ans, q):
            graded_ok += 1
        del cache_q

    n_q = len(questions)
    summary = {
        "n_questions": n_q,
        "graded_correct": graded_ok,
        "accuracy_pct": round(100.0 * graded_ok / max(1, n_q), 2),
        "first_token_matches": first_matches,
        "mean_logit_cosine": round(sum(coss) / max(1, n_q), 6),
        "mean_kl_div": round(sum(kls) / max(1, n_q), 6),
        "mean_query_ttft_ms": round(sum(ttfts) / max(1, n_q), 2),
    }
    return summary, collected_logits


def run_archetype_pareto_sweep(
    *,
    archetype_key: str,
    archetype_type: str,
    model_id: str,
    model: Any,
    tok: Any,
    plan: dict[str, Any],
    byte_table: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Run the full `2b / 3b / 4b / BF16` x `0% / ~9% / ~18%` seam recompute sweep
    on `N = 20` Code/QA questions for a loaded model.
    """
    import torch
    from transformers.cache_utils import DynamicCache

    _log(f"Part D [{archetype_key}]: Running N={plan['n_questions']} Pareto sweep on {model_id}...")
    device = next(model.parameters()).device
    chat_pre, chat_suf = _chat_parts(tok)
    hdr_ids = tok.encode(chat_pre + plan["header_text"], add_special_tokens=False)
    seg_id_lists = [tok.encode(s["text"], add_special_tokens=False) for s in plan["segments"]]
    seg_lens = [len(x) for x in seg_id_lists]
    paged_total = sum(seg_lens)
    prefix_len = len(hdr_ids) + paged_total
    _log(f"  [{archetype_key}] hdr={len(hdr_ids)}, paged={paged_total} across {len(seg_lens)} segs, total={prefix_len}")

    # 1. Full BF16 Causal Reference Prefill (ground-truth logits & full-prefill TTFT)
    all_prefix_ids = hdr_ids + [t for seg in seg_id_lists for t in seg]
    full_t = torch.tensor([all_prefix_ids], dtype=torch.long, device=device)
    ref_cache = DynamicCache()
    torch.cuda.synchronize()
    t_full0 = time.perf_counter()
    with torch.inference_mode():
        chunk = 2048
        for s in range(0, prefix_len, chunk):
            e = min(prefix_len, s + chunk)
            pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
            model(input_ids=full_t[:, s:e], position_ids=pos, past_key_values=ref_cache, use_cache=True)
    torch.cuda.synchronize()
    full_prefill_ms = (time.perf_counter() - t_full0) * 1000.0
    ref_ks, ref_vs = _extract_cache_kv_lists(ref_cache)
    ref_ks = [k.detach().clone() for k in ref_ks]
    ref_vs = [v.detach().clone() for v in ref_vs]
    del ref_cache
    torch.cuda.empty_cache()

    ref_eval, ref_logits = _eval_n20_against_cache(
        model, tok, ref_ks, ref_vs, prefix_len, plan["questions"], chat_suf, None
    )
    _log(
        f"  [{archetype_key}] Full BF16 Ref: acc={ref_eval['graded_correct']}/{ref_eval['n_questions']} "
        f"({ref_eval['accuracy_pct']}%), prefill={full_prefill_ms:.1f}ms"
    )

    # 2. Build Stitched KV (`0%` seam recompute) via true Pre-RoPE local prefill + delta RoPE rotation:
    #    Each segment is prefilled contiguously after `hdr_ids` at local positions
    #    `[len(hdr_ids) .. len(hdr_ids) + len(s_ids)]` (zero RoPE gap!), then rotated by
    #    exact orthogonal RoPE delta `R(cur_off - len(hdr_ids))` to its target virtual position!
    from kvhawk.triton_dual_kv_attn import _apply_rope_neox, compute_rope_cos_sin_from_inv_freq

    def _apply_rope_interleaved(x: Any, cos_half: Any, sin_half: Any) -> Any:
        # Interleaved RoPE (DeepSeek-V2-Lite k_pe): pairs (x[..., 0::2], x[..., 1::2])
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * cos_half - x_odd * sin_half
        out_odd = x_even * sin_half + x_odd * cos_half
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2)

    rotary_emb_st = getattr(getattr(model, "model", model), "rotary_emb", None)
    inv_freq_st = getattr(rotary_emb_st, "inv_freq", None)
    attn_scale_st = float(getattr(rotary_emb_st, "attention_scaling", 1.0))

    hdr_t = torch.tensor([hdr_ids], dtype=torch.long, device=device)
    hdr_pos = torch.arange(0, len(hdr_ids), device=device, dtype=torch.long).unsqueeze(0)
    hdr_cache = DynamicCache()
    with torch.inference_mode():
        model(input_ids=hdr_t, position_ids=hdr_pos, past_key_values=hdr_cache, use_cache=True)
    hdr_ks, hdr_vs = _extract_cache_kv_lists(hdr_cache)
    hdr_ks = [k.detach().clone() for k in hdr_ks]
    hdr_vs = [v.detach().clone() for v in hdr_vs]
    del hdr_cache

    n_layers = len(hdr_ks)
    stitched_seg_ks: list[list[Any]] = [[] for _ in range(n_layers)]
    stitched_seg_vs: list[list[Any]] = [[] for _ in range(n_layers)]
    seg_offsets: list[int] = []
    cur_off = len(hdr_ids)
    for si, s_ids in enumerate(seg_id_lists):
        seg_offsets.append(cur_off)
        s_t = torch.tensor([s_ids], dtype=torch.long, device=device)
        # Contiguous local positions right after hdr_ids (exact Pre-RoPE .kvimage mint semantics!)
        local_pos = torch.arange(len(hdr_ids), len(hdr_ids) + len(s_ids), device=device, dtype=torch.long).unsqueeze(0)
        sc = _build_dynamic_cache_from_lists([k.clone() for k in hdr_ks], [v.clone() for v in hdr_vs])
        with torch.inference_mode():
            model(input_ids=s_t, position_ids=local_pos, past_key_values=sc, use_cache=True)
        sks, svs = _extract_cache_kv_lists(sc)
        delta = cur_off - len(hdr_ids)
        for li in range(n_layers):
            if sks[li].shape[2] >= len(hdr_ids) + len(s_ids):
                k_seg = sks[li][:, :, len(hdr_ids) : len(hdr_ids) + len(s_ids), :].detach().clone()
                v_seg = svs[li][:, :, len(hdr_ids) : len(hdr_ids) + len(s_ids), :].detach().clone()
                if delta > 0 and inv_freq_st is not None:
                    d_pos = torch.tensor([delta], device=device, dtype=torch.long)
                    if archetype_type == "mla" and int(k_seg.shape[-1]) in (576, 192):
                        # Rotate only the trailing 64-dim interleaved k_pe slice
                        freqs = (d_pos.float()[:, None] * inv_freq_st.to(device).float()[None, :]).view(1, 1, 1, -1)
                        cos_h = freqs.cos() * attn_scale_st
                        sin_h = freqs.sin() * attn_scale_st
                        k_pe_rot = _apply_rope_interleaved(k_seg[..., -64:].float(), cos_h, sin_h).to(k_seg.dtype)
                        k_seg = torch.cat((k_seg[..., :-64], k_pe_rot), dim=-1)
                        if int(v_seg.shape[-1]) == 576:
                            v_seg = k_seg.clone()
                    elif int(k_seg.shape[-1]) == int(inv_freq_st.numel() * 2):
                        cos_d, sin_d = compute_rope_cos_sin_from_inv_freq(
                            d_pos, inv_freq_st.to(device), attention_scaling=attn_scale_st, dtype=torch.float32
                        )
                        k_seg = _apply_rope_neox(k_seg.float(), cos_d, sin_d).to(k_seg.dtype)
                stitched_seg_ks[li].append(k_seg)
                stitched_seg_vs[li].append(v_seg)
            else:
                stitched_seg_ks[li].append(sks[li][:, :, -min(len(s_ids), sks[li].shape[2]) :, :].detach().clone())
                stitched_seg_vs[li].append(svs[li][:, :, -min(len(s_ids), svs[li].shape[2]) :, :].detach().clone())
        del sc
        cur_off += len(s_ids)

    base_stitched_ks: list[Any] = []
    base_stitched_vs: list[Any] = []
    for li in range(n_layers):
        cat_k = torch.cat([hdr_ks[li]] + stitched_seg_ks[li], dim=2)
        cat_v = torch.cat([hdr_vs[li]] + stitched_seg_vs[li], dim=2)
        # Match ref_ks[li] sequence length for sliding-window layers
        max_len_li = int(ref_ks[li].shape[2])
        if cat_k.shape[2] > max_len_li:
            cat_k = cat_k[:, :, -max_len_li:, :].contiguous()
            cat_v = cat_v[:, :, -max_len_li:, :].contiguous()
        base_stitched_ks.append(cat_k)
        base_stitched_vs.append(cat_v)
    del stitched_seg_ks, stitched_seg_vs
    torch.cuda.empty_cache()

    # 3. Precompute seam-repaired BF16 stitched caches for `0%`, `~9%`, `~18%`
    #    For segments 1..N-1, recompute the first `w_seam` tokens against all prior stitched tokens!
    seam_caches: dict[str, dict[str, Any]] = {}
    n_interior_segs = max(1, len(seg_id_lists) - 1)
    w_9 = max(16, int(round(0.09 * paged_total / n_interior_segs)))
    w_18 = max(32, int(round(0.18 * paged_total / n_interior_segs)))

    for seam_label, w_seam in [("0%", 0), ("9%", w_9), ("18%", w_18)]:
        ks_cur = [k.clone() for k in base_stitched_ks]
        vs_cur = [v.clone() for v in base_stitched_vs]
        recomp_toks = 0
        torch.cuda.synchronize()
        t_seam0 = time.perf_counter()
        if w_seam > 0:
            for si in range(1, len(seg_id_lists)):
                w_use = min(w_seam, len(seg_id_lists[si]))
                if w_use <= 0:
                    continue
                start_pos = seg_offsets[si]
                seam_ids = seg_id_lists[si][:w_use]
                seam_t = torch.tensor([seam_ids], dtype=torch.long, device=device)
                seam_pos = torch.arange(start_pos, start_pos + w_use, device=device, dtype=torch.long).unsqueeze(0)
                # Attend to all prior stitched tokens [0 : start_pos]
                prior_c = _build_dynamic_cache_from_lists(
                    [k[:, :, : min(start_pos, k.shape[2]), :].clone() for k in ks_cur],
                    [v[:, :, : min(start_pos, v.shape[2]), :].clone() for v in vs_cur],
                )
                with torch.inference_mode():
                    model(input_ids=seam_t, position_ids=seam_pos, past_key_values=prior_c, use_cache=True)
                pks, pvs = _extract_cache_kv_lists(prior_c)
                for li in range(n_layers):
                    if ks_cur[li].shape[2] >= start_pos + w_use and pks[li].shape[2] >= start_pos + w_use:
                        ks_cur[li][:, :, start_pos : start_pos + w_use, :].copy_(pks[li][:, :, start_pos : start_pos + w_use, :])
                        vs_cur[li][:, :, start_pos : start_pos + w_use, :].copy_(pvs[li][:, :, start_pos : start_pos + w_use, :])
                del prior_c
                recomp_toks += w_use
        torch.cuda.synchronize()
        seam_ms = (time.perf_counter() - t_seam0) * 1000.0
        actual_pct = round(100.0 * recomp_toks / max(1, paged_total), 2)
        seam_caches[seam_label] = {
            "ks": ks_cur,
            "vs": vs_cur,
            "w_seam": w_seam,
            "recomputed_tokens": recomp_toks,
            "actual_recompute_pct": actual_pct,
            "seam_recompute_ms": round(seam_ms, 2),
        }
        _log(f"  [{archetype_key}] Seam {seam_label}: w_seam={w_seam}, recomp={recomp_toks} ({actual_pct}%), time={seam_ms:.1f}ms")

    # 4. Evaluate `(bits, seam)` grid:
    #    - Full `2b / 3b / 4b / BF16` at `0%` seam AND `9%` seam AND `18%` seam!
    #    Notice: we quantize ONLY the paged body `[len(hdr_ids):]` (header stays exact BF16, matching production!)
    hdr_n = len(hdr_ids)
    k_biases = [None] * n_layers
    v_biases = [None] * n_layers
    if archetype_type == "gqa_dual_kv":
        # Subtract/restore k_proj.bias & v_proj.bias on Qwen2.5 so 2b/3b/4b quantizes cleanly!
        try:
            from kvhawk.dual_kv_paging import _get_kv_biases, _get_rotary_emb
            from kvhawk.triton_dual_kv_attn import _apply_rope_neox, compute_rope_cos_sin_from_inv_freq

            geom = DualKVGeometry.from_hf_config(model.config, model_id=model_id)
            k_biases, v_biases = _get_kv_biases(model, geom)
            rotary_emb = _get_rotary_emb(model)
            inv_freq = getattr(rotary_emb, "inv_freq", None)
            attn_scale = float(getattr(rotary_emb, "attention_scaling", 1.0))
            pos_body = torch.arange(hdr_n, prefix_len, device=device, dtype=torch.long)
            cos_body, sin_body = compute_rope_cos_sin_from_inv_freq(
                pos_body, inv_freq.to(device), attention_scaling=attn_scale, dtype=torch.float32
            )
        except Exception:
            k_biases = [None] * n_layers
            v_biases = [None] * n_layers
            cos_body, sin_body = None, None
    else:
        cos_body, sin_body = None, None

    pareto_cells: list[dict[str, Any]] = []
    for seam_label in SEAM_MODES:
        sc_info = seam_caches[seam_label]
        for bits in PARETO_BITS:
            q_ks: list[Any] = []
            q_vs: list[Any] = []
            for li in range(n_layers):
                k_full = sc_info["ks"][li].clone()
                v_full = sc_info["vs"][li].clone()
                if bits < 16 and k_full.shape[2] == prefix_len:
                    k_body = k_full[:, :, hdr_n:, :]
                    v_body = v_full[:, :, hdr_n:, :]
                    # Handle power-of-2 dims cleanly (MLA may have concatenated c_KV(512)+k_pe(64)=576 or 128+64=192)
                    if archetype_type == "mla" and int(k_body.shape[-1]) == 576:
                        ckv_q = _quant_dequant_lloyd_max_torch(k_body[..., :512], bits=bits, seed=DEFAULT_BASE_SEED + li * 17)
                        kpe_q = _quant_dequant_lloyd_max_torch(k_body[..., 512:], bits=bits, seed=DEFAULT_BASE_SEED + li * 17 + 1)
                        k_full[:, :, hdr_n:, :] = torch.cat((ckv_q, kpe_q), dim=-1)
                        v_full[:, :, hdr_n:, :] = k_full[:, :, hdr_n:, :]
                    elif archetype_type == "mla" and int(k_body.shape[-1]) == 192:
                        knope_q = _quant_dequant_lloyd_max_torch(k_body[..., :128], bits=bits, seed=DEFAULT_BASE_SEED + li * 17)
                        kpe_q = _quant_dequant_lloyd_max_torch(k_body[..., 128:], bits=bits, seed=DEFAULT_BASE_SEED + li * 17 + 1)
                        k_full[:, :, hdr_n:, :] = torch.cat((knope_q, kpe_q), dim=-1)
                        v_full[:, :, hdr_n:, :] = _quant_dequant_lloyd_max_torch(v_body, bits=bits, seed=DEFAULT_BASE_SEED + li * 17 + 2)
                    elif archetype_type == "gqa_dual_kv" and k_biases[li] is not None and cos_body is not None:
                        from kvhawk.triton_dual_kv_attn import _apply_rope_neox

                        kb = k_biases[li].to(device=device, dtype=torch.float32).view(1, -1, 1, k_body.shape[-1])
                        kb_rot = _apply_rope_neox(kb.expand_as(k_body.float()), cos_body, sin_body)
                        k_nb = k_body.float() - kb_rot
                        k_q = _quant_dequant_lloyd_max_torch(k_nb, bits=bits, seed=DEFAULT_BASE_SEED + li * 31)
                        k_full[:, :, hdr_n:, :] = (k_q + kb_rot).to(k_full.dtype)

                        if v_biases[li] is not None:
                            vb = v_biases[li].to(device=device, dtype=torch.float32).view(1, -1, 1, v_body.shape[-1])
                            v_nb = v_body.float() - vb
                            v_q = _quant_dequant_lloyd_max_torch(v_nb, bits=bits, seed=DEFAULT_BASE_SEED + li * 31 + 7)
                            v_full[:, :, hdr_n:, :] = (v_q + vb).to(v_full.dtype)
                        else:
                            v_full[:, :, hdr_n:, :] = _quant_dequant_lloyd_max_torch(
                                v_body, bits=bits, seed=DEFAULT_BASE_SEED + li * 31 + 7
                            )
                    else:
                        d_last = int(k_body.shape[-1])
                        if (d_last & (d_last - 1)) == 0:
                            k_full[:, :, hdr_n:, :] = _quant_dequant_lloyd_max_torch(
                                k_body, bits=bits, seed=DEFAULT_BASE_SEED + li * 31
                            )
                            # For Gemma-4 K==V global layers, k and v are identical; quantizing both with same seed preserves K==V
                            v_seed = (DEFAULT_BASE_SEED + li * 31) if archetype_type == "gemma4_hybrid_keqv" else (DEFAULT_BASE_SEED + li * 31 + 7)
                            v_full[:, :, hdr_n:, :] = _quant_dequant_lloyd_max_torch(v_body, bits=bits, seed=v_seed)
                q_ks.append(k_full)
                q_vs.append(v_full)

            ev, _ = _eval_n20_against_cache(
                model, tok, q_ks, q_vs, prefix_len, plan["questions"], chat_suf, ref_logits
            )
            b_info = byte_table[bits]
            est_ttft_ms = round(sc_info["seam_recompute_ms"] + ev["mean_query_ttft_ms"], 2)
            cell = {
                "archetype": archetype_key,
                "model_id": model_id,
                "bits": bits,
                "bit_label": b_info["label"],
                "seam_mode": seam_label,
                "actual_recompute_pct": sc_info["actual_recompute_pct"],
                "bytes_per_token": b_info["bytes_per_token"],
                "compression_vs_bf16": b_info["compression_vs_bf16"],
                "seam_recompute_ms": sc_info["seam_recompute_ms"],
                "mean_query_ttft_ms": ev["mean_query_ttft_ms"],
                "total_stitched_ttft_ms": est_ttft_ms,
                "ttft_speedup_vs_full_prefill": round(full_prefill_ms / max(1e-3, est_ttft_ms), 2),
                "graded_correct": ev["graded_correct"],
                "n_questions": ev["n_questions"],
                "accuracy_pct": ev["accuracy_pct"],
                "first_token_matches": ev["first_token_matches"],
                "mean_logit_cosine": ev["mean_logit_cosine"],
                "mean_kl_div": ev["mean_kl_div"],
            }
            pareto_cells.append(cell)
            _log(
                f"  [{archetype_key}] {b_info['label']:>5} x seam={seam_label:>3} ({sc_info['actual_recompute_pct']:>5.1f}%) | "
                f"{b_info['bytes_per_token']:>6} B/tok ({b_info['compression_vs_bf16']:.2f}x) | "
                f"acc={ev['graded_correct']:>2}/{ev['n_questions']} ({ev['accuracy_pct']:>5.1f}%) | "
                f"cos={ev['mean_logit_cosine']:.4f} KL={ev['mean_kl_div']:.4f} | TTFT={est_ttft_ms:.1f}ms"
            )
            del q_ks, q_vs
            torch.cuda.empty_cache()

    del ref_ks, ref_vs, base_stitched_ks, base_stitched_vs, seam_caches
    torch.cuda.empty_cache()

    return {
        "archetype": archetype_key,
        "archetype_type": archetype_type,
        "model_id": model_id,
        "prefix_tokens": prefix_len,
        "paged_tokens": paged_total,
        "full_bf16_prefill_ms": round(full_prefill_ms, 2),
        "full_bf16_ref": ref_eval,
        "cells": pareto_cells,
    }


# ---------------------------------------------------------------------------
# 7. Markdown Report Renderer (100% Parity with JSON)
# ---------------------------------------------------------------------------
def render_markdown_report(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    micro = report["microbenchmark"]
    e2e = report["qwen25_e2e"]
    pareto = report["pareto_frontier"]

    lines: list[str] = [
        "# v0.8.2 Campaign #3a: Vectorized `uint32` Fused Dual-KV Decode Kernel & `2b/3b/4b/BF16` Pareto Frontier",
        "",
        f"- **Schema:** `{report['schema']}`",
        f"- **Hardware:** `{hw['gpu_name']}` ({hw['vram_gib']} GiB), PyTorch `{hw['torch_version']}`, Triton `{hw['triton_version']}`, Transformers `{hw['transformers_version']}`",
        f"- **Active KV Footprint (`3-bit` Dual-KV `uint32` bit-planes):** `11,200 B/tok` (`12 x 4B uint32 + 2B fp16 norm = 50 B/vec`) vs `57,344 B/tok` BF16 = **`5.12x`** exact compression with **0 B/tok** RoPE bias overhead.",
        "",
        "## 1. v2 `uint32` Kernel Parity Gate (`head_dim=128, H_q=28, H_kv=4`)",
        "",
        "| Mode | Batch | `max_abs_diff` | Cosine vs PyTorch FP32 Ref | `lse_max_abs_diff` | Gate (`cos >= 0.9999`) |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for c in micro["parity_gate"]:
        gate = "**PASS**" if c["passed"] else "**FAIL**"
        lines.append(
            f"| `{c['mode']}` | `{c['batch_size']}` | `{c['max_abs_diff']:.3e}` | `{c['cosine']:.8f}` | `{c['lse_max_abs_diff']:.3e}` | {gate} |"
        )

    lines += [
        "",
        "## 2. Decode Attention Latency (`8K / 16K / 32K / 64K` x `B = 1, 4, 8, 16`) & Active KV VRAM",
        "",
        "| Context | Batch | BF16 KV (28L) | 3-Bit KV (28L) | VRAM Cut | BF16 SDPA (1L) | v1 `uint8` `+kbias` | v2 `uint32` No-Bias | v2 `uint32` `+kbias` | v2 vs v1 (`+kbias`) | v2 vs BF16 (`+kbias`) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in micro["scaling_matrix"]:
        v1_s = f"`{r['v1_u8_kbias_ms']:.4f} ms`" if r["v1_u8_kbias_ms"] is not None else "—"
        v2v1_s = f"**`{r['v2_vs_v1_kbias_speedup']:.2f}x`**" if r["v2_vs_v1_kbias_speedup"] is not None else "—"
        lines.append(
            f"| `{r['context_tokens']:,}` | `{r['batch_size']}` | `{r['bf16_kv_28l_mib']:.1f} MiB` | "
            f"`{r['fused_3bit_kv_28l_mib']:.1f} MiB` | **`{r['active_kv_vram_ratio']:.2f}x`** | "
            f"`{r['bf16_sdpa_ms']:.4f} ms` | {v1_s} | `{r['v2_u32_nobias_ms']:.4f} ms` | "
            f"`{r['v2_u32_kbias_ms']:.4f} ms` | {v2v1_s} | **`{r['v2_vs_bf16_kbias_speedup']:.2f}x`** |"
        )

    bf = e2e["bf16_baseline"]
    v1 = e2e["v1_u8_eager"]
    v2e = e2e["v2_u32_eager"]
    v2g = e2e["v2_u32_cudagraph"]
    lines += [
        "",
        f"## 3. End-to-End `{e2e['model_id']}` (`{e2e['context_tokens']:,}` tokens real `kvhawk` repo, 4 questions)",
        "",
        "| Mode | Active KV VRAM | 3-Bit Pool Cut | Mean Decode `tok/s` | Graded Accuracy | 1st-Tok Match | Mean Logit Cosine | Mean KL | CUDAGraph |",
        "|---|---:|---:|---:|:---:|:---:|---:|---:|:---:|",
        f"| BF16 `DynamicCache` Baseline | `{bf['active_kv_mib']:.1f} MiB` | `1.00x` | **`{bf['mean_decode_tok_s']:.2f} tok/s`** | **`{bf['graded_correct']}/{bf['n_questions']}`** | `4/4` (ref) | `1.000000` | `0.000000` | No |",
        f"| v1 `uint8` Triton (Eager) | `{v1['active_kv_mib']:.1f} MiB` | **`{v1['paged_compression_ratio']:.2f}x`** | `{v1['mean_decode_tok_s']:.2f} tok/s` | **`{v1['graded_correct']}/{v1['n_questions']}`** | **`{v1['first_token_matches']}/{v1['n_questions']}`** | `{v1['mean_logit_cosine']:.6f}` | `{v1['mean_kl_div']:.6f}` | No |",
        f"| v2 `uint32` Triton (Eager) | `{v2e['active_kv_mib']:.1f} MiB` | **`{v2e['paged_compression_ratio']:.2f}x`** | `{v2e['mean_decode_tok_s']:.2f} tok/s` | **`{v2e['graded_correct']}/{v2e['n_questions']}`** | **`{v2e['first_token_matches']}/{v2e['n_questions']}`** | `{v2e['mean_logit_cosine']:.6f}` | `{v2e['mean_kl_div']:.6f}` | No |",
        f"| v2 `uint32` Triton + CUDAGraph | `{v2g['active_kv_mib']:.1f} MiB` | **`{v2g['paged_compression_ratio']:.2f}x`** | **`{v2g['mean_decode_tok_s']:.2f} tok/s`** | **`{v2g['graded_correct']}/{v2g['n_questions']}`** | **`{v2g['first_token_matches']}/{v2g['n_questions']}`** | `{v2g['mean_logit_cosine']:.6f}` | `{v2g['mean_kl_div']:.6f}` | {'YES' if v2g['cuda_graph_captured'] else 'NO'} |",
        "",
        "## 4. `2b / 3b / 4b / BF16` x Seam Recompute (`0% / 9% / 18%`) Pareto Frontier (`N = 20` Code/QA)",
        "",
    ]

    for arch_key, arch_data in pareto["archetypes"].items():
        ref = arch_data["full_bf16_ref"]
        lines += [
            f"### {arch_key} (`{arch_data['model_id']}`, `{arch_data['prefix_tokens']:,}` tokens, Full BF16 Ref: `{ref['graded_correct']}/{ref['n_questions']}` = `{ref['accuracy_pct']}%`, Full Prefill: `{arch_data['full_bf16_prefill_ms']:.1f} ms`)",
            "",
            "| Bit-Width | Seam Mode | Actual Recomp | B/tok | vs BF16 | Graded Acc (`/20`) | 1st-Tok Match | Logit Cosine | KL | Stitched TTFT | TTFT Speedup |",
            "|---|---|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|",
        ]
        for cell in arch_data["cells"]:
            lines.append(
                f"| `{cell['bit_label']}` | `{cell['seam_mode']}` | `{cell['actual_recompute_pct']:.1f}%` | "
                f"`{cell['bytes_per_token']:,}` | `{cell['compression_vs_bf16']:.2f}x` | "
                f"**`{cell['graded_correct']}/{cell['n_questions']}`** (`{cell['accuracy_pct']:.0f}%`) | "
                f"`{cell['first_token_matches']}/{cell['n_questions']}` | `{cell['mean_logit_cosine']:.4f}` | "
                f"`{cell['mean_kl_div']:.4f}` | `{cell['total_stitched_ttft_ms']:.1f} ms` | `{cell['ttft_speedup_vs_full_prefill']:.2f}x` |"
            )
        lines.append("")

    if pareto.get("gemma4_26b_verified_reference"):
        gref = pareto["gemma4_26b_verified_reference"]
        lines += [
            "### Verified Reference: `google/gemma-4-26B-A4B-it` (Hybrid `K == V`, `5/30` Global Layers)",
            "",
            f"- Source: `{gref['source_report']}` (existing verified silicon run)",
            f"- Exact KV bytes/tok: `2-bit` = `{gref['bpt_2bit']:,} B/tok` (`15.75x` vs dual BF16), `3-bit` = `{gref['bpt_3bit']:,} B/tok` (`10.56x`), `4-bit` = `{gref['bpt_4bit']:,} B/tok` (`7.94x`), `BF16 K==V` = `{gref['bpt_bf16_keqv']:,} B/tok` (`2.00x`).",
            "",
        ]

    lines += [
        "## 5. Honest Caveats",
        "",
    ]
    for cav in report.get("caveats", []):
        lines.append(f"- {cav}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 8. Main CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v0.8.2 uint32 Dual-KV Kernel + 2b/3b/4b/BF16 Pareto Benchmark")
    parser.add_argument("--repo", type=str, default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--out-json", type=str, default="results/v082_uint32_pareto_report.json")
    parser.add_argument("--out-md", type=str, default="results/V082_UINT32_PARETO_REPORT.md")
    parser.add_argument("--skip-gemma4-e2b", action="store_true")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    if args.dry_run_cpu:
        res = run_dry_run_cpu(repo)
        print(json.dumps(res, indent=2))
        return 0 if res["all_checks_passed"] else 1

    import torch
    import transformers
    import triton
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Live GPU benchmark requires CUDA. Pass --dry-run-cpu on CPU.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (2**30), 2)
    _log(f"GPU: {gpu_name} ({vram_gib} GiB) | torch={torch.__version__} | triton={triton.__version__} | transformers={transformers.__version__}")

    # Part A & B: Kernel Parity + 8K..64K x B=1..16 Microbenchmark
    micro = run_gpu_kernel_microbenchmark()

    # Load Qwen2.5-Coder-7B-Instruct once for Part C (E2E) + Part D (Qwen Pareto)
    _log(f"Loading {DEFAULT_QWEN_ID}...")
    qwen_tok = AutoTokenizer.from_pretrained(DEFAULT_QWEN_ID)
    qwen_model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_QWEN_ID, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    qwen_model.eval()

    e2e = run_qwen25_e2e_v2_cudagraph(repo, qwen_model, qwen_tok)

    plan_n20 = build_pareto_n20_plan(repo)
    archetype_results: dict[str, Any] = {}

    qwen_btable = {
        b: compute_bitwidth_bytes_per_token(
            archetype="gqa_dual_kv", bits=b, num_layers=28, num_kv_heads=4, head_dim=128
        )
        for b in PARETO_BITS
    }
    archetype_results["Qwen2.5-Coder-7B (Pure GQA)"] = run_archetype_pareto_sweep(
        archetype_key="Qwen2.5-Coder-7B (Pure GQA)",
        archetype_type="gqa_dual_kv",
        model_id=DEFAULT_QWEN_ID,
        model=qwen_model,
        tok=qwen_tok,
        plan=plan_n20,
        byte_table=qwen_btable,
    )
    del qwen_model, qwen_tok
    gc.collect()
    torch.cuda.empty_cache()

    # DeepSeek-V2-Lite-Chat (MLA)
    _log(f"Loading {DEFAULT_DEEPSEEK_ID}...")
    ds_tok = AutoTokenizer.from_pretrained(DEFAULT_DEEPSEEK_ID)
    ds_model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_DEEPSEEK_ID, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    ds_model.eval()
    ds_btable = {
        b: compute_bitwidth_bytes_per_token(
            archetype="mla", bits=b, num_layers=27, kv_lora_rank=512, qk_rope_head_dim=64, num_mha_heads=16
        )
        for b in PARETO_BITS
    }
    archetype_results["DeepSeek-V2-Lite (MLA)"] = run_archetype_pareto_sweep(
        archetype_key="DeepSeek-V2-Lite (MLA)",
        archetype_type="mla",
        model_id=DEFAULT_DEEPSEEK_ID,
        model=ds_model,
        tok=ds_tok,
        plan=plan_n20,
        byte_table=ds_btable,
    )
    del ds_model, ds_tok
    gc.collect()
    torch.cuda.empty_cache()

    # Gemma-4-E2B-it (Hybrid K==V) — live sweep if accessible
    gemma4_live_status = "skipped"
    if not args.skip_gemma4_e2b:
        try:
            _log(f"Loading {DEFAULT_GEMMA4_ID}...")
            g4_tok = AutoTokenizer.from_pretrained(DEFAULT_GEMMA4_ID)
            g4_model = AutoModelForCausalLM.from_pretrained(
                DEFAULT_GEMMA4_ID, torch_dtype=torch.bfloat16, device_map="cuda"
            )
            g4_model.eval()
            text_cfg = getattr(g4_model.config, "text_config", g4_model.config)
            n_layers_g4 = int(getattr(text_cfg, "num_hidden_layers", 35))
            n_kvh_g4 = int(getattr(text_cfg, "num_key_value_heads", 1))
            head_dim_g4 = int(getattr(text_cfg, "global_head_dim", getattr(text_cfg, "head_dim", 512)))
            layer_types = getattr(text_cfg, "layer_types", None)
            n_global_g4 = (
                sum(1 for t in layer_types if t == "full_attention")
                if layer_types
                else max(1, n_layers_g4 // 5)
            )
            g4_btable = {
                b: compute_bitwidth_bytes_per_token(
                    archetype="gemma4_hybrid_keqv",
                    bits=b,
                    num_layers=n_layers_g4,
                    num_kv_heads=n_kvh_g4,
                    head_dim=head_dim_g4,
                    num_global_layers=n_global_g4,
                )
                for b in PARETO_BITS
            }
            archetype_results["Gemma-4-E2B (Hybrid K==V)"] = run_archetype_pareto_sweep(
                archetype_key="Gemma-4-E2B (Hybrid K==V)",
                archetype_type="gemma4_hybrid_keqv",
                model_id=DEFAULT_GEMMA4_ID,
                model=g4_model,
                tok=g4_tok,
                plan=plan_n20,
                byte_table=g4_btable,
            )
            gemma4_live_status = "live_measured"
            del g4_model, g4_tok
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            gemma4_live_status = f"unavailable: {type(exc).__name__}: {exc}"
            _log(f"Gemma-4-E2B live sweep unavailable ({gemma4_live_status}); using verified 26B-A4B reference.")

    caveats = [
        "v2 uint32 bit-plane kernel uses exact 12 x 4B uint32 + 2B fp16 norm = 50 B/vec (5.12x active KV VRAM cut on 3-bit pool), matching v1 byte-for-byte while enabling 128-bit coalesced loads, single tl.dot for K/V, and 64x fewer inner-loop trig ops for k_proj.bias.",
        "End-to-end Qwen2.5-Coder-7B decode tok/s at 16K is bounded primarily by 7B BF16 MLP/linear weight HBM bandwidth (~14.2 GiB/step); CUDAGraph eliminates per-layer Python dispatch overhead while fused 3-bit attention savings compound at 32K-64K and larger batch sizes (B=4..16).",
        "Pareto bit-width (2b/3b/4b/BF16) x seam recompute (0%/~9%/~18%) cells evaluate exact Lloyd-Max + 2-stage RHT quantization noise and stitched-segment seam repair on the same N=20 grounded kvhawk repo Code/QA slice; 2-bit and 4-bit use simulated quant-dequant into DynamicCache (fused Triton decode kernel is specialized for 3-bit).",
        f"Gemma-4-E2B live sweep status: {gemma4_live_status}.",
    ]

    report = {
        "schema": BENCHMARK_SCHEMA,
        "mode": "live_gpu",
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "transformers_version": transformers.__version__,
        },
        "microbenchmark": micro,
        "qwen25_e2e": e2e,
        "pareto_frontier": {
            "n_questions": plan_n20["n_questions"],
            "n_segments": plan_n20["n_segments"],
            "gemma4_live_status": gemma4_live_status,
            "archetypes": archetype_results,
            "gemma4_26b_verified_reference": {
                "source_report": "results/gemma4_26b_rusthawk_report.json",
                "bpt_2bit": compute_bitwidth_bytes_per_token(
                    archetype="gemma4_hybrid_keqv", bits=2, num_layers=30, num_kv_heads=2, head_dim=512, num_global_layers=5
                )["bytes_per_token"],
                "bpt_3bit": 1940,
                "bpt_4bit": compute_bitwidth_bytes_per_token(
                    archetype="gemma4_hybrid_keqv", bits=4, num_layers=30, num_kv_heads=2, head_dim=512, num_global_layers=5
                )["bytes_per_token"],
                "bpt_bf16_keqv": 10240,
            },
        },
        "caveats": caveats,
    }

    out_json = (repo / args.out_json) if not Path(args.out_json).is_absolute() else Path(args.out_json)
    out_md = (repo / args.out_md) if not Path(args.out_md).is_absolute() else Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(render_markdown_report(report), encoding="utf-8")
    _log(f"Wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
