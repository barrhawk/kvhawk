#!/usr/bin/env python3
"""KVHawk v0.4.1 Silicon Proof #1: Native sm_120 Two-Pointer Swap + Arm 3 Self-Editing `.kvlayer` Eval.

Combines:
  - Part 1A (`--run-twoptr-gpu-bench` or built-in pre-check):
      Native CUDA (`sm_120`) verification of `kvhawk.triton_twoptr_attn`:
        * `D=256, G=4, K!=V` (Gemma 4 E2B / sliding geometry) AND `D=512, G=8, K==V` (Gemma 4 26B-A4B global)
        * Both `USE_BF16_DOT=False` and `USE_BF16_DOT=True`, packed Pool 1 & dense BF16 Pool 1
        * Exact `0.0` diff vs single-slab Split-K on aligned `N_paged`
        * Tight parity vs FP32/FP64 reference (`dense_fp32_reference_attention`)
        * Mid-generation `TwoPointerKVCacheHandle.swap_pool0_slab()` + rollback latency (`< 0.1 ms`),
          Pool 1 `data_ptr()` unchanged (zero copy / zero invalidation), and exact `0.0` rollback parity.
  - Part 1B (Arm 3 Self-Editing `.kvlayer` over all 19 RustHawk modules — 2,652 frozen vectors):
      Wires every v0.4.1 Track 1 component live with 100% frozen `google/gemma-4-26B-A4B-it`:
        * `KVContextSession`: pinned base `.kvimage` prefix (`recomputed_tokens == 0`), scoped `.kvlayer`
          candidate overlays, O(1) `rollback_kvlayer()`, optional `tenant_salt`.
        * `gamma_sanitize_rust`: deterministic pre-write gate BEFORE touching workspace or `.kvlayer`.
        * `BetaMonotonicController`: lexicographic `(forbid_unsafe, cargo_check, diff_passed, clippy)`
          high-water mark + O(1) rollback + compact targeted repair delta on line-numbered high-water `lib.rs`.
        * `AlphaBlackboardPromoter` + `SharedKVLayerBlackboard`: promotes full-green verified Rust idioms
          & resolved C-macro contracts into `rusthawk_exp.kvlayer` for downstream modules.
        * `KVLayerBanditRouter`: non-parametric test-time discounted Thompson Sampling routing over Tier-2
          experience pages, updated strictly from dense `(β, α)` external verifier rewards (`0` weight updates).

Strictly Colab-only / CPU-dry-run testable (ZERO Modal imports, ZERO self-grading).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(REPO_ROOT / "src"),
    str(REPO_ROOT / "src" / "kvhawk"),
    str(REPO_ROOT / "benchmarks" / "rusthawk"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kvhawk.bandit_router import KVLayerBanditRouter, verifier_reward_from_verdict
from kvhawk.kv_context_api import KVContextSession
from kvhawk.phase_contract_gate import (
    AlphaBlackboardPromoter,
    BetaMonotonicController,
    CandidateVerification,
    SharedKVLayerBlackboard,
    gamma_sanitize_rust,
)
from kvhawk.rust_port_loop import (
    compute_topological_module_order,
    mount_rusthawk_archive,
    retrieve_kvhawk_context_for_module,
    summarize_rusthawk_arm,
    verify_rust_workspace,
    write_verified_rust_kvlayer,
)

T0 = time.time()
LOG_PATH: Path | None = None

# Domain-general Safe-Rust C-porting seed recipes (Tier-2 experience pages before live alpha promotions).
# Zero module-specific answers — purely idiomatic Safe-Rust engineering practices.
SEED_EXPERIENCE_RECIPES: dict[str, dict[str, Any]] = {
    "seed::safe_int_wrapping": {
        "title": "Safe C-Compatible Integer Wrapping & Shift Guards",
        "text": (
            "// TIER-2 EXPERIENCE PAGE [seed::safe_int_wrapping]\n"
            "// When porting C integer arithmetic to #![forbid(unsafe_code)] Rust:\n"
            "// 1. Use .wrapping_add / .wrapping_sub / .wrapping_mul / .wrapping_neg for C unsigned/signed wraparound.\n"
            "// 2. Guard division/remainder against (i64::MIN, -1) and divisor == 0 to avoid runtime panics.\n"
            "// 3. Mask shift counts (or handle shift >= bit_width explicitly as C defines) so debug shifts never panic.\n"
            "// 4. Match exact C cast widths: (x as u8), (x as i8), (x as u32), (x as i64) with explicit masking.\n"
        ),
    },
    "seed::clippy_clean_rust": {
        "title": "Zero-Warning `cargo clippy -- -D warnings` Idioms",
        "text": (
            "// TIER-2 EXPERIENCE PAGE [seed::clippy_clean_rust]\n"
            "// To pass `cargo clippy -- -D warnings` on first attempt:\n"
            "// 1. Avoid `needless_return`, `unused_mut`, `unused_variables`, `dead_code`, and `collapsible_if`.\n"
            "// 2. Use `.is_empty()` instead of `.len() == 0`, `(a..=b).contains(&x)` instead of `x >= a && x <= b`.\n"
            "// 3. Prefer `iter().enumerate()` or slices over `for i in 0..vec.len()` (`needless_range_loop`).\n"
            "// 4. Remove unused imports/helper functions and avoid `match` with a single arm (`single_match`).\n"
        ),
    },
    "seed::byte_slice_cursor": {
        "title": "Safe Byte-Slice Cursors Replacing C `const char *` Pointers",
        "text": (
            "// TIER-2 EXPERIENCE PAGE [seed::byte_slice_cursor]\n"
            "// Translate C pointer arithmetic (`const char *p`, `p++`, `p < end`) into `(bytes: &[u8], pos: usize)`:\n"
            "// 1. Always index bytes (`&[u8]`) rather than UTF-8 `str` chars when C operates on raw bytes.\n"
            "// 2. Use `bytes.get(pos).copied()` or explicit `while pos < bytes.len()` bounds checks.\n"
            "// 3. Match C sentinel/NUL termination rules explicitly (`b'\\0'`) without assuming NUL padding.\n"
            "// 4. Track exact consumed byte offsets and return exact C error/token status codes.\n"
        ),
    },
    "seed::arena_tree_safe": {
        "title": "Safe Arena / Vec / Enum Ownership for C Pointer Structures",
        "text": (
            "// TIER-2 EXPERIENCE PAGE [seed::arena_tree_safe]\n"
            "// Translate C pointer-linked structs, radix trees, hash tables, and DOM nodes in #![forbid(unsafe_code)]:\n"
            "// 1. Use `Vec<Node>` + `usize` node indices or `Box<Node>` / `BTreeMap` / `Vec` ownership.\n"
            "// 2. Preserve exact traversal order (lexicographic key order, insertion order, or bucket chain order).\n"
            "// 3. Handle empty containers, duplicate keys, prefix splits, and delete-then-reinsert cleanly.\n"
        ),
    },
    "seed::c_escape_utf8_edge": {
        "title": "Exact C Escape, Hex, Number & UTF-8 Boundary Semantics",
        "text": (
            "// TIER-2 EXPERIENCE PAGE [seed::c_escape_utf8_edge]\n"
            "// Watch C lexical/encoding edge cases:\n"
            "// 1. Reject overlong UTF-8, UTF-16 surrogates (0xD800..=0xDFFF), and code points > 0x10FFFF where C does.\n"
            "// 2. Match exact whitespace sets (C `isspace` vs JSON/XML/Lua/Redis whitespace definitions).\n"
            "// 3. Handle leading signs, hex (`0x`), octal/decimal escapes, quote-unquote transitions, and EOF mid-escape.\n"
        ),
    },
}


def log(*args: Any) -> None:
    msg = f"[{time.time() - T0:7.1f}s] " + " ".join(str(a) for a in args)
    print(msg, flush=True)
    if LOG_PATH is not None:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")


def compute_model_weight_sha256(model: Any, max_tensors: int = 32, sample_bytes: int = 8192) -> str:
    """Compute a deterministic SHA-256 fingerprint across model parameter tensors to prove 0 weight drift."""
    h = hashlib.sha256()
    params = list(model.named_parameters())
    step = max(1, len(params) // max(1, max_tensors))
    sampled = params[::step][:max_tensors]
    for name, p in sampled:
        h.update(name.encode("utf-8"))
        arr = p.detach().float().cpu().contiguous().numpy().tobytes()
        h.update(arr[:sample_bytes])
        if len(arr) > sample_bytes:
            h.update(arr[-sample_bytes:])
    h.update(f"total_params={len(params)}".encode("ascii"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Part 1A: Native CUDA (sm_120) Two-Pointer Zero-Copy `.kvlayer` Swap Proof
# ---------------------------------------------------------------------------
def _rand_kv_gpu(
    h_kv: int,
    seq_len: int,
    dim: int,
    seed: int,
    device: Any,
    dtype: Any,
    outlier_scale: float = 4.0,
) -> tuple[Any, Any]:
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    k = torch.randn((1, h_kv, seq_len, dim), generator=g, dtype=torch.float32)
    v = torch.randn((1, h_kv, seq_len, dim), generator=g, dtype=torch.float32)
    k[:, :, :, 0] *= outlier_scale
    k[:, :, :, 7] *= outlier_scale * 0.6
    k = k / k.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    v = v / v.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    return k.to(device=device, dtype=dtype), v.to(device=device, dtype=dtype)


def _concat_packed_slabs_ref(s0: Any, s1: Any, codec: Any) -> Any:
    import torch
    from kvhawk.triton_twoptr_attn import PackedKVSlab

    k0 = s0.k_pkg_view()
    k1 = s1.k_pkg_view()
    k_cat = {fk: torch.cat([k0[fk], k1[fk]], dim=2).contiguous() for fk in k0}
    if s0.k_eq_v:
        v_cat = None
    else:
        v0 = s0.v_pkg_view()
        v1 = s1.v_pkg_view()
        assert v0 is not None and v1 is not None
        v_cat = {fv: torch.cat([v0[fv], v1[fv]], dim=2).contiguous() for fv in v0}
    return PackedKVSlab.from_packed_dicts(k_cat, v_cat, codec, k_eq_v=s0.k_eq_v, read_only=True)


def run_twoptr_gpu_bench(out_path: Path | None = None) -> dict[str, Any]:
    """Run native CUDA (`sm_120`) verification & latency benchmark of `kvhawk.triton_twoptr_attn`."""
    import torch
    import triton

    import gemma4_turboquant_paging_pt as TQ
    from kvhawk.triton_twoptr_attn import (
        DenseKVTail,
        PackedKVSlab,
        TwoPointerKVCacheHandle,
        dense_fp32_reference_attention,
        twoptr_decode_attention_triton,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Part 1A native GPU benchmark requires CUDA GPU!")

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    cc_str = f"{props.major}.{props.minor}"
    log(
        f"=== PART 1A: NATIVE CUDA sm_{props.major}{props.minor} TWO-POINTER `.kvlayer` SWAP PROOF "
        f"({props.name}, torch={torch.__version__}, triton={triton.__version__}) ==="
    )

    geometries = [
        {
            "name": "gemma4_e2b_d256_g4_kneqv",
            "head_dim": 256,
            "h_kv": 2,
            "gqa_g": 4,
            "k_eq_v": False,
            "k_bits": 2,
            "v_bits": 3,
            "n_paged": 2048,
            "n_active": 1024,
            "num_splits": 12,
            "block_n": 64,
        },
        {
            "name": "gemma4_26b_d512_g8_keqv",
            "head_dim": 512,
            "h_kv": 2,
            "gqa_g": 8,
            "k_eq_v": True,
            "k_bits": 2,
            "v_bits": 2,
            "n_paged": 2048,
            "n_active": 1024,
            "num_splits": 12,
            "block_n": 64,
        },
    ]

    geom_results: dict[str, Any] = {}
    all_passed = True

    with torch.no_grad():
        for cfg in geometries:
            gname = cfg["name"]
            hd = cfg["head_dim"]
            h_kv = cfg["h_kv"]
            h_q = h_kv * cfg["gqa_g"]
            k_eq_v = cfg["k_eq_v"]
            scale = 1.0 / math.sqrt(hd)
            n_paged = cfg["n_paged"]
            n_active = cfg["n_active"]
            n_splits = cfg["num_splits"]
            block_n = cfg["block_n"]

            codec = TQ.TurboQuantCodec(
                dim=hd, k_mse_bits=cfg["k_bits"], v_mse_bits=cfg["v_bits"], seed=700 + hd, device=device
            )
            k0, v0 = _rand_kv_gpu(h_kv, n_paged, hd, seed=101, device=device, dtype=torch.float32)
            k1, v1 = _rand_kv_gpu(h_kv, n_active, hd, seed=202, device=device, dtype=torch.float32)
            k0_alt, v0_alt = _rand_kv_gpu(h_kv, n_paged, hd, seed=303, device=device, dtype=torch.float32)

            slab_a = PackedKVSlab.from_dense(
                k0, None if k_eq_v else v0, codec, k_eq_v=k_eq_v, slab_id=f"{gname}_A", read_only=True
            )
            slab_b = PackedKVSlab.from_dense(
                k0_alt, None if k_eq_v else v0_alt, codec, k_eq_v=k_eq_v, slab_id=f"{gname}_B", read_only=True
            )
            pool1_packed = PackedKVSlab.from_dense(
                k1, None if k_eq_v else v1, codec, k_eq_v=k_eq_v, slab_id=f"{gname}_tail", read_only=False
            )
            single_slab = _concat_packed_slabs_ref(slab_a, pool1_packed, codec)
            empty_tail = PackedKVSlab.allocate(h_kv, codec, capacity=1, k_eq_v=k_eq_v, device=device, read_only=False)

            single_buffer_verified = bool((slab_a.v_idx is None and slab_a.v_norm is None) if k_eq_v else True)

            pool1_dense_bf16 = DenseKVTail.allocate(
                h_kv, hd, capacity=n_active, dtype=torch.bfloat16, device=device, k_eq_v=k_eq_v
            )
            pool1_dense_bf16.append(k1.to(torch.bfloat16), None if k_eq_v else v1.to(torch.bfloat16))

            g_q = torch.Generator(device="cpu").manual_seed(404 + hd)
            q_fp32 = torch.randn((1, h_q, 1, hd), generator=g_q, dtype=torch.float32).to(device)
            q_bf16 = q_fp32.to(torch.bfloat16)

            ref_packed_fp32 = dense_fp32_reference_attention(q_fp32, slab_a, pool1_packed, codec, scale=scale)
            ref_dense_bf16 = dense_fp32_reference_attention(q_bf16, slab_a, pool1_dense_bf16, codec, scale=scale)

            mode_rows: dict[str, Any] = {}
            for use_bf16_dot in (False, True):
                mode_key = "bf16_dot" if use_bf16_dot else "fp32_dot"
                q_cur = q_bf16 if use_bf16_dot else q_fp32

                # 1. Packed Pool 0 + Packed Pool 1 vs Single-Slab Split-K (exact 0.0 diff on aligned N_paged!)
                out_2p = twoptr_decode_attention_triton(
                    q_cur, slab_a, pool1_packed, codec, scale=scale,
                    use_bf16_dot=use_bf16_dot, num_splits_override=n_splits, block_n=block_n,
                )
                out_1p = twoptr_decode_attention_triton(
                    q_cur, single_slab, empty_tail, codec, scale=scale,
                    use_bf16_dot=use_bf16_dot, num_splits_override=n_splits, block_n=block_n,
                )
                torch.cuda.synchronize()
                diff_vs_single = float((out_2p.float() - out_1p.float()).abs().max().item())
                diff_vs_ref = float((out_2p.float() - ref_packed_fp32.float()).abs().max().item())

                # 2. Packed Pool 0 + Dense BF16 Pool 1 vs FP32/FP64 reference
                out_hyb = twoptr_decode_attention_triton(
                    q_bf16, slab_a, pool1_dense_bf16, codec, scale=scale,
                    use_bf16_dot=use_bf16_dot, num_splits_override=n_splits, block_n=block_n,
                )
                torch.cuda.synchronize()
                diff_hyb_vs_ref = float((out_hyb.float() - ref_dense_bf16.float()).abs().max().item())

                # 3. Kernel latency benchmark (warmup + 50 CUDA events)
                for _ in range(5):
                    _ = twoptr_decode_attention_triton(
                        q_cur, slab_a, pool1_packed, codec, scale=scale,
                        use_bf16_dot=use_bf16_dot, num_splits_override=n_splits, block_n=block_n,
                    )
                torch.cuda.synchronize()
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                iters = 50
                ev_start.record()
                for _ in range(iters):
                    _ = twoptr_decode_attention_triton(
                        q_cur, slab_a, pool1_packed, codec, scale=scale,
                        use_bf16_dot=use_bf16_dot, num_splits_override=n_splits, block_n=block_n,
                    )
                ev_end.record()
                torch.cuda.synchronize()
                packed_kernel_ms = ev_start.elapsed_time(ev_end) / iters

                for _ in range(5):
                    _ = twoptr_decode_attention_triton(
                        q_bf16, slab_a, pool1_dense_bf16, codec, scale=scale,
                        use_bf16_dot=use_bf16_dot, num_splits_override=n_splits, block_n=block_n,
                    )
                torch.cuda.synchronize()
                ev_start.record()
                for _ in range(iters):
                    _ = twoptr_decode_attention_triton(
                        q_bf16, slab_a, pool1_dense_bf16, codec, scale=scale,
                        use_bf16_dot=use_bf16_dot, num_splits_override=n_splits, block_n=block_n,
                    )
                ev_end.record()
                torch.cuda.synchronize()
                hybrid_kernel_ms = ev_start.elapsed_time(ev_end) / iters

                # Tight thresholds: 0.0 exact vs single-slab Split-K; <=1e-5 FP32 / <=1e-2 BF16 (~1.28 BF16 ULP at D=512) vs FP32 ref
                ref_tol = 1e-2 if use_bf16_dot else 1e-5
                hyb_tol = 1.5e-2 if use_bf16_dot else 5e-3
                ok = (
                    torch.isfinite(out_2p).all().item()
                    and torch.isfinite(out_hyb).all().item()
                    and diff_vs_single == 0.0
                    and diff_vs_ref <= ref_tol
                    and diff_hyb_vs_ref <= hyb_tol
                )
                if not ok:
                    all_passed = False

                mode_rows[mode_key] = {
                    "use_bf16_dot": use_bf16_dot,
                    "packed_diff_vs_single_slab_splitk": diff_vs_single,
                    "packed_diff_vs_fp32_ref": round(diff_vs_ref, 9),
                    "hybrid_dense_bf16_diff_vs_ref": round(diff_hyb_vs_ref, 9),
                    "packed_kernel_ms": round(packed_kernel_ms, 4),
                    "hybrid_dense_kernel_ms": round(hybrid_kernel_ms, 4),
                    "passed": bool(ok),
                }
                log(
                    f"  [{gname} | {mode_key}] diff_single={diff_vs_single:.1e} "
                    f"diff_ref={diff_vs_ref:.3e} diff_hyb={diff_hyb_vs_ref:.3e} "
                    f"packed={packed_kernel_ms:.3f}ms hyb={hybrid_kernel_ms:.3f}ms ok={ok}"
                )

            # 4. Live Mid-Generation O(1) Swap + Rollback Benchmark (on Hybrid Dense BF16 Pool 1!)
            handle = TwoPointerKVCacheHandle(pool0=slab_a, pool1=pool1_dense_bf16, codec=codec)
            ptrs_before = handle.pool1_data_ptrs()
            out_a = handle.decode_attention(
                q_bf16, scale=scale, use_bf16_dot=False, num_splits_override=n_splits, block_n=block_n
            )
            torch.cuda.synchronize()

            # Warmup swap
            old_w = handle.swap_pool0_slab(slab_b)
            _ = handle.swap_pool0_slab(old_w)

            swap_latencies_ms: list[float] = []
            for _ in range(1000):
                t_s0 = time.perf_counter()
                prev_s = handle.swap_pool0_slab(slab_b)
                t_s1 = time.perf_counter()
                swap_latencies_ms.append((t_s1 - t_s0) * 1000.0)
                t_r0 = time.perf_counter()
                _ = handle.swap_pool0_slab(prev_s)
                t_r1 = time.perf_counter()
                swap_latencies_ms.append((t_r1 - t_r0) * 1000.0)

            # Live swap to B -> verify B output -> rollback to A -> verify exact 0.0 rollback diff
            old_slab = handle.swap_pool0_slab(slab_b)
            ptrs_after_swap = handle.pool1_data_ptrs()
            out_b = handle.decode_attention(
                q_bf16, scale=scale, use_bf16_dot=False, num_splits_override=n_splits, block_n=block_n
            )
            ref_b = dense_fp32_reference_attention(q_bf16, slab_b, pool1_dense_bf16, codec, scale=scale)
            diff_b_vs_ref = float((out_b.float() - ref_b.float()).abs().max().item())
            diff_a_vs_b = float((out_a.float() - out_b.float()).abs().max().item())

            _ = handle.swap_pool0_slab(old_slab)
            ptrs_after_rb = handle.pool1_data_ptrs()
            out_a_rb = handle.decode_attention(
                q_bf16, scale=scale, use_bf16_dot=False, num_splits_override=n_splits, block_n=block_n
            )
            torch.cuda.synchronize()
            rollback_diff = float((out_a.float() - out_a_rb.float()).abs().max().item())

            swap_latencies_ms.sort()
            swap_med_ms = swap_latencies_ms[len(swap_latencies_ms) // 2]
            swap_p99_ms = swap_latencies_ms[int(len(swap_latencies_ms) * 0.99)]
            swap_max_ms = swap_latencies_ms[-1]
            ptrs_unchanged = (ptrs_before == ptrs_after_swap == ptrs_after_rb)

            swap_ok = (
                ptrs_unchanged
                and swap_med_ms < 0.1
                and swap_p99_ms < 0.1
                and rollback_diff == 0.0
                and diff_b_vs_ref <= 5e-3
                and diff_a_vs_b > 1e-3
            )
            if not swap_ok or not single_buffer_verified:
                all_passed = False

            log(
                f"  [{gname} | SWAP] med={swap_med_ms:.5f}ms p99={swap_p99_ms:.5f}ms "
                f"pool1_ptr_unchanged={ptrs_unchanged} rollback_diff={rollback_diff:.1e} "
                f"b_vs_ref={diff_b_vs_ref:.3e} ok={swap_ok}"
            )
            geom_results[gname] = {
                "head_dim": hd,
                "h_kv": h_kv,
                "gqa_g": cfg["gqa_g"],
                "k_eq_v": k_eq_v,
                "single_buffer_verified": single_buffer_verified,
                "n_paged": n_paged,
                "n_active": n_active,
                "num_splits": n_splits,
                "block_n": block_n,
                "modes": mode_rows,
                "swap_benchmark": {
                    "n_swaps_measured": len(swap_latencies_ms),
                    "median_swap_ms": round(swap_med_ms, 6),
                    "p99_swap_ms": round(swap_p99_ms, 6),
                    "max_swap_ms": round(swap_max_ms, 6),
                    "under_0_1ms_target": bool(swap_p99_ms < 0.1),
                    "pool1_data_ptr_unchanged": ptrs_unchanged,
                    "post_swap_b_vs_ref_max_diff": round(diff_b_vs_ref, 9),
                    "post_swap_a_vs_b_diff": round(diff_a_vs_b, 9),
                    "rollback_exact_diff": rollback_diff,
                    "passed": bool(swap_ok),
                },
            }

    report = {
        "schema": "kvhawk.v041.twoptr_gpu_bench.v1",
        "gpu_name": props.name,
        "compute_capability": cc_str,
        "sm_arch": f"sm_{props.major}{props.minor}",
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "all_passed": bool(all_passed),
        "geometries": geom_results,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log(f"Wrote Part 1A two-pointer GPU report -> {out_path}")
    if not all_passed:
        raise AssertionError(f"Part 1A two-pointer GPU verification FAILED! See {out_path}")
    return report


# ---------------------------------------------------------------------------
# Part 1B: Arm 3 Self-Editing `.kvlayer` + (α, β, γ) + Blackboard + Bandit
# ---------------------------------------------------------------------------
def load_all_module_specs(prestage_dir: Path) -> list[dict[str, Any]]:
    """Load Track B1 (`cJSON`) + all 18 Track B2 module specifications from prestage."""
    specs: list[dict[str, Any]] = []
    b1_dir = prestage_dir / "track_b1_cjson"
    specs.append({
        "track": "track_b1_cjson",
        "module_id": "cjson_core",
        "repo": "cJSON",
        "module_dir": str(b1_dir),
        "rust_ws_dir": str(b1_dir / "rust_ws"),
        "source_files": ["cJSON.h", "cJSON.c"],
        "target_symbols": [
            "cJSON_ParseWithOpts",
            "cJSON_Parse",
            "cJSON_PrintUnformatted",
            "cJSON_Print",
            "cJSON_Minify",
            "cJSON_Compare",
            "cJSON_Duplicate",
            "cJSON_GetObjectItem",
            "cJSON_GetArrayItem",
            "cJSON_GetArraySize",
            "cJSON_AddItemToObject",
            "cJSON_DeleteItemFromObject",
            "cJSON_ReplaceItemInObject",
        ],
        "vector_count": 1206,
        "max_new_tokens": 4608,
    })

    b2_man = json.loads((prestage_dir / "track_b2_modules" / "track_b2_manifest.json").read_text(encoding="utf-8"))
    for m in b2_man["modules"]:
        mdir = prestage_dir / "track_b2_modules" / m["module_id"]
        specs.append({
            "track": "track_b2_modules",
            "module_id": str(m["module_id"]),
            "repo": str(m["repo"]),
            "module_dir": str(mdir),
            "rust_ws_dir": str(mdir / "rust_ws"),
            "source_files": list(m["source_files"]),
            "target_symbols": list(m["target_symbols"]),
            "vector_count": int(m["vector_count"]),
            "max_new_tokens": 1536,
        })
    return specs


def ensure_ref_bins_runnable(prestage_dir: Path) -> dict[str, Any]:
    """Verify pre-compiled `ref_bin` runs on host glibc; rebuild cleanly if needed."""
    b1_bin = prestage_dir / "track_b1_cjson" / "cjson_ref_bin"
    proc = subprocess.run([str(b1_bin)], input="", text=True, capture_output=True)
    if proc.returncode == 0:
        return {"ref_bins_status": "precompiled_native_ok"}

    log(f"Pre-compiled ref_bin needs rebuild for host glibc ({proc.stderr.strip()[:140]})...")
    cjson_repo = prestage_dir / "repos" / "cJSON"
    subprocess.run(
        [
            "gcc", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{cjson_repo}",
            str(prestage_dir / "track_b1_cjson" / "cjson_ref_driver.c"),
            str(cjson_repo / "cJSON.c"),
            "-lm", "-o", str(b1_bin),
        ],
        check=True,
    )
    for mod_dir in sorted((prestage_dir / "track_b2_modules").iterdir()):
        if not mod_dir.is_dir() or not (mod_dir / "ref_driver.c").is_file():
            continue
        mid = mod_dir.name
        rbin = mod_dir / "ref_bin"
        if mid.startswith("expat_"):
            er = prestage_dir / "repos" / "libexpat" / "expat" / "lib"
            cmd = [
                "gcc", "-O2", "-DHAVE_EXPAT_CONFIG_H=0", "-DXML_GE=1",
                f"-I{er}", str(mod_dir / "ref_driver.c"), str(er / "xmltok.c"), "-lm", "-o", str(rbin),
            ]
        elif mid.startswith("lua_"):
            lr = prestage_dir / "repos" / "lua"
            lua_srcs = [str(p) for p in sorted(lr.glob("*.c")) if p.name not in ("lua.c", "luac.c", "onelua.c")]
            cmd = ["gcc", "-O2", f"-I{lr}", str(mod_dir / "ref_driver.c"), *lua_srcs, "-lm", "-o", str(rbin)]
        elif mid.startswith("redis_"):
            rr = prestage_dir / "repos" / "redis" / "src"
            extra = [str(rr / "sds.c"), str(rr / "zmalloc.c")] if "sds" in mid else [str(rr / "rax.c"), str(rr / "zmalloc.c")]
            extra = [p for p in extra if Path(p).is_file()]
            cmd = ["gcc", "-O2", f"-I{rr}", str(mod_dir / "ref_driver.c"), *extra, "-lm", "-o", str(rbin)]
        else:
            continue
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            log(f"  Warning: direct gcc rebuild failed for {mid}: {res.stderr[:200]}")
    return {"ref_bins_status": "rebuilt_for_host_glibc"}


def build_arm_workspace_copy(prestage_dir: Path, arm_root: Path) -> Path:
    """Create arm-isolated copy of workspaces + symlinks to `vendor/`, `vectors/`, `ref_bin`."""
    if arm_root.exists():
        shutil.rmtree(arm_root)
    arm_root.mkdir(parents=True, exist_ok=True)
    os.symlink((prestage_dir / "vendor").resolve(), arm_root / "vendor")

    b1_src = prestage_dir / "track_b1_cjson"
    b1_dst = arm_root / "track_b1_cjson"
    b1_dst.mkdir(parents=True, exist_ok=True)
    os.symlink((b1_src / "cjson_ref_bin").resolve(), b1_dst / "cjson_ref_bin")
    os.symlink((b1_src / "vectors").resolve(), b1_dst / "vectors")
    shutil.copytree(b1_src / "rust_ws", b1_dst / "rust_ws", ignore=shutil.ignore_patterns("target"))

    b2_src = prestage_dir / "track_b2_modules"
    b2_dst = arm_root / "track_b2_modules"
    b2_dst.mkdir(parents=True, exist_ok=True)
    for mdir in sorted(b2_src.iterdir()):
        if not mdir.is_dir() or not (mdir / "rust_ws").is_dir():
            continue
        dst_m = b2_dst / mdir.name
        dst_m.mkdir(parents=True, exist_ok=True)
        for fname in ("ref_bin", "vectors", "spec.json", "ref_driver.c"):
            sp = mdir / fname
            if sp.exists():
                os.symlink(sp.resolve(), dst_m / fname)
        shutil.copytree(mdir / "rust_ws", dst_m / "rust_ws", ignore=shutil.ignore_patterns("target"))
    return arm_root


def _read_stub_and_harness_contract(ws_dir: Path) -> tuple[str, str]:
    stub = (ws_dir / "translated_core" / "src" / "lib.rs").read_text(encoding="utf-8")
    harness = (ws_dir / "diff_harness" / "src" / "main.rs").read_text(encoding="utf-8")
    return stub, harness[:3600]


def _extract_diagnostic_chunks(stderr: str, max_chunks: int = 8, max_chunk_chars: int = 340) -> tuple[str, ...]:
    """Split rustc/clippy stderr into crisp actionable error/warning chunks with line numbers & help hints."""
    if not stderr or not stderr.strip():
        return ()
    blocks = re.split(r"(?m)(?=^(?:error(?:\[E\d+\])?:|warning:))", stderr.strip())
    chunks: list[str] = []
    for blk in blocks:
        s = blk.strip()
        if not s:
            continue
        if s.startswith(("error", "warning")):
            chunks.append(s[:max_chunk_chars].replace("\n", " | "))
    if not chunks:
        tail_lines = [ln.strip() for ln in stderr.strip().splitlines()[-8:] if ln.strip()]
        chunks = [ln[:max_chunk_chars] for ln in tail_lines]
    return tuple(chunks[:max_chunks])


def _extract_verified_idioms_and_contracts(
    rust_code: str,
    spec: dict[str, Any],
    ctx_blocks: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Deterministically extract verified Rust idioms and resolved C-macro contracts from a full-green module."""
    idioms: list[str] = []
    pub_fns = re.findall(r"pub\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)(?:\s*->\s*[^{\n]+)?", rust_code)
    for fn_sig in re.findall(r"pub\s+fn\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)(?:\s*->\s*[^{\n]+)?", rust_code)[:6]:
        idioms.append(f"verified_sig: {fn_sig.strip()}")
    if "wrapping_" in rust_code:
        idioms.append("uses safe wrapping integer arithmetic (wrapping_add/sub/mul)")
    if "checked_" in rust_code or "saturating_" in rust_code:
        idioms.append("uses overflow-safe checked/saturating arithmetic")
    if "&[u8]" in rust_code:
        idioms.append("uses safe &[u8] byte-slice cursor indexing")
    if "match " in rust_code:
        idioms.append("uses exhaustive pattern matching with clippy -D warnings clean")
    if not idioms:
        idioms.append(f"safe_rust_verified({', '.join(pub_fns[:4]) or spec['module_id']})")

    contracts: list[str] = [f"target_symbols={','.join(spec.get('target_symbols', [])[:8])}"]
    for b in ctx_blocks:
        if b.get("source_tag") == "macro_defs":
            for m in re.findall(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*.*)$", b.get("text", ""), re.MULTILINE)[:8]:
                contracts.append(f"#define {m.strip()[:100]}")
    return idioms[:10], contracts[:10]


def _build_arm3_instruction(
    spec: dict[str, Any],
    stub_rs: str,
    harness_excerpt: str,
    *,
    repair_delta: str | None = None,
    high_water_code: str | None = None,
    experience_notes: list[str] | None = None,
) -> str:
    syms = ", ".join(spec["target_symbols"])
    parts = [
        f"Task: Translate C module `{spec['module_id']}` (repo=`{spec['repo']}`, target symbols: {syms}) into 100% pure Safe Rust.",
        "MANDATORY RULES:",
        "1. Start the file with `#![forbid(unsafe_code)]`. ZERO `unsafe`, ZERO `extern \"C\"` FFI, ZERO external crates (std only).",
        "2. Preserve EVERY public type, enum, struct, method, and `pub fn` signature from the stub below EXACTLY.",
        "3. Match the C reference behavior BYTE-FOR-BYTE (all edge cases, integer wrapping/overflow, bit masks, UTF-8/hex/escape handling, error codes, offsets).",
        "4. Code MUST pass `cargo clippy -- -D warnings` with ZERO warnings (no unused vars/imports, idiomatic safe Rust).",
        "5. Output ONLY a single closed ```rust ... ``` code block containing the complete `translated_core/src/lib.rs` (do NOT edit diff_harness or Cargo.toml).",
        "",
        "--- REQUIRED PUBLIC API STUB (`translated_core/src/lib.rs`) ---",
        stub_rs.strip(),
        "",
        "--- DIFFERENTIAL HARNESS USAGE EXCERPT (READ-ONLY SPECIFICATION) ---",
        harness_excerpt.strip(),
    ]
    if experience_notes:
        parts.extend(["", "--- ROUTED TIER-2 `.kvlayer` VERIFIED EXPERIENCE PAGES ---"])
        parts.extend(experience_notes)
    if high_water_code:
        numbered = "\n".join(f"{i + 1:4d}: {ln}" for i, ln in enumerate(high_water_code.splitlines()[:400]))
        parts.extend(["", "--- HIGH-WATER MARK `translated_core/src/lib.rs` (PRESERVE WORKING LOGIC, APPLY TARGETED REPAIR) ---", numbered])
    if repair_delta:
        parts.extend(["", "--- TARGETED VERIFIER REPAIR DELTA ---", repair_delta.strip()])
    return "\n".join(parts)


def _compute_arm_comparison(arm3_summary: dict[str, Any], baseline_path: Path | None) -> dict[str, Any] | None:
    if baseline_path is None or not baseline_path.is_file():
        return None
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    pb = base.get("phase_b", base)
    a1 = pb.get("arm1_vanilla_flat", {}).get("summary", {}).get("overall")
    a2 = pb.get("arm2_kvhawk_26b", {}).get("summary", {}).get("overall")
    a3 = arm3_summary.get("overall", {})
    if not a1 or not a2:
        return None

    # Normalize Arm 1 / Arm 2 denominators to unified 2,652 if loading raw phase_b_results.json
    def _norm(s: dict[str, Any], mods: list[dict[str, Any]] | None) -> dict[str, Any]:
        out = dict(s)
        if int(out.get("vectors_total", 0)) != 2652 and mods:
            vp = sum(int(m.get("diff_passed", 0)) for m in mods)
            out["vectors_passed"] = vp
            out["vectors_total"] = 2652
            out["vector_pass_rate"] = round(vp / 2652.0, 4)
        return out

    a1n = _norm(a1, pb.get("arm1_vanilla_flat", {}).get("modules"))
    a2n = _norm(a2, pb.get("arm2_kvhawk_26b", {}).get("modules"))
    return {
        "arm1_vanilla_flat": {
            "forbid_unsafe_compile_passed": a1n.get("forbid_unsafe_compile_passed"),
            "clippy_passed": a1n.get("clippy_passed"),
            "pass_at_1": a1n.get("pass_at_1"),
            "pass_at_3": a1n.get("pass_at_3"),
            "vectors_passed": a1n.get("vectors_passed"),
            "vectors_total": a1n.get("vectors_total"),
            "vector_pass_rate": a1n.get("vector_pass_rate"),
            "median_paged_tokens": a1n.get("median_paged_tokens"),
            "max_peak_vram_gib": a1n.get("max_peak_vram_gib"),
        },
        "arm2_kvhawk_v040": {
            "forbid_unsafe_compile_passed": a2n.get("forbid_unsafe_compile_passed"),
            "clippy_passed": a2n.get("clippy_passed"),
            "pass_at_1": a2n.get("pass_at_1"),
            "pass_at_3": a2n.get("pass_at_3"),
            "vectors_passed": a2n.get("vectors_passed"),
            "vectors_total": a2n.get("vectors_total"),
            "vector_pass_rate": a2n.get("vector_pass_rate"),
            "median_paged_tokens": a2n.get("median_paged_tokens"),
            "max_peak_vram_gib": a2n.get("max_peak_vram_gib"),
        },
        "arm3_self_editing_v041": {
            "forbid_unsafe_compile_passed": a3.get("forbid_unsafe_compile_passed"),
            "clippy_passed": a3.get("clippy_passed"),
            "pass_at_1": a3.get("pass_at_1"),
            "pass_at_3": a3.get("pass_at_3"),
            "vectors_passed": a3.get("vectors_passed"),
            "vectors_total": a3.get("vectors_total"),
            "vector_pass_rate": a3.get("vector_pass_rate"),
            "median_paged_tokens": a3.get("median_paged_tokens"),
            "max_peak_vram_gib": a3.get("max_peak_vram_gib"),
        },
        "delta_arm3_vs_arm2": {
            "pass_at_3_delta": int(a3.get("pass_at_3", 0)) - int(a2n.get("pass_at_3", 0)),
            "vectors_passed_delta": int(a3.get("vectors_passed", 0)) - int(a2n.get("vectors_passed", 0)),
            "vector_pass_rate_delta": round(float(a3.get("vector_pass_rate", 0.0)) - float(a2n.get("vector_pass_rate", 0.0)), 4),
            "clippy_passed_delta": int(a3.get("clippy_passed", 0)) - int(a2n.get("clippy_passed", 0)),
            "compile_passed_delta": int(a3.get("forbid_unsafe_compile_passed", 0)) - int(a2n.get("forbid_unsafe_compile_passed", 0)),
        },
        "delta_arm3_vs_arm1": {
            "pass_at_3_delta": int(a3.get("pass_at_3", 0)) - int(a1n.get("pass_at_3", 0)),
            "vectors_passed_delta": int(a3.get("vectors_passed", 0)) - int(a1n.get("vectors_passed", 0)),
            "vector_pass_rate_delta": round(float(a3.get("vector_pass_rate", 0.0)) - float(a1n.get("vector_pass_rate", 0.0)), 4),
            "clippy_passed_delta": int(a3.get("clippy_passed", 0)) - int(a1n.get("clippy_passed", 0)),
            "compile_passed_delta": int(a3.get("forbid_unsafe_compile_passed", 0)) - int(a1n.get("forbid_unsafe_compile_passed", 0)),
        },
    }


def _write_checkpoint(
    out_dir: Path,
    blackboard: SharedKVLayerBlackboard,
    bandit: KVLayerBanditRouter,
    payload: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    bb_json = out_dir / "rusthawk_exp_blackboard.json"
    blackboard.save(bb_json)
    blackboard.save(out_dir / "rusthawk_exp.kvlayer")
    (out_dir / "bandit_router_state.json").write_text(json.dumps(bandit.to_dict(), indent=2) + "\n", encoding="utf-8")
    tmp = out_dir / "arm3_results.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_dir / "arm3_results.json")


def run_arm3_self_editing_kvhawk(
    engine: Any,
    specs: list[dict[str, Any]],
    prestage_dir: Path,
    kvimages_dir: Path,
    arm3_root: Path,
    shared_target_dir: Path,
    out_dir: Path,
    *,
    active_kv_budget: int = 8192,
    max_retries: int = 3,
    tenant_salt: str | None = None,
    max_wall_s: float = 2250.0,
    bandit_top_k: int = 2,
    twoptr_report: dict[str, Any] | None = None,
    baseline_json: Path | None = None,
    weight_sha_before: str = "",
    dry_run_cpu: bool = False,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    """Arm 3: Self-Editing `.kvlayer` + `(α, β, γ)` Monotonic Gate + Shared Blackboard + Bandit Router."""
    ws, mount_stats = mount_rusthawk_archive(kvimages_dir, mode="lexical")
    repos_root = prestage_dir / "repos"
    out_layers_dir = out_dir / "kvlayers"
    out_layers_dir.mkdir(parents=True, exist_ok=True)

    # Order Track B2 bottom-up topologically FIRST so verified idioms populate rusthawk_exp.kvlayer before cJSON!
    b1_specs = [s for s in specs if s["track"] == "track_b1_cjson"]
    b2_specs = compute_topological_module_order(ws, [s for s in specs if s["track"] == "track_b2_modules"])
    ordered_specs = b2_specs + b1_specs
    topo_order = [s["module_id"] for s in ordered_specs]
    log("ARM3 SELF-EDITING ORDER:", topo_order)

    # Initialize KVContextSession with pinned base .kvimage descriptors (recomputed_tokens == 0)
    kv_session = KVContextSession(
        session_id="rusthawk_arm3_v041",
        active_tail_tokens=["<bos>", "rusthawk_arm3_eval_tail"],
        tenant_salt=tenant_salt,
        workspace=ws,
    )
    for rname, rinfo in mount_stats.items():
        kv_session.register_kvimage(
            f"base::{rname}",
            [
                {
                    "block_id": f"kvimage::{rname}::root",
                    "text": f"// Pinned base .kvimage for {rname}: ref={rinfo['ref']} blocks={rinfo['blocks']}",
                    "metadata": dict(rinfo),
                }
            ],
            metadata={"repo": rname},
            tenant_salt=tenant_salt,
            pin_blocks=True,
        )

    # Initialize SharedKVLayerBlackboard + AlphaBlackboardPromoter + KVLayerBanditRouter
    blackboard = SharedKVLayerBlackboard(
        storage_path=out_dir / "rusthawk_exp.kvlayer",
        layer_name="rusthawk_exp.kvlayer",
        tenant_salt=tenant_salt,
    )
    bandit = KVLayerBanditRouter(policy="discounted_thompson", seed=42, discount_gamma=0.95)
    for repo_bucket in ("libexpat", "lua", "redis", "cJSON"):
        for pid, rec in SEED_EXPERIENCE_RECIPES.items():
            bandit.register_page(pid, context_bucket=repo_bucket, metadata={"kind": "seed", "title": rec["title"]})

    # Track global Arm 3 self-editing telemetry (optionally restored from --resume-from checkpoint!)
    results: list[dict[str, Any]] = []
    layers_committed: list[str] = []
    alpha_promotions: list[dict[str, Any]] = []
    regressions_prevented: list[dict[str, Any]] = []
    bandit_reward_curve: list[dict[str, Any]] = []
    total_gamma_rejections = 0
    total_beta_rollbacks = 0
    resumed_done_ids: set[str] = set()

    if resume_from is not None and resume_from.is_file():
        prev = json.loads(resume_from.read_text(encoding="utf-8"))
        prev_dir = resume_from.parent
        bb_prev_json = prev_dir / "rusthawk_exp_blackboard.json"
        bb_prev_dir = prev_dir / "rusthawk_exp.kvlayer"
        if bb_prev_json.is_file():
            blackboard = SharedKVLayerBlackboard.load(bb_prev_json, verify=True, tenant_salt=tenant_salt)
            blackboard.storage_path = out_dir / "rusthawk_exp.kvlayer"
        elif bb_prev_dir.is_dir():
            blackboard = SharedKVLayerBlackboard.load(bb_prev_dir, verify=True, tenant_salt=tenant_salt)
            blackboard.storage_path = out_dir / "rusthawk_exp.kvlayer"
        bandit_prev = prev_dir / "bandit_router_state.json"
        if bandit_prev.is_file():
            bandit = KVLayerBanditRouter.from_dict(json.loads(bandit_prev.read_text(encoding="utf-8")))
        results = [m for m in prev.get("modules", []) if not m.get("skipped_wall_cap")]
        resumed_done_ids = {str(m["module_id"]) for m in results}
        tel = prev.get("self_editing_telemetry", {})
        layers_committed = list(tel.get("kvlayers_committed", []))
        alpha_promotions = list(tel.get("alpha_promotions", []))
        regressions_prevented = list(tel.get("regressions_prevented", []))
        bandit_reward_curve = list(tel.get("bandit_reward_curve", []))
        total_gamma_rejections = int(tel.get("total_gamma_rejections", 0))
        total_beta_rollbacks = int(tel.get("total_beta_rollbacks", 0))
        if twoptr_report is None and prev.get("twoptr_gpu_bench"):
            twoptr_report = prev["twoptr_gpu_bench"]
        log(
            f"RESUMED from {resume_from}: completed={len(resumed_done_ids)}/{len(ordered_specs)} "
            f"blackboard_entries={len(blackboard)} gamma_rejects={total_gamma_rejections} "
            f"beta_rollbacks={total_beta_rollbacks}"
        )

    promoter = AlphaBlackboardPromoter(blackboard)
    early_stopped_wall = False
    t_arm3_start = time.perf_counter()

    def _build_payload(completed: bool, weight_sha_after: str = "") -> dict[str, Any]:
        # Always compute summary over ALL 19 specs so denominator stays strictly 2,652 even on partial checkpoints!
        done_ids = {r["module_id"] for r in results}
        full_rows = list(results)
        n_skipped = 0
        for sp in ordered_specs:
            if sp["module_id"] not in done_ids:
                n_skipped += 1
                full_rows.append({
                    "arm": "arm3_self_editing_v041",
                    "track": sp["track"],
                    "module_id": sp["module_id"],
                    "repo": sp["repo"],
                    "skipped_wall_cap": True,
                    "paged_tokens": 0,
                    "pass_at_1": False,
                    "pass_at_3": False,
                    "forbid_unsafe_compile_ok": False,
                    "clippy_ok": False,
                    "diff_passed": 0,
                    "diff_total": int(sp["vector_count"]),
                    "diff_pass_rate": 0.0,
                    "final_failure_category": "skipped_wall_cap",
                    "e2e_s": 0.0,
                    "peak_vram_gib": 0.0,
                    "attempts": [],
                })
        arm3_sum = summarize_rusthawk_arm(full_rows)
        if n_skipped > 0:
            arm3_sum["overall"]["failure_taxonomy"]["skipped_wall_cap"] = n_skipped
        comp = _compute_arm_comparison(arm3_sum, baseline_json)
        inv_now = kv_session.verify_invariants()
        return {
            "schema": "kvhawk.v041.arm3_self_editing_results.v1",
            "completed": completed,
            "early_stopped_wall_cap": early_stopped_wall,
            "modules_evaluated": len(results),
            "modules_total": len(ordered_specs),
            "dry_run_cpu": dry_run_cpu,
            "k_eq_v_mode": bool(getattr(engine, "k_eq_v_mode", True)),
            "tenant_salt_enabled": tenant_salt is not None,
            "weight_verification": {
                "weight_sha_before": weight_sha_before,
                "weight_sha_after": weight_sha_after if weight_sha_after else None,
                "weight_sha_match": (weight_sha_after == weight_sha_before) if weight_sha_after else None,
                "weight_updates": 0,
            },
            "twoptr_gpu_bench": twoptr_report,
            "arm3_summary": arm3_sum,
            "arm_comparison": comp,
            "self_editing_telemetry": {
                "kv_session_stats": kv_session.stats(),
                "kv_invariants_ok": inv_now.ok,
                "recomputed_tokens": inv_now.recomputed_tokens,
                "total_gamma_rejections": total_gamma_rejections,
                "total_beta_rollbacks": total_beta_rollbacks,
                "n_regressions_prevented": len(regressions_prevented),
                "regressions_prevented": regressions_prevented,
                "n_alpha_promotions": len(alpha_promotions),
                "alpha_promotions": alpha_promotions,
                "kvlayers_committed": layers_committed,
                "blackboard_n_entries": len(blackboard),
                "blackboard_sha256": blackboard.content_sha256,
                "bandit_policy": bandit.policy,
                "bandit_stats": bandit.stats(),
                "bandit_reward_curve": bandit_reward_curve,
            },
            "meta": {
                "mount_stats": mount_stats,
                "topological_order": topo_order,
                "active_kv_budget": active_kv_budget,
                "max_retries": max_retries,
                "max_wall_s": max_wall_s,
            },
            "modules": results,
            "elapsed_s": round(time.perf_counter() - t_arm3_start, 2),
        }

    for mod_idx, spec in enumerate(ordered_specs, 1):
        if spec["module_id"] in resumed_done_ids:
            log(f"  [Arm3 {mod_idx:02d}/{len(ordered_specs)}] {spec['module_id']} SKIP (already in --resume-from checkpoint)")
            continue
        elapsed_now = time.perf_counter() - t_arm3_start
        if elapsed_now >= max_wall_s:
            early_stopped_wall = True
            log(f"WALL-CLOCK GUARD triggered ({elapsed_now:.1f}s >= {max_wall_s:.1f}s) before {spec['module_id']}; saving clean checkpoint!")
            break

        mid = spec["module_id"]
        repo = spec["repo"]
        vec_total = int(spec["vector_count"])
        ws_dir = (
            (arm3_root / "track_b1_cjson" / "rust_ws")
            if spec["track"] == "track_b1_cjson"
            else (arm3_root / "track_b2_modules" / mid / "rust_ws")
        )
        stub_rs, harness_ex = _read_stub_and_harness_contract(ws_dir)

        ctx = retrieve_kvhawk_context_for_module(
            ws,
            spec,
            repos_root=repos_root,
            max_blocks=10,
            max_tokens_budget=4096,
            include_rust_layers=True,
            tenant_salt=tenant_salt,
        )
        base_blocks = list(ctx["blocks"])

        # Per-module scoped BetaMonotonicController backed by KVContextSession
        beta_ctrl = BetaMonotonicController(kv_session, module_id=mid, tenant_salt=tenant_salt)

        t_mod0 = time.perf_counter()
        repair_delta: str | None = None
        high_water_code: str | None = None
        best_vr: dict[str, Any] = {}
        best_code: str = stub_rs
        attempts_log: list[dict[str, Any]] = []
        pass_at_1 = False
        pass_at_3 = False
        peak_vram = 0.0
        paged_toks = 0
        mod_gamma_rejections = 0
        mod_rollbacks = 0
        mod_alpha_promoted = False

        for attempt in range(1, max_retries + 1):
            # 1. Bandit router selects top-k Tier-2 experience pages (seeds + live alpha-promoted blackboard entries)
            bb_entries = blackboard.list_entries(tenant_salt=tenant_salt)
            bb_by_id = {e.entry_id: e for e in bb_entries}
            candidate_pages = list(SEED_EXPERIENCE_RECIPES.keys()) + [e.entry_id for e in bb_entries]
            selected_pages = bandit.select_top_k(
                min(bandit_top_k, len(candidate_pages)),
                candidate_pages=candidate_pages,
                context_bucket=repo,
            )

            exp_blocks: list[dict[str, Any]] = []
            for pid in selected_pages:
                if pid in SEED_EXPERIENCE_RECIPES:
                    txt = SEED_EXPERIENCE_RECIPES[pid]["text"]
                    exp_blocks.append({"text": txt, "source_tag": "bandit_seed"})
                elif pid in bb_by_id:
                    ent = bb_by_id[pid]
                    summary_txt = (
                        f"// TIER-2 ALPHA-PROMOTED BLACKBOARD PAGE [{ent.entry_id}] from {ent.module_id} ({ent.domain})\n"
                        f"// Verified idioms: {'; '.join(ent.rust_idioms[:5])}\n"
                        f"// Resolved C contracts: {'; '.join(ent.c_contracts[:4])}\n"
                        f"// Excerpt:\n{ent.verified_code[:900]}\n"
                    )
                    exp_blocks.append({"text": summary_txt, "source_tag": "bandit_blackboard"})

            # 2. Multi-hop KV refinement on retry from mounted .kvimage
            cur_blocks = list(base_blocks)
            if attempt > 1 and repair_delta:
                extra_syms = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{3,32}\b", repair_delta)[:8]
                if extra_syms:
                    hop_res = ws.search(query=" ".join(extra_syms), top_k=2, namespace=repo, expand_graph=True)
                    for h in hop_res.get("hits", []):
                        txt = str(h.get("text", "")).strip()
                        if txt and all(txt[:120] not in b["text"] for b in cur_blocks):
                            cur_blocks.insert(0, {"text": f"// HOP-REFINED: {h.get('rel_path', '')}\n{txt}"})

            # Combine retrieved .kvimage blocks + compact bandit-routed Tier-2 pages
            # Keep retrieved C definitions + macro_defs highest-priority (at index 0..n so relevance-nearest preserves them!)
            # Avoid verbatim duplicating `exp_blocks` inside the instruction prompt; pass only a compact index header.
            all_blocks = cur_blocks + exp_blocks
            exp_header = [f"- Routed Tier-2 page: `{pid}` (mounted in `.kvlayer` archive above)" for pid in selected_pages]

            instr = _build_arm3_instruction(
                spec,
                stub_rs,
                harness_ex,
                repair_delta=repair_delta,
                high_water_code=high_water_code,
                experience_notes=exp_header if attempt == 1 else None,
            )
            q_prompt = f"\n--- END ARCHIVE ---\n{instr}"

            if dry_run_cpu:
                # Deterministic CPU dry-run stub exercising gamma fail, beta rollback, and alpha promotion
                dec_text, dec_paged, dec_ttft, dec_decode, dec_vram = engine.mock_generate(mid, attempt, stub_rs)
                cold_nvme_ms, page_in_ms = 0.0, 0.0
            else:
                dec = engine.page_and_decode(
                    all_blocks,
                    q_prompt,
                    active_kv_budget=active_kv_budget,
                    tail_sliding_window=True,
                    max_tail_tokens=1024,
                    max_new_tokens=int(spec["max_new_tokens"]),
                    stop_on_rust_fence=True,
                )
                dec_text = dec.text
                dec_paged = int(dec.paged_tokens)
                dec_ttft = float(dec.ttft_ms)
                dec_decode = float(dec.decode_ms)
                dec_vram = float(dec.peak_vram_gib)
                cold_nvme_ms = float(dec.cold_nvme_ms)
                page_in_ms = float(dec.page_in_ms)

            peak_vram = max(peak_vram, dec_vram)
            paged_toks = dec_paged

            # 3. PRE-WRITE γ SANITIZER GATE (BEFORE touching workspace lib.rs or .kvlayer!)
            gamma_v = gamma_sanitize_rust(dec_text, target_path="translated_core/src/lib.rs")
            if not gamma_v.ok:
                total_gamma_rejections += 1
                mod_gamma_rejections += 1
                cand = CandidateVerification(
                    attempt_id=f"att_{attempt}",
                    code=dec_text,
                    forbid_unsafe_ok=False,
                    cargo_check_ok=False,
                    diff_passed=0,
                    diff_total=vec_total,
                    clippy_ok=False,
                    target_path="translated_core/src/lib.rs",
                    metadata={"gamma_rejected_prewrite": True},
                )
                decision = beta_ctrl.evaluate_attempt(cand)
                reward = 0.0
                for pid in selected_pages:
                    bandit.update(pid, reward, context_bucket=repo)
                bandit_reward_curve.append({
                    "step": len(bandit_reward_curve) + 1,
                    "module_id": mid,
                    "repo": repo,
                    "attempt": attempt,
                    "selected_pages": selected_pages,
                    "reward": reward,
                    "event": "gamma_reject",
                    "violations": list(gamma_v.violations),
                })
                attempts_log.append({
                    "attempt": attempt,
                    "selected_pages": selected_pages,
                    "gamma_ok": False,
                    "gamma_violations": list(gamma_v.violations),
                    "beta_accepted": False,
                    "beta_rolled_back": False,
                    "repair_mode": decision.repair_mode,
                    "recomputed_tokens": decision.recomputed_tokens,
                    "bandit_reward": reward,
                    "paged_tokens": dec_paged,
                    "cold_nvme_ms": cold_nvme_ms,
                    "page_in_ms": page_in_ms,
                    "ttft_ms": dec_ttft,
                    "decode_ms": dec_decode,
                    "forbid_unsafe_ok": False,
                    "cargo_check_ok": False,
                    "cargo_clippy_ok": False,
                    "cargo_test_ok": False,
                    "diff_harness_ok": False,
                    "diff_passed": 0,
                    "diff_total": vec_total,
                    "diff_pass_rate": 0.0,
                    "failure_category": "rust_borrow_idiom_errors",
                })
                log(
                    f"  [Arm3 {mod_idx:02d}/{len(ordered_specs)}] {mid} att={attempt}/{max_retries}: "
                    f"GAMMA_REJECT violations={list(gamma_v.violations)} (workspace untouched, recomp=0)"
                )
                # Anchor next retry on high-water code if available, with gamma repair feedback
                high_water_code = beta_ctrl.best_code or None
                repair_delta = decision.repair_delta_prompt
                continue

            # 4. Write γ-sanitized Safe Rust to workspace and run EXTERNAL deterministic verifiers!
            sanitized_code = gamma_v.sanitized_code + "\n"
            (ws_dir / "translated_core" / "src" / "lib.rs").write_text(sanitized_code, encoding="utf-8")
            if dry_run_cpu:
                vr = engine.mock_verify(mid, attempt, vec_total)
            else:
                vr = verify_rust_workspace(ws_dir, shared_target_dir=shared_target_dir)

            att_total = int(vr.get("diff_total") or vec_total)
            att_passed = int(vr.get("diff_passed", 0))
            compiler_diags = _extract_diagnostic_chunks(str(vr.get("compiler_stderr", "")))
            clippy_diags = _extract_diagnostic_chunks(str(vr.get("clippy_stderr", "")))
            failing_vecs: list[dict[str, Any] | str] = list(vr.get("sample_mismatches") or [])
            if vr.get("cargo_check_ok") and not vr.get("diff_harness_ok") and int(vr.get("diff_total", 0)) == 0:
                panic_msg = str(vr.get("diff_stderr", "")).strip()[-600:]
                failing_vecs.append(
                    f"RUNTIME_PANIC_IN_DIFF_HARNESS (check integer overflow e.g. i64::MIN/-1, shift>=64, slice bounds): {panic_msg}"
                )

            prev_best_score = beta_ctrl.best_score
            cand = CandidateVerification(
                attempt_id=f"att_{attempt}",
                code=sanitized_code,
                forbid_unsafe_ok=bool(vr.get("forbid_unsafe_ok")),
                cargo_check_ok=bool(vr.get("cargo_check_ok")),
                diff_passed=att_passed,
                diff_total=att_total,
                clippy_ok=bool(vr.get("cargo_clippy_ok")),
                target_path="translated_core/src/lib.rs",
                compiler_diagnostics=compiler_diags,
                clippy_diagnostics=clippy_diags,
                failing_diff_vectors=tuple(failing_vecs[:8]),
                metadata={"cargo_test_ok": bool(vr.get("cargo_test_ok")), "failure_category": vr.get("failure_category")},
            )
            decision = beta_ctrl.evaluate_attempt(cand)
            assert decision.recomputed_tokens == 0, f"Invariant broken: recomputed_tokens={decision.recomputed_tokens}"

            if decision.improved:
                best_vr = vr
                best_code = sanitized_code
            elif decision.rolled_back:
                total_beta_rollbacks += 1
                mod_rollbacks += 1
                # Immediately restore high-water lib.rs on disk (matching O(1) .kvlayer rollback!)
                (ws_dir / "translated_core" / "src" / "lib.rs").write_text(best_code, encoding="utf-8")
                if prev_best_score is not None and decision.score.comparison_key() < prev_best_score.comparison_key():
                    regressions_prevented.append({
                        "module_id": mid,
                        "attempt": attempt,
                        "high_water_tuple": list(prev_best_score.as_tuple()),
                        "high_water_diff": f"{prev_best_score.diff_passed}/{prev_best_score.diff_total}",
                        "regressed_tuple": list(decision.score.as_tuple()),
                        "regressed_diff": f"{decision.score.diff_passed}/{decision.score.diff_total}",
                        "recomputed_tokens": decision.recomputed_tokens,
                    })

            # 5. Strict α Full-Green Promotion into SharedKVLayerBlackboard + workspace .kvlayer!
            alpha_promoted = False
            if vr.get("all_gates_passed") and decision.full_green:
                idioms, contracts = _extract_verified_idioms_and_contracts(best_code, spec, base_blocks)
                ares = promoter.promote(
                    mid,
                    cand,
                    rust_idioms=idioms,
                    c_contracts=contracts,
                    domain=repo,
                    metadata={"attempt": attempt, "diff_total": att_total},
                    tenant_salt=tenant_salt,
                )
                if ares.promoted and ares.entry is not None:
                    alpha_promoted = True
                    mod_alpha_promoted = True
                    bandit.register_page(
                        ares.entry.entry_id,
                        context_bucket=repo,
                        metadata={"kind": "alpha_promoted", "module_id": mid},
                    )
                    alpha_promotions.append({
                        "module_id": mid,
                        "repo": repo,
                        "attempt": attempt,
                        "entry_id": ares.entry.entry_id,
                        "entry_hash": ares.entry.entry_hash,
                        "n_idioms": len(idioms),
                        "n_contracts": len(contracts),
                    })
                try:
                    write_verified_rust_kvlayer(ws, mid, repo, best_code, layer_store_dir=out_layers_dir)
                    layers_committed.append(mid)
                except Exception as exc:
                    log(f"  Warning: workspace .kvlayer write-back failed for {mid}: {exc}")

            # 6. Non-parametric Bandit update strictly from dense (β, α) external verifier reward (0 weight updates!)
            reward = verifier_reward_from_verdict(
                forbid_unsafe_ok=bool(vr.get("forbid_unsafe_ok")),
                cargo_check_ok=bool(vr.get("cargo_check_ok")),
                diff_passed=att_passed,
                diff_total=att_total,
                clippy_ok=bool(vr.get("cargo_clippy_ok")),
                alpha_promoted=alpha_promoted,
            )
            for pid in selected_pages:
                bandit.update(pid, reward, context_bucket=repo)
            bandit_reward_curve.append({
                "step": len(bandit_reward_curve) + 1,
                "module_id": mid,
                "repo": repo,
                "attempt": attempt,
                "selected_pages": selected_pages,
                "reward": reward,
                "event": "alpha_promoted" if alpha_promoted else ("beta_rollback" if decision.rolled_back else "beta_commit"),
                "diff": f"{att_passed}/{att_total}",
                "clippy_ok": bool(vr.get("cargo_clippy_ok")),
            })

            attempts_log.append({
                "attempt": attempt,
                "selected_pages": selected_pages,
                "gamma_ok": True,
                "gamma_violations": [],
                "beta_accepted": decision.accepted,
                "beta_improved": decision.improved,
                "beta_rolled_back": decision.rolled_back,
                "repair_mode": decision.repair_mode,
                "recomputed_tokens": decision.recomputed_tokens,
                "alpha_promoted": alpha_promoted,
                "bandit_reward": reward,
                "paged_tokens": dec_paged,
                "cold_nvme_ms": cold_nvme_ms,
                "page_in_ms": page_in_ms,
                "ttft_ms": dec_ttft,
                "decode_ms": dec_decode,
                "forbid_unsafe_ok": bool(vr.get("forbid_unsafe_ok")),
                "cargo_check_ok": bool(vr.get("cargo_check_ok")),
                "cargo_clippy_ok": bool(vr.get("cargo_clippy_ok")),
                "cargo_test_ok": bool(vr.get("cargo_test_ok")),
                "diff_harness_ok": bool(vr.get("diff_harness_ok")),
                "diff_passed": att_passed,
                "diff_total": att_total,
                "diff_pass_rate": round(att_passed / max(1, att_total), 4),
                "failure_category": str(vr.get("failure_category", "unknown")),
            })

            status_tag = "ALPHA_PROMOTED" if alpha_promoted else ("BETA_ROLLBACK" if decision.rolled_back else "BETA_COMMIT")
            log(
                f"  [Arm3 {mod_idx:02d}/{len(ordered_specs)}] {mid} att={attempt}/{max_retries}: "
                f"chk={vr.get('cargo_check_ok')} clippy={vr.get('cargo_clippy_ok')} "
                f"diff={att_passed}/{att_total} {status_tag} mode={decision.repair_mode} "
                f"r={reward:.3f} paged={dec_paged}tok ttft={dec_ttft:.1f}ms"
            )

            if vr.get("all_gates_passed"):
                if attempt == 1:
                    pass_at_1 = True
                pass_at_3 = True
                break

            high_water_code = beta_ctrl.best_code if beta_ctrl.best_code else sanitized_code
            repair_delta = decision.repair_delta_prompt

        # Always leave highest-water verified Safe Rust on disk for this module and persist immediately
        # to out_dir/translated_crates so an outer timeout never loses an evaluated crate!
        (ws_dir / "translated_core" / "src" / "lib.rs").write_text(best_code, encoding="utf-8")
        per_mod_crates = out_dir / "translated_crates" / "arm3_self_editing"
        per_mod_crates.mkdir(parents=True, exist_ok=True)
        (per_mod_crates / f"{mid}_lib.rs").write_text(best_code, encoding="utf-8")
        true_total = int(best_vr.get("diff_total") or vec_total)
        best_passed = int(best_vr.get("diff_passed", 0))
        results.append({
            "arm": "arm3_self_editing_v041",
            "track": spec["track"],
            "module_id": mid,
            "repo": repo,
            "retrieved_blocks": ctx["n_blocks"],
            "rust_layer_hits": ctx["rust_layer_hits"],
            "retrieve_ms": ctx["retrieve_ms"],
            "paged_tokens": paged_toks,
            "pass_at_1": pass_at_1,
            "pass_at_3": pass_at_3,
            "forbid_unsafe_compile_ok": bool(best_vr.get("forbid_unsafe_ok") and best_vr.get("cargo_check_ok")),
            "clippy_ok": bool(best_vr.get("cargo_clippy_ok")),
            "diff_passed": best_passed,
            "diff_total": true_total,
            "diff_pass_rate": round(best_passed / max(1, true_total), 4),
            "final_failure_category": str(best_vr.get("failure_category", "rust_borrow_idiom_errors")),
            "gamma_rejections": mod_gamma_rejections,
            "beta_rollbacks": mod_rollbacks,
            "alpha_promoted": mod_alpha_promoted,
            "high_water_beta_score": beta_ctrl.best_score.to_dict() if beta_ctrl.best_score else None,
            "e2e_s": round(time.perf_counter() - t_mod0, 2),
            "peak_vram_gib": round(peak_vram, 3),
            "attempts": attempts_log,
        })

        # Checkpoint after EVERY module so zero progress can ever be lost!
        _write_checkpoint(out_dir, blackboard, bandit, _build_payload(completed=False))

    # Harvest ONLY actually-evaluated translated crates (never copy untouched stubs for wall-capped modules!)
    evaluated_ids = {str(r["module_id"]) for r in results}
    newly_evaluated_ids = evaluated_ids - resumed_done_ids
    harvest_crates = out_dir / "translated_crates" / "arm3_self_editing"
    harvest_crates.mkdir(parents=True, exist_ok=True)
    if resume_from is not None:
        prev_crates = resume_from.parent / "translated_crates" / "arm3_self_editing"
        if prev_crates.is_dir():
            for rs_file in sorted(prev_crates.glob("*.rs")):
                dst_rs = harvest_crates / rs_file.name
                if rs_file.resolve() != dst_rs.resolve():
                    shutil.copy2(rs_file, dst_rs)
    b1_lib = arm3_root / "track_b1_cjson" / "rust_ws" / "translated_core" / "src" / "lib.rs"
    if "cjson_core" in newly_evaluated_ids and b1_lib.is_file():
        shutil.copy2(b1_lib, harvest_crates / "cjson_core_lib.rs")
    for m in ordered_specs:
        if m["track"] == "track_b2_modules":
            mid = m["module_id"]
            if mid not in newly_evaluated_ids:
                continue
            src_rs = arm3_root / "track_b2_modules" / mid / "rust_ws" / "translated_core" / "src" / "lib.rs"
            if src_rs.is_file():
                shutil.copy2(src_rs, harvest_crates / f"{mid}_lib.rs")

    weight_sha_after = weight_sha_before if dry_run_cpu else compute_model_weight_sha256(engine.model)
    if weight_sha_before and weight_sha_after != weight_sha_before:
        raise AssertionError(
            f"FROZEN WEIGHT INVARIANT VIOLATED: before={weight_sha_before} != after={weight_sha_after}"
        )

    final_payload = _build_payload(completed=not early_stopped_wall, weight_sha_after=weight_sha_after)
    _write_checkpoint(out_dir, blackboard, bandit, final_payload)
    log("ARM 3 SUMMARY:", json.dumps(final_payload["arm3_summary"]["overall"]))
    if final_payload.get("arm_comparison"):
        log("ARM 1 vs 2 vs 3 COMPARISON:", json.dumps(final_payload["arm_comparison"]))
    return final_payload


class _DryRunMockEngine:
    """Zero-CU CPU dry-run engine simulating γ violation, β regression/rollback, and α promotion."""

    k_eq_v_mode = True

    def mock_generate(self, module_id: str, attempt: int, stub_rs: str) -> tuple[str, int, float, float, float]:
        if module_id.startswith("expat_01") and attempt == 1:
            return f"```rust\n#![forbid(unsafe_code)]\npub fn ok_mod() -> u32 {{ 42u32.wrapping_add(1) }}\n```", 3200, 12.0, 25.0, 0.0
        if module_id.startswith("lua_02"):
            if attempt == 1:
                return "```rust\n#![forbid(unsafe_code)]\npub fn lua_ok() -> u32 { 80 }\n```", 3400, 14.0, 30.0, 0.0
            if attempt == 2:
                return "```rust\n#![forbid(unsafe_code)]\npub fn lua_regressed() -> u32 { 5 }\n```", 3500, 15.0, 31.0, 0.0
            return "```rust\n#![forbid(unsafe_code)]\npub fn lua_fixed() -> u32 { 80 }\n```", 3500, 15.0, 31.0, 0.0
        if module_id.startswith("redis_03") and attempt == 1:
            # Deliberate gamma violation (unsafe block + unclosed fence)
            return "```rust\nunsafe { core::ptr::null::<u8>() }\n", 3300, 13.0, 20.0, 0.0
        return f"```rust\n#![forbid(unsafe_code)]\n{stub_rs}\n```", 3100, 11.0, 22.0, 0.0

    def mock_verify(self, module_id: str, attempt: int, vec_total: int) -> dict[str, Any]:
        if module_id.startswith("expat_01"):
            return {
                "forbid_unsafe_ok": True, "cargo_check_ok": True, "cargo_clippy_ok": True,
                "cargo_test_ok": True, "diff_harness_ok": True, "all_gates_passed": True,
                "diff_passed": vec_total, "diff_total": vec_total, "failure_category": "passed",
                "compiler_stderr": "", "clippy_stderr": "", "diff_stderr": "", "sample_mismatches": [],
            }
        if module_id.startswith("lua_02"):
            if attempt == 1:
                return {
                    "forbid_unsafe_ok": True, "cargo_check_ok": True, "cargo_clippy_ok": False,
                    "cargo_test_ok": True, "diff_harness_ok": True, "all_gates_passed": False,
                    "diff_passed": vec_total, "diff_total": vec_total, "failure_category": "rust_borrow_idiom_errors",
                    "compiler_stderr": "", "clippy_stderr": "error: needless `return` statement", "diff_stderr": "", "sample_mismatches": [],
                }
            if attempt == 2:
                return {
                    "forbid_unsafe_ok": True, "cargo_check_ok": True, "cargo_clippy_ok": False,
                    "cargo_test_ok": True, "diff_harness_ok": False, "all_gates_passed": False,
                    "diff_passed": 5, "diff_total": vec_total, "failure_category": "c_context_semantic_errors",
                    "compiler_stderr": "", "clippy_stderr": "", "diff_stderr": "",
                    "sample_mismatches": [{"id": "v0", "expected": "ok", "actual": "bad"}],
                }
            return {
                "forbid_unsafe_ok": True, "cargo_check_ok": True, "cargo_clippy_ok": True,
                "cargo_test_ok": True, "diff_harness_ok": True, "all_gates_passed": True,
                "diff_passed": vec_total, "diff_total": vec_total, "failure_category": "passed",
                "compiler_stderr": "", "clippy_stderr": "", "diff_stderr": "", "sample_mismatches": [],
            }
        return {
            "forbid_unsafe_ok": True, "cargo_check_ok": True, "cargo_clippy_ok": True,
            "cargo_test_ok": True, "diff_harness_ok": False, "all_gates_passed": False,
            "diff_passed": min(10, vec_total), "diff_total": vec_total, "failure_category": "c_context_semantic_errors",
            "compiler_stderr": "", "clippy_stderr": "", "diff_stderr": "",
            "sample_mismatches": [{"id": "v0", "expected": "c_val", "actual": "stub"}],
        }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="KVHawk v0.4.1 Silicon Proof #1: Native sm_120 Two-Pointer Swap + Arm 3 Self-Editing `.kvlayer` Eval."
    )
    ap.add_argument("--model-id", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--prestage-dir", type=Path, default=None)
    ap.add_argument("--kvimages-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nvme-dir", type=Path, default=Path("/tmp/kvhawk_arm3_nvme"))
    ap.add_argument("--phase-b-baseline-json", type=Path, default=None)
    ap.add_argument("--k-eq-v-mode", action="store_true", default=True)
    ap.add_argument("--no-k-eq-v-mode", dest="k_eq_v_mode", action="store_false")
    ap.add_argument("--active-kv-budget", type=int, default=8192)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--max-wall-s", type=float, default=2250.0)
    ap.add_argument("--tenant-salt", type=str, default=None)
    ap.add_argument("--resume-from", type=Path, default=None, help="Resume from a prior partial arm3_results.json checkpoint.")
    ap.add_argument("--run-twoptr-gpu-bench", action="store_true", help="Run Part 1A native GPU two-pointer benchmark.")
    ap.add_argument("--twoptr-only", action="store_true", help="Run ONLY Part 1A two-pointer GPU benchmark and exit.")
    ap.add_argument("--dry-run-cpu", action="store_true", help="Run 0-CU CPU dry-run of Part 1B orchestration (zero torch).")
    return ap


def main() -> None:
    global LOG_PATH
    args = build_arg_parser().parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    LOG_PATH = args.out_dir / "arm3.log"

    log("=== KVHAWK v0.4.1 SILICON PROOF #1: TWO-POINTER SWAP + ARM 3 SELF-EDITING `.kvlayer` ===")

    twoptr_report: dict[str, Any] | None = None
    if (args.run_twoptr_gpu_bench or args.twoptr_only) and not args.dry_run_cpu:
        twoptr_report = run_twoptr_gpu_bench(args.out_dir / "twoptr_gpu_results.json")
        if args.twoptr_only:
            log("Part 1A (--twoptr-only) complete.")
            return

    if args.prestage_dir is None or args.kvimages_dir is None:
        raise ValueError("--prestage-dir and --kvimages-dir are required for Part 1B Arm 3 evaluation.")

    specs = load_all_module_specs(args.prestage_dir)
    arm3_root = build_arm_workspace_copy(args.prestage_dir, Path("/tmp/rusthawk_arm3_ws"))
    shared_target = Path("/tmp/rusthawk_arm3_shared_target")

    if args.dry_run_cpu:
        log("Running 0-CU CPU dry-run of Arm 3 self-editing orchestration (zero torch/GPU)...")
        engine: Any = _DryRunMockEngine()
        weight_sha_before = "dry_run_cpu_zero_weights"
    else:
        import torch
        from transformers import AutoTokenizer

        from kvhawk import fused_rope_paging as FRP
        from kvhawk.gemma4_26b_engine import load_gemma4_26b_text_only, patch_gemma4_moe_fast_decode
        from run_phase_a_26b import Gemma4_26B_KVHawkEngine

        ref_status = ensure_ref_bins_runnable(args.prestage_dir)
        log("REF_BINS CHECK:", json.dumps(ref_status))

        tk = AutoTokenizer.from_pretrained(args.model_id)
        model, _geom = load_gemma4_26b_text_only(args.model_id, dtype=torch.bfloat16)
        for p in model.parameters():
            p.requires_grad_(False)
        n_fast = patch_gemma4_moe_fast_decode(model)
        weight_sha_before = compute_model_weight_sha256(model)
        log(
            f"Loaded 100% FROZEN 26B-A4B ({args.model_id}), k_eq_v_mode={args.k_eq_v_mode}, "
            f"moe_fast_c1_layers={n_fast}, weight_sha256={weight_sha_before[:16]}..."
        )

        engine = Gemma4_26B_KVHawkEngine(
            model, tk, args.nvme_dir, k_eq_v_mode=args.k_eq_v_mode, tenant_salt=args.tenant_salt, max_cache_tokens=16384
        )
        FRP.warmup_fixed_bucket_triton_kernels(
            model, engine.hdr_kv, engine.global_lis, engine.codecs, engine.persistent_cache,
            buckets=(4096, 8192), use_bf16_dot=False, k_eq_v_mode=args.k_eq_v_mode,
        )

    res = run_arm3_self_editing_kvhawk(
        engine,
        specs,
        args.prestage_dir,
        args.kvimages_dir,
        arm3_root,
        shared_target,
        args.out_dir,
        active_kv_budget=args.active_kv_budget,
        max_retries=args.max_retries,
        tenant_salt=args.tenant_salt,
        max_wall_s=args.max_wall_s,
        twoptr_report=twoptr_report,
        baseline_json=args.phase_b_baseline_json,
        weight_sha_before=weight_sha_before,
        dry_run_cpu=args.dry_run_cpu,
        resume_from=args.resume_from,
    )
    log(
        f"ARM 3 DONE | modules={res['modules_evaluated']}/{res['modules_total']} | "
        f"pass@3={res['arm3_summary']['overall']['pass_at_3']}/19 | "
        f"vectors={res['arm3_summary']['overall']['vectors_passed']}/{res['arm3_summary']['overall']['vectors_total']} | "
        f"rollbacks={res['self_editing_telemetry']['total_beta_rollbacks']} | "
        f"gamma_rejects={res['self_editing_telemetry']['total_gamma_rejections']} | "
        f"alpha_promoted={res['self_editing_telemetry']['n_alpha_promotions']} | "
        f"weight_sha_match={res['weight_verification']['weight_sha_match']}"
    )


if __name__ == "__main__":
    main()
