#!/usr/bin/env python3
"""KVHawk v1.2.0 Live GPU Kernel Shootout: `Hopper-4bit-KV` (KVH-027)
Warp-Specialized Producer/Consumer Pipelining & Register-Fed Tensor-Core 3-Bit / 4-Bit Decode.

Head-to-head on Ergo_NoPE_D128 (H_q=32/64, H_kv=8, D=128) & Gemma4_NoPE_D256/D512
across B in {1, 8} and S in {16384, 32768, 65536, 131072} comparing:
  1. PyTorch CUTLASS/Flash BF16 SDPA (`enable_gqa=True`)
  2. KVHawk `762f799` `triton_nope_3bit_flashdecode` (`lo48/hi48` uint64 + cubic baseline)
  3. NEW `KVH-027` Pure-uint32 `4x24` ZP-Factored Tensor-Core 3-Bit Decode
  4. NEW `KVH-027` Contiguous-Nibble ZP-Factored Tensor-Core 4-Bit Decode (TMA/warp-spec on SM90+)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _PARENTS[2] if len(_PARENTS) > 2 else _PARENTS[-1]
for candidate in (REPO_ROOT / "src", Path("/tmp/kvhawk_src")):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from kvhawk.triton_hopper_warp_kv import (  # noqa: E402
    HOPPER_WARP_KV_SCHEMA,
    analyze_roofline,
    dequantize_3bit_affine_torch,
    dequantize_4bit_affine_torch,
    hopper_warp_3bit_decode,
    hopper_warp_4bit_decode,
    kv_bytes_per_token,
    quantize_3bit_affine_torch,
    quantize_4bit_affine_torch,
    resolve_gpu_profile,
)
from kvhawk.triton_nope_3bit_flashdecode import (  # noqa: E402
    fused_nope_3bit_flashdecode,
    quantize_3bit_cubic_torch,
)


def _cuda_time_us(fn, warmup: int = 12, iters: int = 60) -> float:
    """Steady-state CUDA event timing in microseconds (standard do_bench protocol)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) * 1000.0 / float(iters))


def _sdpa_bf16(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    try:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale, enable_gqa=True)
    except TypeError:
        n_rep = q.shape[1] // k.shape[1]
        return F.scaled_dot_product_attention(
            q, k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1), is_causal=False, scale=scale
        )


def _reference_attention_fp32(q: torch.Tensor, k_dq: torch.Tensor, v_dq: torch.Tensor, scale: float) -> torch.Tensor:
    b, h_q, _, d = q.shape
    h_kv = k_dq.shape[1]
    n_rep = h_q // h_kv
    qf = q.float().view(b, h_kv, n_rep, d)
    scores = torch.einsum("bhgd,bhsd->bhgs", qf, k_dq.float()) * scale
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhgs,bhsd->bhgd", probs, v_dq.float())
    return out.reshape(b, h_q, 1, d)


def _cosine_and_max_err(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    max_err = float((af - bf).abs().max().item())
    return cos, max_err


def run_ablation(gpu_name: str, peak_hbm_gbs: float) -> list[dict[str, Any]]:
    """Sweep tile/stage/warp/split/TMA configs on Ergo_NoPE_B1_D128 S=65536."""
    dev = torch.device("cuda")
    torch.manual_seed(7)
    b, h_q, h_kv, s, d = 1, 32, 8, 65536, 128
    scale = 1.0 / math.sqrt(d)
    q = torch.randn((b, h_q, 1, d), device=dev, dtype=torch.bfloat16)
    k = torch.randn((b, h_kv, s, d), device=dev, dtype=torch.bfloat16)
    v = torch.randn((b, h_kv, s, d), device=dev, dtype=torch.bfloat16)

    k4_p, k4_s = quantize_4bit_affine_torch(k)
    v4_p, v4_s = quantize_4bit_affine_torch(v)
    k3_p, k3_s = quantize_3bit_affine_torch(k)
    v3_p, v3_s = quantize_3bit_affine_torch(v)

    bytes_4b = float(b * s * kv_bytes_per_token(d, h_kv, bits=4))
    bytes_3b = float(b * s * kv_bytes_per_token(d, h_kv, bits=3))

    cc_major, _ = torch.cuda.get_device_capability()
    results: list[dict[str, Any]] = []

    sweep_4b = [
        (64, 4, 2, 16, False, False),
        (64, 4, 3, 16, False, False),
        (64, 4, 4, 32, False, False),
        (128, 4, 3, 32, False, False),
        (128, 8, 4, 32, False, False),
        (128, 4, 4, 64, False, False),
    ]
    if cc_major >= 9:
        sweep_4b.extend([
            (64, 4, 3, 32, True, False),
            (128, 4, 4, 32, True, False),
            (128, 8, 4, 32, True, True),
            (64, 4, 4, 32, True, True),
        ])

    print("\n--- KVH-027 4-Bit Ablation (Ergo B=1, H_q=32, H_kv=8, D=128, S=65536) ---")
    for bn, nw, ns, nsp, tma, ws in sweep_4b:
        scratch: dict[str, Any] = {}
        try:
            us = _cuda_time_us(
                lambda: hopper_warp_4bit_decode(
                    q, k4_p, k4_s, v4_p, v4_s,
                    scale=scale, block_n=bn, num_warps=nw, num_stages=ns,
                    num_splits=nsp, use_tma=tma, warp_specialize=ws, scratch=scratch,
                ),
                warmup=6,
                iters=30,
            )
            bw = bytes_4b / (us * 1e-6) / 1e9
            util = 100.0 * bw / peak_hbm_gbs
            row = {
                "bits": 4, "block_n": bn, "num_warps": nw, "num_stages": ns,
                "num_splits": nsp, "use_tma": tma, "warp_specialize": ws,
                "us": round(us, 2), "bw_gbs": round(bw, 1), "hbm_util_pct": round(util, 2),
            }
            results.append(row)
            print(f"  4b BN={bn:3d} W={nw} ST={ns} SP={nsp:2d} TMA={int(tma)} WS={int(ws)} -> {us:6.2f} us | {bw:6.1f} GB/s ({util:5.1f}% HBM)")
        except Exception as exc:
            print(f"  4b BN={bn:3d} W={nw} ST={ns} SP={nsp:2d} TMA={int(tma)} WS={int(ws)} -> SKIP ({type(exc).__name__}: {str(exc)[:80]})")

    sweep_3b = [
        (64, 4, 2, 16, False),
        (64, 4, 3, 32, False),
        (64, 4, 4, 32, False),
        (128, 4, 3, 32, False),
        (128, 8, 4, 32, False),
        (64, 4, 4, 64, False),
    ]
    if cc_major >= 9:
        sweep_3b.extend([
            (64, 4, 4, 32, True),
            (128, 8, 4, 32, True),
        ])

    print("\n--- KVH-027 3-Bit Ablation (Ergo B=1, H_q=32, H_kv=8, D=128, S=65536) ---")
    for bn, nw, ns, nsp, ws in sweep_3b:
        scratch = {}
        try:
            us = _cuda_time_us(
                lambda: hopper_warp_3bit_decode(
                    q, k3_p, k3_s, v3_p, v3_s,
                    scale=scale, block_n=bn, num_warps=nw, num_stages=ns,
                    num_splits=nsp, warp_specialize=ws, scratch=scratch,
                ),
                warmup=6,
                iters=30,
            )
            bw = bytes_3b / (us * 1e-6) / 1e9
            util = 100.0 * bw / peak_hbm_gbs
            row = {
                "bits": 3, "block_n": bn, "num_warps": nw, "num_stages": ns,
                "num_splits": nsp, "use_tma": False, "warp_specialize": ws,
                "us": round(us, 2), "bw_gbs": round(bw, 1), "hbm_util_pct": round(util, 2),
            }
            results.append(row)
            print(f"  3b BN={bn:3d} W={nw} ST={ns} SP={nsp:2d} WS={int(ws)} -> {us:6.2f} us | {bw:6.1f} GB/s ({util:5.1f}% HBM)")
        except Exception as exc:
            print(f"  3b BN={bn:3d} W={nw} ST={ns} SP={nsp:2d} WS={int(ws)} -> SKIP ({type(exc).__name__}: {str(exc)[:80]})")

    del q, k, v, k4_p, k4_s, v4_p, v4_s, k3_p, k3_s, v3_p, v3_s
    gc.collect()
    torch.cuda.empty_cache()
    return results


def run_shootout(best_4b: dict[str, Any] | None, best_3b: dict[str, Any] | None) -> dict[str, Any]:
    """Run full head-to-head shootout across Ergo D=128 and Gemma-4 D=256/512."""
    import triton

    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(dev)
    cc = torch.cuda.get_device_capability(dev)
    vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024**3)
    prof = resolve_gpu_profile(gpu_name)
    peak_hbm = prof.peak_hbm_gbs

    print("=" * 88)
    print(f"KVHawk v1.2.0 `Hopper-4bit-KV` (KVH-027) Live GPU Shootout")
    print(f"GPU: {gpu_name} (SM{cc[0]}{cc[1]}, {vram_gb:.1f} GB, peak HBM={peak_hbm:.0f} GB/s)")
    print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | Triton {triton.__version__}")
    print("=" * 88)

    # Pick tuned D=128 params from ablation if available
    t4_bn = best_4b["block_n"] if best_4b else None
    t4_nw = best_4b["num_warps"] if best_4b else None
    t4_ns = best_4b["num_stages"] if best_4b else None
    t4_tma = best_4b["use_tma"] if best_4b else None
    t4_ws = best_4b["warp_specialize"] if best_4b else None

    t3_bn = best_3b["block_n"] if best_3b else None
    t3_nw = best_3b["num_warps"] if best_3b else None
    t3_ns = best_3b["num_stages"] if best_3b else None
    t3_ws = best_3b["warp_specialize"] if best_3b else None

    b8_s_list = [16384, 32768, 65536, 131072] if vram_gb >= 32.0 else [16384, 32768, 65536]
    configs = [
        {"name": "Ergo_NoPE_B1_D128", "B": 1, "H_q": 32, "H_kv": 8, "D": 128, "S_list": [16384, 32768, 65536, 131072]},
        {"name": "Ergo_NoPE_B8_D128", "B": 8, "H_q": 32, "H_kv": 8, "D": 128, "S_list": b8_s_list},
        {"name": "Ergo64_NoPE_B1_D128", "B": 1, "H_q": 64, "H_kv": 8, "D": 128, "S_list": [16384, 65536, 131072]},
        {"name": "Gemma4_NoPE_B1_D256", "B": 1, "H_q": 16, "H_kv": 8, "D": 256, "S_list": [16384, 65536, 131072]},
        {"name": "Gemma4_NoPE_B1_D512", "B": 1, "H_q": 16, "H_kv": 4, "D": 512, "S_list": [16384, 65536]},
    ]

    torch.manual_seed(42)
    rows: list[dict[str, Any]] = []

    for cfg in configs:
        b, h_q, h_kv, d = cfg["B"], cfg["H_q"], cfg["H_kv"], cfg["D"]
        scale = 1.0 / math.sqrt(d)
        for s in cfg["S_list"]:
            q = torch.randn((b, h_q, 1, d), device=dev, dtype=torch.bfloat16)
            k = torch.randn((b, h_kv, s, d), device=dev, dtype=torch.bfloat16)
            v = torch.randn((b, h_kv, s, d), device=dev, dtype=torch.bfloat16)

            # Quantize for all 3 quantized arms
            k762_p, k762_s = quantize_3bit_cubic_torch(k)
            v762_p, v762_s = quantize_3bit_cubic_torch(v)
            k3_p, k3_s = quantize_3bit_affine_torch(k)
            v3_p, v3_s = quantize_3bit_affine_torch(v)
            k4_p, k4_s = quantize_4bit_affine_torch(k)
            v4_p, v4_s = quantize_4bit_affine_torch(v)

            sc_762: dict[str, Any] = {}
            sc_3b: dict[str, Any] = {}
            sc_4b: dict[str, Any] = {}

            # Parity check (on slice if B*S huge to avoid OOM in einsum)
            parity_s = min(s, 4096)
            with torch.no_grad():
                out_4b_p = hopper_warp_4bit_decode(
                    q[:1], k4_p[:1, :, :parity_s], k4_s[:1, :, :parity_s],
                    v4_p[:1, :, :parity_s], v4_s[:1, :, :parity_s], scale=scale,
                )
                ref_4b = _reference_attention_fp32(
                    q[:1],
                    dequantize_4bit_affine_torch(k4_p[:1, :, :parity_s], k4_s[:1, :, :parity_s]),
                    dequantize_4bit_affine_torch(v4_p[:1, :, :parity_s], v4_s[:1, :, :parity_s]),
                    scale,
                )
                cos_4b, err_4b = _cosine_and_max_err(out_4b_p, ref_4b)

                out_3b_p = hopper_warp_3bit_decode(
                    q[:1], k3_p[:1, :, :parity_s], k3_s[:1, :, :parity_s],
                    v3_p[:1, :, :parity_s], v3_s[:1, :, :parity_s], scale=scale,
                )
                ref_3b = _reference_attention_fp32(
                    q[:1],
                    dequantize_3bit_affine_torch(k3_p[:1, :, :parity_s], k3_s[:1, :, :parity_s]),
                    dequantize_3bit_affine_torch(v3_p[:1, :, :parity_s], v3_s[:1, :, :parity_s]),
                    scale,
                )
                cos_3b, err_3b = _cosine_and_max_err(out_3b_p, ref_3b)
            del out_4b_p, ref_4b, out_3b_p, ref_3b

            # Time all 4 arms
            iters = 50 if (b * s <= 131072) else 25
            bf16_us = _cuda_time_us(lambda: _sdpa_bf16(q, k, v, scale), warmup=10, iters=iters)
            k762_us = _cuda_time_us(
                lambda: fused_nope_3bit_flashdecode(q, k762_p, k762_s, v762_p, v762_s, scale=scale, scratch=sc_762),
                warmup=10, iters=iters,
            )

            kw_3b = {"scale": scale, "scratch": sc_3b}
            kw_4b = {"scale": scale, "scratch": sc_4b}
            if d == 128 and t3_bn is not None:
                kw_3b.update({"block_n": t3_bn, "num_warps": t3_nw, "num_stages": t3_ns, "warp_specialize": t3_ws})
            if d == 128 and t4_bn is not None:
                kw_4b.update({"block_n": t4_bn, "num_warps": t4_nw, "num_stages": t4_ns, "use_tma": t4_tma, "warp_specialize": t4_ws})

            kvh3_us = _cuda_time_us(lambda: hopper_warp_3bit_decode(q, k3_p, k3_s, v3_p, v3_s, **kw_3b), warmup=10, iters=iters)
            kvh4_us = _cuda_time_us(lambda: hopper_warp_4bit_decode(q, k4_p, k4_s, v4_p, v4_s, **kw_4b), warmup=10, iters=iters)

            bytes_bf16 = float(b * s * kv_bytes_per_token(d, h_kv, bits=16))
            bytes_3b = float(b * s * kv_bytes_per_token(d, h_kv, bits=3))
            bytes_4b = float(b * s * kv_bytes_per_token(d, h_kv, bits=4))

            bw_bf16 = bytes_bf16 / (bf16_us * 1e-6) / 1e9
            bw_762 = bytes_3b / (k762_us * 1e-6) / 1e9
            bw_kvh3 = bytes_3b / (kvh3_us * 1e-6) / 1e9
            bw_kvh4 = bytes_4b / (kvh4_us * 1e-6) / 1e9

            row = {
                "profile": cfg["name"],
                "B": b, "H_q": h_q, "H_kv": h_kv, "D": d, "S": s,
                "bf16_sdpa_us": round(bf16_us, 2),
                "k762_3bit_us": round(k762_us, 2),
                "kvh027_3bit_us": round(kvh3_us, 2),
                "kvh027_4bit_us": round(kvh4_us, 2),
                "bf16_bw_gbs": round(bw_bf16, 1),
                "k762_3bit_bw_gbs": round(bw_762, 1),
                "kvh027_3bit_bw_gbs": round(bw_kvh3, 1),
                "kvh027_3bit_hbm_pct": round(100.0 * bw_kvh3 / peak_hbm, 2),
                "kvh027_4bit_bw_gbs": round(bw_kvh4, 1),
                "kvh027_4bit_hbm_pct": round(100.0 * bw_kvh4 / peak_hbm, 2),
                "kvh027_3bit_vs_bf16": round(bf16_us / kvh3_us, 3),
                "kvh027_3bit_vs_762": round(k762_us / kvh3_us, 3),
                "kvh027_4bit_vs_bf16": round(bf16_us / kvh4_us, 3),
                "kvh027_4bit_vs_762": round(k762_us / kvh4_us, 3),
                "parity_3bit_cos": round(cos_3b, 6),
                "parity_3bit_max_err": round(err_3b, 6),
                "parity_4bit_cos": round(cos_4b, 6),
                "parity_4bit_max_err": round(err_4b, 6),
            }
            rows.append(row)
            print(
                f"{cfg['name']:20s} S={s:6d} | BF16={bf16_us:7.1f}us | 762={k762_us:6.1f}us ({bw_762:5.1f}GB/s) | "
                f"KVH3={kvh3_us:6.1f}us ({bw_kvh3:5.1f}GB/s, {row['kvh027_3bit_hbm_pct']:4.1f}%, {row['kvh027_3bit_vs_bf16']:.2f}x BF16, {row['kvh027_3bit_vs_762']:.2f}x 762) | "
                f"KVH4={kvh4_us:6.1f}us ({bw_kvh4:5.1f}GB/s, {row['kvh027_4bit_hbm_pct']:4.1f}%, {row['kvh027_4bit_vs_bf16']:.2f}x BF16, {row['kvh027_4bit_vs_762']:.2f}x 762) | "
                f"cos={cos_3b:.5f}/{cos_4b:.5f}"
            )

            del q, k, v, k762_p, k762_s, v762_p, v762_s, k3_p, k3_s, v3_p, v3_s, k4_p, k4_s, v4_p, v4_s
            gc.collect()
            torch.cuda.empty_cache()

    roofline_audits = {
        v: analyze_roofline(prof, v, batch_size=1, num_q_heads=32, num_kv_heads=8, seq_len=65536, head_dim=128).to_dict()
        for v in ("legacy_lut_3bit", "nope_3bit_lo48_u64", "kvh027_3bit_u32_zpf", "kvh027_4bit_u8_zpf")
    }
    return {
        "schema": HOPPER_WARP_KV_SCHEMA,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "gpu_name": gpu_name,
            "sm_capability": f"SM{cc[0]}{cc[1]}",
            "vram_gb": round(vram_gb, 2),
            "peak_hbm_gbs": peak_hbm,
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "triton_version": triton.__version__,
        },
        "roofline_audits": roofline_audits,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v1.2.0 KVH-027 Live GPU Shootout")
    parser.add_argument("--out-json", type=str, default="/tmp/v120_hopper_warp_kv_report.json")
    args = parser.parse_args()

    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(dev)
    prof = resolve_gpu_profile(gpu_name)

    ablation = run_ablation(gpu_name, prof.peak_hbm_gbs)
    ab_4b = [r for r in ablation if r["bits"] == 4]
    ab_3b = [r for r in ablation if r["bits"] == 3]
    best_4b = min(ab_4b, key=lambda r: r["us"]) if ab_4b else None
    best_3b = min(ab_3b, key=lambda r: r["us"]) if ab_3b else None
    print(f"\nBest 4-bit D=128 config: {best_4b}")
    print(f"Best 3-bit D=128 config: {best_3b}\n")

    report = run_shootout(best_4b, best_3b)
    report["ablation_d128_s65536"] = ablation
    report["best_d128_4bit_config"] = best_4b
    report["best_d128_3bit_config"] = best_3b

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report JSON to {out_path}")


if __name__ == "__main__":
    main()
