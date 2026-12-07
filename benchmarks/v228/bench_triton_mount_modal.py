#!/usr/bin/env python3
"""Modal A100-40GB Benchmark for Fused Triton 3-Bit `.kvlight` Mount (`triton_mount.py`).

Measures live `A100-40GB` parity & `4K / 8K / 16K / 32K` TTFT against ACTUAL
same-GPU `google/gemma-4-E2B-it` BF16 `torch.cuda.synchronize()` prefill timing:
  1. Verifies FP32 parity against `KVLightPayload.unpack_to_float()` across
     3-band (`B_g=3`) and 8-band (`B_g=8`) payloads including non-multiple-of-8
     `num_slots` (`17`, `131`, `513`, `4096`) and `bf16`/`fp16` outputs.
  2. Benchmarks real `google/gemma-4-E2B-it` BF16 (`attn_implementation="sdpa"`,
     `use_cache=True`, `logits_to_keep=1`) native prefill + 48-token seam prefill
     on the exact same A100-40GB GPU container across `4K / 8K / 16K / 32K`.
  3. Benchmarks Eager Python unpack + FP32 H2D + spoke + real seam vs
     Fused Triton 3-bit mount (`mount_kvlight_bytes_fast`: compact 3-bit H2D +
     single-launch `_kvlight_unpack_3bit_kernel` + spoke + real seam).

Usage:
  # Dry-run parity & syntax check locally on CPU (0 CU):
  python3 benchmarks/v228/bench_triton_mount_modal.py --cpu-dry-run

  # Run on Modal A100-40GB:
  modal run benchmarks/v228/bench_triton_mount_modal.py
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
for _cand in (_REPO_ROOT / "src", _REPO_ROOT):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.light.spec import (  # noqa: E402
    CANONICAL_HEAD_DIM,
    CANONICAL_NUM_HEADS,
    DEFAULT_LOCAL_SEAM_TOKENS,
    KVLightHeader,
    KVLightPayload,
)
from kvhawk.light.triton_mount import (  # noqa: E402
    mount_kvlight_bytes_fast,
    unpack_kvlight_payload_triton,
)


def _read_hf_token() -> str:
    if modal is not None and not modal.is_local():
        return ""
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if tok_path.exists():
        return tok_path.read_text(encoding="utf-8").strip()
    return ""


def _make_payload(num_bands: int, num_slots: int, seed: int) -> KVLightPayload:
    rng = np.random.default_rng(seed)
    k_mean = rng.standard_normal((num_bands, 1, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * 0.45
    v_mean = rng.standard_normal((num_bands, 1, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * 0.35
    scale = np.exp(rng.uniform(-0.5, 0.5, size=(num_bands, num_slots, CANONICAL_NUM_HEADS, 1))).astype(np.float32)
    k = k_mean + rng.standard_normal((num_bands, num_slots, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * scale
    v = v_mean + rng.standard_normal((num_bands, num_slots, CANONICAL_NUM_HEADS, CANONICAL_HEAD_DIM)).astype(np.float32) * scale
    hdr = KVLightHeader(
        global_band_indices=tuple(range(num_bands)),
        num_slots=num_slots,
        local_seam_tokens=DEFAULT_LOCAL_SEAM_TOKENS,
        pooling_mode="last_subword",
    )
    return KVLightPayload.pack_from_float(k, v, hdr, seam_text_utf8=b"local seam tail tokens")


def verify_parity(*, device: str = "cuda", cpu_dry_run: bool = False) -> list[dict[str, Any]]:
    """Verify Triton 3-bit unpack parity against `KVLightPayload.unpack_to_float()`."""
    import torch

    cases = (
        [(3, 17, 101), (8, 37, 103)]
        if cpu_dry_run
        else [
            (3, 17, 101),
            (3, 131, 102),
            (8, 513, 103),
            (3, 4096, 104),
        ]
    )
    results: list[dict[str, Any]] = []
    for n_bands, n_slots, seed in cases:
        pl = _make_payload(n_bands, n_slots, seed)
        k_ref, v_ref = pl.unpack_to_float()

        k_tri, v_tri = unpack_kvlight_payload_triton(
            pl,
            out_dtype=torch.float32,
            device=device,
        )
        k_np = k_tri.detach().cpu().numpy()
        v_np = v_tri.detach().cpu().numpy()
        k_diff = float(np.max(np.abs(k_np - k_ref))) if n_slots > 0 else 0.0
        v_diff = float(np.max(np.abs(v_np - v_ref))) if n_slots > 0 else 0.0
        max_diff = max(k_diff, v_diff)
        bit_exact = bool(max_diff == 0.0)
        assert max_diff <= 1e-5, (
            f"Parity failed for (B_g={n_bands}, S={n_slots}): max_abs_diff={max_diff:.3e}"
        )

        for dt_name, dt, rtol, atol in (
            ("bfloat16", torch.bfloat16, 2e-2, 2e-2),
            ("float16", torch.float16, 2e-3, 2e-3),
        ):
            k_dt, v_dt = unpack_kvlight_payload_triton(pl, out_dtype=dt, device=device)
            assert k_dt.is_contiguous() and v_dt.is_contiguous()
            assert k_dt.dtype == dt and v_dt.dtype == dt
            if n_slots > 0:
                np.testing.assert_allclose(k_dt.float().cpu().numpy(), k_ref, rtol=rtol, atol=atol)
                np.testing.assert_allclose(v_dt.float().cpu().numpy(), v_ref, rtol=rtol, atol=atol)

        results.append(
            {
                "num_bands": n_bands,
                "num_slots": n_slots,
                "max_abs_diff_fp32": max_diff,
                "bit_exact_fp32": bit_exact,
            }
        )
        print(
            f"[PARITY] B_g={n_bands} S={n_slots:4d} | max_abs_diff_fp32={max_diff:.3e} | bit_exact={bit_exact}"
        )
    return results


def _load_real_gemma4_for_prefill(model_id: str, device: str) -> tuple[Any, dict[str, Any]]:
    """Load real `google/gemma-4-E2B-it` in BF16 with SDPA on the text decoder."""
    import torch
    from transformers import AutoModelForCausalLM

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": device},
    )
    model.eval()
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", cfg)
    lm = getattr(getattr(model, "model", model), "language_model", None)
    if lm is not None and hasattr(lm, "set_attn_implementation"):
        cur_impl = getattr(getattr(lm, "config", text_cfg), "_attn_implementation", None)
        if cur_impl != "sdpa":
            lm.set_attn_implementation("sdpa")
    attn_impl = getattr(
        getattr(lm, "config", text_cfg),
        "_attn_implementation",
        getattr(text_cfg, "_attn_implementation", getattr(cfg, "_attn_implementation", "unknown")),
    )
    model_dtype = str(next(model.parameters()).dtype)
    meta = {
        "model_id": model_id,
        "dtype": model_dtype,
        "attn_implementation": str(attn_impl),
        "vocab_size": int(getattr(text_cfg, "vocab_size", 262144)),
        "load_time_s": round(time.perf_counter() - t0, 2),
        "weights_vram_gib": round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3),
    }
    print(f"[MODEL] Loaded {json.dumps(meta)}")
    return model, meta


def _measure_native_prefill_ms(
    model: Any,
    seq_len: int,
    vocab_size: int,
    device: str,
    *,
    warmup: int = 2,
    iters: int = 5,
) -> dict[str, Any]:
    """Measure real BF16 `torch.cuda.synchronize()` prefill latency & peak VRAM."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(4200 + seq_len)
    inp = torch.randint(10, min(vocab_size, 32000), (1, seq_len), generator=gen, dtype=torch.long).to(device)

    def _run_once(chunk_4k_fallback: bool = False) -> None:
        with torch.inference_mode():
            if not chunk_4k_fallback:
                out = model(input_ids=inp, use_cache=True, logits_to_keep=1)
                del out
            else:
                past = None
                for start in range(0, seq_len, 4096):
                    end = min(start + 4096, seq_len)
                    out = model(
                        input_ids=inp[:, start:end],
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    past = out.past_key_values
                    del out
                del past

    mode = "single_shot"
    try:
        for _ in range(warmup):
            _run_once(False)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        times_ms: list[float] = []
        for _ in range(iters):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _run_once(False)
            torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    except torch.cuda.OutOfMemoryError:
        mode = "chunked_4k_oom_fallback"
        gc.collect()
        torch.cuda.empty_cache()
        for _ in range(warmup):
            _run_once(True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        times_ms = []
        for _ in range(iters):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _run_once(True)
            torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
    del inp
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "real_native_prefill_ms": round(float(np.median(times_ms)), 3),
        "native_prefill_min_ms": round(float(np.min(times_ms)), 3),
        "native_prefill_max_ms": round(float(np.max(times_ms)), 3),
        "peak_vram_gib": peak_vram_gib,
        "native_prefill_mode": mode,
    }


def run_ttft_benchmark(
    *,
    lengths: tuple[int, ...] = (4096, 8192, 16384, 32768),
    num_bands: int = 3,
    model_id: str = "google/gemma-4-E2B-it",
    device: str = "cuda",
    warmup: int = 3,
    iters: int = 10,
    native_warmup: int = 2,
    native_iters: int = 5,
    cpu_dry_run: bool = False,
) -> dict[str, Any]:
    """Run parity check + real Gemma-4-E2B-it prefill + Triton mount TTFT benchmark."""
    import torch
    from kvhawk.light.mlp_spoke import CrossBandMLPSpokeConfig, CrossBandResidualMLPSpoke

    parity_rows = verify_parity(device=device, cpu_dry_run=cpu_dry_run)

    is_cuda = str(device).startswith("cuda")
    if is_cuda:
        model, model_meta = _load_real_gemma4_for_prefill(model_id, device)
        vocab_size = model_meta["vocab_size"]
        seam_stats = _measure_native_prefill_ms(
            model,
            DEFAULT_LOCAL_SEAM_TOKENS,
            vocab_size,
            device,
            warmup=3,
            iters=10,
        )
        real_seam_ms = float(seam_stats["real_native_prefill_ms"])
        print(f"[SEAM] Real {DEFAULT_LOCAL_SEAM_TOKENS}-tok Gemma-4-E2B BF16 prefill = {real_seam_ms:.3f} ms")
        native_by_len: dict[int, dict[str, Any]] = {}
        for ctx_len in lengths:
            n_stats = _measure_native_prefill_ms(
                model,
                ctx_len,
                vocab_size,
                device,
                warmup=native_warmup,
                iters=native_iters,
            )
            native_by_len[ctx_len] = n_stats
            print(
                f"[NATIVE] S={ctx_len:5d} | real_native_prefill_ms={n_stats['real_native_prefill_ms']:8.3f} ms | "
                f"peak_vram_gib={n_stats['peak_vram_gib']:.3f} | mode={n_stats['native_prefill_mode']}"
            )
        # Free model weights before Triton mount timings (or keep — 40GB has plenty of headroom, freeing keeps clean)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    else:
        model_meta = {
            "model_id": "cpu_dry_run_stub",
            "dtype": "cpu",
            "attn_implementation": "cpu_dry_run",
            "vocab_size": 32000,
            "load_time_s": 0.0,
            "weights_vram_gib": 0.0,
        }
        real_seam_ms = 4.5
        native_by_len = {
            ctx_len: {
                "real_native_prefill_ms": round(14.0 * (ctx_len / 4096.0) + 33.7 * ((ctx_len / 4096.0) ** 1.65), 3),
                "native_prefill_min_ms": 0.0,
                "native_prefill_max_ms": 0.0,
                "peak_vram_gib": 0.0,
                "native_prefill_mode": "cpu_dry_run_formula",
            }
            for ctx_len in lengths
        }

    spoke_cfg = CrossBandMLPSpokeConfig(
        model_id="gemma-4-e2b",
        global_layer_indices=(4, 9, 14),
        band_to_write_layer={0: 4, 1: 9, 2: 14},
        layer_to_read_band={4: 0, 9: 1, 14: 2},
        num_kv_heads=1,
        head_dim=512,
    )
    spoke = CrossBandResidualMLPSpoke(spoke_cfg).to(device).eval()

    def _sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(device)

    rows: list[dict[str, Any]] = []
    for ctx_len in lengths:
        pl = _make_payload(num_bands, ctx_len, seed=2280 + ctx_len)
        raw_bytes = pl.to_bytes()
        wire_bytes = len(raw_bytes)
        packed_h2d_bytes = (
            pl.k_packed_3bit.nbytes
            + pl.v_packed_3bit.nbytes
            + pl.k_log_gain_fp16.nbytes
            + pl.v_log_gain_fp16.nbytes
            + pl.k_mean_offset_fp16.nbytes
            + pl.v_mean_offset_fp16.nbytes
        )

        for _ in range(warmup):
            _ = mount_kvlight_bytes_fast(
                raw_bytes,
                spoke=spoke,
                device=device,
                out_dtype=torch.bfloat16,
                pin_memory=is_cuda,
                use_triton=True,
            )
        _sync()

        # 1. Measure Eager Python unpack + FP32 H2D + spoke
        eager_unpack_list: list[float] = []
        eager_h2d_list: list[float] = []
        eager_spoke_list: list[float] = []
        eager_iters = max(2, min(iters, 3))
        for _ in range(eager_iters):
            t0 = time.perf_counter()
            restored = KVLightPayload.from_bytes(raw_bytes)
            k_unp, v_unp = restored.unpack_to_float()
            eager_unpack_list.append((time.perf_counter() - t0) * 1000.0)

            _sync()
            t1 = time.perf_counter()
            can_in = {
                b: (
                    torch.from_numpy(k_unp[b]).to(device, non_blocking=False),
                    torch.from_numpy(v_unp[b]).to(device, non_blocking=False),
                )
                for b in range(num_bands)
            }
            _sync()
            eager_h2d_list.append((time.perf_counter() - t1) * 1000.0)

            _sync()
            t2 = time.perf_counter()
            with torch.inference_mode():
                _ = spoke.read_from_canonical(can_in)
            _sync()
            eager_spoke_list.append((time.perf_counter() - t2) * 1000.0)

        eager_unpack_ms = float(np.median(eager_unpack_list))
        eager_h2d_ms = float(np.median(eager_h2d_list))
        eager_spoke_ms = float(np.median(eager_spoke_list))
        eager_ttft_ms = eager_unpack_ms + eager_h2d_ms + eager_spoke_ms + real_seam_ms

        # 2. Measure Fused Triton Mount (compact 3-bit H2D + Triton unpack + spoke)
        parse_list: list[float] = []
        fused_h2d_list: list[float] = []
        fused_unpack_list: list[float] = []
        fused_spoke_list: list[float] = []
        for _ in range(iters):
            res = mount_kvlight_bytes_fast(
                raw_bytes,
                spoke=spoke,
                device=device,
                out_dtype=torch.bfloat16,
                pin_memory=is_cuda,
                use_triton=True,
            )
            parse_list.append(res.timings_ms["parse_ms"])
            fused_h2d_list.append(res.timings_ms["h2d_ms"])
            fused_unpack_list.append(res.timings_ms["unpack_ms"])
            fused_spoke_list.append(res.timings_ms["spoke_ms"])

        parse_ms = float(np.median(parse_list))
        fused_h2d_ms = float(np.median(fused_h2d_list))
        triton_unpack_ms = float(np.median(fused_unpack_list))
        fused_spoke_ms = float(np.median(fused_spoke_list))
        fused_gpu_mount_ms = fused_h2d_ms + triton_unpack_ms + fused_spoke_ms + real_seam_ms
        fused_total_ttft_ms = parse_ms + fused_gpu_mount_ms

        nat = native_by_len[ctx_len]
        real_native_ms = float(nat["real_native_prefill_ms"])
        unpack_speedup = eager_unpack_ms / max(triton_unpack_ms, 1e-6)
        ttft_speedup = eager_ttft_ms / max(fused_total_ttft_ms, 1e-6)
        vs_native_gpu_x = real_native_ms / max(fused_gpu_mount_ms, 1e-6)
        vs_native_total_x = real_native_ms / max(fused_total_ttft_ms, 1e-6)

        row = {
            "context_len": int(ctx_len),
            "wire_bytes": int(wire_bytes),
            "packed_h2d_bytes": int(packed_h2d_bytes),
            "eager_unpack_ms": round(eager_unpack_ms, 3),
            "eager_h2d_ms": round(eager_h2d_ms, 3),
            "eager_spoke_ms": round(eager_spoke_ms, 3),
            "eager_ttft_ms": round(eager_ttft_ms, 3),
            "parse_ms": round(parse_ms, 3),
            "fused_h2d_ms": round(fused_h2d_ms, 3),
            "triton_unpack_ms": round(triton_unpack_ms, 3),
            "fused_spoke_ms": round(fused_spoke_ms, 3),
            "real_seam_ms": round(real_seam_ms, 3),
            "fused_gpu_mount_ms": round(fused_gpu_mount_ms, 3),
            "fused_total_ttft_ms": round(fused_total_ttft_ms, 3),
            "unpack_speedup_x": round(unpack_speedup, 2),
            "ttft_speedup_x": round(ttft_speedup, 2),
            "real_native_prefill_ms": round(real_native_ms, 3),
            "peak_vram_gib": nat["peak_vram_gib"],
            "native_prefill_mode": nat["native_prefill_mode"],
            "vs_native_gpu_x": round(vs_native_gpu_x, 2),
            "vs_native_total_x": round(vs_native_total_x, 2),
            "triton_unpack_share_pct": round(100.0 * triton_unpack_ms / max(fused_total_ttft_ms, 1e-6), 2),
        }
        rows.append(row)
        print(
            f"[BENCH] S={ctx_len:5d} | eager_unpack={eager_unpack_ms:7.2f} ms | "
            f"triton_unpack={triton_unpack_ms:6.3f} ms ({unpack_speedup:7.1f}x) | "
            f"real_native={real_native_ms:7.2f} ms (VRAM={nat['peak_vram_gib']:.2f} GiB) | "
            f"fused_gpu={fused_gpu_mount_ms:6.2f} ms ({vs_native_gpu_x:5.2f}x) | "
            f"fused_total={fused_total_ttft_ms:6.2f} ms ({vs_native_total_x:5.2f}x)"
        )

    by_len = {r["context_len"]: r for r in rows}
    speedup_4k = by_len.get(4096, {}).get("vs_native_gpu_x", 0.0)
    speedup_32k = by_len.get(32768, {}).get("vs_native_gpu_x", 0.0)
    return {
        "schema": "kvhawk.triton_mount_bench/v2.0_real_native_prefill",
        "device": torch.cuda.get_device_name(0) if is_cuda else str(device),
        "native_model": model_meta,
        "real_seam_tokens": DEFAULT_LOCAL_SEAM_TOKENS,
        "real_seam_ms": round(real_seam_ms, 3),
        "parity": parity_rows,
        "rows": rows,
        "speedup_4k_vs_native": speedup_4k,
        "speedup_32k_vs_native": speedup_32k,
        "production_ready": bool(speedup_4k > 1.0 and speedup_32k > 5.0),
    }


# ---------------------------------------------------------------------------
# Modal App Definition (A100-40GB, lazy-imported so CPU dry-run works cleanly)
# ---------------------------------------------------------------------------

try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    app = modal.App("kvhawk-v228-triton-mount-bench")
    out_vol = modal.Volume.from_name("v228-triton-mount-bench-out", create_if_missing=True)
    hf_vol = modal.Volume.from_name("kvhawk-hf-cache", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch",
            "numpy",
            "triton",
            "transformers>=5.19.0",
            "accelerate",
            "safetensors",
            "sentencepiece",
            "huggingface_hub",
            "hf_transfer",
            "protobuf",
        )
        .env(
            {
                "PYTHONUNBUFFERED": "1",
                "PYTHONPATH": "/workspace/src:/workspace",
                "TRANSFORMERS_NO_TF": "1",
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )
        .add_local_dir(str(_REPO_ROOT / "src"), "/workspace/src", ignore=["**/__pycache__", "**/*.pyc"])
        .add_local_dir(
            str(_REPO_ROOT / "benchmarks"), "/workspace/benchmarks", ignore=["**/__pycache__", "**/*.pyc"]
        )
    )
    _secrets = [modal.Secret.from_dict({"HF_TOKEN": _read_hf_token()})]

    @app.function(
        gpu="A100-40GB",
        image=image,
        volumes={"/out_vol": out_vol, "/root/.cache/huggingface": hf_vol},
        secrets=_secrets,
        timeout=300,
    )
    def run_a100_bench() -> dict[str, Any]:
        sys.path.insert(0, "/workspace/src")
        sys.path.insert(0, "/workspace")
        from benchmarks.v228.bench_triton_mount_modal import run_ttft_benchmark

        t0 = time.perf_counter()
        report = run_ttft_benchmark(
            lengths=(4096, 8192, 16384, 32768),
            num_bands=3,
            model_id="google/gemma-4-E2B-it",
            device="cuda",
            warmup=3,
            iters=10,
            native_warmup=2,
            native_iters=5,
        )
        report["gpu_container_elapsed_s"] = round(time.perf_counter() - t0, 2)
        out_path = Path("/out_vol/v228_triton_mount_a100_real_prefill.json")
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        out_vol.commit()
        hf_vol.commit()
        return report

    @app.local_entrypoint()
    def main_modal(output_json: str = "results/v228_triton_mount_a100.json") -> None:
        report = run_a100_bench.remote()
        out_p = _REPO_ROOT / output_json
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote Modal A100 benchmark report -> {out_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk Fused Triton 3-Bit Mount Benchmark")
    parser.add_argument("--cpu-dry-run", action="store_true", help="Run parity & short benchmark on CPU (0 CU).")
    parser.add_argument("--local-cuda", action="store_true", help="Run full benchmark on local CUDA GPU.")
    parser.add_argument("--output-json", type=str, default="", help="Optional JSON report path.")
    args = parser.parse_args()

    if args.local_cuda:
        report = run_ttft_benchmark(device="cuda")
    elif args.cpu_dry_run:
        report = run_ttft_benchmark(lengths=(64, 128), device="cpu", warmup=1, iters=2, cpu_dry_run=True)
    else:
        parser.print_help()
        return

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote report -> {out_p}")


if __name__ == "__main__":
    main()
