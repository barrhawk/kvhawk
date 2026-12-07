#!/usr/bin/env python3
"""KVHawk v1.2.0 Live GPU Proof:
  - Proof A: Before vs After `vllm_connector.py` Hot-Path Hardening (All 6 Bugs Nuked, 28L CUDA)
  - Proof B: Live Wired `KVH-027` Direct 3-Bit / 4-Bit Attention Forward vs Dequant+SDPA vs BF16 SDPA
             (28L Qwen2.5-7B & 16L Gemma-4 NoPE at 16K/32K + Real `Qwen/Qwen2.5-Coder-7B-Instruct` 16K Decode)
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from kvhawk.connector_wire import QuantMode
from kvhawk.live_kvh027_attention import (
    KVH027AttentionConfig,
    KVH027DynamicCache,
    KVH027LayerKVBuffer,
    KVH027LiveAttentionDispatcher,
    patch_hf_model_kvh027,
    unpatch_hf_model_kvh027,
)
from kvhawk.vllm_connector import (
    KVConnectorRole,
    KVHawkVLLMConnectorV1,
    quantize_kv_3bit_g128_np,
)


def _load_before_connector_cls(before_path: Path) -> Any:
    """Dynamically load the pre-hardening `KVHawkVLLMConnectorV1` inside the `kvhawk` package."""
    spec = importlib.util.spec_from_file_location("kvhawk._vllm_connector_before", str(before_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "kvhawk"
    sys.modules["kvhawk._vllm_connector_before"] = mod
    spec.loader.exec_module(mod)
    return mod.KVHawkVLLMConnectorV1, mod.KVConnectorRole


def _bench_connector_variant(
    label: str,
    connector_cls: Any,
    role_cls: Any,
    *,
    num_layers: int = 28,
    num_blocks_pool: int = 256,
    block_size: int = 16,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    n_active_blocks: int = 64,
    n_runs_pattern: int = 32,
    iters: int = 5,
) -> dict[str, Any]:
    """Benchmark 28-layer save + reload latency, Layer-0 ready latency, alloc churn, and disk writes."""
    dev = torch.device("cuda")
    with tempfile.TemporaryDirectory(prefix=f"kvhawk_{label}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        key = b"kvhawk_proofa_k!"
        sched = connector_cls(
            role=role_cls.SCHEDULER,
            store_dir=tmp_path,
            block_size=block_size,
            siphash_key=key,
        )
        worker = connector_cls(
            role=role_cls.WORKER,
            store_dir=tmp_path,
            block_size=block_size,
            siphash_key=key,
        )
        worker.keep_sink_block_bf16 = True

        # Allocate 28-layer vLLM NHD GPU KV cache: [2, num_blocks, block_size, H_kv, D]
        torch.manual_seed(42)
        kv_pool: dict[str, torch.Tensor] = {}
        for i in range(num_layers):
            kv_pool[f"model.layers.{i}.self_attn.attn"] = torch.randn(
                (2, num_blocks_pool, block_size, num_kv_heads, head_dim),
                device=dev,
                dtype=torch.bfloat16,
            )
        worker.register_kv_caches(kv_pool, run_h2d_calibration=False)

        # Build scattered physical/host block mapping so `len(runs) == n_runs_pattern`
        # First save a dummy spacer request so we can interleave slots to force fragmentation!
        telem_file = tmp_path / "connector_telemetry.json"

        def _measure_disk_writes(fn: Any) -> tuple[Any, int]:
            before_ns = telem_file.stat().st_mtime_ns if telem_file.exists() else 0
            out = fn()
            after_ns = telem_file.stat().st_mtime_ns if telem_file.exists() else 0
            return out, (1 if after_ns > before_ns else 0)

        # Pre-populate interleaved host slots so our target request hits `n_runs_pattern` fragmented runs
        n_total_toks = n_active_blocks * block_size + 5
        # Create 2 interleaved requests to create fragmented host slot indices
        if n_runs_pattern > 1:
            stride = max(1, n_active_blocks // n_runs_pattern)
            # Save spacer blocks interleaved with target blocks
            target_tokens = list(range(10_000, 10_000 + n_total_toks))
            spacer_tokens = list(range(50_000, 50_000 + n_total_toks))
            # Save 1 block at a time alternating spacer & target to guarantee fragmented host slots!
            # Actually even faster: save chunks of `stride` blocks alternating!
            # Wait: prefix hashes depend on prefix, so we just save target in chunks and spacer in chunks:
            req_t = SimpleNamespace(request_id="req_target", prompt_token_ids=target_tokens, prompt="t")
            req_s = SimpleNamespace(request_id="req_spacer", prompt_token_ids=spacer_tokens, prompt="s")
            sched.on_new_request(req_t)
            sched.on_new_request(req_s)
            sched.get_num_new_matched_tokens(req_t, 0)
            sched.get_num_new_matched_tokens(req_s, 0)
            phys_t = list(range(0, n_active_blocks + 1))
            phys_s = list(range(n_active_blocks + 1, 2 * (n_active_blocks + 1)))
            sched.update_state_after_alloc(req_t, {0: phys_t[:stride]}, 0)
            sched.update_state_after_alloc(req_s, {0: phys_s[:stride]}, 0)

            for chunk_idx in range(0, n_active_blocks, stride):
                c_end = min(n_active_blocks, chunk_idx + stride)
                c_blks_t = phys_t[chunk_idx:c_end]
                c_blks_s = phys_s[chunk_idx:c_end]
                for rid, r_toks, c_blks in (
                    ("req_target", target_tokens, c_blks_t),
                    ("req_spacer", spacer_tokens, c_blks_s),
                ):
                    if chunk_idx == 0:
                        so = SimpleNamespace(
                            scheduled_new_reqs=[SimpleNamespace(req_id=rid, block_ids=[c_blks], prompt_token_ids=r_toks)],
                            scheduled_cached_reqs=None,
                            num_scheduled_tokens={rid: len(c_blks) * block_size},
                        )
                    else:
                        so = SimpleNamespace(
                            scheduled_new_reqs=[],
                            scheduled_cached_reqs=SimpleNamespace(req_ids=[rid], new_block_ids=[[c_blks]]),
                            num_scheduled_tokens={rid: len(c_blks) * block_size},
                        )
                    meta_c = sched.build_connector_meta(so)
                    worker.bind_connector_metadata(meta_c)
                    for lname, arr in kv_pool.items():
                        worker.save_kv_layer(lname, arr, attn_metadata=object())
                    worker.wait_for_save()
                    worker.clear_connector_metadata()
            sched.request_finished(req_t, phys_t)
            sched.request_finished(req_s, phys_s)
        else:
            target_tokens = list(range(10_000, 10_000 + n_total_toks))
            req_t = SimpleNamespace(request_id="req_target", prompt_token_ids=target_tokens, prompt="t")
            sched.on_new_request(req_t)
            sched.get_num_new_matched_tokens(req_t, 0)
            phys_t = list(range(0, n_active_blocks + 1))
            sched.update_state_after_alloc(req_t, {0: phys_t}, 0)
            so = SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="req_target", block_ids=[phys_t], prompt_token_ids=target_tokens)],
                scheduled_cached_reqs=None,
                num_scheduled_tokens={"req_target": n_total_toks},
            )
            meta_c = sched.build_connector_meta(so)
            worker.bind_connector_metadata(meta_c)
            for lname, arr in kv_pool.items():
                worker.save_kv_layer(lname, arr, attn_metadata=object())
            worker.wait_for_save()
            worker.clear_connector_metadata()
            sched.request_finished(req_t, phys_t)

        # Verify actual run count for target_tokens reload!
        req_chk = SimpleNamespace(request_id="req_reload_chk", prompt_token_ids=target_tokens[:-5] + [999, 998, 997], prompt="r")
        sched.on_new_request(req_chk)
        matched_toks, _ = sched.get_num_new_matched_tokens(req_chk, 0)
        assert matched_toks == n_active_blocks * block_size, f"Expected {n_active_blocks * block_size}, got {matched_toks}"
        phys_reload = list(range(140, 140 + n_active_blocks + 1))
        sched.update_state_after_alloc(req_chk, {0: phys_reload}, matched_toks)
        so_reload = SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="req_reload_chk", block_ids=[phys_reload], prompt_token_ids=req_chk.prompt_token_ids)],
            scheduled_cached_reqs=None,
            num_scheduled_tokens={"req_reload_chk": 3},
        )
        meta_reload = sched.build_connector_meta(so_reload)
        sched.request_finished(req_chk, phys_reload)

        # Measure actual runs count
        h_slots = [worker._host_hash_to_slot[op.block_hash] for op in meta_reload.paged_loads if op.block_hash in worker._host_hash_to_slot]
        actual_runs = len(worker._contiguous_runs(h_slots))

        # --- Measure Reload (Warmup + iters) ---
        load_total_ms: list[float] = []
        layer0_ready_ms: list[float] = []
        alloc_deltas_load: list[int] = []
        disk_writes_load = 0
        l0_name = "model.layers.0.self_attn.attn"
        layer_names = list(kv_pool.keys())

        for it in range(iters + 1):
            torch.cuda.synchronize(dev)
            alloc_before = torch.cuda.memory_stats(dev).get("allocation.all.allocated", 0)
            telem_before = telem_file.stat().st_mtime_ns if telem_file.exists() else 0

            t0 = time.perf_counter()
            worker.bind_connector_metadata(meta_reload)
            worker.start_load_kv()
            # Immediately wait ONLY for Layer 0 on current stream and measure when Layer 0 is ready!
            worker.wait_for_layer_load(l0_name)
            ev0 = torch.cuda.Event()
            ev0.record(torch.cuda.current_stream(dev))
            ev0.synchronize()
            t_l0 = (time.perf_counter() - t0) * 1000.0

            # Now wait for remaining layers 1..27
            for ln in layer_names[1:]:
                worker.wait_for_layer_load(ln)
            torch.cuda.synchronize(dev)
            t_all = (time.perf_counter() - t0) * 1000.0
            worker.clear_connector_metadata()

            alloc_after = torch.cuda.memory_stats(dev).get("allocation.all.allocated", 0)
            telem_after = telem_file.stat().st_mtime_ns if telem_file.exists() else 0

            if it > 0:
                layer0_ready_ms.append(t_l0)
                load_total_ms.append(t_all)
                alloc_deltas_load.append(alloc_after - alloc_before)
                if telem_after > telem_before:
                    disk_writes_load += 1

        # --- Measure Fresh 28L Save (new unique blocks + new sink block each iter) ---
        save_total_ms: list[float] = []
        alloc_deltas_save: list[int] = []
        disk_writes_save = 0

        for it in range(iters + 1):
            base_tok = 200_000 + it * 5000
            save_toks = list(range(base_tok, base_tok + n_total_toks))
            rid = f"req_save_{it}"
            req_sv = SimpleNamespace(request_id=rid, prompt_token_ids=save_toks, prompt="sv")
            sched.on_new_request(req_sv)
            sched.get_num_new_matched_tokens(req_sv, 0)
            phys_sv = list(range(0, n_active_blocks + 1))
            sched.update_state_after_alloc(req_sv, {0: phys_sv}, 0)
            so_sv = SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id=rid, block_ids=[phys_sv], prompt_token_ids=save_toks)],
                scheduled_cached_reqs=None,
                num_scheduled_tokens={rid: n_total_toks},
            )
            meta_sv = sched.build_connector_meta(so_sv)
            # Re-order paged_saves to simulate scattered host_slots if n_runs_pattern > 1
            if n_runs_pattern > 1 and len(meta_sv.paged_saves) > 2:
                # Keep logical block 0 (sink) first, interleave evens/odds for rest
                s0 = meta_sv.paged_saves[0]
                rest = meta_sv.paged_saves[1:]
                meta_sv.paged_saves = [s0] + rest[0::2] + rest[1::2]

            torch.cuda.synchronize(dev)
            alloc_before = torch.cuda.memory_stats(dev).get("allocation.all.allocated", 0)
            telem_before = telem_file.stat().st_mtime_ns if telem_file.exists() else 0

            t0 = time.perf_counter()
            worker.bind_connector_metadata(meta_sv)
            for lname, arr in kv_pool.items():
                worker.save_kv_layer(lname, arr, attn_metadata=object())
            worker.wait_for_save()
            torch.cuda.synchronize(dev)
            t_sv = (time.perf_counter() - t0) * 1000.0
            worker.clear_connector_metadata()
            sched.request_finished(req_sv, phys_sv)

            alloc_after = torch.cuda.memory_stats(dev).get("allocation.all.allocated", 0)
            telem_after = telem_file.stat().st_mtime_ns if telem_file.exists() else 0

            if it > 0:
                save_total_ms.append(t_sv)
                alloc_deltas_save.append(alloc_after - alloc_before)
                if telem_after > telem_before:
                    disk_writes_save += 1

        # --- Scenario A3: Legacy `_stage_and_load_layer` across 12 layers (> 4 slots) ---
        stage_shape = (4, 64, 128)
        stage_targets = {
            f"stage_layer_{i}": (
                torch.zeros(stage_shape, device=dev, dtype=torch.bfloat16),
                torch.zeros(stage_shape, device=dev, dtype=torch.bfloat16),
            )
            for i in range(12)
        }
        rng_np = np.random.default_rng(99)
        stage_payloads = []
        stage_origs = []
        for i in range(12):
            k0 = rng_np.standard_normal(stage_shape).astype(np.float16)
            v0 = rng_np.standard_normal(stage_shape).astype(np.float16)
            stage_origs.append((k0, v0))
            stage_payloads.append(quantize_kv_3bit_g128_np(k0) + quantize_kv_3bit_g128_np(v0))

        torch.cuda.synchronize(dev)
        t_st0 = time.perf_counter()
        for i in range(12):
            lname = f"stage_layer_{i}"
            worker._stage_and_load_layer(
                layer_name=lname,
                target=stage_targets[lname],
                payload=stage_payloads[i],
                slot_idx=i % 4,
                quant_mode=QuantMode.THREE_BIT_G128,
                total_tokens=64,
                is_swa=False,
                shape_hint=stage_shape,
            )
        torch.cuda.synchronize(dev)
        stage_12l_ms = (time.perf_counter() - t_st0) * 1000.0

        # Check cosine of last staged layer
        k_orig, _ = stage_origs[-1]
        k_rec = stage_targets["stage_layer_11"][0].float().cpu().numpy()
        stage_cos = float(
            np.sum(k_orig.astype(np.float32) * k_rec)
            / (np.linalg.norm(k_orig.astype(np.float32)) * np.linalg.norm(k_rec) + 1e-12)
        )

        # Cleanup GPU memory
        del kv_pool, stage_targets, worker, sched
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "label": label,
            "num_layers": num_layers,
            "n_active_blocks": n_active_blocks,
            "actual_runs": actual_runs,
            "load_28l_total_ms_p50": round(statistics.median(load_total_ms), 3),
            "layer0_ready_ms_p50": round(statistics.median(layer0_ready_ms), 3),
            "save_28l_total_ms_p50": round(statistics.median(save_total_ms), 3),
            "cuda_alloc_delta_load_p50": int(statistics.median(alloc_deltas_load)),
            "cuda_alloc_delta_save_p50": int(statistics.median(alloc_deltas_save)),
            "hotpath_disk_writes_load": disk_writes_load,
            "hotpath_disk_writes_save": disk_writes_save,
            "stage_12l_ms": round(stage_12l_ms, 3),
            "stage_12l_cosine": round(stage_cos, 6),
        }


def run_proof_a_connector_before_after(before_connector_path: Path) -> dict[str, Any]:
    """Proof A: Side-by-side live CUDA Before vs After `vllm_connector.py` across 28 layers."""
    before_cls, before_role = _load_before_connector_cls(before_connector_path)

    results: dict[str, Any] = {}
    for scen_name, n_runs in (("fragmented_gt16_runs", 32), ("medium_8_runs", 8)):
        print(f"[Proof A] Running {scen_name} (BEFORE)...", flush=True)
        res_before = _bench_connector_variant(
            f"before_{scen_name}", before_cls, before_role, n_runs_pattern=n_runs
        )
        print(f"[Proof A] Running {scen_name} (AFTER)...", flush=True)
        res_after = _bench_connector_variant(
            f"after_{scen_name}", KVHawkVLLMConnectorV1, KVConnectorRole, n_runs_pattern=n_runs
        )
        results[scen_name] = {
            "before": res_before,
            "after": res_after,
            "speedup_load_total": round(res_before["load_28l_total_ms_p50"] / max(1e-6, res_after["load_28l_total_ms_p50"]), 2),
            "speedup_layer0_ready": round(res_before["layer0_ready_ms_p50"] / max(1e-6, res_after["layer0_ready_ms_p50"]), 2),
            "speedup_save_total": round(res_before["save_28l_total_ms_p50"] / max(1e-6, res_after["save_28l_total_ms_p50"]), 2),
            "speedup_stage_12l": round(res_before["stage_12l_ms"] / max(1e-6, res_after["stage_12l_ms"]), 2),
            "alloc_reduction_load_pct": round(
                100.0 * (1.0 - res_after["cuda_alloc_delta_load_p50"] / max(1, res_before["cuda_alloc_delta_load_p50"])),
                1,
            ),
        }
    return results


def _time_cuda_fn(fn: Any, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        ev_s.record()
        fn()
        ev_e.record()
        torch.cuda.synchronize()
        times.append(ev_s.elapsed_time(ev_e))
    return float(statistics.median(times))


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def run_proof_b1_attention_micro() -> list[dict[str, Any]]:
    """Proof B1: Full-model attention decode `ms/step` & parity across Qwen2.5-7B (28L) & Gemma-4 NoPE (16L)."""
    dev = torch.device("cuda")
    configs = [
        ("Qwen2.5-7B_28L_16K", 28, 28, 4, 128, 16384),
        ("Qwen2.5-7B_28L_32K", 28, 28, 4, 128, 32768),
        ("Gemma4_NoPE_16L_16K", 16, 16, 2, 512, 16384),
        ("Gemma4_NoPE_16L_32K", 16, 16, 2, 512, 32768),
    ]
    rows: list[dict[str, Any]] = []
    for name, n_layers, h_q, h_kv, d, s_len in configs:
        print(f"[Proof B1] Benchmarking {name}...", flush=True)
        torch.manual_seed(7)
        k_bf16 = torch.randn((1, h_kv, s_len, d), device=dev, dtype=torch.bfloat16)
        v_bf16 = torch.randn((1, h_kv, s_len, d), device=dev, dtype=torch.bfloat16)
        # Peaked query matching realistic retrieval attention
        k_rep_q = k_bf16.repeat_interleave(h_q // h_kv, dim=1)
        q = (0.7 * k_rep_q[:, :, 123:124, :] + 0.3 * torch.randn((1, h_q, 1, d), device=dev, dtype=torch.bfloat16)).contiguous()
        scale = 1.0 / math.sqrt(float(d))

        # 1. Native BF16 SDPA
        def _bf16_sdpa() -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k_bf16, v_bf16, scale=scale, enable_gqa=True)

        out_bf16 = _bf16_sdpa()
        bf16_1l_ms = _time_cuda_fn(_bf16_sdpa)

        # Build KVH-027 4-bit and 3-bit resident buffers
        buf4 = KVH027LayerKVBuffer(batch_size=1, num_kv_heads=h_kv, head_dim=d, max_seq_len=s_len, bits=4, use_hadamard=False, device=dev, use_torch=True)
        buf4.ingest_bf16(k_bf16, v_bf16)
        buf3 = KVH027LayerKVBuffer(batch_size=1, num_kv_heads=h_kv, head_dim=d, max_seq_len=s_len, bits=3, use_hadamard=False, device=dev, use_torch=True)
        buf3.ingest_bf16(k_bf16, v_bf16)

        disp4 = KVH027LiveAttentionDispatcher(KVH027AttentionConfig(bits=4))
        disp3 = KVH027LiveAttentionDispatcher(KVH027AttentionConfig(bits=3))
        sc4: dict[str, Any] = {}
        sc3: dict[str, Any] = {}

        # 2. Old path: 3-Bit Dequant -> BF16 + SDPA
        def _deq3_sdpa() -> torch.Tensor:
            kd, vd = buf3.dequantize_bf16(out_dtype=torch.bfloat16)
            return F.scaled_dot_product_attention(q, kd, vd, scale=scale, enable_gqa=True)

        out_deq3 = _deq3_sdpa()
        deq3_1l_ms = _time_cuda_fn(_deq3_sdpa, warmup=3, iters=10)

        # 3. Old path: 4-Bit Dequant -> BF16 + SDPA
        def _deq4_sdpa() -> torch.Tensor:
            kd, vd = buf4.dequantize_bf16(out_dtype=torch.bfloat16)
            return F.scaled_dot_product_attention(q, kd, vd, scale=scale, enable_gqa=True)

        out_deq4 = _deq4_sdpa()
        deq4_1l_ms = _time_cuda_fn(_deq4_sdpa, warmup=3, iters=10)

        # 4. Live Wired KVH-027 3-Bit Direct
        def _kvh027_3b() -> torch.Tensor:
            return disp3.forward_decode(q, buf3, scale=scale, scratch=sc3)

        out_kvh3 = _kvh027_3b()
        kvh3_1l_ms = _time_cuda_fn(_kvh027_3b)

        # 5. Live Wired KVH-027 4-Bit Direct
        def _kvh027_4b() -> torch.Tensor:
            return disp4.forward_decode(q, buf4, scale=scale, scratch=sc4)

        out_kvh4 = _kvh027_4b()
        kvh4_1l_ms = _time_cuda_fn(_kvh027_4b)

        rows.append(
            {
                "config": name,
                "num_layers": n_layers,
                "seq_len": s_len,
                "head_dim": d,
                "bf16_sdpa_model_ms": round(bf16_1l_ms * n_layers, 3),
                "deq3_sdpa_model_ms": round(deq3_1l_ms * n_layers, 3),
                "deq4_sdpa_model_ms": round(deq4_1l_ms * n_layers, 3),
                "kvh027_3bit_model_ms": round(kvh3_1l_ms * n_layers, 3),
                "kvh027_4bit_model_ms": round(kvh4_1l_ms * n_layers, 3),
                "speedup_kvh3_vs_bf16": round(bf16_1l_ms / max(1e-6, kvh3_1l_ms), 2),
                "speedup_kvh4_vs_bf16": round(bf16_1l_ms / max(1e-6, kvh4_1l_ms), 2),
                "speedup_kvh3_vs_deq3": round(deq3_1l_ms / max(1e-6, kvh3_1l_ms), 2),
                "speedup_kvh4_vs_deq4": round(deq4_1l_ms / max(1e-6, kvh4_1l_ms), 2),
                "cos_kvh3_vs_deq3": round(_cosine(out_kvh3, out_deq3), 6),
                "cos_kvh4_vs_deq4": round(_cosine(out_kvh4, out_deq4), 6),
                "cos_kvh3_vs_bf16": round(_cosine(out_kvh3, out_bf16), 6),
                "cos_kvh4_vs_bf16": round(_cosine(out_kvh4, out_bf16), 6),
                "kv_bf16_mib": round(buf4.bf16_equiv_bytes() * n_layers / (1024 * 1024), 2),
                "kv_4bit_mib": round(buf4.active_memory_bytes() * n_layers / (1024 * 1024), 2),
                "kv_3bit_mib": round(buf3.active_memory_bytes() * n_layers / (1024 * 1024), 2),
            }
        )
        del k_bf16, v_bf16, k_rep_q, q, buf4, buf3
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def run_proof_b2_real_qwen7b_live_decode(seq_len: int = 16384, decode_steps: int = 16) -> dict[str, Any]:
    """Proof B2: Real `Qwen/Qwen2.5-Coder-7B-Instruct` 16K Live Decode with `patch_hf_model_kvh027`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache

    model_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
    print(f"[Proof B2] Loading {model_id} in BF16 on CUDA...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()

    # Construct a realistic 16K-token code prompt with an embedded exact needle
    code_chunk = (
        "def verify_block_mac(tenant_id: str, epoch: int, phys_blk: int) -> int:\n"
        "    acc = (epoch * 2654435761 + phys_blk * 40503) & 0xFFFFFFFF\n"
        "    for ch in tenant_id:\n"
        "        acc = ((acc << 5) ^ (acc >> 2) ^ ord(ch)) & 0xFFFFFFFF\n"
        "    return acc\n\n"
    )
    needle = "\n# CRITICAL_CONFIG: KVHAWK_RELEASE_CODENAME = 'HYPERION_V120_FREEZE'\n"
    question = "\n# Question: What is the exact value of KVHAWK_RELEASE_CODENAME?\n# Answer: KVHAWK_RELEASE_CODENAME ="
    base_ids = tok.encode(code_chunk, add_special_tokens=False)
    needle_ids = tok.encode(needle, add_special_tokens=False)
    q_ids = tok.encode(question, add_special_tokens=False)
    reps = max(1, (seq_len - len(needle_ids) - len(q_ids) - 16) // len(base_ids))
    prompt_ids = (base_ids * (reps // 2)) + needle_ids + (base_ids * (reps - reps // 2)) + q_ids
    prompt_ids = prompt_ids[:seq_len]
    input_ids = torch.tensor([prompt_ids], device="cuda", dtype=torch.long)
    actual_s = int(input_ids.shape[1])
    print(f"[Proof B2] Chunked prefill of {actual_s} tokens...", flush=True)

    # Chunked prefill (2048 tokens/chunk) to stay comfortably within L4 24GB VRAM
    bf16_cache = DynamicCache()
    chunk_sz = 2048
    with torch.no_grad():
        for start in range(0, actual_s, chunk_sz):
            end = min(actual_s, start + chunk_sz)
            out = model(
                input_ids=input_ids[:, start:end],
                past_key_values=bf16_cache,
                use_cache=True,
            )
            last_logits = out.logits[:, -1, :]
    first_tok = torch.argmax(last_logits, dim=-1, keepdim=True)
    torch.cuda.synchronize()

    # Snapshot exact BF16 KV cache tensors so every arm starts from identical prefilled state
    if hasattr(bf16_cache, "key_cache") and hasattr(bf16_cache, "value_cache"):
        base_kv = [(k.clone(), v.clone()) for k, v in zip(bf16_cache.key_cache, bf16_cache.value_cache)]
    else:
        base_kv = [(ly.keys.clone(), ly.values.clone()) for ly in bf16_cache.layers]
    del bf16_cache
    gc.collect()
    torch.cuda.empty_cache()

    def _build_dynamic_cache_from_base() -> Any:
        c = DynamicCache()
        for li, (k, v) in enumerate(base_kv):
            c.update(k.clone(), v.clone(), li)
        return c

    # --- Arm 1: Native BF16 SDPA ---
    print("[Proof B2] Running Arm 1: Native BF16 SDPA...", flush=True)
    c_bf16 = _build_dynamic_cache_from_base()
    bf16_tokens: list[int] = []
    bf16_step_ms: list[float] = []
    bf16_first_logits = None
    cur_tok = first_tok.clone()
    with torch.no_grad():
        for step in range(decode_steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(input_ids=cur_tok, past_key_values=c_bf16, use_cache=True)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if step == 0:
                bf16_first_logits = out.logits[:, -1, :].detach().clone()
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            bf16_tokens.append(int(nxt.item()))
            if step >= 2:
                bf16_step_ms.append(dt)
            cur_tok = nxt
    del c_bf16
    gc.collect()
    torch.cuda.empty_cache()

    # --- Arm 2: Old 3-Bit Dequant -> BF16 + SDPA (simulated materialization overhead per decode step) ---
    print("[Proof B2] Running Arm 2: 3-Bit Dequant->BF16 + SDPA (old path)...", flush=True)
    cfg_deq3 = KVH027AttentionConfig(bits=3, use_hadamard=True, max_seq_len=actual_s + decode_steps + 32)
    deq3_cache_store = KVH027DynamicCache.from_hf_past_key_values(base_kv, config=cfg_deq3)
    deq3_step_ms: list[float] = []
    cur_tok = first_tok.clone()
    with torch.no_grad():
        for step in range(6):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            # Materialize all 28 layers from 3-bit -> BF16 DynamicCache before SDPA (the ~88 ms bottleneck!)
            tmp_c = DynamicCache()
            for li in range(len(deq3_cache_store)):
                kd, vd = deq3_cache_store.layers[li].dequantize_bf16(out_dtype=torch.bfloat16)
                tmp_c.update(kd, vd, li)
            out = model(input_ids=cur_tok, past_key_values=tmp_c, use_cache=True)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            del tmp_c
            if step >= 1:
                deq3_step_ms.append(dt)
    del deq3_cache_store
    gc.collect()
    torch.cuda.empty_cache()

    # --- Arms 3 & 4: Live Wired KVH-027 (4-Bit + Hadamard AND 3-Bit + Hadamard) ---
    kvh027_arms: dict[str, Any] = {}
    for arm_key, bits, use_had in (
        ("kvh027_4bit_hadamard", 4, True),
        ("kvh027_4bit_raw", 4, False),
        ("kvh027_3bit_hadamard", 3, True),
    ):
        print(f"[Proof B2] Running Live Wired {arm_key}...", flush=True)
        cfg_k = KVH027AttentionConfig(
            bits=bits,
            use_hadamard=use_had,
            min_decode_seq_len=128,
            max_seq_len=actual_s + decode_steps + 32,
        )
        patch_hf_model_kvh027(model, config=cfg_k)
        k_cache = KVH027DynamicCache.from_hf_past_key_values(base_kv, config=cfg_k)
        tokens_k: list[int] = []
        step_ms_k: list[float] = []
        first_logits_k = None
        cur_tok = first_tok.clone()
        with torch.no_grad():
            for step in range(decode_steps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(input_ids=cur_tok, past_key_values=k_cache, use_cache=True)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                if step == 0:
                    first_logits_k = out.logits[:, -1, :].detach().clone()
                nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                tokens_k.append(int(nxt.item()))
                if step >= 2:
                    step_ms_k.append(dt)
                cur_tok = nxt
        unpatch_hf_model_kvh027(model)

        matched = sum(1 for a, b in zip(bf16_tokens, tokens_k) if a == b)
        logit_cos = _cosine(first_logits_k, bf16_first_logits)
        kvh027_arms[arm_key] = {
            "bits": bits,
            "use_hadamard": use_had,
            "decode_ms_per_step_p50": round(statistics.median(step_ms_k), 3),
            "decode_tok_s": round(1000.0 / statistics.median(step_ms_k), 2),
            "first_step_logit_cosine_vs_bf16": round(logit_cos, 6),
            "greedy_token_match": f"{matched}/{decode_steps}",
            "greedy_match_pct": round(100.0 * matched / decode_steps, 1),
            "kvh027_decode_dispatches": k_cache.stats["kvh027_decode_dispatches"],
            "resident_kv_mib": round(k_cache.total_active_bytes() / (1024 * 1024), 2),
            "bf16_equiv_kv_mib": round(k_cache.total_bf16_equiv_bytes() / (1024 * 1024), 2),
            "compression_ratio": round(k_cache.compression_ratio(), 2),
            "decoded_text_preview": tok.decode(tokens_k, skip_special_tokens=True),
        }
        del k_cache
        gc.collect()
        torch.cuda.empty_cache()

    bf16_p50 = statistics.median(bf16_step_ms)
    deq3_p50 = statistics.median(deq3_step_ms)
    return {
        "model_id": model_id,
        "context_tokens": actual_s,
        "decode_steps": decode_steps,
        "bf16_sdpa": {
            "decode_ms_per_step_p50": round(bf16_p50, 3),
            "decode_tok_s": round(1000.0 / bf16_p50, 2),
            "decoded_text_preview": tok.decode(bf16_tokens, skip_special_tokens=True),
        },
        "deq3_then_sdpa_old_path": {
            "decode_ms_per_step_p50": round(deq3_p50, 3),
            "decode_tok_s": round(1000.0 / deq3_p50, 2),
            "overhead_vs_bf16_ms": round(deq3_p50 - bf16_p50, 3),
        },
        "live_kvh027_arms": kvh027_arms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before-connector", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--qwen-seq-len", type=int, default=16384)
    parser.add_argument("--skip-qwen", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== KVHawk v1.2.0 Live GPU Proof on {gpu_name} ===", flush=True)

    proof_a = run_proof_a_connector_before_after(args.before_connector)
    proof_b1 = run_proof_b1_attention_micro()
    proof_b2 = None if args.skip_qwen else run_proof_b2_real_qwen7b_live_decode(seq_len=args.qwen_seq_len)

    report = {
        "schema": "kvhawk.v120.connector_hardening_kvh027_live/v1",
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "wall_time_sec": round(time.perf_counter() - t_start, 2),
        "proof_a_connector_before_after": proof_a,
        "proof_b1_attention_micro_28l_16l": proof_b1,
        "proof_b2_real_qwen7b_live_decode": proof_b2,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== DONE in {report['wall_time_sec']}s -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
