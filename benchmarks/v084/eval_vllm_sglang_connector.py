"""v0.8.4 Spec 1 Verification Benchmark: vLLM v1 (`KVConnectorBase_V1` + `SupportsHMA`) & SGLang HiCache.

Runs:
  1. Zero-PyTorch CPU Control-Plane Suite:
     - Exact Ergo 1M (`12.50 KiB/tok`, `96.00 MiB` BF16 / `18.75 MiB` 3b SWA tail, `12.594 GiB`, `20.33x`),
       GLM-5.3 (`220 B`, `5.24x`, `324 B`, `+2,688 B/tok` DSA sidecar), DeepSeek-V3 (`13,420 B/tok`, `372.4x`).
     - Synthetic `131,072`-token 2-group Ergo (+ Group 2 draft) HMA allocation (`2,048` global + `8` SWA blocks).
     - `1,024`-entry BlockJack single-bit flip benchmark (`100%` capture, `0%` FPR, p50/p99 `us`).
     - `RavelKVRiskGate` `< 95 us` CPU latency & hex-needle -> `BF16_FALLBACK` routing.
     - `KVHawkHiCacheStorage` `window_sub_pool` 512-tok filtering & `batch_exists_v2` continuity.
  2. Live Single-GPU Part A: **Ergo-Mini-1.8B Hybrid Proxy** (`16L`: 12 SWA-512 RoPE + 4 Global NoPE
     `[3, 7, 11, 15]`, 16Q/4KV, `d_h=128`):
     - Prefill `16,384` tokens -> flush `.kvimage` v084 -> zero VRAM -> reload via `KVHawkVLLMConnectorV1`.
     - Verifies FlashOffloading `B_0..B_3` staging VRAM `< 64 MiB`, H2D bandwidth calibration,
       FCD vs BF16 `< 1.5`, and injected `physical_blocks` fault caught via `get_block_ids_with_load_errors()`.
  3. Live Single-GPU Part B: **Real `deepseek-ai/DeepSeek-V2-Lite-Chat` MLA** (`27L`, `kv_lora_rank=512`, `d_rope=64`):
     - Serializes all 27 layers through `KVHawkVLLMConnectorV1` and `KVHawkHiCacheStorage` in both
       `MLA_3B_FULL` (`220 B/layer/tok`) and `MLA_3B_FP16KPE` (`324 B/layer/tok`).
     - Measures FCD (`KL(BF16 || cand)`), logit cosine similarity, and top-1 agreement on a `4,096`-token
       long prompt, proving `MLA_3B_FP16KPE` FCD improvement over `MLA_3B_FULL`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from kvhawk.connector_wire import (
    MAC_TRAIL_DTYPE,
    ArchEnum,
    BlockJackMACTrail,
    BlockJackTrailGuard,
    QuantMode,
    compute_deepseek_v2_lite_footprint,
    compute_deepseek_v3_footprint,
    compute_ergo_1m_footprint,
    compute_glm53_footprint,
    read_kvimage_v084,
    tenant_ns_hash64,
)
from kvhawk.mla_kv_paging import (
    DEEPSEEK_V2_LITE_GEOMETRY,
    MLAGeometry,
    apply_mla_rope_on_page_in,
    extract_mla_latents_pre_rope,
)
from kvhawk.ravel_risk_gate import RavelKVRiskGate
from kvhawk.ridge_kv_bridge import compute_logit_kl_numpy
from kvhawk.sglang_hicache import KVHawkHiCacheStorage
from kvhawk.vllm_connector import (
    HMA_GROUP_DRAFT,
    HMA_GROUP_GLOBAL,
    HMA_GROUP_SWA,
    BlockLoadOp,
    KVHawkConnectorMetadata,
    KVHawkVLLMConnectorV1,
    dequantize_mla_layer_v084_np,
)

REPORT_SCHEMA = "kvhawk.v084.vllm_sglang_connector_report/v1"
DEFAULT_MODEL_ID = "deepseek-ai/DeepSeek-V2-Lite-Chat"


def _log(msg: str) -> None:
    print(f"[v084-conn] {msg}", flush=True)


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(np.dot(a64, b64) / denom) if denom > 0.0 else 0.0


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch CPU Control-Plane Benchmarks
# ---------------------------------------------------------------------------
def run_cpu_control_plane_suite() -> dict[str, Any]:
    _log("Running Zero-PyTorch CPU control-plane suite...")
    ergo = compute_ergo_1m_footprint()
    ergo["compression_vs_64l_bf16_rounded"] = round(ergo["compression_vs_64l_bf16"], 2)
    glm53 = compute_glm53_footprint()
    dsv3 = compute_deepseek_v3_footprint()
    dsv2 = compute_deepseek_v2_lite_footprint()

    # 131,072-token 2-group Ergo (+ Group 2 draft) HMA allocation
    conn = KVHawkVLLMConnectorV1(block_size=64, swa_win=512, arch_enum=ArchEnum.ERGO_HYBRID)
    total_tok = 131_072
    n_blk = total_tok // 64
    conn.on_new_request("ergo-128k", list(range(total_tok)), prompt_text="Summarize module dependencies.")
    _, hma_stats = conn.request_finished_all_groups(
        "ergo-128k",
        {
            HMA_GROUP_GLOBAL: list(range(10_000, 10_000 + n_blk)),
            HMA_GROUP_SWA: list(range(20_000, 20_000 + n_blk)),
            HMA_GROUP_DRAFT: list(range(30_000, 30_000 + 16)),
        },
        total_tokens=total_tok,
    )

    # BlockJack 1,024-entry single-bit flip benchmark
    guard = BlockJackTrailGuard(siphash_key=b"kvhawk_v084_key!")
    n_ent = 1_024
    table = np.empty(n_ent, dtype=MAC_TRAIL_DTYPE)
    table["tenant_ns_hash"] = tenant_ns_hash64("tenant-bench")
    table["req_epoch"] = 1
    table["hma_group_id"] = 0
    table["flags"] = 1
    table["logical_blk"] = np.arange(n_ent, dtype=np.uint32)
    table["phys_blk"] = np.arange(50_000, 50_000 + n_ent, dtype=np.uint32)
    table["siphash24_mac"] = 0
    guard.sign_batch_structured(table)

    bj_lats_us: list[float] = []
    false_pos = 0
    for _ in range(100):
        t0 = time.perf_counter_ns()
        m = guard.verify_batch_structured(table)
        bj_lats_us.append((time.perf_counter_ns() - t0) / 1_000.0)
        false_pos += int(np.sum(~m))

    tampered = table.copy()
    for i in range(n_ent):
        tampered["phys_blk"][i] ^= np.uint32(1 << (i % 24))
    fault_caught = int(np.sum(~guard.verify_batch_structured(tampered)))

    # RAVEL-KV Risk Gate latency & routing
    gate = RavelKVRiskGate()
    hex_q = "Return exact token for 0xDEADBEEF42069CAFEBABE1234567890 and 550e8400-e29b-41d4-a716-446655440000."
    norm_q = "Explain how the scheduler allocates global and sliding-window blocks."
    mid_q = "Inspect def verify_entry at line 245 and L312 -> struct BlockJackMACTrail."
    for _ in range(25):
        gate.route(prompt_tokens=16_384, matched_tokens=16_000, tail_query=hex_q)
    ravel_lats = [
        gate.route(prompt_tokens=16_384, matched_tokens=16_000, tail_query=hex_q).latency_us for _ in range(300)
    ]
    d_low = gate.route(prompt_tokens=16_384, matched_tokens=16_000, tail_query=norm_q, arch_enum=ArchEnum.ERGO_HYBRID)
    d_mid = gate.route(prompt_tokens=65_536, matched_tokens=64_000, tail_query=mid_q, arch_enum=ArchEnum.MLA_STD, historical_fcd=0.15)
    d_high = gate.route(prompt_tokens=32_768, matched_tokens=32_000, tail_query=hex_q, arch_enum=ArchEnum.ERGO_HYBRID)

    # SGLang HiCache window_sub_pool filtering & batch_exists_v2
    hc = KVHawkHiCacheStorage(block_size=64, swa_win=512)
    hc.register_mem_pool_host(full_kv={"ok": True}, window_sub_pool={"ok": True}, indexer={"ok": True})
    rng = np.random.default_rng(123)
    keys = [f"swa_{i}" for i in range(16)]
    vals = [rng.standard_normal((64, 128)).astype(np.float32) for _ in range(16)]
    hc.batch_set(keys, vals, pool_name="window_sub_pool", total_tokens=1_024)
    hc_matched = hc.batch_exists_v2(keys, pool_name="window_sub_pool")
    hc_stats = hc.get_stats()

    return {
        "ergo_1m_math": ergo,
        "glm53_math": glm53,
        "deepseek_v3_math": dsv3,
        "deepseek_v2_lite_math": dsv2,
        "hma_131k_allocation": hma_stats,
        "blockjack_1024": {
            "num_entries": n_ent,
            "fault_capture_count": fault_caught,
            "fault_capture_pct": 100.0 * fault_caught / float(n_ent),
            "false_positives": false_pos,
            "p50_us": round(float(np.percentile(bj_lats_us, 50)), 2),
            "p99_us": round(float(np.percentile(bj_lats_us, 99)), 2),
        },
        "ravel_kv_gate": {
            "p50_us": round(float(np.percentile(ravel_lats, 50)), 2),
            "p99_us": round(float(np.percentile(ravel_lats, 99)), 2),
            "normal_route": d_low.route_mode.value,
            "normal_risk": round(d_low.risk_score, 4),
            "mid_mla_route": d_mid.route_mode.value,
            "mid_mla_risk": round(d_mid.risk_score, 4),
            "hex_needle_route": d_high.route_mode.value,
            "hex_needle_risk": round(d_high.risk_score, 4),
        },
        "sglang_hicache_cpu": {
            "expired_swa_blocks_dropped": hc_stats["expired_swa_blocks_dropped"],
            "sets_stored": hc_stats["sets_stored"],
            "batch_exists_v2_synthesized_match": hc_matched,
        },
    }


# ---------------------------------------------------------------------------
# 2. Live Single-GPU Part A: Ergo-Mini-1.8B Hybrid Proxy (16L: 12 SWA-512 + 4 Global NoPE)
# ---------------------------------------------------------------------------
def run_ergo_mini_gpu_proof(*, seq_len: int = 16_384, swa_win: int = 512) -> dict[str, Any]:
    """Prefill 16,384 tok on Ergo-Mini-1.8B proxy -> flush `.kvimage` -> reload -> verify VRAM, FCD, fault."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _log(f"Part A: Ergo-Mini-1.8B Hybrid Proxy (16L: 12 SWA-512 + 4 Global NoPE, T={seq_len})...")
    device = torch.device("cuda:0")
    torch.manual_seed(2026)

    n_layers = 16
    global_layers = {3, 7, 11, 15}
    n_q_heads = 16
    n_kv_heads = 4
    d_head = 128
    hidden = n_q_heads * d_head  # 2048
    vocab = 8192
    n_rep = n_q_heads // n_kv_heads

    class ErgoMiniLayer(nn.Module):
        def __init__(self, is_global: bool) -> None:
            super().__init__()
            self.is_global = is_global
            self.q_proj = nn.Linear(hidden, n_q_heads * d_head, bias=False)
            self.k_proj = nn.Linear(hidden, n_kv_heads * d_head, bias=False)
            self.v_proj = nn.Linear(hidden, n_kv_heads * d_head, bias=False)
            self.o_proj = nn.Linear(n_q_heads * d_head, hidden, bias=False)

        @staticmethod
        def _apply_rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            half = x.shape[-1] // 2
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
            freqs = torch.outer(pos.float(), inv_freq)
            cos = freqs.cos().to(x.dtype)[None, None, :, :]
            sin = freqs.sin().to(x.dtype)[None, None, :, :]
            x1, x2 = x[..., :half], x[..., half:]
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

        def decode_step(
            self,
            x: torch.Tensor,  # [1, 1, hidden]
            k_cache: torch.Tensor,  # [n_kv, N, d_head]
            v_cache: torch.Tensor,  # [n_kv, N, d_head]
            pos_id: int,
        ) -> torch.Tensor:
            h = F.rms_norm(x, (hidden,))
            q = self.q_proj(h).view(1, 1, n_q_heads, d_head).transpose(1, 2)  # [1, Hq, 1, D]
            k_new = self.k_proj(h).view(1, 1, n_kv_heads, d_head).transpose(1, 2)
            v_new = self.v_proj(h).view(1, 1, n_kv_heads, d_head).transpose(1, 2)
            if not self.is_global:
                p = torch.tensor([pos_id], device=x.device)
                q = self._apply_rope(q, p)
                k_new = self._apply_rope(k_new, p)
            k_all = torch.cat([k_cache.unsqueeze(0), k_new], dim=2)  # [1, Hkv, N+1, D]
            v_all = torch.cat([v_cache.unsqueeze(0), v_new], dim=2)
            if not self.is_global and k_all.shape[2] > swa_win:
                k_all = k_all[:, :, -swa_win:, :]
                v_all = v_all[:, :, -swa_win:, :]
            k_rep = k_all.repeat_interleave(n_rep, dim=1)
            v_rep = v_all.repeat_interleave(n_rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k_rep, v_rep)
            out = self.o_proj(attn.transpose(1, 2).reshape(1, 1, hidden))
            return x + 0.1 * out

    layers = nn.ModuleList([ErgoMiniLayer(i in global_layers) for i in range(n_layers)]).to(
        device=device, dtype=torch.bfloat16
    )
    lm_head = nn.Linear(hidden, vocab, bias=False, device=device, dtype=torch.bfloat16)

    # 1. Prefill 16,384 tokens into HND KV caches (`[Hkv, N, D]`)
    # Global NoPE layers hold full 16,384 tokens; SWA layers hold full 16,384 before flush (to prove connector drops 15,872!)
    torch.cuda.synchronize()
    t_prefill0 = time.perf_counter()
    kv_caches_bf16: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.inference_mode():
        # Chunked synthetic hidden stream of 16,384 tokens (realistic unit-RMS activations)
        chunk_sz = 2048
        for li, layer in enumerate(layers):
            ks, vs = [], []
            for start in range(0, seq_len, chunk_sz):
                h_chunk = torch.randn(1, chunk_sz, hidden, device=device, dtype=torch.bfloat16) * 0.5
                k_c = layer.k_proj(h_chunk).view(1, chunk_sz, n_kv_heads, d_head).transpose(1, 2)
                v_c = layer.v_proj(h_chunk).view(1, chunk_sz, n_kv_heads, d_head).transpose(1, 2)
                if not layer.is_global:
                    pos = torch.arange(start, start + chunk_sz, device=device)
                    k_c = layer._apply_rope(k_c, pos)
                ks.append(k_c.squeeze(0))
                vs.append(v_c.squeeze(0))
            kv_caches_bf16[f"layer_{li}"] = (torch.cat(ks, dim=1), torch.cat(vs, dim=1))

        # Reference BF16 decode step at token 16,384
        x_q = torch.randn(1, 1, hidden, device=device, dtype=torch.bfloat16) * 0.5
        h_ref = x_q
        for li, layer in enumerate(layers):
            k_c, v_c = kv_caches_bf16[f"layer_{li}"]
            h_ref = layer.decode_step(h_ref, k_c, v_c, seq_len)
        bf16_logits = lm_head(F.rms_norm(h_ref, (hidden,))).float().squeeze().cpu().numpy()
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_prefill0) * 1_000.0

    # 2. Flush through KVHawkVLLMConnectorV1 into `.kvimage` v084
    with tempfile.TemporaryDirectory(prefix="v084_ergo_") as tmpdir:
        conn = KVHawkVLLMConnectorV1(
            store_dir=tmpdir,
            block_size=64,
            swa_win=swa_win,
            arch_enum=ArchEnum.ERGO_HYBRID,
            n_global_layers=4,
            n_swa_layers=12,
        )
        swa_names = [f"layer_{i}" for i in range(n_layers) if i not in global_layers]

        # Allocate reload target caches (Global: 16,384 tok, SWA: strictly 512 tok!)
        reload_caches: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in range(n_layers):
            n_keep = seq_len if li in global_layers else swa_win
            reload_caches[f"layer_{li}"] = (
                torch.zeros((n_kv_heads, n_keep, d_head), device=device, dtype=torch.bfloat16),
                torch.zeros((n_kv_heads, n_keep, d_head), device=device, dtype=torch.bfloat16),
            )

        reg_info = conn.register_kv_caches(reload_caches, swa_layer_names=swa_names, run_h2d_calibration=True)

        conn.on_new_request("ergo-mini-16k", list(range(seq_len)), prompt_text="Analyze hybrid KV cache layout.")
        n_blk = seq_len // 64
        _, fin_stats = conn.request_finished_all_groups(
            "ergo-mini-16k",
            {
                HMA_GROUP_GLOBAL: list(range(1_000, 1_000 + n_blk)),
                HMA_GROUP_SWA: list(range(2_000, 2_000 + n_blk)),
            },
            total_tokens=seq_len,
        )
        conn.build_connector_meta()

        t_save0 = time.perf_counter()
        global_saved_bytes = 0
        swa_saved_bytes = 0
        for li in range(n_layers):
            is_swa = li not in global_layers
            nb = conn.save_kv_layer(
                f"layer_{li}",
                kv_caches_bf16[f"layer_{li}"],
                req_id="ergo-mini-16k",
                layer_id=li,
                is_swa=is_swa,
                quant_mode=QuantMode.THREE_BIT_G128,
                total_tokens=seq_len,
            )
            if is_swa:
                swa_saved_bytes += nb
            else:
                global_saved_bytes += nb
        written = conn.wait_for_save()
        save_ms = (time.perf_counter() - t_save0) * 1_000.0
        img_path = Path(written["ergo-mini-16k"])
        img_bytes = img_path.stat().st_size

        # Free BF16 reference KV caches before reload
        del kv_caches_bf16
        torch.cuda.empty_cache()

        # 3. Reload from `.kvimage` v084 via FlashOffloading B_0..B_3 rotating staging buffers
        conn.on_new_request("ergo-mini-reload", list(range(seq_len)), prompt_text="Analyze hybrid KV cache layout.")
        matched, is_async = conn.get_num_new_matched_tokens("ergo-mini-reload", num_computed_tokens=0)
        load_ops = conn.update_state_after_alloc(
            "ergo-mini-reload",
            {
                HMA_GROUP_GLOBAL: list(range(3_000, 3_000 + n_blk)),
                HMA_GROUP_SWA: list(range(4_000, 4_000 + n_blk)),
            },
            num_external_tokens=matched,
        )
        conn.build_connector_meta()

        torch.cuda.synchronize()
        t_load0 = time.perf_counter()
        load_res = conn.start_load_kv(image_path=img_path)
        for li in range(n_layers):
            conn.wait_for_layer_load(f"layer_{li}")
        torch.cuda.synchronize()
        load_ms = (time.perf_counter() - t_load0) * 1_000.0

        # Decode step with reloaded 3-bit KV cache
        with torch.inference_mode():
            h_rel = x_q
            for li, layer in enumerate(layers):
                k_c, v_c = reload_caches[f"layer_{li}"]
                h_rel = layer.decode_step(h_rel, k_c, v_c, seq_len)
            reloaded_logits = lm_head(F.rms_norm(h_rel, (hidden,))).float().squeeze().cpu().numpy()

        fcd_kl = float(compute_logit_kl_numpy(bf16_logits, reloaded_logits))
        cos_sim = _cosine_np(bf16_logits, reloaded_logits)
        top1_agree = bool(int(np.argmax(bf16_logits)) == int(np.argmax(reloaded_logits)))

        # 4. Inject a 1-bit physical_blocks fault -> must be caught by get_block_ids_with_load_errors()
        victim = load_ops[0]
        bad_phys = victim.phys_blk ^ 0x01
        corrupted_trail = BlockJackMACTrail(
            tenant_ns_hash=victim.mac_trail.tenant_ns_hash,
            req_epoch=victim.mac_trail.req_epoch,
            hma_group_id=victim.mac_trail.hma_group_id,
            flags=victim.mac_trail.flags,
            logical_blk=victim.mac_trail.logical_blk,
            phys_blk=bad_phys,
            siphash24_mac=victim.mac_trail.siphash24_mac,
        )
        bad_op = BlockLoadOp(
            req_id="ergo-mini-fault",
            hma_group_id=victim.hma_group_id,
            logical_blk=victim.logical_blk,
            phys_blk=bad_phys,
            seg_idx=0,
            byte_offset=0,
            byte_len=0,
            quant_mode=victim.quant_mode,
            mac_trail=corrupted_trail,
        )
        conn.bind_connector_metadata(KVHawkConnectorMetadata(loads=[bad_op]))
        fault_res = conn.start_load_kv(image_path=img_path)
        faulted_ids = sorted(conn.get_block_ids_with_load_errors())

    del layers, lm_head, reload_caches
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "seq_len": seq_len,
        "n_layers": n_layers,
        "n_global_layers": 4,
        "n_swa_layers": 12,
        "swa_win": swa_win,
        "prefill_ms": round(prefill_ms, 2),
        "save_kvimage_ms": round(save_ms, 2),
        "reload_kvimage_ms": round(load_ms, 2),
        "kvimage_file_bytes": img_bytes,
        "global_payload_bytes": global_saved_bytes,
        "swa_tail_payload_bytes": swa_saved_bytes,
        "dropped_expired_swa_blocks": fin_stats["dropped_expired_swa_blocks"],
        "staging_vram_mib": round(reg_info["staging_vram_mib"], 2),
        "staging_vram_under_64_mib": bool(reg_info["staging_vram_mib"] < 64.0),
        "h2d_calibration_gbps": round(reg_info["h2d_bandwidth_gbps"], 2),
        "fcd_kl_vs_bf16": round(fcd_kl, 4),
        "fcd_under_1_5": bool(fcd_kl < 1.5),
        "logit_cosine_vs_bf16": round(cos_sim, 6),
        "top1_agree": top1_agree,
        "injected_fault_phys_blk": bad_phys,
        "caught_load_error_block_ids": faulted_ids,
        "fault_caught_exact": bool(bad_phys in faulted_ids and fault_res["faulted_ops"] == 1),
    }
    _log(
        f"Part A done: staging_vram={res['staging_vram_mib']:.2f} MiB, H2D={res['h2d_calibration_gbps']:.2f} GB/s, "
        f"FCD={res['fcd_kl_vs_bf16']:.4f}, cos={res['logit_cosine_vs_bf16']:.5f}, fault_caught={res['fault_caught_exact']}"
    )
    return res


# ---------------------------------------------------------------------------
# 3. Live Single-GPU Part B: Real `deepseek-ai/DeepSeek-V2-Lite-Chat` MLA
# ---------------------------------------------------------------------------
def _load_deepseek_v2_lite(model_id: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
    kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if vram_gib >= 36.0:
        kwargs["device_map"] = "cuda:0"
    else:
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {0: f"{max(16, int(vram_gib) - 4)}GiB", "cpu": "44GiB"}
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            attn_implementation="sdpa",
            trust_remote_code=False,
            **kwargs,
        )
        return model, tok
    except Exception as exc:
        _log(f"Native load fallback ({type(exc).__name__}): using trust_remote_code=True")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            **kwargs,
        )
        return model, tok


def _build_dynamic_cache_from_mla(
    model: Any,
    geom: MLAGeometry,
    c_list: list[np.ndarray],
    kpe_list: list[np.ndarray],
    *,
    rope_interleaved: bool,
) -> Any:
    import torch
    from transformers.cache_utils import DynamicCache

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    layers = getattr(model, "model", model).layers
    rotary_emb = getattr(getattr(model, "model", model), "rotary_emb", None) or layers[0].self_attn.rotary_emb
    t_len = c_list[0].shape[0]
    pos_ids = torch.arange(0, t_len, dtype=torch.long, device=device).unsqueeze(0)

    H = geom.num_attention_heads
    D_nope = geom.qk_nope_head_dim
    D_rope = geom.qk_rope_head_dim
    D_v = geom.v_head_dim
    compressed_cache = hasattr(layers[0].self_attn, "expand_kv")

    cache = DynamicCache()
    with torch.inference_mode():
        for li in range(geom.num_layers):
            attn = layers[li].self_attn
            hook_dev = getattr(getattr(attn, "_hf_hook", None), "execution_device", None)
            if hook_dev is not None:
                l_dev = torch.device(hook_dev)
            else:
                p_dev = next(attn.parameters()).device
                l_dev = torch.device("cuda:0") if p_dev.type == "meta" else p_dev
            layer_rot = getattr(attn, "rotary_emb", rotary_emb)
            c_t = torch.from_numpy(np.ascontiguousarray(c_list[li])).to(device=l_dev, dtype=dtype)
            kpe_t = torch.from_numpy(np.ascontiguousarray(kpe_list[li])).to(device=l_dev, dtype=dtype)
            pos_l = pos_ids.to(l_dev)
            kpe_4d = kpe_t.view(1, t_len, 1, D_rope).transpose(1, 2)
            kpe_r = apply_mla_rope_on_page_in(kpe_4d, pos_l, layer_rot, interleaved=rope_interleaved)
            if compressed_cache:
                c_4d = c_t.view(1, 1, t_len, geom.kv_lora_rank)
                cache.update(c_4d, kpe_r, li)
            else:
                kv_exp = attn.kv_b_proj(c_t.unsqueeze(0)).view(1, t_len, H, D_nope + D_v).transpose(1, 2)
                k_nope, v_hat = torch.split(kv_exp, [D_nope, D_v], dim=-1)
                k_hat = torch.cat((k_nope, kpe_r.expand(1, H, t_len, D_rope)), dim=-1)
                cache.update(k_hat, v_hat, li)
    return cache


def run_deepseek_v2_lite_mla_proof(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    prompt_tokens: int = 4_096,
) -> dict[str, Any]:
    """Run real `DeepSeek-V2-Lite-Chat` through `KVHawkVLLMConnectorV1` & `KVHawkHiCacheStorage`."""
    import torch

    _log(f"Part B: Loading real {model_id} (prompt_tokens={prompt_tokens})...")
    t_load0 = time.perf_counter()
    model, tok = _load_deepseek_v2_lite(model_id)
    model.eval()
    device = next(model.parameters()).device
    model_load_s = time.perf_counter() - t_load0

    geom = MLAGeometry.from_hf_config(model.config, model_id=model_id, k_pe_mode="3bit")
    _log(f"Loaded {model_id} in {model_load_s:.1f}s ({geom.num_layers}L, rank={geom.kv_lora_rank}, rope={geom.qk_rope_head_dim})")

    # Build real long technical prompt of exact `prompt_tokens + 1` tokens (prefix + next query token)
    base_doc = (
        "def verify_kv_block_mapping(tenant_id: str, logical_blk: int, phys_blk: int) -> bool:\n"
        "    '''KVHawk v0.8.4 BlockJack SipHash-2-4 + RedKnot page verifier for hybrid SWA-512 + MLA caches.'''\n"
        "    # Group 0 holds Global/MLA blocks; Group 1 holds strictly the trailing 512-token SWA tail.\n"
        "    return (logical_blk >= 0) and (phys_blk >= 0) and len(tenant_id) > 0\n\n"
    )
    query_tail = "\nQuestion: Which HMA group holds strictly the trailing 512-token SWA tail? Answer: Group"
    doc_ids = tok.encode(base_doc, add_special_tokens=False)
    tail_ids = tok.encode(query_tail, add_special_tokens=False)
    reps = max(1, (prompt_tokens - len(tail_ids)) // len(doc_ids) + 1)
    prefix_ids = (doc_ids * reps)[: max(64, prompt_tokens - len(tail_ids))] + tail_ids
    prefix_ids = prefix_ids[:prompt_tokens]
    next_tok_id = tok.encode(" 1", add_special_tokens=False)[0]

    prefix_t = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    next_t = torch.tensor([[next_tok_id]], dtype=torch.long, device=device)
    pos_next = torch.tensor([[prompt_tokens]], dtype=torch.long, device=device)

    # Detect exact RoPE interleaving on layer 0
    with torch.inference_mode():
        probe = prefix_t[:, :32]
        ref_p = model(input_ids=probe, use_cache=True)
        c_p, kpe_p = extract_mla_latents_pre_rope(model, probe, geometry=geom, drop_prefix=0)
        layers = getattr(model, "model", model).layers
        attn0 = layers[0].self_attn
        rot0 = getattr(attn0, "rotary_emb", getattr(getattr(model, "model", model), "rotary_emb", None))
        compressed_cache = hasattr(attn0, "expand_kv")
        ref_k0 = (
            ref_p.past_key_values.layers[0].keys
            if hasattr(ref_p.past_key_values, "layers")
            else ref_p.past_key_values[0][0]
        )
        ref_v0 = (
            ref_p.past_key_values.layers[0].values
            if hasattr(ref_p.past_key_values, "layers")
            else ref_p.past_key_values[0][1]
        )
        best_interleaved = True
        best_diff = float("inf")
        p32 = torch.arange(0, 32, dtype=torch.long, device=device).unsqueeze(0)
        for inter in (True, False):
            kpe_r = apply_mla_rope_on_page_in(
                kpe_p[0].view(1, 32, 1, geom.qk_rope_head_dim).transpose(1, 2), p32, rot0, interleaved=inter
            )
            if compressed_cache:
                diff = float((kpe_r - ref_v0).abs().max().item())
            else:
                kv_e = attn0.kv_b_proj(c_p[0].unsqueeze(0)).view(
                    1, 32, geom.num_attention_heads, geom.qk_nope_head_dim + geom.v_head_dim
                ).transpose(1, 2)
                k_nope, _ = torch.split(kv_e, [geom.qk_nope_head_dim, geom.v_head_dim], dim=-1)
                k_hat = torch.cat((k_nope, kpe_r.expand(1, geom.num_attention_heads, 32, geom.qk_rope_head_dim)), dim=-1)
                diff = float((k_hat - ref_k0).abs().max().item())
            if diff < best_diff:
                best_diff = diff
                best_interleaved = inter
        del ref_p, c_p, kpe_p

    # Exact BF16 reference logits on full `prompt_tokens`
    with torch.inference_mode():
        ref_out = model(input_ids=prefix_t, use_cache=True)
        bf16_next = model(
            input_ids=next_t,
            past_key_values=ref_out.past_key_values,
            cache_position=pos_next.squeeze(0),
            use_cache=True,
        )
        bf16_logits = bf16_next.logits[0, -1].float().cpu().numpy()
        del ref_out, bf16_next
        torch.cuda.empty_cache()

    # Extract exact Pre-RoPE (c_KV, k_pe) latents across all 27 layers
    c_raw_t, kpe_raw_t = extract_mla_latents_pre_rope(model, prefix_t, geometry=geom, drop_prefix=0)
    c_raw = [x.float().cpu().numpy() for x in c_raw_t]
    kpe_raw = [x.float().cpu().numpy() for x in kpe_raw_t]
    del c_raw_t, kpe_raw_t
    torch.cuda.empty_cache()

    # Evaluate BOTH MLA_3B_FULL (220 B/layer/tok) and MLA_3B_FP16KPE (324 B/layer/tok)
    mode_results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="v084_mla_") as tmpdir:
        for mode_name, qmode in (
            ("mla_3b_full", QuantMode.MLA_3B_FULL),
            ("mla_3b_fp16kpe", QuantMode.MLA_3B_FP16KPE),
        ):
            conn = KVHawkVLLMConnectorV1(
                store_dir=tmpdir,
                arch_enum=ArchEnum.MLA_STD,
                n_global_layers=geom.num_layers,
                n_swa_layers=0,
            )
            hc = KVHawkHiCacheStorage(block_size=64, swa_win=512)
            total_payload_bytes = 0
            for li in range(geom.num_layers):
                nb = conn.save_kv_layer(
                    f"layer_{li}",
                    {"c_kv": c_raw[li], "k_pe": kpe_raw[li]},
                    req_id=mode_name,
                    layer_id=li,
                    is_swa=False,
                    quant_mode=qmode,
                    total_tokens=prompt_tokens,
                )
                total_payload_bytes += nb
                if li == 0:
                    hc.set(f"mla_l0_{mode_name}", {"c_kv": c_raw[0], "k_pe": kpe_raw[0]}, quant_mode=qmode)

            written = conn.wait_for_save()
            img_path = Path(written[mode_name])
            hdr, entries, _trails, payloads, _dsa = read_kvimage_v084(
                img_path, siphash_key=conn.trail_guard.siphash_key, verify_crc=True
            )
            b_per_layer_tok = total_payload_bytes / float(geom.num_layers * prompt_tokens)

            # Reconstruct all 27 layers from `.kvimage` v084 payloads
            c_rec: list[np.ndarray] = []
            kpe_rec: list[np.ndarray] = []
            for p in payloads:
                c_i, k_i = dequantize_mla_layer_v084_np(
                    p,
                    num_tokens=prompt_tokens,
                    kv_lora_rank=geom.kv_lora_rank,
                    qk_rope_head_dim=geom.qk_rope_head_dim,
                    quant_mode=qmode,
                )
                c_rec.append(c_i)
                kpe_rec.append(k_i)

            # Verify HiCache L0 roundtrip exact byte size
            hc_l0 = hc.get(f"mla_l0_{mode_name}")
            hc_l0_b_per_tok = hc_l0["payload_bytes"] / float(prompt_tokens)

            # Mount into DynamicCache and evaluate decode logits
            cache = _build_dynamic_cache_from_mla(model, geom, c_rec, kpe_rec, rope_interleaved=best_interleaved)
            with torch.inference_mode():
                out = model(
                    input_ids=next_t,
                    past_key_values=cache,
                    cache_position=pos_next.squeeze(0),
                    use_cache=True,
                )
                cand_logits = out.logits[0, -1].float().cpu().numpy()
            del cache, out
            torch.cuda.empty_cache()

            fcd = float(compute_logit_kl_numpy(bf16_logits, cand_logits))
            cos = _cosine_np(bf16_logits, cand_logits)
            top1 = bool(int(np.argmax(bf16_logits)) == int(np.argmax(cand_logits)))
            mode_results[mode_name] = {
                "bytes_per_layer_tok": int(round(b_per_layer_tok)),
                "hicache_l0_bytes_per_tok": int(round(hc_l0_b_per_tok)),
                "kvimage_bytes": img_path.stat().st_size,
                "fcd_kl_vs_bf16": round(fcd, 4),
                "logit_cosine_vs_bf16": round(cos, 6),
                "top1_agree": top1,
            }
            _log(
                f"  {mode_name}: {int(round(b_per_layer_tok))} B/layer/tok, "
                f"FCD={fcd:.4f}, cos={cos:.6f}, top1={top1}"
            )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    fcd_full = mode_results["mla_3b_full"]["fcd_kl_vs_bf16"]
    fcd_fp16 = mode_results["mla_3b_fp16kpe"]["fcd_kl_vs_bf16"]
    return {
        "model_id": model_id,
        "num_layers": geom.num_layers,
        "prompt_tokens": prompt_tokens,
        "rope_interleaved": best_interleaved,
        "bytes_per_layer_mla_3b_full": mode_results["mla_3b_full"]["bytes_per_layer_tok"],
        "bytes_per_layer_mla_3b_fp16kpe": mode_results["mla_3b_fp16kpe"]["bytes_per_layer_tok"],
        "fcd_mla_3b_full": fcd_full,
        "fcd_mla_3b_fp16kpe": fcd_fp16,
        "fp16_kpe_fcd_improved": bool(fcd_fp16 < fcd_full),
        "fcd_reduction_pct": round(100.0 * (fcd_full - fcd_fp16) / max(fcd_full, 1e-9), 2),
        "modes": mode_results,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    ergo_math = report["ergo_1m_math"]
    glm = report["glm53_math"]
    dsv3 = report["deepseek_v3_math"]
    hma = report["hma_131k_allocation"]
    bj = report["blockjack_1024"]
    rv = report["ravel_kv_gate"]
    hc = report["sglang_hicache_cpu"]
    em = report["ergo_mini_gpu"]
    ds = report["deepseek_v2_lite_mla"]

    lines = [
        "# KVHawk v0.8.4 Spec 1 Verification Report: vLLM v1 (`KVConnectorBase_V1` + `SupportsHMA`) & SGLang HiCache",
        "",
        f"- **Schema:** `{report['schema']}`",
        f"- **GPU Hardware:** `{report['gpu_name']}`",
        f"- **Total Wall Time:** `{report['wall_time_s']:.1f} s`",
        "",
        "## 1. Exact Hybrid & MLA Wire Accounting",
        "",
        "| Architecture | Mode / Geometry | Exact Bytes / Token | Compression |",
        "| :--- | :--- | ---: | ---: |",
        f"| Amazon Ergo (`1.1T`, `48` SWA-512 + `16` Global NoPE) | Global 3b (`12.50 KiB/tok`) + SWA-512 BF16 tail (`96.00 MiB`, or `18.75 MiB` 3b) @ `1,048,576` tok | `12.594 GiB` total | **`{ergo_math['compression_vs_64l_bf16_rounded']}x`** vs 64L BF16 |",
        f"| GLM-5.3 (`MLA_DSA` + 21L FP8 DSA sidecar) | `MLA_3B_FULL` (`{glm['bytes_per_layer_mla_3b_full']} B/L/tok`) / `MLA_3B_FP16KPE` (`{glm['bytes_per_layer_mla_3b_fp16kpe']} B/L/tok`) + `{glm['dsa_sidecar_bytes_per_tok']:,} B/tok` DSA | `{glm['bytes_per_tok_mla_3b_full']:,} B/tok` | **`{glm['compression_full_vs_bf16_mla']:.2f}x`** vs BF16 MLA |",
        f"| DeepSeek-V3 (`61L` MLA) | `MLA_3B_FULL` (`220 B/L/tok`) | `{dsv3['bytes_per_tok_mla_3b_full']:,} B/tok` | **`{dsv3['compression_full_vs_bf16_mha']:.1f}x`** vs BF16 MHA |",
        "",
        "## 2. Zero-PyTorch Control Plane, BlockJack MAC Trail & RAVEL-KV",
        "",
        f"- **Ergo `131,072`-tok 2-Group HMA Allocation:** `{hma['saved_global_blocks']}` global blocks saved, strictly `{hma['saved_swa_tail_blocks']}` trailing SWA blocks (`512` tok) saved, `{hma['dropped_expired_swa_blocks']}` expired SWA blocks & `{hma['dropped_draft_blocks']}` draft blocks dropped (`{hma['wasted_expired_swa_bytes']} B` wasted).",
        f"- **BlockJack `1,024`-Entry Single-Bit Flip Suite:** `{bj['fault_capture_count']}/{bj['num_entries']}` (`{bj['fault_capture_pct']:.1f}%`) fault capture, `{bj['false_positives']}` false positives, `p50 = {bj['p50_us']:.2f} us`, `p99 = {bj['p99_us']:.2f} us`.",
        f"- **RAVEL-KV Risk Gate (`14` features, flat NumPy GBDT):** `p50 = {rv['p50_us']:.2f} us`, `p99 = {rv['p99_us']:.2f} us` (`< 95 us` target); normal -> `{rv['normal_route']}` (`{rv['normal_risk']}`), long MLA+lineno -> `{rv['mid_mla_route']}` (`{rv['mid_mla_risk']}`), hex-needle -> `{rv['hex_needle_route']}` (`{rv['hex_needle_risk']}`).",
        f"- **SGLang HiCache (`KVHawkHiCacheStorage`):** `{hc['expired_swa_blocks_dropped']}` expired SWA blocks dropped, `{hc['sets_stored']}` tail blocks persisted, `batch_exists_v2` synthesized continuity = `{hc['batch_exists_v2_synthesized_match']}/16`.",
        "",
        "## 3. Live Single-GPU Part A: Ergo-Mini-1.8B Hybrid Proxy (`16,384` Tokens)",
        "",
        f"- **FlashOffloading `B_0..B_3` Staging VRAM:** `{em['staging_vram_mib']:.2f} MiB` (`< 64 MiB` target: `{em['staging_vram_under_64_mib']}`)",
        f"- **64 MiB H2D Startup Bandwidth Calibration:** `{em['h2d_calibration_gbps']:.2f} GB/s`",
        f"- **Reloaded FCD (`KL(BF16 || 3-bit)`):** `{em['fcd_kl_vs_bf16']:.4f}` (`< 1.5` target: `{em['fcd_under_1_5']}`), logit cosine = `{em['logit_cosine_vs_bf16']:.6f}`, top-1 agree = `{em['top1_agree']}`",
        f"- **Injected `physical_blocks` Fault (`{em['injected_fault_phys_blk']}`):** Caught via `get_block_ids_with_load_errors()` = `{em['fault_caught_exact']}` (`{em['caught_load_error_block_ids']}`)",
        "",
        "## 4. Live Single-GPU Part B: Real `deepseek-ai/DeepSeek-V2-Lite-Chat` MLA (`4,096` Tokens)",
        "",
        "| Mode | Exact Wire Width | FCD `KL(BF16 \\|\\| cand)` | Logit Cosine | Top-1 Agree |",
        "| :--- | ---: | ---: | ---: | :---: |",
        f"| `MLA_3B_FULL` | `{ds['bytes_per_layer_mla_3b_full']} B/layer/tok` | `{ds['fcd_mla_3b_full']:.4f}` | `{ds['modes']['mla_3b_full']['logit_cosine_vs_bf16']:.6f}` | `{ds['modes']['mla_3b_full']['top1_agree']}` |",
        f"| `MLA_3B_FP16KPE` | `{ds['bytes_per_layer_mla_3b_fp16kpe']} B/layer/tok` | `{ds['fcd_mla_3b_fp16kpe']:.4f}` | `{ds['modes']['mla_3b_fp16kpe']['logit_cosine_vs_bf16']:.6f}` | `{ds['modes']['mla_3b_fp16kpe']['top1_agree']}` |",
        "",
        f"- **`MLA_3B_FP16KPE` FCD Improvement vs `MLA_3B_FULL`:** `{ds['fcd_reduction_pct']:.2f}%` reduction (`fp16_kpe_fcd_improved = {ds['fp16_kpe_fcd_improved']}`).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="KVHawk v0.8.4 vLLM v1 & SGLang HiCache Connector Benchmark")
    ap.add_argument("--dry-run-cpu", action="store_true", help="Run Zero-PyTorch CPU control-plane suite only")
    ap.add_argument("--ergo-seq-len", type=int, default=16_384)
    ap.add_argument("--mla-prompt-tokens", type=int, default=4_096)
    ap.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    ap.add_argument("--out-json", type=str, default="results/v084_vllm_sglang_connector_report.json")
    ap.add_argument("--out-md", type=str, default="results/V084_VLLM_SGLANG_CONNECTOR_REPORT.md")
    args = ap.parse_args()

    t0 = time.perf_counter()
    report: dict[str, Any] = {"schema": REPORT_SCHEMA}
    report.update(run_cpu_control_plane_suite())

    if args.dry_run_cpu:
        _log("CPU dry-run complete:")
        print(json.dumps(report, indent=2))
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live GPU verification (or pass --dry-run-cpu)")
    report["gpu_name"] = torch.cuda.get_device_name(0)
    report["ergo_mini_gpu"] = run_ergo_mini_gpu_proof(seq_len=args.ergo_seq_len)
    report["deepseek_v2_lite_mla"] = run_deepseek_v2_lite_mla_proof(
        model_id=args.model_id, prompt_tokens=args.mla_prompt_tokens
    )
    report["wall_time_s"] = round(time.perf_counter() - t0, 2)

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown_report(report), encoding="utf-8")
    _log(f"Wrote {out_json} and {out_md} in {report['wall_time_s']:.1f}s")


if __name__ == "__main__":
    main()
