#!/usr/bin/env python3
"""Stage 1 4-GPU Parallel Worker (`4x NVIDIA L4`):
Fused Triton TurboQuant 3-Bit Attention + Real 131K -> 2M Multi-Needle & RULER Benchmark.

Arms:
  - GPU 0 (`micro_and_256k`):
      1) CUDA BF16 vs PyTorch FP32/BF16 numerical parity (K_len=4096, 32768; C=1 & C=512)
      2) Head-to-head Triton vs PyTorch eager microbenchmark at K_len=131K, 262K, 524K, 1,048,576
      3) Real Gemma-4-E2B (YaRN 8x) at 131K & 262K: 4-needle depth, multi-needle, 4-hop RULER, 32-tok decode
  - GPU 1 (`dense_524k_ruler`):
      Real Gemma-4-E2B (YaRN 8x) at 524,288 dense tokens: 4-needle + multi-needle + 4-hop RULER + decode tok/s
  - GPU 2 (`dense_1m_multi`):
      Real Gemma-4-E2B (YaRN 8x, 1.15 GiB KV) at 1,048,576 dense tokens: prefill vs 4,883s + 4-needle + multi-needle + RULER + decode tok/s
  - GPU 3 (`dense_2m_probe`):
      Real Gemma-4-E2B (YaRN 16x, ~2.30 GiB KV) at 2,097,152 dense tokens: prefill + 3-needle (0.10, 0.50, 0.90) + decode tok/s
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

import gemma4_1m_yarn_delta_pt as YD
import gemma4_turboquant_paging_pt as TQ
import hawk1b_engine as H1B
import triton_turboquant_attn as TTQ

os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

OUT_DIR = Path(os.environ.get("STAGE1_OUT_DIR", "/kaggle/working/triton_tq_stage1_out"))

FILLER = [
    "Telemetry notes from distributed cluster maintenance indicate steady queue throughput across regional shards while background compaction trims stale WAL segments without interrupting reader replicas.",
    "During quarterly archive reviews, infrastructure engineers verify checksum manifests, rotate ephemeral service certificates, and inspect cold-storage bucket lifecycles for compliance anomalies.",
    "Compiler optimization passes routinely inline small pure helper functions, hoist loop-invariant loads outside inner blocks, and fold constant bitmask expressions before register allocation.",
    "Oceanographic buoys record barometric pressure, salinity gradients, and surface current drift every fifteen minutes, transmitting compressed telemetry bursts over low-earth satellite relays.",
    "Municipal transit schedules balance peak commuter headway with off-peak maintenance windows so signaling relays and substation transformers undergo preventive inspection overnight.",
    "Botanical field journals catalog seasonal leaf emergence, soil moisture retention across clay and loam plots, and pollinator activity following early spring rainfall cycles.",
    "Subsea fiber repeater stations log laser pump currents, optical signal-to-noise margins, and thermal drift across transoceanic trunk segments during routine maintenance sweeps.",
    "Geophysical borehole arrays sample microseismic waveforms, pore-fluid pressure, and acoustic velocity anomalies continuously across basalt formations.",
]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_e2b_dir() -> str:
    env_dir = os.environ.get("E2B_MODEL_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    for cfgp in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(cfgp)
        if "gemma-4-e2b-it" in d.split("/"):
            return d
    raise FileNotFoundError("gemma-4-e2b-it not found via E2B_MODEL_DIR or /kaggle/input")


def _gemma4_eos_ids(tok) -> set[int]:
    ids = {1, 50, 106}
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    for sp in ("<turn|>", "<end_of_turn>", "<eos>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            ids.add(tid)
    return ids


def _build_chat_shell(tok, bos_id: int) -> tuple[list[int], str, str]:
    sentinel_ctx = "<<<STAGE1_DOC_SLOT>>>"
    sentinel_q = "<<<STAGE1_Q_SLOT>>>"
    shell = (
        f"You are analyzing a long system log and code archive.\n"
        f"--- BEGIN ARCHIVE ---\n{sentinel_ctx}\n--- END ARCHIVE ---\n\n"
        f"{sentinel_q}"
    )
    try:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": shell}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": shell}],
            tokenize=False,
            add_generation_prompt=True,
        )
    pre_txt, rest_txt = txt.split(sentinel_ctx, 1)
    mid_txt, post_txt = rest_txt.split(sentinel_q, 1)
    pre_ids = tok.encode(pre_txt, add_special_tokens=False)
    if not pre_ids or pre_ids[0] != bos_id:
        pre_ids = [bos_id] + pre_ids
    return pre_ids, mid_txt, post_txt


def build_diverse_haystack(tok, n_tokens: int, seed: int = 20261122) -> list[int]:
    """Generate ~65K tokens of varied non-6-digit log lines in Rust tokenizer and tile cleanly."""
    rng = random.Random(seed)
    lines = []
    for i in range(1800):
        s_a = FILLER[(i * 3 + rng.randint(0, 7)) % len(FILLER)]
        lines.append(f"[Log #{i:04d} node={rng.randint(100,99999)} seq={rng.randint(10,99999)}] {s_a}\n")
    enc = tok(lines, add_special_tokens=False)["input_ids"]
    blk: list[int] = []
    for row in enc:
        blk.extend(row)
        if len(blk) >= 65536:
            break
    blk = blk[:65536]
    reps = (n_tokens // len(blk)) + 2
    return (blk * reps)[:n_tokens]


# ---------------------------------------------------------------------------
# GPU 0 Part 1 & Part 2: CUDA Parity + Triton vs PyTorch Microbenchmarks
# ---------------------------------------------------------------------------
def _make_cuda_kv_pkg(codec: TQ.TurboQuantCodec, h_kv: int, k_len: int, device: torch.device):
    k = torch.randn((1, h_kv, k_len, codec.dim), dtype=torch.bfloat16, device=device)
    v = torch.randn((1, h_kv, k_len, codec.dim), dtype=torch.bfloat16, device=device)
    k[:, :, :, 0] *= 15.0
    k[:, :, :, 7] *= 9.0
    kp = codec.quantize_keys(k)
    vp = codec.quantize_values(v)
    return kp, vp


def run_cuda_parity_checks(device: torch.device) -> list[dict]:
    torch.manual_seed(707)
    dim, h_q, h_kv = 512, 8, 1
    scale = 1.0 / math.sqrt(dim)
    codec = TQ.TurboQuantCodec(dim=dim, k_mse_bits=2, v_mse_bits=3, seed=1000, device=device)
    rows = []

    for k_len in (4096, 32768):
        kp, vp = _make_cuda_kv_pkg(codec, h_kv=h_kv, k_len=k_len, device=device)
        configs = [(1, False), (512, True), (512, False)]
        for c_len, causal in configs:
            q = torch.randn((1, h_q, c_len, dim), dtype=torch.bfloat16, device=device)
            ref_fp32 = H1B.turboquant_tiled_attention_fast(
                q.float(), kp, vp, codec, scale=scale, causal_from_end=causal,
                q_block=min(512, c_len), kv_block=16384, use_bf16_bmm=False,
            )
            ref_bf16 = H1B.turboquant_tiled_attention_fast(
                q, kp, vp, codec, scale=scale, causal_from_end=causal,
                q_block=min(512, c_len), kv_block=16384, use_bf16_bmm=True,
            )
            tri_bf16 = TTQ.turboquant_attention_triton(
                q, kp, vp, codec, scale=scale, causal_from_end=causal, use_bf16_dot=True,
            )
            assert torch.isfinite(tri_bf16).all(), f"Non-finite Triton output K={k_len} C={c_len}"

            diff_fp32 = float((tri_bf16.float() - ref_fp32).abs().max().item())
            diff_bf16 = float((tri_bf16.float() - ref_bf16.float()).abs().max().item())
            cos_fp32 = float(F.cosine_similarity(tri_bf16.float().flatten(), ref_fp32.flatten(), dim=0).item())
            cos_bf16 = float(F.cosine_similarity(tri_bf16.float().flatten(), ref_bf16.float().flatten(), dim=0).item())
            assert diff_fp32 < 3e-2 and cos_fp32 > 0.9995, (
                f"CUDA parity failed K={k_len} C={c_len} causal={causal}: diff={diff_fp32:.4f} cos={cos_fp32:.6f}"
            )
            row = {
                "k_len": k_len, "c_len": c_len, "causal": causal,
                "max_abs_diff_vs_fp32": round(diff_fp32, 6),
                "max_abs_diff_vs_bf16": round(diff_bf16, 6),
                "cos_vs_fp32": round(cos_fp32, 7),
                "cos_vs_bf16": round(cos_bf16, 7),
            }
            rows.append(row)
            log(f"  [CUDA PARITY OK] K={k_len:5d} C={c_len:3d} causal={str(causal):5s} | max_diff_fp32={diff_fp32:.4e} | cos={cos_fp32:.6f}")
        del kp, vp
    gc.collect(); torch.cuda.empty_cache()
    return rows


def run_microbenchmarks(device: torch.device) -> list[dict]:
    """Direct head-to-head Triton vs PyTorch eager microbenchmark up to 1,048,576 tokens."""
    torch.manual_seed(808)
    dim, h_q, h_kv = 512, 8, 1
    scale = 1.0 / math.sqrt(dim)
    codec = TQ.TurboQuantCodec(dim=dim, k_mse_bits=2, v_mse_bits=3, seed=1000, device=device)

    max_k = 1_048_576
    # Quantize 16K random KV tokens once and tile into a 1M buffer (~392 MiB total!)
    kp_16k, vp_16k = _make_cuda_kv_pkg(codec, h_kv=h_kv, k_len=16384, device=device)
    reps = max_k // 16384
    kp_full = {fk: torch.cat([t] * reps, dim=2) for fk, t in kp_16k.items()}
    vp_full = {fv: torch.cat([t] * reps, dim=2) for fv, t in vp_16k.items()}
    del kp_16k, vp_16k
    gc.collect(); torch.cuda.empty_cache()

    q_dec = torch.randn((1, h_q, 1, dim), dtype=torch.bfloat16, device=device)
    q_pre = torch.randn((1, h_q, 4096, dim), dtype=torch.bfloat16, device=device)

    def _bench_ms(fn, n_warm: int, n_rep: int) -> float:
        for _ in range(n_warm):
            _ = fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            _ = fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(times)

    rows = []
    for k_len in (131_072, 262_144, 524_288, 1_048_576):
        kp = {fk: t[:, :, :k_len, :] for fk, t in kp_full.items()}
        vp = {fv: t[:, :, :k_len, :] for fv, t in vp_full.items()}

        tri_dec_ms = _bench_ms(
            lambda: TTQ.turboquant_attention_triton(q_dec, kp, vp, codec, scale=scale, causal_from_end=False, use_bf16_dot=True),
            n_warm=2, n_rep=15,
        )
        pt_dec_ms = _bench_ms(
            lambda: H1B.turboquant_tiled_attention_fast(q_dec, kp, vp, codec, scale=scale, causal_from_end=False, q_block=1, kv_block=16384, use_bf16_bmm=True),
            n_warm=1, n_rep=(4 if k_len >= 524_288 else 6),
        )

        tri_pre_ms = _bench_ms(
            lambda: TTQ.turboquant_attention_triton(q_pre, kp, vp, codec, scale=scale, causal_from_end=True, use_bf16_dot=True),
            n_warm=1, n_rep=3,
        )
        pt_pre_ms = _bench_ms(
            lambda: H1B.turboquant_tiled_attention_fast(q_pre, kp, vp, codec, scale=scale, causal_from_end=True, q_block=512, kv_block=16384, use_bf16_bmm=True),
            n_warm=1, n_rep=(1 if k_len >= 524_288 else 2),
        )

        row = {
            "k_len": k_len,
            "decode_c1": {
                "triton_ms": round(tri_dec_ms, 3),
                "pytorch_ms": round(pt_dec_ms, 3),
                "speedup_x": round(pt_dec_ms / max(tri_dec_ms, 1e-4), 2),
                "implied_7layer_attn_tok_s": round(1000.0 / max(7.0 * tri_dec_ms, 1e-4), 1),
            },
            "prefill_c4096": {
                "triton_ms": round(tri_pre_ms, 2),
                "pytorch_ms": round(pt_pre_ms, 2),
                "speedup_x": round(pt_pre_ms / max(tri_pre_ms, 1e-4), 2),
            },
        }
        rows.append(row)
        log(
            f"  [MICRO K={k_len:7d}] C=1: Triton={tri_dec_ms:6.2f}ms vs PT={pt_dec_ms:7.2f}ms ({row['decode_c1']['speedup_x']:5.1f}x) | "
            f"C=4096: Triton={tri_pre_ms:7.1f}ms vs PT={pt_pre_ms:7.1f}ms ({row['prefill_c4096']['speedup_x']:4.1f}x)"
        )

    del kp_full, vp_full, q_dec, q_pre
    gc.collect(); torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------------
# Multi-Needle + 4-Hop RULER Variable-Tracking Suite Builder & Runner
# ---------------------------------------------------------------------------
def build_eval_document_and_suite(tok, bos_id: int, haystack: list[int], target_len: int, seed: int, include_ruler: bool = True):
    """Build a single `<target_len>` document with:
      - 4 needles at depths [0.10, 0.35, 0.65, 0.90] (or 3 needles [0.10, 0.50, 0.90] when `include_ruler=False`)
      - Optional 4-hop RULER Variable-Tracking chain at depths [0.15, 0.40, 0.65, 0.85]
    """
    rng = random.Random(seed)
    pre_ids, mid_txt, post_txt = _build_chat_shell(tok, bos_id)
    # Leave ~160 tokens headroom so doc + query + 32 generated tokens stay strictly <= target_len
    doc_len = target_len - len(pre_ids) - 160

    insertions: list[tuple[float, list[int]]] = []
    single_queries: list[dict] = []

    if include_ruler:
        specs = [
            (0.10, "code", "OBSIDIAN"),
            (0.35, "passkey", "KESTREL"),
            (0.65, "code", "SOLSTICE"),
            (0.90, "passkey", "HALCYON"),
        ]
    else:
        specs = [
            (0.10, "code", "OBSIDIAN"),
            (0.50, "passkey", "KESTREL"),
            (0.90, "code", "SOLSTICE"),
        ]

    needle_answers: list[tuple[str, str, str]] = []
    for d_frac, kind, nm in specs:
        code = f"{rng.randint(100000, 999999)}"
        if kind == "code":
            fact = f"\n```python\ndef compute_{nm.lower()}_magic_checksum():\n    return {code}\n```\n"
            q = f"What exact 6-digit integer does Python function `compute_{nm.lower()}_magic_checksum()` return? Output ONLY the 6 digits."
        else:
            fact = f"\nIMPORTANT VAULT RECORD: The emergency override passkey for sector {nm} is {code}.\n"
            q = f"What is the exact 6-digit emergency override passkey for sector {nm}? Output ONLY the 6 digits."
        insertions.append((d_frac, tok.encode(fact, add_special_tokens=False)))
        needle_answers.append((nm, kind, code))
        single_queries.append({"id": f"needle_{nm.lower()}", "depth": d_frac, "kind": kind, "gt": code, "question": q, "max_new": 16})

    ruler_query = None
    if include_ruler:
        r_val = f"{rng.randint(100000, 999999)}"
        r_tag = f"R{rng.randint(100, 999)}"
        v0, v1, v2, v3 = f"VAR_{r_tag}_ROOT", f"VAR_{r_tag}_HOP1", f"VAR_{r_tag}_HOP2", f"VAR_{r_tag}_FINAL"
        hops = [
            (0.15, f"\n[ENV ASSIGN 0] Set {v0} = {r_val}.\n"),
            (0.42, f"\n[ENV ASSIGN 1] Set {v1} = {v0}.\n"),
            (0.68, f"\n[ENV ASSIGN 2] Set {v2} = {v1}.\n"),
            (0.85, f"\n[ENV ASSIGN 3] Set {v3} = {v2}.\n"),
        ]
        for df, htxt in hops:
            insertions.append((df, tok.encode(htxt, add_special_tokens=False)))
        ruler_query = {
            "id": "ruler_4hop_var_tracking",
            "gt": r_val,
            "chain": [v0, v1, v2, v3],
            "depths": [h[0] for h in hops],
            "question": f"Trace the variable assignment chain in the archive above to find the final 6-digit integer value of `{v3}`. Output ONLY the 6 digits.",
            "max_new": 24,
        }

    # Assemble single doc_ids cleanly around fractional positions without exceeding doc_len
    insertions.sort(key=lambda x: x[0])
    total_ins_len = sum(len(ids) for _, ids in insertions)
    filler_needed = doc_len - total_ins_len
    assert filler_needed > 0

    doc_ids: list[int] = []
    fill_cursor = 0
    prev_frac = 0.0
    for df, ins_ids in insertions:
        take = int(round((df - prev_frac) * filler_needed))
        if take > 0:
            doc_ids.extend(haystack[fill_cursor : fill_cursor + take])
            fill_cursor += take
        doc_ids.extend(ins_ids)
        prev_frac = df
    rem = doc_len - len(doc_ids)
    if rem > 0:
        doc_ids.extend(haystack[fill_cursor : fill_cursor + rem])
    doc_ids = doc_ids[:doc_len]

    multi_query = None
    if include_ruler:
        items_txt = "\n".join(
            f"{i+1}) compute_{nm.lower()}_magic_checksum()" if k == "code" else f"{i+1}) sector {nm} passkey"
            for i, (nm, k, _) in enumerate(needle_answers)
        )
        multi_query = {
            "id": "multi_needle_all4",
            "gts": [c for _, _, c in needle_answers],
            "question": f"Retrieve ALL FOUR 6-digit values from the archive above:\n{items_txt}\nOutput all four 6-digit numbers separated by spaces.",
            "max_new": 48,
        }

    decode_probe = {
        "id": "decode_throughput_32tok",
        "question": "Write a 60-word technical summary describing the distributed telemetry, compiler optimization, and infrastructure maintenance themes observed across the log archive.",
        "max_new": 32,
    }

    return {
        "prefill_ids": pre_ids + doc_ids,
        "mid_txt": mid_txt,
        "post_txt": post_txt,
        "single_queries": single_queries,
        "multi_query": multi_query,
        "ruler_query": ruler_query,
        "decode_probe": decode_probe,
    }


def eval_context_length(
    model,
    tok,
    bos_id: int,
    eos_ids: set[int],
    haystack: list[int],
    target_len: int,
    seed: int,
    include_ruler: bool,
    save_cb,
    tag: str,
) -> dict:
    device = torch.device("cuda:0")
    suite = build_eval_document_and_suite(tok, bos_id, haystack, target_len=target_len, seed=seed, include_ruler=include_ruler)
    prefill_seq = suite["prefill_ids"]
    inp_body = torch.tensor([prefill_seq], dtype=torch.long, device=device)

    cache = TTQ.PreallocTurboQuantKVCache(model, k_mse_bits=2, v_mse_bits=3, max_seq_len=target_len + 64)
    torch.cuda.reset_peak_memory_stats(device)

    def _pcb(done_t, tot_t, el_s, kv_m):
        log(f"  [{tag} L={target_len:,}] prefill {done_t:,}/{tot_t:,} ({100.0*done_t/tot_t:5.1f}%) | {el_s:6.1f}s ({done_t/max(el_s,1e-3):,.0f} tok/s) | kv={kv_m:6.1f} MiB")

    p_res = TTQ.prefill_into_cache_triton(
        model, inp_body, cache, chunk_size=4096, need_final_logits_state=False, use_bf16_dot=True, progress_cb=_pcb
    )
    del inp_body
    snap = cache.snapshot_state()
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)

    out = {
        "target_len": target_len,
        "prefill_tokens": len(prefill_seq),
        "prefill_s": p_res["prefill_s"],
        "prefill_tok_s": round(len(prefill_seq) / max(p_res["prefill_s"], 1e-4), 1),
        "kv_cache_mib": p_res["kv_cache_mib"],
        "peak_vram_gb": peak_gb,
        "single_needles": [],
        "multi_needle": None,
        "ruler_4hop": None,
        "decode_probe": None,
    }
    save_cb(out)
    log(f"  [{tag} L={target_len:,} PREFILLED] prefill={p_res['prefill_s']}s ({out['prefill_tok_s']} tok/s) | kv={p_res['kv_cache_mib']} MiB | peak={peak_gb} GB")

    def _run_q(q_text: str, max_new: int, q_eos: set[int]) -> tuple[dict, str]:
        cache.restore_state(snap)
        q_str = f"\n---\n{suite['mid_txt']}{q_text}{suite['post_txt']}"
        q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long, device=device)
        res = TTQ.generate_from_cache_triton(
            model, cache, q_ids, max_new_tokens=max_new, eos_ids=q_eos, chunk_size=4096, use_bf16_dot=True
        )
        pred_txt = tok.decode(res["generated_ids"], skip_special_tokens=True).strip()
        del q_ids
        return res, pred_txt

    # 1) Single Needles
    hits = 0
    for nq in suite["single_queries"]:
        res, pred = _run_q(nq["question"], nq["max_new"], eos_ids)
        ok = (nq["gt"] in pred)
        hits += int(ok)
        out["single_needles"].append({
            "id": nq["id"], "depth": nq["depth"], "kind": nq["kind"],
            "gt": nq["gt"], "pred": pred[:48], "ok": ok,
            "first_tok_upper_ms": res["first_tok_upper_ms"],
        })
        log(f"    [needle d={nq['depth']:.2f}] gt={nq['gt']} pred={pred[:20]!r} ok={ok}")
    out["single_needle_recall_pct"] = round(100.0 * hits / len(suite["single_queries"]), 1)
    save_cb(out)

    # 2) Multi-Needle All-4 Synthesis
    if suite["multi_query"] is not None:
        mq = suite["multi_query"]
        res, pred = _run_q(mq["question"], mq["max_new"], eos_ids)
        found = [g for g in mq["gts"] if g in pred]
        out["multi_needle"] = {
            "gts": mq["gts"], "found": found, "hits_of_4": len(found),
            "all_4_ok": (len(found) == len(mq["gts"])), "pred": pred[:120],
        }
        log(f"    [multi_needle] {len(found)}/4 found | all_ok={out['multi_needle']['all_4_ok']} | pred={pred[:60]!r}")
        save_cb(out)

    # 3) 4-Hop RULER Variable-Tracking
    if suite["ruler_query"] is not None:
        rq = suite["ruler_query"]
        res, pred = _run_q(rq["question"], rq["max_new"], eos_ids)
        ok = (rq["gt"] in pred)
        out["ruler_4hop"] = {
            "gt": rq["gt"], "pred": pred[:64], "ok": ok,
            "chain": rq["chain"], "depths": rq["depths"],
        }
        log(f"    [RULER 4-hop] gt={rq['gt']} pred={pred[:24]!r} ok={ok}")
        save_cb(out)

    # 4) Clean 32-token Decode Speed Probe (eos_ids=set() so all 32 tokens decode)
    dp = suite["decode_probe"]
    res, pred = _run_q(dp["question"], dp["max_new"], set())
    out["decode_probe"] = {
        "decode_steps": res["decode_steps"],
        "decode_s": res["decode_s"],
        "decode_tok_s": res["decode_tok_s"],
        "first_tok_upper_ms": res["first_tok_upper_ms"],
        "total_tokens_seen": res["total_tokens_seen"],
        "pred_preview": pred[:100],
    }
    log(f"    [DECODE 32-tok @ L={target_len:,}] steps={res['decode_steps']} | {res['decode_tok_s']} tok/s | first_upper={res['first_tok_upper_ms']}ms")
    save_cb(out)

    del cache, snap
    gc.collect(); torch.cuda.empty_cache()
    return out


def _load_e2b_and_yarn(factor: float, device: torch.device):
    e2b_dir = find_e2b_dir()
    tok = AutoTokenizer.from_pretrained(e2b_dir)
    bos_id = int(tok.bos_token_id or 2)
    eos_ids = _gemma4_eos_ids(tok)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        e2b_dir, dtype=torch.bfloat16, device_map={"": "cuda:0"}
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.vision_tower = None
    model.model.audio_tower = None
    gc.collect(); torch.cuda.empty_cache()
    yarn_info = YD.apply_global_only_yarn(model, factor=factor, orig_max_pos=131072, use_mscale=True)
    return model, tok, bos_id, eos_ids, yarn_info


def _run_e2b_lengths_arm(
    arm: str,
    device: torch.device,
    results: dict,
    save_fn,
    lengths: tuple[int, ...],
    factor: float,
    haystack_tokens: int,
    include_ruler: bool,
):
    model, tok, bos_id, eos_ids, yarn_info = _load_e2b_and_yarn(factor=factor, device=device)
    results["yarn_info"] = yarn_info
    results["lengths"] = {}
    haystack = build_diverse_haystack(tok, haystack_tokens, seed=202611)
    for L in lengths:
        seed = (100 + L) if len(lengths) > 1 else L
        def _cb(d, key=f"L_{L}"):
            results["lengths"][key] = d
            save_fn()
        eval_context_length(model, tok, bos_id, eos_ids, haystack, L, seed=seed, include_ruler=include_ruler, save_cb=_cb, tag=arm)
    save_fn()


def run_arm(arm: str):
    t0 = time.time()
    out_dir = Path(os.environ.get("STAGE1_OUT_DIR", str(OUT_DIR)))
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    out_p = out_dir / f"stage1_{arm}.json"
    results: dict = {"arm": arm}

    def _save():
        results["wall_s"] = round(time.time() - t0, 1)
        out_p.write_text(json.dumps(results, indent=2))

    if arm in ("parity_and_micro_only", "micro_and_256k"):
        log(f"[{arm}] Running CUDA parity verification...")
        results["cuda_parity"] = run_cuda_parity_checks(device)
        _save()

        log(f"[{arm}] Running Triton vs PyTorch microbenchmarks (131K -> 1M)...")
        results["microbench"] = run_microbenchmarks(device)
        _save()

        if arm == "micro_and_256k":
            _run_e2b_lengths_arm(arm, device, results, _save, (131_072, 262_144), factor=8.0, haystack_tokens=265_000, include_ruler=True)

    elif arm == "dense_131k_256k":
        _run_e2b_lengths_arm(arm, device, results, _save, (131_072, 262_144), factor=8.0, haystack_tokens=265_000, include_ruler=True)

    elif arm == "dense_524k_ruler":
        _run_e2b_lengths_arm(arm, device, results, _save, (524_288,), factor=8.0, haystack_tokens=530_000, include_ruler=True)

    elif arm == "dense_1m_multi":
        _run_e2b_lengths_arm(arm, device, results, _save, (1_048_576,), factor=8.0, haystack_tokens=1_052_000, include_ruler=True)

    elif arm == "dense_2m_probe":
        _run_e2b_lengths_arm(arm, device, results, _save, (2_097_152,), factor=16.0, haystack_tokens=2_102_000, include_ruler=False)

    else:
        raise ValueError(arm)

    _save()
    log(f"[{arm} DONE] wall={results['wall_s']}s | saved {out_p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arm",
        required=True,
        choices=["parity_and_micro_only", "dense_131k_256k", "micro_and_256k", "dense_524k_ruler", "dense_1m_multi", "dense_2m_probe"],
    )
    args = ap.parse_args()
    run_arm(args.arm)


if __name__ == "__main__":
    main()
