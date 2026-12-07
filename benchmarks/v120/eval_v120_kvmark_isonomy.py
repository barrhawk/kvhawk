#!/usr/bin/env python3
"""KVHawk v1.2.0 Play 5 Live GPU Benchmark: KVMark (KVH-253) + Isonomy (KVH-239).

Runs two real GPU proofs on an open model (default `Qwen/Qwen2.5-Coder-7B-Instruct`):
  - Proof A (`KVMark`): Embeds 64-bit keyed fragile inner-tensor watermarks directly
    into real 3-bit Pre-RoPE `.kvimage` KV tensors across all layers, evaluates
    16-task coding QA accuracy (BF16 vs 3-bit unwatermarked vs 3-bit KVMark),
    measures exact cosine similarity & verify latency, and runs 500 adversarial
    in-memory tamper/swap/HijackKV poisoning trials + 500 benign verifications.
  - Proof B (`Isonomy`): Runs a live timing side-channel attacker (`N=200` interleaved
    hit vs miss probes) against unprotected shared-prefix caching vs `IsonomyScheduler`
    constant-time bucketed dispatch + GPU dummy-work padding, reporting attacker
    ROC-AUC, KS-test p-value, mutual information (bits), and exact `B=16` throughput
    overhead (%).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure local src/ is importable when run standalone on Colab
_HERE = Path(__file__).resolve()
_CANDS = [Path("/tmp/kvhawk_src")]
if len(_HERE.parents) >= 3:
    _CANDS.insert(0, _HERE.parents[2] / "src")
for _cand in _CANDS:
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.dual_kv_paging import (
    DualKV3BitCodec,
    DualKV3BitImage,
    DualKVGeometry,
    encode_dual_kv_segment_gpu,
    page_in_dual_kv_to_dynamic_cache,
)
from kvhawk.kvmark_isonomy import (
    IsonomyBucketConfig,
    IsonomyRequest,
    IsonomyScheduler,
    KVMarkBlockContext,
    KVMarkWatermarker,
    audit_timing_side_channel,
)


# ---------------------------------------------------------------------------
# Realistic Multi-File Codebase Corpus & 16 Verifiable Coding QA Tasks
# ---------------------------------------------------------------------------
CODEBASE_FILES: list[tuple[str, str]] = [
    (
        "services/gateway/config.py",
        '''"""Gateway runtime configuration for Helios Payment Router."""

GATEWAY_PORT = 8443
GRPC_INTERNAL_PORT = 9104
MAX_CONCURRENT_STREAMS = 128
TLS_MIN_VERSION = "TLSv1.3"
IDEMPOTENCY_HEADER = "X-Helios-Idempotency-Key"
DEFAULT_CONNECT_TIMEOUT_MS = 1750
CIRCUIT_BREAKER_THRESHOLD = 7
CIRCUIT_BREAKER_RESET_SEC = 45
''',
    ),
    (
        "services/gateway/ratelimit.py",
        '''"""Token-bucket rate limiter with per-tenant burst quotas."""

class TenantRateLimiter:
    DEFAULT_RPS = 240
    BURST_MULTIPLIER = 3
    PENALTY_WINDOW_SEC = 120
    ERROR_CODE_THROTTLED = "ERR_HELIOS_429_BURST"

    def compute_burst_cap(self, tier_rps: int) -> int:
        return tier_rps * self.BURST_MULTIPLIER

    def retry_after_header(self) -> str:
        return "X-Helios-Retry-After-Ms"
''',
    ),
    (
        "services/ledger/settlement.py",
        '''"""Double-entry settlement engine and fee schedule."""

SETTLEMENT_CURRENCY = "USD"
BASIS_POINTS_DOMESTIC = 29
BASIS_POINTS_CROSS_BORDER = 85
FIXED_CLEARING_FEE_CENTS = 30
LEDGER_TABLE_NAME = "helios_ledger_entries_v4"
RECONCILIATION_CRON = "15 2 * * *"

def calculate_domestic_fee_cents(amount_cents: int) -> int:
    return (amount_cents * BASIS_POINTS_DOMESTIC) // 10000 + FIXED_CLEARING_FEE_CENTS
''',
    ),
    (
        "services/crypto/vault_signer.py",
        '''"""HSM envelope signing and key rotation constants."""

SIGNING_ALGORITHM = "Ed25519-BLAKE2b"
KEY_ROTATION_DAYS = 90
ENVELOPE_MAGIC_BYTES = "HLV4"
MAX_CLOCK_SKEW_SEC = 180
ATTESTATION_HEADER = "X-Helios-Attest-Sig"
NONCE_LENGTH_BYTES = 24
''',
    ),
    (
        "services/storage/shard_router.py",
        '''"""Consistent-hash shard router for multi-region PostgreSQL."""

NUM_VIRTUAL_NODES = 256
PRIMARY_REGION = "us-west-2"
FAILOVER_REGION = "eu-central-1"
REPLICA_READ_LAG_LIMIT_MS = 450
SHARD_KEY_COLUMN = "merchant_account_uuid"
BACKUP_RETENTION_DAYS = 35
''',
    ),
    (
        "services/telemetry/audit_sink.py",
        '''"""Immutable audit log shipper and alert routing."""

AUDIT_TOPIC_NAME = "helios.security.audit.v2"
PAGERDUTY_SEVERITY_CRITICAL = "SEV1_IMMEDIATE"
BATCH_FLUSH_INTERVAL_MS = 500
MAX_BATCH_EVENTS = 512
PII_REDACTION_TOKEN = "[HELIOS_REDACTED]"
RETENTION_BUCKET = "s3://helios-immutable-audit-prod"
''',
    ),
]

QA_TASKS: list[dict[str, str]] = [
    {"id": "q01", "q": "What is the exact value of GATEWAY_PORT in services/gateway/config.py?", "expected": "8443"},
    {"id": "q02", "q": "What is the exact value of GRPC_INTERNAL_PORT in services/gateway/config.py?", "expected": "9104"},
    {"id": "q03", "q": "What is the exact HTTP header name stored in IDEMPOTENCY_HEADER?", "expected": "X-Helios-Idempotency-Key"},
    {"id": "q04", "q": "What is the exact value of DEFAULT_CONNECT_TIMEOUT_MS?", "expected": "1750"},
    {"id": "q05", "q": "What is the exact value of CIRCUIT_BREAKER_RESET_SEC?", "expected": "45"},
    {"id": "q06", "q": "What is the exact value of ERROR_CODE_THROTTLED in TenantRateLimiter?", "expected": "ERR_HELIOS_429_BURST"},
    {"id": "q07", "q": "What header string does TenantRateLimiter.retry_after_header() return?", "expected": "X-Helios-Retry-After-Ms"},
    {"id": "q08", "q": "What is the exact value of BASIS_POINTS_CROSS_BORDER in settlement.py?", "expected": "85"},
    {"id": "q09", "q": "What is the exact SQL table name in LEDGER_TABLE_NAME?", "expected": "helios_ledger_entries_v4"},
    {"id": "q10", "q": "What is the exact value of FIXED_CLEARING_FEE_CENTS?", "expected": "30"},
    {"id": "q11", "q": "What is the exact value of SIGNING_ALGORITHM in vault_signer.py?", "expected": "Ed25519-BLAKE2b"},
    {"id": "q12", "q": "What is the exact string in ENVELOPE_MAGIC_BYTES?", "expected": "HLV4"},
    {"id": "q13", "q": "What is the exact value of FAILOVER_REGION in shard_router.py?", "expected": "eu-central-1"},
    {"id": "q14", "q": "What is the exact column name in SHARD_KEY_COLUMN?", "expected": "merchant_account_uuid"},
    {"id": "q15", "q": "What is the exact topic string in AUDIT_TOPIC_NAME?", "expected": "helios.security.audit.v2"},
    {"id": "q16", "q": "What is the exact string in PII_REDACTION_TOKEN?", "expected": "[HELIOS_REDACTED]"},
]


def build_codebase_text() -> str:
    chunks = ["You are a precise code analysis assistant. Answer using ONLY the exact value from the repository.\n"]
    for rel_path, body in CODEBASE_FILES:
        chunks.append(f"\n### FILE: {rel_path}\n```python\n{body.strip()}\n```\n")
    return "".join(chunks)


def clone_dynamic_cache(cache: Any) -> Any:
    """Deep-clone a HuggingFace DynamicCache on GPU for clean repeated suffix queries."""
    from transformers.cache_utils import DynamicCache

    cloned = DynamicCache()
    # Handle both transformers 4.x (key_cache/value_cache) and 5.x (layers)
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for li in range(len(cache.key_cache)):
            cloned.update(cache.key_cache[li].clone(), cache.value_cache[li].clone(), li)
    elif hasattr(cache, "layers"):
        for li, layer in enumerate(cache.layers):
            cloned.update(layer.keys.clone(), layer.values.clone(), li)
    else:
        raise RuntimeError(f"Unsupported DynamicCache structure: {type(cache)}")
    return cloned


def greedy_generate_from_cache(
    model: Any,
    tokenizer: Any,
    base_cache: Any,
    prefix_len: int,
    question: str,
    *,
    max_new_tokens: int = 24,
) -> tuple[str, float]:
    import torch

    device = next(model.parameters()).device
    prompt = f"\nQuestion: {question}\nExact Answer:"
    q_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor([q_ids], dtype=torch.long, device=device)
    q_len = input_ids.shape[1]

    cache = clone_dynamic_cache(base_cache)
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.inference_mode():
        pos_ids = torch.arange(prefix_len, prefix_len + q_len, device=device, dtype=torch.long).unsqueeze(0)
        attn_mask = torch.ones((1, prefix_len + q_len), device=device, dtype=torch.long)
        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=cache,
            use_cache=True,
        )
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        generated = [int(next_tok.item())]
        cur_pos = prefix_len + q_len
        cache = out.past_key_values

        for _ in range(max_new_tokens - 1):
            if generated[-1] == tokenizer.eos_token_id:
                break
            step_pos = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
            step_mask = torch.ones((1, cur_pos + 1), device=device, dtype=torch.long)
            out = model(
                input_ids=next_tok,
                attention_mask=step_mask,
                position_ids=step_pos,
                past_key_values=cache,
                use_cache=True,
            )
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            tok_id = int(next_tok.item())
            generated.append(tok_id)
            cur_pos += 1
            cache = out.past_key_values
            decoded_so_far = tokenizer.decode(generated, skip_special_tokens=True)
            if "\n" in decoded_so_far.strip():
                break

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = tokenizer.decode(generated, skip_special_tokens=True).strip().splitlines()[0].strip()
    return text, elapsed_ms


def score_answer(pred: str, expected: str) -> bool:
    return expected.lower() in pred.lower()


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v1.2.0 Play 5 Live GPU Eval: KVMark + Isonomy")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--out-json", default="/tmp/v120_kvmark_isonomy_report.json")
    parser.add_argument("--n-probes", type=int, default=200, help="Total probes for Proof B (half hit, half miss)")
    parser.add_argument("--n-tamper-trials", type=int, default=500, help="Adversarial trials for Proof A")
    parser.add_argument("--block-tokens", type=int, default=32)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache

    assert torch.cuda.is_available(), "CUDA GPU is required for live v1.2.0 eval"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[v120] GPU: {gpu_name} ({gpu_vram_gb:.1f} GiB) | Model: {args.model_id}", flush=True)

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    load_s = time.perf_counter() - t_load0
    print(f"[v120] Model loaded in {load_s:.1f}s", flush=True)

    geom = DualKVGeometry.from_hf_config(model.config, model_id=args.model_id)
    codec = DualKV3BitCodec(geom.head_dim, num_layers=geom.num_layers)
    model_sha = hashlib.sha256(args.model_id.encode("utf-8")).hexdigest()[:32]

    # =========================================================================
    # PROOF A: KVMark (KVH-253) Live Quality + Security on Real 3-Bit .kvimage
    # =========================================================================
    print("\n=== PROOF A: KVMark (KVH-253) Live Quality + 500-Trial Security ===", flush=True)
    codebase_text = build_codebase_text()
    bos_ids = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else [tokenizer.encode("<|im_start|>", add_special_tokens=False)[0]]
    body_ids = tokenizer.encode(codebase_text, add_special_tokens=False)
    full_prefix_ids = bos_ids + body_ids
    prefix_len = len(full_prefix_ids)
    print(f"[Proof A] Codebase prefix length: {prefix_len} tokens ({len(QA_TASKS)} QA tasks)", flush=True)

    # 1. Arm 1: BF16 Baseline prefill
    device = next(model.parameters()).device
    full_tensor = torch.tensor([full_prefix_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        bf16_out = model(input_ids=full_tensor, use_cache=True)
    bf16_cache = bf16_out.past_key_values

    bf16_hits = 0
    bf16_records = []
    for task in QA_TASKS:
        pred, ms = greedy_generate_from_cache(model, tokenizer, bf16_cache, prefix_len, task["q"])
        ok = score_answer(pred, task["expected"])
        bf16_hits += int(ok)
        bf16_records.append({"id": task["id"], "expected": task["expected"], "pred": pred, "correct": ok, "ms": round(ms, 2)})
    print(f"[Proof A] Arm 1 BF16 baseline: {bf16_hits}/{len(QA_TASKS)}", flush=True)

    # 2. Mint real 3-bit Pre-RoPE .kvimage segment
    # Header = BOS sink (1 token); body = codebase tokens
    with torch.inference_mode():
        hdr_out = model(input_ids=torch.tensor([bos_ids], dtype=torch.long, device=device), use_cache=True)
    hdr_kv_cache = hdr_out.past_key_values
    if hasattr(hdr_kv_cache, "key_cache"):
        header_kv = [(hdr_kv_cache.key_cache[li].clone(), hdr_kv_cache.value_cache[li].clone()) for li in range(geom.num_layers)]
    else:
        header_kv = [(hdr_kv_cache.layers[li].keys.clone(), hdr_kv_cache.layers[li].values.clone()) for li in range(geom.num_layers)]

    k_idx_raw, k_norm_raw, v_idx_raw, v_norm_raw = encode_dual_kv_segment_gpu(
        model,
        codec,
        geom,
        sink_ids=bos_ids,
        left_ctx_ids=[],
        segment_token_ids=body_ids,
    )
    # Shapes from encode_dual_kv_segment_gpu:
    # k_idx_raw: [L, H, T, packed_dim] uint8, k_norm_raw: [L, H, T] float16

    with tempfile.TemporaryDirectory(prefix="kvmark_eval_") as tmpdir:
        # Arm 2: 3-bit unwatermarked .kvimage
        img_unwm = DualKV3BitImage(
            Path(tmpdir) / "unwatermarked",
            geometry=geom,
            codec_fingerprint=codec.fingerprint(),
        )
        img_unwm.write_segment(
            seg_id="repo_main",
            rel_path="repo_main.py",
            k_idx=k_idx_raw,
            k_norm=k_norm_raw,
            v_idx=v_idx_raw,
            v_norm=v_norm_raw,
        )
        img_unwm.save_manifest()
        cache_unwm, pagein_unwm_stats = page_in_dual_kv_to_dynamic_cache(
            img_unwm, model, header_kv=header_kv, header_len=len(bos_ids), codec=codec
        )

        unwm_hits = 0
        unwm_records = []
        for task in QA_TASKS:
            pred, ms = greedy_generate_from_cache(model, tokenizer, cache_unwm, prefix_len, task["q"])
            ok = score_answer(pred, task["expected"])
            unwm_hits += int(ok)
            unwm_records.append({"id": task["id"], "expected": task["expected"], "pred": pred, "correct": ok, "ms": round(ms, 2)})
        print(f"[Proof A] Arm 2 3-bit unwatermarked: {unwm_hits}/{len(QA_TASKS)}", flush=True)

        # Arm 3: 3-bit + KVMark (KVH-253) inner-tensor fragile watermark
        wm = KVMarkWatermarker(
            master_key=b"kvhawk-v120-prod-kvmark-key-256b",
            tag_bits=64,
            carrier_mode="hybrid",
            min_index_bits=8,
        )
        # Convert [L, H, T, packed_dim] -> list of (kp[T,H,P], kn[T,H], vp[T,H,P], vn[T,H])
        layers_th = [
            (
                np.ascontiguousarray(np.transpose(k_idx_raw[li], (1, 0, 2))),
                np.ascontiguousarray(np.transpose(k_norm_raw[li], (1, 0))),
                np.ascontiguousarray(np.transpose(v_idx_raw[li], (1, 0, 2))),
                np.ascontiguousarray(np.transpose(v_norm_raw[li], (1, 0))),
            )
            for li in range(geom.num_layers)
        ]

        wm_layers_th, embed_summary = wm.embed_kv_layers(
            layers_th,
            tenant_id="tenant-helios-prod",
            model_weight_sha=model_sha,
            block_tokens=args.block_tokens,
            sharing_group_id="grp-helios-core",
            skill_id="helios-repo-v4",
            inplace=False,
        )
        # Verify full 28-layer watermarked image (run 5 times for stable latency)
        full_verify_ms_list = []
        for _ in range(5):
            ver_summary = wm.verify_kv_layers(
                wm_layers_th,
                tenant_id="tenant-helios-prod",
                model_weight_sha=model_sha,
                block_tokens=args.block_tokens,
                sharing_group_id="grp-helios-core",
                skill_id="helios-repo-v4",
            )
            assert ver_summary.valid and ver_summary.failed_blocks == 0
            full_verify_ms_list.append(ver_summary.total_verify_ms)

        # Measure exact cosine similarity between watermarked-dequantized and unwatermarked-dequantized KV
        k_cos_vals, v_cos_vals = [], []
        for li in range(geom.num_layers):
            ko = codec.decode_np(layers_th[li][0], layers_th[li][1], layer_idx=li, kind="k")
            kw = codec.decode_np(wm_layers_th[li][0], wm_layers_th[li][1], layer_idx=li, kind="k")
            vo = codec.decode_np(layers_th[li][2], layers_th[li][3], layer_idx=li, kind="v")
            vw = codec.decode_np(wm_layers_th[li][2], wm_layers_th[li][3], layer_idx=li, kind="v")
            k_cos = np.sum(ko * kw, axis=-1) / (np.linalg.norm(ko, axis=-1) * np.linalg.norm(kw, axis=-1) + 1e-12)
            v_cos = np.sum(vo * vw, axis=-1) / (np.linalg.norm(vo, axis=-1) * np.linalg.norm(vw, axis=-1) + 1e-12)
            k_cos_vals.append(float(np.mean(k_cos)))
            v_cos_vals.append(float(np.mean(v_cos)))

        # Pack back to [L, H, T, packed_dim] and write watermarked .kvimage
        k_idx_wm = np.stack([np.transpose(wm_layers_th[li][0], (1, 0, 2)) for li in range(geom.num_layers)], axis=0)
        k_norm_wm = np.stack([np.transpose(wm_layers_th[li][1], (1, 0)) for li in range(geom.num_layers)], axis=0)
        v_idx_wm = np.stack([np.transpose(wm_layers_th[li][2], (1, 0, 2)) for li in range(geom.num_layers)], axis=0)
        v_norm_wm = np.stack([np.transpose(wm_layers_th[li][3], (1, 0)) for li in range(geom.num_layers)], axis=0)

        img_wm = DualKV3BitImage(
            Path(tmpdir) / "watermarked",
            geometry=geom,
            codec_fingerprint=codec.fingerprint(),
        )
        img_wm.write_segment(
            seg_id="repo_main",
            rel_path="repo_main.py",
            k_idx=k_idx_wm,
            k_norm=k_norm_wm,
            v_idx=v_idx_wm,
            v_norm=v_norm_wm,
        )
        img_wm.save_manifest()
        cache_wm, pagein_wm_stats = page_in_dual_kv_to_dynamic_cache(
            img_wm, model, header_kv=header_kv, header_len=len(bos_ids), codec=codec
        )

        wm_hits = 0
        wm_records = []
        exact_match_vs_unwm = 0
        for idx_q, task in enumerate(QA_TASKS):
            pred, ms = greedy_generate_from_cache(model, tokenizer, cache_wm, prefix_len, task["q"])
            ok = score_answer(pred, task["expected"])
            wm_hits += int(ok)
            if pred == unwm_records[idx_q]["pred"]:
                exact_match_vs_unwm += 1
            wm_records.append({"id": task["id"], "expected": task["expected"], "pred": pred, "correct": ok, "ms": round(ms, 2)})

        print(
            f"[Proof A] Arm 3 3-bit KVMark: {wm_hits}/{len(QA_TASKS)} "
            f"(exact pred match vs unwatermarked: {exact_match_vs_unwm}/{len(QA_TASKS)}, "
            f"mean K-cos={np.mean(k_cos_vals):.6f}, mean V-cos={np.mean(v_cos_vals):.6f})",
            flush=True,
        )

        # 3. 500-trial adversarial in-memory tamper/swap/HijackKV poisoning test on REAL tensors
        rng = np.random.Generator(np.random.PCG64(20261202))
        n_trials = args.n_tamper_trials
        n_tokens_seg = int(wm_layers_th[0][0].shape[0])
        n_blocks_per_layer = (n_tokens_seg + args.block_tokens - 1) // args.block_tokens

        # 500 benign verifications -> measure FPR & per-block verify latency
        benign_fp = 0
        block_verify_ms = []
        for _ in range(n_trials):
            li = int(rng.integers(0, geom.num_layers))
            bi = int(rng.integers(0, n_blocks_per_layer))
            kind = "k" if int(rng.integers(0, 2)) == 0 else "v"
            start = bi * args.block_tokens
            end = min(start + args.block_tokens, n_tokens_seg)
            p_arr = wm_layers_th[li][0] if kind == "k" else wm_layers_th[li][2]
            n_arr = wm_layers_th[li][1] if kind == "k" else wm_layers_th[li][3]
            ctx = KVMarkBlockContext(
                tenant_id="tenant-helios-prod",
                model_weight_sha=model_sha,
                layer_idx=li,
                kind=kind,
                block_idx=bi,
                seq_offset=start,
                sharing_group_id="grp-helios-core",
                skill_id="helios-repo-v4",
            )
            res = wm.verify_block(p_arr[start:end], n_arr[start:end], context=ctx)
            block_verify_ms.append(res.verify_ms)
            if not res.valid:
                benign_fp += 1

        # 500 adversarial trials -> measure TPR / FN across 4 attack classes
        attack_breakdown = {
            "packed_1bit_flip": {"trials": 0, "detected": 0},
            "norm_1bit_flip": {"trials": 0, "detected": 0},
            "cross_block_layer_tenant_swap": {"trials": 0, "detected": 0},
            "hijackkv_token_poison": {"trials": 0, "detected": 0},
        }
        wm_wrong = KVMarkWatermarker(master_key=b"attacker-forged-key", tag_bits=64, carrier_mode="hybrid")

        for trial in range(n_trials):
            li = int(rng.integers(0, geom.num_layers))
            bi = int(rng.integers(0, max(1, n_blocks_per_layer - 1)))
            kind = "k" if int(rng.integers(0, 2)) == 0 else "v"
            start = bi * args.block_tokens
            end = min(start + args.block_tokens, n_tokens_seg)
            p_orig = wm_layers_th[li][0] if kind == "k" else wm_layers_th[li][2]
            n_orig = wm_layers_th[li][1] if kind == "k" else wm_layers_th[li][3]
            p_att = p_orig[start:end].copy()
            n_att = n_orig[start:end].copy()
            ctx = KVMarkBlockContext(
                tenant_id="tenant-helios-prod",
                model_weight_sha=model_sha,
                layer_idx=li,
                kind=kind,
                block_idx=bi,
                seq_offset=start,
                sharing_group_id="grp-helios-core",
                skill_id="helios-repo-v4",
            )
            ctx_att = ctx

            if trial < int(n_trials * 0.30):
                cls_name = "packed_1bit_flip"
                t_i = int(rng.integers(0, p_att.shape[0]))
                h_i = int(rng.integers(0, p_att.shape[1]))
                b_i = int(rng.integers(0, p_att.shape[2]))
                p_att[t_i, h_i, b_i] ^= np.uint8(1 << int(rng.integers(0, 8)))
                detected = not wm.verify_block(p_att, n_att, context=ctx_att).valid
            elif trial < int(n_trials * 0.60):
                cls_name = "norm_1bit_flip"
                t_i = int(rng.integers(0, n_att.shape[0]))
                h_i = int(rng.integers(0, n_att.shape[1]))
                n_att.view(np.uint16)[t_i, h_i] ^= np.uint16(1 << int(rng.integers(0, 16)))
                detected = not wm.verify_block(p_att, n_att, context=ctx_att).valid
            elif trial < int(n_trials * 0.80):
                cls_name = "cross_block_layer_tenant_swap"
                sub = trial % 4
                if sub == 0 and n_blocks_per_layer > 1:
                    other_bi = (bi + 1) % (n_blocks_per_layer - 1) if n_blocks_per_layer > 2 else 1 - bi
                    o_s = other_bi * args.block_tokens
                    o_e = min(o_s + (end - start), n_tokens_seg)
                    if o_e - o_s == end - start:
                        p_att = p_orig[o_s:o_e].copy()
                        n_att = n_orig[o_s:o_e].copy()
                    else:
                        ctx_att = KVMarkBlockContext(
                            tenant_id="tenant-attacker",
                            model_weight_sha=model_sha,
                            layer_idx=li,
                            kind=kind,
                            block_idx=bi,
                            seq_offset=start,
                            sharing_group_id="grp-helios-core",
                            skill_id="helios-repo-v4",
                        )
                    detected = not wm.verify_block(p_att, n_att, context=ctx_att).valid
                elif sub == 1:
                    ctx_att = KVMarkBlockContext(
                        tenant_id=ctx.tenant_id,
                        model_weight_sha=ctx.model_weight_sha,
                        layer_idx=(li + 1) % geom.num_layers,
                        kind=kind,
                        block_idx=bi,
                        seq_offset=start,
                        sharing_group_id=ctx.sharing_group_id,
                        skill_id=ctx.skill_id,
                    )
                    detected = not wm.verify_block(p_att, n_att, context=ctx_att).valid
                elif sub == 2:
                    ctx_att = KVMarkBlockContext(
                        tenant_id="tenant-evil-probe",
                        model_weight_sha=ctx.model_weight_sha,
                        layer_idx=li,
                        kind=kind,
                        block_idx=bi,
                        seq_offset=start,
                        sharing_group_id=ctx.sharing_group_id,
                        skill_id=ctx.skill_id,
                    )
                    detected = not wm.verify_block(p_att, n_att, context=ctx_att).valid
                else:
                    detected = not wm_wrong.verify_block(p_att, n_att, context=ctx_att).valid
            else:
                cls_name = "hijackkv_token_poison"
                # Splice a foreign token KV from another layer/position into this block
                other_li = (li + 7) % geom.num_layers
                other_p = wm_layers_th[other_li][0] if kind == "k" else wm_layers_th[other_li][2]
                other_n = wm_layers_th[other_li][1] if kind == "k" else wm_layers_th[other_li][3]
                tok_i = int(rng.integers(0, p_att.shape[0]))
                src_t = int(rng.integers(0, n_tokens_seg))
                p_att[tok_i] = other_p[src_t]
                n_att[tok_i] = other_n[src_t]
                detected = not wm.verify_block(p_att, n_att, context=ctx_att).valid

            attack_breakdown[cls_name]["trials"] += 1
            attack_breakdown[cls_name]["detected"] += int(detected)

        total_detected = sum(v["detected"] for v in attack_breakdown.values())
        total_fn = n_trials - total_detected
        print(
            f"[Proof A] Security: {total_detected}/{n_trials} detected (FN={total_fn}, FP={benign_fp}/{n_trials}), "
            f"per-block verify p50={np.percentile(block_verify_ms, 50):.4f} ms, "
            f"full 28-layer verify={np.mean(full_verify_ms_list):.2f} ms",
            flush=True,
        )

    # Free Proof A caches before Proof B
    del cache_unwm, cache_wm
    torch.cuda.empty_cache()

    # =========================================================================
    # PROOF B: Isonomy (KVH-239) Live Timing Side-Channel Attack vs Defense
    # =========================================================================
    print("\n=== PROOF B: Isonomy (KVH-239) Live Timing Side-Channel Attack vs Defense ===", flush=True)
    # Use a 1024-token shared prefix + 32-token probe suffix (total 1056 -> bucket 2048)
    probe_prefix_ids = full_prefix_ids[:1024] if len(full_prefix_ids) >= 1024 else (full_prefix_ids * 2)[:1024]
    probe_suffix_ids = tokenizer.encode(
        "\nQuestion: Summarize the settlement fee calculation and gateway port.\nAnswer:",
        add_special_tokens=False,
    )[:32]
    while len(probe_suffix_ids) < 32:
        probe_suffix_ids.append(probe_suffix_ids[-1])

    prefix_t = torch.tensor([probe_prefix_ids], dtype=torch.long, device=device)
    suffix_t = torch.tensor([probe_suffix_ids], dtype=torch.long, device=device)
    full_probe_t = torch.cat([prefix_t, suffix_t], dim=1)
    p_len = prefix_t.shape[1]
    s_len = suffix_t.shape[1]
    total_probe_len = p_len + s_len

    # Pre-warm shared prefix KV cache on GPU
    with torch.inference_mode():
        shared_prefix_cache = model(input_ids=prefix_t, use_cache=True).past_key_values
        # Warmup GPU kernels
        for _ in range(3):
            _ = model(input_ids=full_probe_t, use_cache=True)
            c_tmp = clone_dynamic_cache(shared_prefix_cache)
            pos_s = torch.arange(p_len, p_len + s_len, device=device, dtype=torch.long).unsqueeze(0)
            mask_s = torch.ones((1, p_len + s_len), device=device, dtype=torch.long)
            _ = model(input_ids=suffix_t, attention_mask=mask_s, position_ids=pos_s, past_key_values=c_tmp, use_cache=True)
    torch.cuda.synchronize()

    pos_suffix = torch.arange(p_len, p_len + s_len, device=device, dtype=torch.long).unsqueeze(0)
    mask_suffix = torch.ones((1, p_len + s_len), device=device, dtype=torch.long)

    def run_single_probe(is_hit: bool) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        with torch.inference_mode():
            if is_hit:
                c_tmp = clone_dynamic_cache(shared_prefix_cache)
                _ = model(
                    input_ids=suffix_t,
                    attention_mask=mask_suffix,
                    position_ids=pos_suffix,
                    past_key_values=c_tmp,
                    use_cache=True,
                )
            else:
                _ = model(input_ids=full_probe_t, use_cache=True)
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - t0) / 1e6

    # 1. Calibrate Isonomy bucket from 20 offline MISS probes
    cal_miss_ms = [run_single_probe(False) for _ in range(20)]
    iso_cfg = IsonomyBucketConfig(
        max_batch_size=16,
        quantum_ms=5.0,
        enable_dummy_work=True,
        spin_tail_ms=2.0,
    )
    scheduler = IsonomyScheduler(iso_cfg)
    bucket_tok = scheduler.select_token_bucket(total_probe_len)
    target_ms = scheduler.calibrate_bucket(bucket_tok, cal_miss_ms, safety_factor=1.15, percentile=99.0)
    print(
        f"[Proof B] Calibrated bucket={bucket_tok} from 20 MISS probes "
        f"(p50={np.percentile(cal_miss_ms, 50):.2f} ms, p99={np.percentile(cal_miss_ms, 99):.2f} ms) "
        f"-> target_release_ms={target_ms:.2f} ms",
        flush=True,
    )

    # Pre-allocate GPU dummy-work tensors (constant-power GPU matmul filler during hit padding)
    dummy_a = torch.randn((1024, 1024), device=device, dtype=torch.bfloat16)
    dummy_b = torch.randn((1024, 1024), device=device, dtype=torch.bfloat16)

    def gpu_dummy_work(budget_ms: float) -> None:
        end_ns = time.perf_counter_ns() + int(max(0.0, budget_ms - 1.0) * 1e6)
        while time.perf_counter_ns() < end_ns:
            _ = torch.mm(dummy_a, dummy_b)
            torch.cuda.synchronize()

    # 2. Interleaved N=200 probes (100 HIT + 100 MISS) — Unprotected
    n_half = args.n_probes // 2
    probe_schedule = [True] * n_half + [False] * n_half
    py_rng = random.Random(20261202)
    py_rng.shuffle(probe_schedule)

    unprot_hit_ms, unprot_miss_ms = [], []
    for is_hit in probe_schedule:
        dt = run_single_probe(is_hit)
        if is_hit:
            unprot_hit_ms.append(dt)
        else:
            unprot_miss_ms.append(dt)
    audit_unprot = audit_timing_side_channel(unprot_hit_ms, unprot_miss_ms)
    print(
        f"[Proof B] Unprotected (N={args.n_probes}): "
        f"hit={audit_unprot['hit_mean_ms']:.2f}ms, miss={audit_unprot['miss_mean_ms']:.2f}ms, "
        f"ROC-AUC={audit_unprot['attacker_roc_auc']:.4f}, "
        f"KS p={audit_unprot['ks_p_value']:.3e}, MI={audit_unprot['mutual_information_bits']:.4f} bits",
        flush=True,
    )

    # 3. Interleaved N=200 probes (100 HIT + 100 MISS) — Isonomy-protected
    py_rng.shuffle(probe_schedule)
    iso_hit_ms, iso_miss_ms = [], []
    overrun_count = 0
    for idx_p, is_hit in enumerate(probe_schedule):
        req = IsonomyRequest(
            request_id=f"probe-{idx_p}",
            tenant_id="tenant-attacker" if not is_hit else "tenant-victim-peer",
            sharing_group_id="grp-shared",
            prompt_tokens=total_probe_len,
            max_new_tokens=1,
            is_cache_hit=is_hit,
        )
        plan = scheduler.plan_batch([req])
        _, m = scheduler.execute_constant_time(
            plan,
            lambda _p, _hit=is_hit: run_single_probe(_hit),
            dummy_work_fn=gpu_dummy_work,
        )
        if m.overran_target:
            overrun_count += 1
        if is_hit:
            iso_hit_ms.append(m.total_visible_ms)
        else:
            iso_miss_ms.append(m.total_visible_ms)

    audit_iso = audit_timing_side_channel(iso_hit_ms, iso_miss_ms)
    print(
        f"[Proof B] Isonomy-Protected (N={args.n_probes}): "
        f"hit={audit_iso['hit_mean_ms']:.2f}ms, miss={audit_iso['miss_mean_ms']:.2f}ms, "
        f"ROC-AUC={audit_iso['attacker_roc_auc']:.4f}, "
        f"KS p={audit_iso['ks_p_value']:.4f}, MI={audit_iso['mutual_information_bits']:.4f} bits, "
        f"overruns={overrun_count}",
        flush=True,
    )

    # 4. B=16 Multi-Tenant Shared-Prefix Batch Throughput Overhead Measurement
    # Realistic B=16 batch: 12 cache HITs + 4 cache MISSes (75% shared-prefix hit rate),
    # each generating 16 decode tokens in lockstep B=16 after prefill.
    batch_size = 16
    n_decode_steps = 16
    n_batch_trials = 6
    b16_miss_slots = 4
    b16_hit_slots = batch_size - b16_miss_slots

    # Build a B=16 batched KV cache for lockstep decode timing
    with torch.inference_mode():
        b16_decode_ids = torch.full((batch_size, 1), int(probe_suffix_ids[-1]), dtype=torch.long, device=device)
        b16_cache_template = DynamicCache()
        if hasattr(shared_prefix_cache, "key_cache"):
            for li in range(geom.num_layers):
                k_rep = shared_prefix_cache.key_cache[li].expand(batch_size, -1, -1, -1).contiguous()
                v_rep = shared_prefix_cache.value_cache[li].expand(batch_size, -1, -1, -1).contiguous()
                b16_cache_template.update(k_rep, v_rep, li)
        else:
            for li, layer in enumerate(shared_prefix_cache.layers):
                k_rep = layer.keys.expand(batch_size, -1, -1, -1).contiguous()
                v_rep = layer.values.expand(batch_size, -1, -1, -1).contiguous()
                b16_cache_template.update(k_rep, v_rep, li)

    def run_b16_batch(use_isonomy: bool) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        with torch.inference_mode():
            # Prefill phase: 4 misses (full prefix+suffix) + 12 hits (suffix-only on cached prefix)
            def _prefill_work(_plan: Any = None) -> None:
                miss_batch = full_probe_t.expand(b16_miss_slots, -1).contiguous()
                _ = model(input_ids=miss_batch, use_cache=False)
                # Suffix prefill for 12 hit slots
                hit_cache = DynamicCache()
                if hasattr(shared_prefix_cache, "key_cache"):
                    for li in range(geom.num_layers):
                        hit_cache.update(
                            shared_prefix_cache.key_cache[li].expand(b16_hit_slots, -1, -1, -1).contiguous(),
                            shared_prefix_cache.value_cache[li].expand(b16_hit_slots, -1, -1, -1).contiguous(),
                            li,
                        )
                else:
                    for li, layer in enumerate(shared_prefix_cache.layers):
                        hit_cache.update(
                            layer.keys.expand(b16_hit_slots, -1, -1, -1).contiguous(),
                            layer.values.expand(b16_hit_slots, -1, -1, -1).contiguous(),
                            li,
                        )
                pos_h = pos_suffix.expand(b16_hit_slots, -1)
                mask_h = mask_suffix.expand(b16_hit_slots, -1)
                _ = model(
                    input_ids=suffix_t.expand(b16_hit_slots, -1),
                    attention_mask=mask_h,
                    position_ids=pos_h,
                    past_key_values=hit_cache,
                    use_cache=True,
                )
                torch.cuda.synchronize()

            if use_isonomy:
                reqs = [
                    IsonomyRequest(
                        f"b16-{i}", f"tenant-{i}", "grp-b16", prompt_tokens=total_probe_len, max_new_tokens=n_decode_steps
                    )
                    for i in range(batch_size)
                ]
                plan = b16_scheduler.plan_batch(reqs)
                b16_scheduler.execute_constant_time(plan, _prefill_work, dummy_work_fn=gpu_dummy_work)
            else:
                _prefill_work()

            # Lockstep B=16 decode phase (16 steps = 256 generated tokens/batch)
            dec_cache = clone_dynamic_cache(b16_cache_template)
            cur_p = p_len
            tok = b16_decode_ids
            for _ in range(n_decode_steps):
                step_pos = torch.full((batch_size, 1), cur_p, device=device, dtype=torch.long)
                step_mask = torch.ones((batch_size, cur_p + 1), device=device, dtype=torch.long)
                out = model(
                    input_ids=tok,
                    attention_mask=step_mask,
                    position_ids=step_pos,
                    past_key_values=dec_cache,
                    use_cache=True,
                )
                tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                dec_cache = out.past_key_values
                cur_p += 1
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - t0) / 1e6

    # Calibrate B=16 batch prefill bucket (worst-case: 4-miss + 12-hit mixed batch)
    b16_prefill_samples = []
    for _ in range(4):
        torch.cuda.synchronize()
        tp0 = time.perf_counter_ns()
        with torch.inference_mode():
            _ = model(input_ids=full_probe_t.expand(b16_miss_slots, -1).contiguous(), use_cache=False)
            hit_cache = DynamicCache()
            if hasattr(shared_prefix_cache, "key_cache"):
                for li in range(geom.num_layers):
                    hit_cache.update(
                        shared_prefix_cache.key_cache[li].expand(b16_hit_slots, -1, -1, -1).contiguous(),
                        shared_prefix_cache.value_cache[li].expand(b16_hit_slots, -1, -1, -1).contiguous(),
                        li,
                    )
            else:
                for li, layer in enumerate(shared_prefix_cache.layers):
                    hit_cache.update(
                        layer.keys.expand(b16_hit_slots, -1, -1, -1).contiguous(),
                        layer.values.expand(b16_hit_slots, -1, -1, -1).contiguous(),
                        li,
                    )
            _ = model(
                input_ids=suffix_t.expand(b16_hit_slots, -1),
                attention_mask=mask_suffix.expand(b16_hit_slots, -1),
                position_ids=pos_suffix.expand(b16_hit_slots, -1),
                past_key_values=hit_cache,
                use_cache=True,
            )
        torch.cuda.synchronize()
        b16_prefill_samples.append((time.perf_counter_ns() - tp0) / 1e6)

    b16_scheduler = IsonomyScheduler(
        IsonomyBucketConfig(max_batch_size=16, quantum_ms=5.0, enable_dummy_work=True, spin_tail_ms=2.0)
    )
    b16_target_ms = b16_scheduler.calibrate_bucket(bucket_tok, b16_prefill_samples, safety_factor=1.10, percentile=99.0)

    b16_unprot_ms = [run_b16_batch(False) for _ in range(n_batch_trials)]
    b16_iso_ms = [run_b16_batch(True) for _ in range(n_batch_trials)]
    tokens_per_batch = batch_size * n_decode_steps
    unprot_tps = tokens_per_batch / (float(np.mean(b16_unprot_ms)) / 1000.0)
    iso_tps = tokens_per_batch / (float(np.mean(b16_iso_ms)) / 1000.0)
    b16_overhead_pct = ((float(np.mean(b16_iso_ms)) - float(np.mean(b16_unprot_ms))) / float(np.mean(b16_unprot_ms))) * 100.0
    single_probe_unprot_mean = 0.5 * (audit_unprot["hit_mean_ms"] + audit_unprot["miss_mean_ms"])
    single_probe_iso_mean = 0.5 * (audit_iso["hit_mean_ms"] + audit_iso["miss_mean_ms"])
    single_probe_overhead_pct = ((single_probe_iso_mean - single_probe_unprot_mean) / single_probe_unprot_mean) * 100.0

    print(
        f"[Proof B] B=16 Batch Throughput: unprotected={unprot_tps:.1f} tok/s ({np.mean(b16_unprot_ms):.1f} ms), "
        f"Isonomy={iso_tps:.1f} tok/s ({np.mean(b16_iso_ms):.1f} ms), "
        f"B=16 overhead={b16_overhead_pct:+.2f}%, single-probe TTFT overhead={single_probe_overhead_pct:+.2f}%",
        flush=True,
    )

    report = {
        "schema": "kvhawk.v120.kvmark_isonomy_report/v1",
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_vram_gb": round(gpu_vram_gb, 2),
            "model_id": args.model_id,
            "geometry": geom.to_dict(),
            "model_load_s": round(load_s, 2),
        },
        "proof_a_kvmark": {
            "prefix_tokens": prefix_len,
            "num_tasks": len(QA_TASKS),
            "block_tokens": args.block_tokens,
            "carrier_mode": "hybrid",
            "tag_bits": 64,
            "min_index_bits": 8,
            "accuracy": {
                "bf16_baseline": f"{bf16_hits}/{len(QA_TASKS)}",
                "bf16_pct": round(100.0 * bf16_hits / len(QA_TASKS), 2),
                "three_bit_unwatermarked": f"{unwm_hits}/{len(QA_TASKS)}",
                "three_bit_unwatermarked_pct": round(100.0 * unwm_hits / len(QA_TASKS), 2),
                "three_bit_kvmark": f"{wm_hits}/{len(QA_TASKS)}",
                "three_bit_kvmark_pct": round(100.0 * wm_hits / len(QA_TASKS), 2),
                "exact_prediction_match_vs_unwatermarked": f"{exact_match_vs_unwm}/{len(QA_TASKS)}",
                "accuracy_delta_vs_unwatermarked_pct": round(100.0 * (wm_hits - unwm_hits) / len(QA_TASKS), 2),
            },
            "distortion": {
                "mean_k_cosine_sim": round(float(np.mean(k_cos_vals)), 7),
                "min_k_cosine_sim": round(float(np.min(k_cos_vals)), 7),
                "mean_v_cosine_sim": round(float(np.mean(v_cos_vals)), 7),
                "min_v_cosine_sim": round(float(np.min(v_cos_vals)), 7),
            },
            "embed_summary": embed_summary,
            "verify_latency": {
                "per_block_p50_ms": round(float(np.percentile(block_verify_ms, 50)), 4),
                "per_block_p95_ms": round(float(np.percentile(block_verify_ms, 95)), 4),
                "per_block_mean_ms": round(float(np.mean(block_verify_ms)), 4),
                "full_image_28layer_mean_ms": round(float(np.mean(full_verify_ms_list)), 3),
                "full_image_28layer_min_ms": round(float(np.min(full_verify_ms_list)), 3),
            },
            "security_500_trials": {
                "adversarial_trials": n_trials,
                "adversarial_detected": total_detected,
                "false_negatives": total_fn,
                "tpr_pct": round(100.0 * total_detected / n_trials, 4),
                "benign_trials": n_trials,
                "false_positives": benign_fp,
                "fpr_pct": round(100.0 * benign_fp / n_trials, 4),
                "attack_breakdown": attack_breakdown,
            },
            "pagein_unwatermarked_stats": pagein_unwm_stats,
            "pagein_kvmark_stats": pagein_wm_stats,
            "task_records": {
                "bf16": bf16_records,
                "unwatermarked": unwm_records,
                "kvmark": wm_records,
            },
        },
        "proof_b_isonomy": {
            "n_probes_total": args.n_probes,
            "n_hit_probes": n_half,
            "n_miss_probes": n_half,
            "prefix_tokens": p_len,
            "suffix_tokens": s_len,
            "bucket_tokens": bucket_tok,
            "quantum_ms": iso_cfg.quantum_ms,
            "calibrated_target_release_ms": target_ms,
            "overran_target_count": overrun_count,
            "unprotected": audit_unprot,
            "isonomy_protected": audit_iso,
            "throughput_b16": {
                "batch_size": batch_size,
                "decode_steps": n_decode_steps,
                "hit_slots": b16_hit_slots,
                "miss_slots": b16_miss_slots,
                "b16_calibrated_prefill_target_ms": b16_target_ms,
                "unprotected_batch_mean_ms": round(float(np.mean(b16_unprot_ms)), 2),
                "isonomy_batch_mean_ms": round(float(np.mean(b16_iso_ms)), 2),
                "unprotected_decode_tok_s": round(unprot_tps, 2),
                "isonomy_decode_tok_s": round(iso_tps, 2),
                "b16_throughput_overhead_pct": round(b16_overhead_pct, 2),
                "single_probe_50_50_ttft_overhead_pct": round(single_probe_overhead_pct, 2),
            },
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[v120] Report written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
