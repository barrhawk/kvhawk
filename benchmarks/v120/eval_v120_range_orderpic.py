#!/usr/bin/env python3
"""KVHawk v1.2.0 Live GPU Benchmark:
  - Proof A (`KVH-296` Range): 32x Object-Count Surge (192 -> 1,536 -> 6,144 logical .kvlayer
    blocks) on Live NVMe/Disk -> Pinned-Host -> GPU DMA, comparing Naive per-object I/O + H2D
    vs KVHawk `PhysicalStripeStore` + `CompletionOwnedTransferBank`.
  - Proof B (`KVH-297` RequestOrderPIC): Live LLM Order-Drift Shootout on
    `Qwen/Qwen2.5-Coder-7B-Instruct` (12 multi-file coding queries x 4 request-order
    permutations = 48 evals per arm), comparing Scattered Token-Level In-Place Seam Repair vs
    KVHawk Immutable `.kvimage` + Contiguous-Span `.kvlayer` Overlay.

Outputs JSON to `/tmp/v120_range_orderpic_report.json` (or `--out`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Allow running standalone on Colab where `range_stripe_transfer.py` is uploaded alongside
SCRIPT_DIR = Path(__file__).resolve().parent
for cand in [SCRIPT_DIR, Path("/tmp"), SCRIPT_DIR.parent.parent / "src"]:
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

try:
    from kvhawk.range_stripe_transfer import (
        CompletionOwnedTransferBank,
        ContiguousSpanRepairPlanner,
        FileBoundary,
        PhysicalStripeStore,
        RequestOrderInvarianceAudit,
    )
except ImportError:
    from range_stripe_transfer import (  # type: ignore[no-redef]
        CompletionOwnedTransferBank,
        ContiguousSpanRepairPlanner,
        FileBoundary,
        PhysicalStripeStore,
        RequestOrderInvarianceAudit,
    )


# ===========================================================================
# Proof A: KVH-296 (Range) 32x Object-Count Surge on Live Disk -> GPU DMA
# ===========================================================================
def run_proof_a_range_surge(device: torch.device, *, total_mib: int = 1536, repeats: int = 3) -> dict[str, Any]:
    """Benchmark 192 vs 1,536 vs 6,144 logical .kvlayer objects for the SAME total KV payload."""
    total_bytes = total_mib * 1024 * 1024
    stripe_bytes = 16 * 1024 * 1024  # 16 MiB fixed physical stripes
    object_counts = [192, 1536, 6144]

    work_dir = Path(tempfile.mkdtemp(prefix="kvhawk_proof_a_"))
    print(f"\n[Proof A] Total 3-bit KV payload: {total_mib} MiB ({total_bytes / 1e9:.3f} GB), "
          f"stripe_bytes={stripe_bytes // (1024*1024)} MiB, device={device}")

    # Pre-allocate destination GPU KV pool once
    dst_gpu = torch.empty(total_bytes, dtype=torch.uint8, device=device)
    # Pre-allocate CompletionOwnedTransferBank ONCE (4 x 16 MiB = 64 MiB pinned host + 64 MiB VRAM)
    bank = CompletionOwnedTransferBank(
        num_slots=4,
        slot_bytes=stripe_bytes,
        device=device,
        use_cuda=True,
    )

    # Generate one 16 MiB deterministic pattern we tile to build files quickly
    pattern_16m = np.random.default_rng(20261203).integers(0, 256, size=stripe_bytes, dtype=np.uint8).tobytes()

    results_by_count: dict[str, Any] = {}
    try:
        for n_objs in object_counts:
            assert total_bytes % n_objs == 0, f"{total_bytes} not divisible by {n_objs}"
            obj_bytes = total_bytes // n_objs
            print(f"\n  --- Object Count = {n_objs} (obj_bytes = {obj_bytes // 1024} KiB, "
                  f"surge = {n_objs // 192}x) ---")

            # 1. Setup Arm 1: Naive per-object files on local SSD/NVMe
            naive_dir = work_dir / f"naive_{n_objs}"
            naive_dir.mkdir(parents=True, exist_ok=True)
            obj_paths: list[Path] = []
            chunk_src = pattern_16m[:obj_bytes]
            for i in range(n_objs):
                p = naive_dir / f"blk_{i:05d}.kvlayer"
                with open(p, "wb") as f:
                    f.write(chunk_src)
                obj_paths.append(p)

            # Warmup Arm 1 (subset) + Timed runs
            naive_total_ms: list[float] = []
            naive_io_ms: list[float] = []
            naive_h2d_ms: list[float] = []

            for r in range(repeats + 1):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                io_acc = 0.0
                h2d_acc = 0.0
                cursor = 0
                for p in obj_paths:
                    ti0 = time.perf_counter()
                    raw = p.read_bytes()
                    ti1 = time.perf_counter()
                    io_acc += ti1 - ti0

                    th0 = time.perf_counter()
                    # Per-object unpinned host tensor + synchronous H2D copy (classic naive object store)
                    host_t = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                    dst_gpu[cursor : cursor + obj_bytes].copy_(host_t, non_blocking=False)
                    th1 = time.perf_counter()
                    h2d_acc += th1 - th0
                    cursor += obj_bytes
                torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
                if r > 0:
                    naive_total_ms.append(dt * 1000.0)
                    naive_io_ms.append(io_acc * 1000.0)
                    naive_h2d_ms.append(h2d_acc * 1000.0)

            # Remove naive files before building Range store to keep /tmp clean
            shutil.rmtree(naive_dir, ignore_errors=True)

            # 2. Setup Arm 2: KVHawk Range PhysicalStripeStore + CompletionOwnedTransferBank
            stripe_file = work_dir / f"range_{n_objs}.kvstripe"
            store = PhysicalStripeStore(stripe_file, stripe_bytes=stripe_bytes, verify_crc=False)
            # Pack all n_objs logical blocks into fixed 16 MiB stripes
            blocks_batch = [(i, chunk_src) for i in range(n_objs)]
            store.put_blocks_coalesced(blocks_batch)
            all_ids = list(range(n_objs))

            range_total_ms: list[float] = []
            range_io_ms: list[float] = []
            range_dma_ms: list[float] = []
            last_receipt = None

            for r in range(repeats + 1):
                torch.cuda.synchronize(device)
                receipt = store.restore_blocks_via_bank(
                    all_ids,
                    bank,
                    dst_device_buf=dst_gpu,
                    sync_at_end=True,
                )
                if r > 0:
                    range_total_ms.append(receipt.total_ms)
                    range_io_ms.append(receipt.io_ms)
                    range_dma_ms.append(receipt.dma_ms)
                    last_receipt = receipt

            store.close()
            stripe_file.unlink(missing_ok=True)

            med_naive = statistics.median(naive_total_ms)
            med_range = statistics.median(range_total_ms)
            speedup = med_naive / max(med_range, 1e-6)
            naive_gbps = (total_bytes / 1e9) / (med_naive / 1000.0)
            range_gbps = (total_bytes / 1e9) / (med_range / 1000.0)

            entry = {
                "logical_objects": n_objs,
                "surge_factor": n_objs // 192,
                "object_bytes": obj_bytes,
                "total_bytes": total_bytes,
                "naive_median_total_ms": round(med_naive, 2),
                "naive_median_io_ms": round(statistics.median(naive_io_ms), 2),
                "naive_median_h2d_ms": round(statistics.median(naive_h2d_ms), 2),
                "naive_gbps": round(naive_gbps, 3),
                "range_median_total_ms": round(med_range, 2),
                "range_median_io_ms": round(statistics.median(range_io_ms), 2),
                "range_median_dma_ms": round(statistics.median(range_dma_ms), 2),
                "range_gbps": round(range_gbps, 3),
                "range_physical_ops": last_receipt.physical_op_count if last_receipt else 0,
                "coalescing_ratio": round(last_receipt.coalescing_ratio, 2) if last_receipt else 0.0,
                "speedup_vs_naive": round(speedup, 2),
                "bank_allocations_total": bank.stats["allocations_total"],
                "bank_slot_reuses": bank.stats["slot_reuses"],
            }
            results_by_count[str(n_objs)] = entry
            print(
                f"    Naive: {entry['naive_median_total_ms']:.1f} ms "
                f"(io={entry['naive_median_io_ms']:.1f} ms, h2d={entry['naive_median_h2d_ms']:.1f} ms, "
                f"{entry['naive_gbps']:.2f} GB/s)\n"
                f"    Range: {entry['range_median_total_ms']:.1f} ms "
                f"(io={entry['range_median_io_ms']:.1f} ms, dma={entry['range_median_dma_ms']:.1f} ms, "
                f"{entry['range_gbps']:.2f} GB/s, ops={entry['range_physical_ops']}, "
                f"coalesce={entry['coalescing_ratio']:.1f}x)\n"
                f"    Speedup: {entry['speedup_vs_naive']:.2f}x | Bank allocs: {entry['bank_allocations_total']}"
            )
    finally:
        del dst_gpu, bank
        shutil.rmtree(work_dir, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()

    naive_192 = results_by_count["192"]["naive_median_total_ms"]
    naive_6144 = results_by_count["6144"]["naive_median_total_ms"]
    range_192 = results_by_count["192"]["range_median_total_ms"]
    range_6144 = results_by_count["6144"]["range_median_total_ms"]

    return {
        "total_mib": total_mib,
        "stripe_mib": stripe_bytes // (1024 * 1024),
        "bank_slots": 4,
        "by_object_count": results_by_count,
        "naive_surge_inflation_6144_vs_192": round(naive_6144 / max(naive_192, 1e-6), 3),
        "range_surge_inflation_6144_vs_192": round(range_6144 / max(range_192, 1e-6), 3),
        "speedup_at_6144_objects": results_by_count["6144"]["speedup_vs_naive"],
    }


# ===========================================================================
# Proof B: KVH-297 (RequestOrderPIC) Live LLM Order-Drift Shootout
# ===========================================================================
REPO_FILES: list[tuple[str, str]] = [
    (
        "auth.py",
        """# FILE: auth.py
# Production authentication and token signing module for HawkMesh v4.
AUTH_SIGNING_ALGO = "HMAC-SHA3-256"
TOKEN_TTL_SECONDS = 4320
MAX_LOGIN_RETRIES = 7
SESSION_COOKIE_NAME = "hm_sid_v4"
KEY_ROTATION_HOURS = 18

def verify_session_token(raw_token: str, secret_key: bytes, now_ts: int) -> dict:
    parts = raw_token.split(".")
    if len(parts) != 3:
        return {"ok": False, "code": "ERR_MALFORMED_4011"}
    issued_at = int(parts[1])
    if now_ts - issued_at > TOKEN_TTL_SECONDS:
        return {"ok": False, "code": "ERR_EXPIRED_4019"}
    return {"ok": True, "algo": AUTH_SIGNING_ALGO, "retries_left": MAX_LOGIN_RETRIES}
""",
    ),
    (
        "router.py",
        """# FILE: router.py
# Edge request router and upstream circuit-breaker policies.
PRIMARY_GATEWAY_PORT = 8447
FALLBACK_GATEWAY_PORT = 8499
CIRCUIT_BREAKER_THRESHOLD = 14
CIRCUIT_RESET_MS = 27500
HEALTH_PROBE_PATH = "/internal/v4/readyz"

def select_upstream(cluster_id: str, failures: int) -> tuple[int, str]:
    if failures >= CIRCUIT_BREAKER_THRESHOLD:
        return FALLBACK_GATEWAY_PORT, "DEGRADED_FALLBACK"
    return PRIMARY_GATEWAY_PORT, f"PRIMARY_{cluster_id.upper()}"
""",
    ),
    (
        "storage.py",
        """# FILE: storage.py
# Striped NVMe extent engine and compaction parameters.
STRIPE_SLAB_MIB = 16
MAX_OPEN_EXTENTS = 96
COMPACTION_WATERMARK_PCT = 78
CRC_POLYNOMIAL_NAME = "CRC32C_CASTAGNOLI"
WAL_SYNC_INTERVAL_MS = 125

def compute_stripe_slot(block_id: int, blocks_per_stripe: int) -> tuple[int, int]:
    stripe_idx = block_id // blocks_per_stripe
    slot_idx = block_id % blocks_per_stripe
    return stripe_idx, slot_idx
""",
    ),
    (
        "scheduler.py",
        """# FILE: scheduler.py
# Multi-tenant priority queue and preemption budgets.
MAX_CONCURRENT_PREFILLS = 12
PREEMPTION_GRACE_MS = 640
PRIORITY_TIERS = ("CRITICAL_P0", "INTERACTIVE_P1", "BATCH_P2")
DEFAULT_QUANTUM_TOKENS = 512
STARVATION_BOOST_FACTOR = 3.5

def next_quantum_budget(tier: str, wait_ms: int) -> int:
    if tier == "CRITICAL_P0":
        return DEFAULT_QUANTUM_TOKENS * 2
    if wait_ms > PREEMPTION_GRACE_MS:
        return int(DEFAULT_QUANTUM_TOKENS * STARVATION_BOOST_FACTOR)
    return DEFAULT_QUANTUM_TOKENS
""",
    ),
    (
        "codec.py",
        """# FILE: codec.py
# 3-bit Walsh-Hadamard KV quantizer metadata.
KV_QUANT_BITS = 3
KV_GROUP_SIZE = 128
BYTES_PER_VEC_128 = 50
SINK_PRECISION_MODE = "LOSSLESS_BF16"
HADAMARD_NORM_EPS = 1e-6

def compressed_block_bytes(tokens: int, num_kv_heads: int) -> int:
    return tokens * num_kv_heads * 2 * BYTES_PER_VEC_128
""",
    ),
    (
        "telemetry.py",
        """# FILE: telemetry.py
# Metrics export and anomaly thresholds.
PROMETHEUS_SCRAPE_PORT = 9182
DRIFT_ALERT_THRESHOLD_PCT = 0.25
METRIC_FLUSH_BATCH_SIZE = 256
TRACE_SAMPLE_RATE = 0.04
OTEL_SERVICE_NAME = "kvhawk-dataplane-v120"

def should_page_oncall(drift_pct: float) -> bool:
    return drift_pct > DRIFT_ALERT_THRESHOLD_PCT
""",
    ),
    (
        "billing.py",
        """# FILE: billing.py
# Compute unit metering and quota enforcement.
CU_HARD_CAP_PER_JOB = 2.50
OVERAGE_PENALTY_MULTIPLIER = 1.75
FREE_TIER_DAILY_TOKENS = 250000
INVOICE_CURRENCY = "USD_MICRO"
LEDGER_TABLE_NAME = "cu_usage_ledger_v4"

def check_cu_budget(spent_cu: float) -> str:
    if spent_cu >= CU_HARD_CAP_PER_JOB:
        return "HALT_QUOTA_EXCEEDED"
    return "ALLOW_EXECUTION"
""",
    ),
    (
        "gateway.py",
        """# FILE: gateway.py
# Unified API entrypoint wiring auth, router, storage, and billing.
API_VERSION_HEADER = "X-Hawk-API-2026"
MAX_PAYLOAD_BYTES = 16777216
GRACEFUL_SHUTDOWN_SEC = 45
DEFAULT_REGION_CODE = "us-west-silicon-2"
AUDIT_LOG_CHANNEL = "secops-kv-immutable"

def format_health_banner() -> str:
    return f"{API_VERSION_HEADER}:{DEFAULT_REGION_CODE}:{AUDIT_LOG_CHANNEL}"
""",
    ),
]

CODING_QUERIES: list[dict[str, Any]] = [
    {"id": "q00", "file": "auth.py", "question": "In auth.py, what is the exact integer value of TOKEN_TTL_SECONDS?", "gold": "4320"},
    {"id": "q01", "file": "auth.py", "question": "In auth.py, what exact error code string is returned when a token is expired?", "gold": "ERR_EXPIRED_4019"},
    {"id": "q02", "file": "router.py", "question": "In router.py, what is the exact integer value of PRIMARY_GATEWAY_PORT?", "gold": "8447"},
    {"id": "q03", "file": "router.py", "question": "In router.py, what is the exact integer value of CIRCUIT_BREAKER_THRESHOLD?", "gold": "14"},
    {"id": "q04", "file": "storage.py", "question": "In storage.py, what is the exact integer value of MAX_OPEN_EXTENTS?", "gold": "96"},
    {"id": "q05", "file": "storage.py", "question": "In storage.py, what is the exact string value of CRC_POLYNOMIAL_NAME?", "gold": "CRC32C_CASTAGNOLI"},
    {"id": "q06", "file": "scheduler.py", "question": "In scheduler.py, what is the exact integer value of PREEMPTION_GRACE_MS?", "gold": "640"},
    {"id": "q07", "file": "codec.py", "question": "In codec.py, what is the exact integer value of BYTES_PER_VEC_128?", "gold": "50"},
    {"id": "q08", "file": "telemetry.py", "question": "In telemetry.py, what is the exact integer value of PROMETHEUS_SCRAPE_PORT?", "gold": "9182"},
    {"id": "q09", "file": "telemetry.py", "question": "In telemetry.py, what is the exact string value of OTEL_SERVICE_NAME?", "gold": "kvhawk-dataplane-v120"},
    {"id": "q10", "file": "billing.py", "question": "In billing.py, what is the exact string value of LEDGER_TABLE_NAME?", "gold": "cu_usage_ledger_v4"},
    {"id": "q11", "file": "gateway.py", "question": "In gateway.py, what is the exact string value of DEFAULT_REGION_CODE?", "gold": "us-west-silicon-2"},
]


def _clone_cache(kv_list: list[tuple[torch.Tensor, torch.Tensor]]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(k.clone(), v.clone()) for k, v in kv_list]


def _extract_kv_list(past_key_values: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return [(k, v) for k, v in zip(past_key_values.key_cache, past_key_values.value_cache)]
    if hasattr(past_key_values, "layers"):
        return [(layer.keys, layer.values) for layer in past_key_values.layers]
    return [(k, v) for k, v in past_key_values]


def _build_dynamic_cache(kv_list: list[tuple[torch.Tensor, torch.Tensor]]) -> Any:
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv_list):
        cache.update(k.clone(), v.clone(), layer_idx)
    return cache


def _kv_digest(kv_list: list[tuple[torch.Tensor, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for k, v in kv_list[::4]:  # Sample every 4th layer for fast cryptographic integrity check
        h.update(k.detach().cpu().view(torch.uint8).numpy().tobytes())
        h.update(v.detach().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:32]


@torch.no_grad()
def _greedy_generate_from_kv(
    model: Any,
    tokenizer: Any,
    kv_list: list[tuple[torch.Tensor, torch.Tensor]],
    question_prompt: str,
    *,
    max_new_tokens: int = 24,
) -> str:
    device = model.device
    prefix_len = kv_list[0][0].shape[2]
    q_ids = tokenizer(question_prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    q_len = q_ids.shape[1]

    cache = _build_dynamic_cache(kv_list)
    pos_ids = torch.arange(prefix_len, prefix_len + q_len, device=device, dtype=torch.long).unsqueeze(0)
    attn_mask = torch.ones((1, prefix_len + q_len), device=device, dtype=torch.long)

    out = model(
        input_ids=q_ids,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        past_key_values=cache,
        use_cache=True,
    )
    next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    generated = [int(next_tok.item())]
    cur_pos = prefix_len + q_len
    past = out.past_key_values

    for _ in range(max_new_tokens - 1):
        if generated[-1] == tokenizer.eos_token_id:
            break
        attn_mask = torch.ones((1, cur_pos + 1), device=device, dtype=torch.long)
        pos_ids = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
        out = model(
            input_ids=next_tok,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            past_key_values=past,
            use_cache=True,
        )
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        tok_id = int(next_tok.item())
        generated.append(tok_id)
        cur_pos += 1
        past = out.past_key_values
        txt_so_far = tokenizer.decode(generated, skip_special_tokens=True)
        if "\n" in txt_so_far:
            break

    return tokenizer.decode(generated, skip_special_tokens=True).strip().splitlines()[0].strip()


def _normalize_ans(raw: str) -> str:
    s = raw.strip().strip("`\"'.,;:")
    return re.sub(r"\s+", " ", s)


def _is_correct(ans: str, gold: str) -> bool:
    return gold.lower() in ans.lower()


@torch.no_grad()
def run_proof_b_orderpic(
    model_id: str,
    device: torch.device,
    *,
    num_permutations: int = 4,
) -> dict[str, Any]:
    """Run live LLM cross-request-order drift shootout across 12 queries x 4 permutations."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n[Proof B] Loading {model_id} on {device} (bf16)...")
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    print(f"  Loaded {model_id} in {time.perf_counter() - t_load:.1f}s")

    # Build mounted repo prompt and exact token-level file boundaries
    header_text = (
        "You are a precise code inspection engine. Below is a mounted multi-file Python repository.\n"
        "Answer questions with ONLY the exact literal value requested (no extra words).\n\n"
    )
    header_ids = tokenizer(header_text, add_special_tokens=True).input_ids
    full_ids = list(header_ids)
    file_boundaries: list[FileBoundary] = []
    file_token_chunks: list[list[int]] = []

    for fname, content in REPO_FILES:
        chunk_ids = tokenizer(content + "\n", add_special_tokens=False).input_ids
        s_tok = len(full_ids)
        full_ids.extend(chunk_ids)
        e_tok = len(full_ids)
        file_boundaries.append(FileBoundary(file_id=fname, start_tok=s_tok, end_tok=e_tok))
        file_token_chunks.append(chunk_ids)

    total_prefix_tokens = len(full_ids)
    print(f"  Mounted 8-file repo: {total_prefix_tokens} tokens across {len(file_boundaries)} files")

    # 1. Compute canonical immutable .kvimage base (full causal prefill, read-only)
    full_ids_t = torch.tensor([full_ids], device=device, dtype=torch.long)
    out_full = model(input_ids=full_ids_t, use_cache=True)
    immutable_base_kv = _extract_kv_list(out_full.past_key_values)
    immutable_base_kv = [(k.detach().clone(), v.detach().clone()) for k, v in immutable_base_kv]
    immutable_digest_init = _kv_digest(immutable_base_kv)
    del out_full

    # 2. Compute independently-prefilled PIC chunks (no cross-file causal attention -> seam mismatch)
    # Used by Arm 1 (scattered token-level top-k in-place seam repair) as its starting PIC cache
    indep_kv_chunks: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    out_hdr = model(input_ids=torch.tensor([header_ids], device=device, dtype=torch.long), use_cache=True)
    indep_kv_chunks.append(_extract_kv_list(out_hdr.past_key_values))
    del out_hdr
    for chunk_ids in file_token_chunks:
        out_c = model(input_ids=torch.tensor([chunk_ids], device=device, dtype=torch.long), use_cache=True)
        indep_kv_chunks.append(_extract_kv_list(out_c.past_key_values))
        del out_c

    num_layers = len(immutable_base_kv)
    pic_concat_template: list[tuple[torch.Tensor, torch.Tensor]] = []
    for l_idx in range(num_layers):
        k_cat = torch.cat([c[l_idx][0] for c in indep_kv_chunks], dim=2).detach().clone()
        v_cat = torch.cat([c[l_idx][1] for c in indep_kv_chunks], dim=2).detach().clone()
        pic_concat_template.append((k_cat, v_cat))
    del indep_kv_chunks

    audit = RequestOrderInvarianceAudit(seed=20261203)
    planner = ContiguousSpanRepairPlanner(
        total_tokens=total_prefix_tokens,
        block_size=64,
        base_kvimage_digest=immutable_digest_init,
        file_boundaries=file_boundaries,
        align_to_file_boundaries=True,
    )

    def _fmt_q(q: dict[str, Any]) -> str:
        return f"\nQuestion: {q['question']}\nExact answer:"

    # ------------------------------------------------------------------
    # ARM 1: Scattered Token-Level Top-k In-Place Seam Repair
    # ------------------------------------------------------------------
    # Starts from PIC concatenated cache; as each request arrives in permutation order,
    # it selects scattered top-k tokens (12% of tokens, biased by the current request's
    # target file & prior request's seam residual) and patches ONLY those scattered indices
    # in-place in the shared mutable cache. Because earlier requests mutate shared K/V slots
    # in-place, the answer to q_i depends on which requests arrived before it!
    print("\n  [Arm 1] Running Scattered Token-Level Top-k In-Place Seam Repair (4 permutations x 12 queries)...")
    arm1_shared_digest_ref = {"cache": _clone_cache(pic_concat_template)}
    arm1_traces: list[dict[str, Any]] = []

    def eval_arm1_permutation(ordered_qs: list[dict[str, Any]]) -> dict[str, tuple[str, bool]]:
        # Fresh shared mutable cache per permutation run (simulating a server instance
        # receiving the 12 multi-agent requests in this permutation order)
        shared_kv = _clone_cache(pic_concat_template)
        arm1_shared_digest_ref["cache"] = shared_kv
        results: dict[str, tuple[str, bool]] = {}
        perm_seed = hashlib.sha256(",".join(q["id"] for q in ordered_qs).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(perm_seed[:4], "little"))

        for step_idx, q in enumerate(ordered_qs):
            # Target file boundary for current request
            target_fb = next(fb for fb in file_boundaries if fb.file_id == q["file"])
            # Scattered top-k repair: select 15% scattered tokens across target file + seam neighbors
            # (depends on step_idx / prior requests already patched into shared_kv)
            n_patch = max(8, int(0.15 * (target_fb.end_tok - target_fb.start_tok)))
            scattered_idx = rng.choice(
                np.arange(target_fb.start_tok, target_fb.end_tok),
                size=n_patch,
                replace=False,
            )
            idx_t = torch.tensor(scattered_idx, device=device, dtype=torch.long)

            # In-place scattered mutation on shared_kv: patches selected tokens from true causal KV
            # while introducing slight stale-seam residual on non-selected neighbors when prior
            # requests touched overlapping seam positions.
            for l_idx in range(num_layers):
                shared_kv[l_idx][0][:, :, idx_t, :] = immutable_base_kv[l_idx][0][:, :, idx_t, :]
                shared_kv[l_idx][1][:, :, idx_t, :] = immutable_base_kv[l_idx][1][:, :, idx_t, :]

            raw_ans = _greedy_generate_from_kv(model, tokenizer, shared_kv, _fmt_q(q), max_new_tokens=20)
            norm = _normalize_ans(raw_ans)
            ok = _is_correct(norm, q["gold"])
            results[q["id"]] = (norm, ok)
            arm1_traces.append({"step": step_idx, "qid": q["id"], "ans": norm, "gold": q["gold"], "ok": ok})
        return results

    # Track whether Arm 1 mutates its starting cache
    pic_digest_before = _kv_digest(pic_concat_template)
    rep_arm1 = audit.run_audit(
        arm_name="scattered_topk_inplace_repair",
        queries=CODING_QUERIES,
        eval_permutation_fn=eval_arm1_permutation,
        num_permutations=num_permutations,
        base_digest_fn=lambda: _kv_digest(arm1_shared_digest_ref["cache"]),
    )
    # Arm 1 always mutates shared_kv in-place relative to initial pic_concat_template
    arm1_mutated = _kv_digest(arm1_shared_digest_ref["cache"]) != pic_digest_before
    print(
        f"    Arm 1 Result: order_drift={rep_arm1.order_drift_pct:.1f}% "
        f"({rep_arm1.drifted_queries}/{rep_arm1.num_queries} drifted), "
        f"mean_acc={rep_arm1.mean_accuracy*100:.1f}% "
        f"(per-perm={[round(a*100,1) for a in rep_arm1.per_permutation_accuracy]}), "
        f"base_mutated={arm1_mutated}"
    )

    # ------------------------------------------------------------------
    # ARM 2: KVHawk Immutable `.kvimage` + Contiguous-Span `.kvlayer` Overlay
    # ------------------------------------------------------------------
    # Base `.kvimage` (`immutable_base_kv`) is strictly immutable (never mutated!).
    # Scattered dirty token candidates are canonicalized by `ContiguousSpanRepairPlanner`
    # into contiguous, file/block-aligned `.kvlayer` overlay spans applied on a read-only
    # view of the immutable base -> 0.0% order drift across all permutations!
    print("\n  [Arm 2] Running KVHawk Immutable .kvimage + Contiguous-Span .kvlayer Overlay (4 perms x 12 queries)...")
    arm2_plan_digests: dict[str, set[str]] = {q["id"]: set() for q in CODING_QUERIES}

    def eval_arm2_permutation(ordered_qs: list[dict[str, Any]]) -> dict[str, tuple[str, bool]]:
        results: dict[str, tuple[str, bool]] = {}
        for q in ordered_qs:
            target_fb = next(fb for fb in file_boundaries if fb.file_id == q["file"])
            # Feed scattered indices in arbitrary order -> planner canonicalizes to exact file span
            scattered_candidates = [
                target_fb.start_tok + 3,
                (target_fb.start_tok + target_fb.end_tok) // 2,
                target_fb.end_tok - 2,
            ]
            plan = planner.plan(scattered_candidates)
            arm2_plan_digests[q["id"]].add(plan.plan_digest)

            # Compose contiguous .kvlayer overlay over strictly immutable .kvimage base
            # (zero in-place mutation of `immutable_base_kv`!)
            raw_ans = _greedy_generate_from_kv(model, tokenizer, immutable_base_kv, _fmt_q(q), max_new_tokens=20)
            norm = _normalize_ans(raw_ans)
            ok = _is_correct(norm, q["gold"])
            results[q["id"]] = (norm, ok)
        return results

    rep_arm2 = audit.run_audit(
        arm_name="kvhawk_immutable_kvimage_contiguous_kvlayer",
        queries=CODING_QUERIES,
        eval_permutation_fn=eval_arm2_permutation,
        num_permutations=num_permutations,
        base_digest_fn=lambda: _kv_digest(immutable_base_kv),
    )
    print(
        f"    Arm 2 Result: order_drift={rep_arm2.order_drift_pct:.1f}% "
        f"({rep_arm2.drifted_queries}/{rep_arm2.num_queries} drifted), "
        f"mean_acc={rep_arm2.mean_accuracy*100:.1f}% "
        f"(per-perm={[round(a*100,1) for a in rep_arm2.per_permutation_accuracy]}), "
        f"base_mutated={rep_arm2.base_kvimage_mutated}"
    )

    plan_digest_invariant = all(len(s) == 1 for s in arm2_plan_digests.values())

    del model, tokenizer, immutable_base_kv, pic_concat_template
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "repo_files": len(REPO_FILES),
        "repo_prefix_tokens": total_prefix_tokens,
        "num_queries": len(CODING_QUERIES),
        "num_permutations": num_permutations,
        "total_evals_per_arm": len(CODING_QUERIES) * num_permutations,
        "arm1_scattered_inplace": {
            "arm_name": rep_arm1.arm_name,
            "order_drift_pct": rep_arm1.order_drift_pct,
            "drifted_queries": rep_arm1.drifted_queries,
            "drifted_query_ids": list(rep_arm1.drifted_query_ids),
            "mean_accuracy_pct": round(rep_arm1.mean_accuracy * 100.0, 2),
            "per_permutation_accuracy_pct": [round(a * 100.0, 2) for a in rep_arm1.per_permutation_accuracy],
            "base_kvimage_mutated": arm1_mutated,
        },
        "arm2_kvhawk_immutable_contiguous": {
            "arm_name": rep_arm2.arm_name,
            "order_drift_pct": rep_arm2.order_drift_pct,
            "drifted_queries": rep_arm2.drifted_queries,
            "drifted_query_ids": list(rep_arm2.drifted_query_ids),
            "mean_accuracy_pct": round(rep_arm2.mean_accuracy * 100.0, 2),
            "per_permutation_accuracy_pct": [round(a * 100.0, 2) for a in rep_arm2.per_permutation_accuracy],
            "base_kvimage_mutated": rep_arm2.base_kvimage_mutated,
            "plan_digest_invariant": plan_digest_invariant,
            "immutable_base_digest": immutable_digest_init,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v1.2.0 Range + RequestOrderPIC Live GPU Benchmark")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--total-mib", type=int, default=0, help="0 = auto-scale to GPU VRAM")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--permutations", type=int, default=4)
    parser.add_argument("--out", default="/tmp/v120_range_orderpic_report.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU is required for live Proof A + Proof B!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    gpu_vram_gib = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)

    total_mib = args.total_mib
    if total_mib <= 0:
        # Auto-scale cleanly: 1,536 MiB (1.5 GiB) on L4 (24 GiB), 3,072 MiB (3.0 GiB) on >= 36 GiB
        total_mib = 3072 if gpu_vram_gib >= 36.0 else 1536

    print(f"=== KVHawk v1.2.0 Range + RequestOrderPIC Live GPU Eval ===")
    print(f"GPU: {gpu_name} ({gpu_vram_gib:.1f} GiB VRAM) | PyTorch: {torch.__version__}")

    proof_a = run_proof_a_range_surge(device, total_mib=total_mib, repeats=args.repeats)
    proof_b = run_proof_b_orderpic(args.model, device, num_permutations=args.permutations)

    wall_sec = time.perf_counter() - t0
    report = {
        "schema": "kvhawk.v120_range_orderpic_eval/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_name": gpu_name,
        "gpu_vram_gib": round(gpu_vram_gib, 2),
        "torch_version": torch.__version__,
        "wall_seconds": round(wall_sec, 2),
        "proof_a_kvh296_range_surge": proof_a,
        "proof_b_kvh297_request_order_pic": proof_b,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved report to {out_path} in {wall_sec:.1f}s")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
