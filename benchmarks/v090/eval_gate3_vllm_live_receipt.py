"""KVHawk v0.9.0 Gate 3: Head-to-Head Live `vLLM` vs `KVHawk` Mutable-Repo
Benchmark Receipt under Real HBM Pressure.

Model: ``Qwen/Qwen2.5-Coder-7B-Instruct`` on real ``16,384``-token ``kvhawk``
repository (``8`` per-file segments x ``2,048`` tokens), replaying a
**12-turn mutable-repo developer session** with:
  - 4 mid-repo file mutations (turns 3, 6, 9, 12)
  - 3 forced HBM prefix evictions (turns 5, 8, 11)
  - 4 warm HBM-hit turns (turns 2, 4, 7, 10)
  - 1 cold turn (turn 1)

Compares 3 Arms on the EXACT SAME GPU & Workload:
  - **Arm A**: Stock ``vLLM`` (``enable_prefix_caching=True``, volatile HBM)
  - **Arm B**: Stock ``vLLM`` + ``KVHawkVLLMConnectorV1`` (``kv_transfer_config``
    + ``1024/1024`` ``BlockJackMACGuard`` tamper-injection fault catch)
  - **Arm C**: KVHawk Native 3-Bit (``CoWKVTree`` + v2 ``uint32`` Fused Split-K
    Dual-KV + CUDAGraph + 1-file incremental re-mint + ``175 MiB`` host-tier reload)

Zero-PyTorch default:
    Importing this module imports ZERO ``torch``, ``triton``, ``transformers``,
    or ``vllm`` at module level. Pass ``--dry-run-cpu`` to validate the 12-turn
    plan, byte accounting, BlockJack 1024/1024 fault catch, and 3-way JSON/CSV/MD
    artifact rendering without a GPU.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from kvhawk.connector_wire import ArchEnum, BlockJackTrailGuard, QuantMode, TierFlags
from kvhawk.cow_fork_kv import CoWKVTree
from kvhawk.dual_kv_paging import DualKVGeometry
from kvhawk.triton_dual_kv_attn import compute_dual_kv_active_bytes
from kvhawk.vllm_connector import (
    BlockLoadOp,
    HMA_GROUP_GLOBAL,
    KVConnectorRole,
    KVHawkConnectorMetadata,
    KVHawkVLLMConnectorV1,
)

BENCHMARK_SCHEMA = "kvhawk.v090.gate3_vllm_live_receipt/v1"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
NUM_SEGMENTS = 8
TOKENS_PER_SEGMENT = 2048
TOTAL_REPO_TOKENS = NUM_SEGMENTS * TOKENS_PER_SEGMENT  # 16,384
MAX_NEW_TOKENS = 64

QWEN25_7B_GEOMETRY = DualKVGeometry(
    model_id=DEFAULT_MODEL_ID,
    num_layers=28,
    num_kv_heads=4,
    head_dim=128,
    rotary_dim=128,
    rope_theta=1_000_000.0,
)

SYSTEM_HEADER = (
    "<|im_start|>system\n"
    "You are a precise code inspection assistant analyzing the live KVHawk repository. "
    "Always read the exact latest DEPLOY_TOKEN string literal from the requested file.<|im_end|>\n"
    "<|im_start|>user\n"
    "Below are 8 live Python source modules from the KVHawk repository.\n"
)

# 12-turn mutable-repo developer session schedule:
#   - 1 cold turn (1)
#   - 4 warm HBM-hit turns (2, 4, 7, 10)
#   - 4 mid-repo file mutations (3, 6, 9, 12)
#   - 3 forced HBM prefix evictions (5, 8, 11)
SESSION_SCHEDULE: tuple[dict[str, Any], ...] = (
    {"turn": 1, "regime": "cold", "mutate_seg": None, "query_seg": 0, "evict_hbm": False},
    {"turn": 2, "regime": "warm", "mutate_seg": None, "query_seg": 2, "evict_hbm": False},
    {"turn": 3, "regime": "mutation", "mutate_seg": 3, "query_seg": 3, "evict_hbm": False},
    {"turn": 4, "regime": "warm", "mutate_seg": None, "query_seg": 5, "evict_hbm": False},
    {"turn": 5, "regime": "eviction", "mutate_seg": None, "query_seg": 1, "evict_hbm": True},
    {"turn": 6, "regime": "mutation", "mutate_seg": 2, "query_seg": 2, "evict_hbm": False},
    {"turn": 7, "regime": "warm", "mutate_seg": None, "query_seg": 4, "evict_hbm": False},
    {"turn": 8, "regime": "eviction", "mutate_seg": None, "query_seg": 6, "evict_hbm": True},
    {"turn": 9, "regime": "mutation", "mutate_seg": 4, "query_seg": 4, "evict_hbm": False},
    {"turn": 10, "regime": "warm", "mutate_seg": None, "query_seg": 7, "evict_hbm": False},
    {"turn": 11, "regime": "eviction", "mutate_seg": None, "query_seg": 0, "evict_hbm": True},
    {"turn": 12, "regime": "mutation", "mutate_seg": 1, "query_seg": 1, "evict_hbm": False},
)


def _log(msg: str) -> None:
    print(f"[v090-gate3] {msg}", flush=True)


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q))


def select_repo_files(repo_src_dir: Path, n_files: int = NUM_SEGMENTS) -> list[Path]:
    """Deterministically select `n_files` real Python modules from `src/kvhawk/`."""
    candidates = sorted(
        p for p in repo_src_dir.glob("*.py")
        if p.is_file() and p.name != "__init__.py" and p.stat().st_size >= 6000
    )
    if len(candidates) < n_files:
        candidates = sorted(
            p for p in repo_src_dir.glob("*.py")
            if p.is_file() and p.name != "__init__.py"
        )
    if len(candidates) < n_files:
        raise RuntimeError(f"Expected at least {n_files} .py files in {repo_src_dir}, found {len(candidates)}")
    return candidates[:n_files]


def _seg_symbol_name(fpath: Path) -> str:
    stem = fpath.stem.upper().replace("-", "_")
    return f"{stem}_DEPLOY_TOKEN"


def _base_tag(seg_idx: int, fpath: Path) -> str:
    h = hashlib.sha256(f"base:{seg_idx}:{fpath.name}".encode("utf-8")).hexdigest()[:6].upper()
    return f"BASE_SEG{seg_idx}_{h}"


def _mutated_tag(turn_idx: int, seg_idx: int, fpath: Path) -> str:
    h = hashlib.sha256(f"mut:t{turn_idx}:s{seg_idx}:{fpath.name}".encode("utf-8")).hexdigest()[:6].upper()
    return f"MUT_T{turn_idx:02d}_S{seg_idx}_{h}"


def build_segment_text(fpath: Path, seg_idx: int, tag_value: str) -> str:
    """Wrap real `kvhawk` Python source with a deterministic `DEPLOY_TOKEN` anchor."""
    sym = _seg_symbol_name(fpath)
    raw = fpath.read_text(encoding="utf-8", errors="replace")
    header = (
        f"\n# ===== FILE {seg_idx}: src/kvhawk/{fpath.name} =====\n"
        f'{sym} = "{tag_value}"\n'
    )
    return header + raw


def build_turn_question(file_key: str, symbol_name: str) -> str:
    return (
        f"\nQuestion: In {file_key}, what is the exact string value assigned to `{symbol_name}`? "
        f"Reply with the exact string value on line 1, then briefly explain this module's role in 2 sentences.<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


@dataclass(frozen=True)
class Gate3TurnSpec:
    turn: int
    regime: str
    mutate_seg: int | None
    query_seg: int
    evict_hbm: bool
    query_file_key: str
    symbol_name: str
    expected_tag: str
    stale_tag: str | None
    invalidated_downstream_segs: int
    invalidated_downstream_tokens: int


def build_gate3_session_plan(
    repo_src_dir: Path,
    *,
    tokens_per_seg: int = TOKENS_PER_SEGMENT,
) -> tuple[list[Path], list[Gate3TurnSpec]]:
    """Build deterministic 12-turn mutable-repo plan (Zero-PyTorch)."""
    files = select_repo_files(repo_src_dir, NUM_SEGMENTS)
    active_tags = [_base_tag(i, f) for i, f in enumerate(files)]
    prev_tags: list[str | None] = [None for _ in range(NUM_SEGMENTS)]
    turns: list[Gate3TurnSpec] = []

    for step in SESSION_SCHEDULE:
        t = int(step["turn"])
        regime = str(step["regime"])
        mut_seg = step["mutate_seg"]
        q_seg = int(step["query_seg"])
        evict = bool(step["evict_hbm"])

        inv_segs = 0
        if mut_seg is not None:
            m_idx = int(mut_seg)
            prev_tags[m_idx] = active_tags[m_idx]
            active_tags[m_idx] = _mutated_tag(t, m_idx, files[m_idx])
            inv_segs = NUM_SEGMENTS - m_idx
        elif evict:
            inv_segs = NUM_SEGMENTS

        turns.append(
            Gate3TurnSpec(
                turn=t,
                regime=regime,
                mutate_seg=mut_seg,
                query_seg=q_seg,
                evict_hbm=evict,
                query_file_key=f"src/kvhawk/{files[q_seg].name}",
                symbol_name=_seg_symbol_name(files[q_seg]),
                expected_tag=active_tags[q_seg],
                stale_tag=prev_tags[q_seg],
                invalidated_downstream_segs=inv_segs,
                invalidated_downstream_tokens=inv_segs * tokens_per_seg,
            )
        )
    return files, turns


def grade_turn_answer(answer: str, expected_tag: str, stale_tag: str | None) -> tuple[bool, bool]:
    """Return `(accurate, stale_leak)` for a turn response."""
    clean = str(answer or "")
    has_expected = expected_tag in clean
    has_stale = (stale_tag is not None) and (stale_tag in clean)
    accurate = bool(has_expected and not has_stale)
    return accurate, bool(has_stale)


def verify_blockjack_1024_tamper_faults(
    connector: KVHawkVLLMConnectorV1 | None = None,
    *,
    num_faults: int = 1024,
) -> dict[str, Any]:
    """Inject `num_faults` (1024) tampered `BlockLoadOp` MAC trails and verify 100% rejection."""
    conn = connector if connector is not None else KVHawkVLLMConnectorV1(
        role=KVConnectorRole.WORKER,
        arch_enum=ArchEnum.GQA_HYBRID,
        n_global_layers=28,
        n_swa_layers=0,
    )
    guard = conn.trail_guard
    ops: list[BlockLoadOp] = []
    injected_phys: set[int] = set()
    t0 = time.perf_counter()
    for i in range(num_faults):
        phys = 10_000 + i
        injected_phys.add(phys)
        good_trail = guard.sign_entry(
            tenant_id="gate3_tenant",
            req_epoch=1,
            hma_group_id=HMA_GROUP_GLOBAL,
            logical_blk=i,
            phys_blk=phys,
            flags=int(TierFlags.GLOBAL),
        )
        # Tamper physical block mapping / MAC tag (1-bit flip in MAC)
        bad_trail = replace(good_trail, siphash24_mac=good_trail.siphash24_mac ^ 0x1)
        ops.append(
            BlockLoadOp(
                req_id="tamper_probe",
                hma_group_id=HMA_GROUP_GLOBAL,
                logical_blk=i,
                phys_blk=phys,
                seg_idx=0,
                byte_offset=0,
                byte_len=0,
                quant_mode=int(QuantMode.THREE_BIT_G128),
                mac_trail=bad_trail,
            )
        )

    conn.bind_connector_metadata(KVHawkConnectorMetadata(loads=ops))
    res = conn.start_load_kv(forward_context=None)
    caught_ids = conn.get_block_ids_with_load_errors()
    caught_count = len(injected_phys & caught_ids)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    conn.clear_connector_metadata()

    return {
        "injected_faults": int(num_faults),
        "caught_faults": int(caught_count),
        "catch_rate_pct": round(100.0 * caught_count / max(1, num_faults), 2),
        "verified_ops_leaked": int(res.get("verified_ops", 0)),
        "loaded_pages_leaked": int(res.get("loaded_pages", 0)),
        "elapsed_ms": round(elapsed_ms, 3),
        "passed": bool(caught_count == num_faults and res.get("verified_ops", 0) == 0),
    }


def _summarize_arm(
    arm_id: str,
    arm_label: str,
    turn_records: list[dict[str, Any]],
    *,
    active_kv_hbm_mib: float,
    peak_gpu_hbm_mib: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cold_ttfts = [r["ttft_ms"] for r in turn_records if r["regime"] == "cold"]
    warm_ttfts = [r["ttft_ms"] for r in turn_records if r["regime"] == "warm"]
    mut_ttfts = [r["ttft_ms"] for r in turn_records if r["regime"] == "mutation"]
    evict_ttfts = [r["ttft_ms"] for r in turn_records if r["regime"] == "eviction"]
    all_ttfts = [r["ttft_ms"] for r in turn_records]
    all_tok_s = [r["decode_tok_s"] for r in turn_records if r["decode_tok_s"] > 0]
    all_tpot = [r["tpot_ms"] for r in turn_records if r["tpot_ms"] > 0]

    n_acc = sum(1 for r in turn_records if r["accurate"])
    n_stale = sum(1 for r in turn_records if r["stale_leak"])

    summary: dict[str, Any] = {
        "arm_id": arm_id,
        "arm_label": arm_label,
        "turns": len(turn_records),
        "cold_ttft_ms": round(cold_ttfts[0], 2) if cold_ttfts else 0.0,
        "warm_ttft_p50_ms": round(_percentile(warm_ttfts, 50), 2),
        "warm_ttft_p95_ms": round(_percentile(warm_ttfts, 95), 2),
        "post_mutation_ttft_p50_ms": round(_percentile(mut_ttfts, 50), 2),
        "post_mutation_ttft_p95_ms": round(_percentile(mut_ttfts, 95), 2),
        "post_eviction_ttft_p50_ms": round(_percentile(evict_ttfts, 50), 2),
        "post_eviction_ttft_p95_ms": round(_percentile(evict_ttfts, 95), 2),
        "overall_ttft_p50_ms": round(_percentile(all_ttfts, 50), 2),
        "overall_ttft_p95_ms": round(_percentile(all_ttfts, 95), 2),
        "decode_tok_s_p50": round(_percentile(all_tok_s, 50), 2),
        "tpot_p50_ms": round(_percentile(all_tpot, 50), 3),
        "active_kv_hbm_mib": round(active_kv_hbm_mib, 2),
        "peak_gpu_hbm_mib": round(peak_gpu_hbm_mib, 2),
        "accuracy_correct": int(n_acc),
        "accuracy_total": len(turn_records),
        "stale_leaks": int(n_stale),
        "turn_records": turn_records,
    }
    if extra:
        summary.update(extra)
    return summary


# ---------------------------------------------------------------------------
# GPU Helpers (Lazy Torch / vLLM / Transformers Imports Only!)
# ---------------------------------------------------------------------------
def _encode_exact_length(tok: Any, text: str, target_len: int) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) >= target_len:
        return ids[:target_len]
    pad_ids = tok.encode("\n# padding line for fixed segment boundary alignment\n", add_special_tokens=False)
    if not pad_ids:
        pad_ids = [tok.eos_token_id or 0]
    while len(ids) < target_len:
        need = target_len - len(ids)
        ids.extend(pad_ids[:need])
    return ids[:target_len]


def _extract_segment_slice_gpu(cache: Any, num_layers: int, start: int, length: int) -> dict[str, Any]:
    """Deep-copy one `[start : start + length]` 3-bit uint32 segment from `PreallocDualKV3BitCache`."""
    end = start + length
    return {
        "k_idx": [cache.buf_k[li]["idx_p"][:, :, :, :, start:end].clone().contiguous() for li in range(num_layers)],
        "k_norm": [cache.buf_k[li]["k_norm"][:, :, start:end, :].clone().contiguous() for li in range(num_layers)],
        "v_idx": [cache.buf_v[li]["idx_p"][:, :, :, :, start:end].clone().contiguous() for li in range(num_layers)],
        "v_norm": [cache.buf_v[li]["v_norm"][:, :, start:end, :].clone().contiguous() for li in range(num_layers)],
    }


def _copy_segment_to_host_pinned(seg_gpu: dict[str, Any]) -> dict[str, Any]:
    """Copy a 3-bit segment from GPU HBM to pinned host DRAM (simulates persistent host/NVMe tier)."""
    return {
        k: [t.detach().to("cpu", non_blocking=False).pin_memory() for t in lst]
        for k, lst in seg_gpu.items()
    }


def _overlay_segment_into_exec_cache(cache: Any, seg_payload: dict[str, Any], start: int, length: int) -> None:
    """Copy a 3-bit segment (GPU D2D or pinned-host H2D) into `cache` at `[start : start + length]`."""
    end = start + length
    for li in range(cache.num_layers):
        cache.buf_k[li]["idx_p"][:, :, :, :, start:end].copy_(seg_payload["k_idx"][li], non_blocking=True)
        cache.buf_k[li]["k_norm"][:, :, start:end, :].copy_(seg_payload["k_norm"][li], non_blocking=True)
        cache.buf_v[li]["idx_p"][:, :, :, :, start:end].copy_(seg_payload["v_idx"][li], non_blocking=True)
        cache.buf_v[li]["v_norm"][:, :, start:end, :].copy_(seg_payload["v_norm"][li], non_blocking=True)


async def _run_vllm_arm_async(
    *,
    arm_id: str,
    arm_label: str,
    model_id: str,
    files: list[Path],
    turns: list[Gate3TurnSpec],
    tok: Any,
    tokens_per_seg: int,
    max_new_tokens: int,
    use_kvhawk_connector: bool,
    connector_store_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Arm A (Stock vLLM) or Arm B (vLLM + KVHawkVLLMConnectorV1) on real vLLM v1."""
    import torch
    import vllm
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

    header_ids = tok.encode(SYSTEM_HEADER, add_special_tokens=False)
    cur_seg_ids = [
        _encode_exact_length(tok, build_segment_text(f, i, _base_tag(i, f)), tokens_per_seg)
        for i, f in enumerate(files)
    ]

    kv_transfer_config = None
    connector_mode = "none"
    connector_note = "Stock vLLM v1 with volatile HBM automatic prefix caching."

    if use_kvhawk_connector:
        import importlib
        import vllm.distributed.kv_transfer.kv_connector.v1.base  # noqa: F401
        import kvhawk.vllm_connector as _kvh_vc
        importlib.reload(_kvh_vc)

        from vllm.config import KVTransferConfig

        store = connector_store_dir if connector_store_dir is not None else Path(tempfile.mkdtemp(prefix="kvhawk_gate3_"))
        store.mkdir(parents=True, exist_ok=True)
        kv_transfer_config = KVTransferConfig(
            kv_connector="KVHawkVLLMConnectorV1",
            kv_connector_module_path="kvhawk.vllm_connector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "store_dir": str(store),
                "block_size": 16,
                "arch_enum": int(ArchEnum.GQA_HYBRID),
                "n_global_layers": 28,
                "n_swa_layers": 0,
            },
        )
        connector_mode = "vllm_v1_native_kv_transfer_config"
        connector_note = (
            "KVHawkVLLMConnectorV1 loaded directly inside real vLLM v1 via "
            "KVTransferConfig(kv_connector='KVHawkVLLMConnectorV1', "
            "kv_connector_module_path='kvhawk.vllm_connector')."
        )

    engine_args_kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": "bfloat16",
        "enable_prefix_caching": True,
        "max_model_len": len(header_ids) + NUM_SEGMENTS * tokens_per_seg + 512,
        "gpu_memory_utilization": 0.80,
        "enforce_eager": False,
        "trust_remote_code": False,
    }
    if kv_transfer_config is not None:
        engine_args_kwargs["kv_transfer_config"] = kv_transfer_config
        engine_args_kwargs["disable_hybrid_kv_cache_manager"] = True

    torch.cuda.reset_peak_memory_stats()
    _log(f"[{arm_id}] Starting AsyncLLMEngine (vllm {vllm.__version__}, connector={use_kvhawk_connector})...")
    t_init0 = time.perf_counter()
    engine_args = AsyncEngineArgs(**engine_args_kwargs)
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    init_s = time.perf_counter() - t_init0
    _log(f"[{arm_id}] Engine ready in {init_s:.1f}s")

    # Quick 1-token warmup to settle CUDA graphs / JIT before Turn 1
    warm_sp = SamplingParams(temperature=0.0, max_tokens=2)
    async for _ in engine.generate("Warmup.", warm_sp, request_id=f"{arm_id}_warmup"):
        pass
    await engine.reset_prefix_cache()

    turn_records: list[dict[str, Any]] = []
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    try:
        for spec in turns:
            if spec.mutate_seg is not None:
                m_idx = int(spec.mutate_seg)
                cur_seg_ids[m_idx] = _encode_exact_length(
                    tok, build_segment_text(files[m_idx], m_idx, spec.expected_tag), tokens_per_seg
                )

            if spec.evict_hbm:
                await engine.reset_prefix_cache()

            q_str = build_turn_question(spec.query_file_key, spec.symbol_name)
            q_ids = tok.encode(q_str, add_special_tokens=False)
            prompt_ids = list(header_ids)
            for s_ids in cur_seg_ids:
                prompt_ids.extend(s_ids)
            prompt_ids.extend(q_ids)

            prompt_input: Any = {"prompt_token_ids": prompt_ids}
            req_id = f"{arm_id}_turn_{spec.turn:02d}"

            t0 = time.perf_counter()
            t_first: float | None = None
            final_text = ""
            n_gen = 0
            async for req_out in engine.generate(prompt_input, sp, request_id=req_id):
                if req_out.outputs:
                    out0 = req_out.outputs[0]
                    if t_first is None and len(out0.token_ids) >= 1:
                        t_first = time.perf_counter()
                    final_text = out0.text
                    n_gen = len(out0.token_ids)
            t_end = time.perf_counter()

            if t_first is None:
                t_first = t_end
            ttft_ms = (t_first - t0) * 1000.0
            dec_s = max(1e-6, t_end - t_first)
            dec_toks = max(1, n_gen - 1)
            tpot_ms = (dec_s * 1000.0) / dec_toks if n_gen > 1 else 0.0
            decode_tok_s = (dec_toks / dec_s) if n_gen > 1 else 0.0
            acc, stale = grade_turn_answer(final_text, spec.expected_tag, spec.stale_tag)

            rec = {
                "turn": spec.turn,
                "regime": spec.regime,
                "mutate_seg": spec.mutate_seg,
                "query_seg": spec.query_seg,
                "evict_hbm": spec.evict_hbm,
                "prompt_tokens": len(prompt_ids),
                "n_gen": n_gen,
                "ttft_ms": round(ttft_ms, 2),
                "total_ms": round((t_end - t0) * 1000.0, 2),
                "tpot_ms": round(tpot_ms, 3),
                "decode_tok_s": round(decode_tok_s, 2),
                "accurate": acc,
                "stale_leak": stale,
                "expected_tag": spec.expected_tag,
                "answer_preview": final_text.strip().replace("\n", " ")[:96],
            }
            turn_records.append(rec)
            _log(
                f"[{arm_id}] T{spec.turn:02d} ({spec.regime:8s}) | "
                f"TTFT={rec['ttft_ms']:7.1f} ms | dec={rec['decode_tok_s']:6.1f} tok/s | "
                f"acc={int(acc)} stale={int(stale)}"
            )
    finally:
        peak_hbm_mib = torch.cuda.max_memory_allocated() / float(1024 ** 2)
        try:
            engine.shutdown()
        except Exception:
            pass
        del engine
        gc.collect()
        torch.cuda.empty_cache()

    active_kv_hbm_mib = (NUM_SEGMENTS * tokens_per_seg * QWEN25_7B_GEOMETRY.bytes_per_token_bf16) / float(1024 ** 2)
    extra: dict[str, Any] = {
        "vllm_version": str(vllm.__version__),
        "engine_init_s": round(init_s, 2),
        "connector_mode": connector_mode,
        "connector_note": connector_note,
    }
    if use_kvhawk_connector:
        extra["blockjack_tamper_verification"] = verify_blockjack_1024_tamper_faults(num_faults=1024)

    return _summarize_arm(
        arm_id,
        arm_label,
        turn_records,
        active_kv_hbm_mib=active_kv_hbm_mib,
        peak_gpu_hbm_mib=peak_hbm_mib,
        extra=extra,
    )


def _run_kvhawk_native_arm(
    *,
    model_id: str,
    files: list[Path],
    turns: list[Gate3TurnSpec],
    tokens_per_seg: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Execute Arm C: KVHawk Native 3-Bit (CoWKVTree + v2 uint32 Fused Split-K Dual-KV + CUDAGraph)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from kvhawk.triton_dual_kv_attn import (
        DualKV3BitCUDAGraphDecoder,
        FusedDualKVAttentionContext,
        PreallocDualKV3BitCache,
    )

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    _log("[arm_c] Loading Qwen/Qwen2.5-Coder-7B-Instruct (BF16) for KVHawk Native 3-Bit...")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
    )
    model.eval()
    torch.cuda.synchronize(device)

    model_weights_gib = torch.cuda.memory_allocated(device) / float(1024 ** 3)
    geom = DualKVGeometry.from_hf_config(model.config, model_id=model_id)
    header_ids = tok.encode(SYSTEM_HEADER, add_special_tokens=False)
    hdr_len = len(header_ids)

    cur_seg_ids = [
        _encode_exact_length(tok, build_segment_text(f, i, _base_tag(i, f)), tokens_per_seg)
        for i, f in enumerate(files)
    ]
    seg_starts = [i * tokens_per_seg for i in range(NUM_SEGMENTS)]
    seg_lens = [tokens_per_seg for _ in range(NUM_SEGMENTS)]
    total_repo_tokens = NUM_SEGMENTS * tokens_per_seg

    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0:
        eos_ids.add(im_end_id)

    exec_cache = PreallocDualKV3BitCache.from_hf_model(
        model,
        max_3bit_seq_len=total_repo_tokens,
        bf16_live_cap=hdr_len + 256,
        packing="uint32",
    )
    exec_cache.pos_offset = hdr_len
    hdr_t = torch.tensor([header_ids], dtype=torch.long, device=device)
    hdr_pos = torch.arange(0, hdr_len, device=device).unsqueeze(0)

    tree = CoWKVTree(
        bytes_per_token_bf16=geom.bytes_per_token_bf16,
        bytes_per_token_3bit=geom.bytes_per_token_3bit,
        model_weights_gib=model_weights_gib,
        gpu_vram_gib=round(torch.cuda.get_device_properties(device).total_memory / float(1024 ** 3), 2),
    )

    host_tier_segments: list[dict[str, Any]] = []
    remint_ms_list: list[float] = []
    evict_reload_ms_list: list[float] = []
    turn_records: list[dict[str, Any]] = []
    cg_captured = False
    cg_err: str | None = None
    cold_mint_ms = 0.0
    fidelity_logits_3bit: Any = None
    fidelity_q_ids: list[int] = []

    with FusedDualKVAttentionContext(model, exec_cache), torch.inference_mode():
        # Cold mint header + 8 repo segments once (Turn 1 cold prefill)
        torch.cuda.synchronize(device)
        t_mint0 = time.perf_counter()
        exec_cache.ingest_mode = "bf16_live"
        model(input_ids=hdr_t, position_ids=hdr_pos, past_key_values=exec_cache, use_cache=True)

        exec_cache.ingest_mode = "3bit"
        for idx in range(NUM_SEGMENTS):
            ids = cur_seg_ids[idx]
            s0 = seg_starts[idx]
            for s in range(0, len(ids), 1024):
                e = min(len(ids), s + 1024)
                c_t = torch.tensor([ids[s:e]], dtype=torch.long, device=device)
                c_pos = torch.arange(hdr_len + s0 + s, hdr_len + s0 + e, device=device).unsqueeze(0)
                model(input_ids=c_t, position_ids=c_pos, past_key_values=exec_cache, use_cache=True)
        torch.cuda.synchronize(device)
        cold_mint_ms = (time.perf_counter() - t_mint0) * 1000.0
        exec_cache.ingest_mode = "bf16_live"
        base_live_snap = exec_cache.snapshot_live_state()

        # Mount into CoWKVTree + snapshot pinned host tier (175 MiB) for eviction recovery
        base_spec: list[dict[str, Any]] = []
        for idx, fpath in enumerate(files):
            seg_gpu = _extract_segment_slice_gpu(exec_cache, exec_cache.num_layers, seg_starts[idx], seg_lens[idx])
            host_tier_segments.append(_copy_segment_to_host_pinned(seg_gpu))
            base_spec.append(
                {
                    "file_key": f"src/kvhawk/{fpath.name}",
                    "payload": seg_gpu,
                    "token_count": seg_lens[idx],
                    "bf16_equiv_nbytes": seg_lens[idx] * geom.bytes_per_token_bf16,
                }
            )
        tree.mount_base(base_spec)
        tree.fork("base", "live_session")
        del base_spec

        cg_decoder = DualKV3BitCUDAGraphDecoder(model, exec_cache, live_cap=hdr_len + 256)

        # Pre-capture CUDAGraph on a dummy 1-token query before Turn 1 so Turn 1 TTFT is clean
        exec_cache.restore_live_state(base_live_snap)
        w_t = torch.tensor([[header_ids[-1]]], dtype=torch.long, device=device)
        w_pos = torch.tensor([[hdr_len + total_repo_tokens]], dtype=torch.long, device=device)
        w_out = model(input_ids=w_t, position_ids=w_pos, past_key_values=exec_cache, use_cache=True)
        w_tok = int(w_out.logits[:, -1, :].argmax(dim=-1).item())
        cg_captured = cg_decoder.capture(w_tok, hdr_len + total_repo_tokens + 1, exec_cache.bf16_live_len[0])
        cg_err = cg_decoder.capture_error
        exec_cache.cuda_graph_state = None
        _log(f"[arm_c] Cold mint={cold_mint_ms:.1f} ms | CUDAGraph captured={cg_captured} (err={cg_err})")

        def _remint_one_segment(seg_idx: int, new_ids: list[int], file_key: str) -> float:
            """Re-mint ONLY 1 mutated segment (2,048 tok) in-place, commit CoW delta, update host tier."""
            exec_cache.restore_live_state(base_live_snap)
            exec_cache.cuda_graph_state = None
            s0 = seg_starts[seg_idx]
            for li in range(exec_cache.num_layers):
                exec_cache.layer_len[li] = s0

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            exec_cache.ingest_mode = "3bit"
            for s in range(0, len(new_ids), 1024):
                e = min(len(new_ids), s + 1024)
                c_t = torch.tensor([new_ids[s:e]], dtype=torch.long, device=device)
                c_pos = torch.arange(hdr_len + s0 + s, hdr_len + s0 + e, device=device).unsqueeze(0)
                model(input_ids=c_t, position_ids=c_pos, past_key_values=exec_cache, use_cache=True)
            exec_cache.ingest_mode = "bf16_live"
            for li in range(exec_cache.num_layers):
                exec_cache.layer_len[li] = total_repo_tokens
            delta_gpu = _extract_segment_slice_gpu(exec_cache, exec_cache.num_layers, s0, len(new_ids))
            tree.commit_delta(
                "live_session",
                file_key,
                delta_gpu,
                token_count=len(new_ids),
                bf16_equiv_nbytes=len(new_ids) * geom.bytes_per_token_bf16,
            )
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            host_tier_segments[seg_idx] = _copy_segment_to_host_pinned(delta_gpu)
            return dt_ms

        def _simulate_eviction_and_reload() -> float:
            """Zero GPU 3-bit KV HBM (eviction) and reload 175 MiB from pinned host tier."""
            for li in range(exec_cache.num_layers):
                exec_cache.buf_k[li]["idx_p"].zero_()
                exec_cache.buf_k[li]["k_norm"].zero_()
                exec_cache.buf_v[li]["idx_p"].zero_()
                exec_cache.buf_v[li]["v_norm"].zero_()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for idx in range(NUM_SEGMENTS):
                _overlay_segment_into_exec_cache(exec_cache, host_tier_segments[idx], seg_starts[idx], seg_lens[idx])
            torch.cuda.synchronize(device)
            return (time.perf_counter() - t0) * 1000.0

        for spec in turns:
            extra_prefill_ms = 0.0
            if spec.turn == 1:
                extra_prefill_ms = cold_mint_ms
            if spec.mutate_seg is not None:
                m_idx = int(spec.mutate_seg)
                cur_seg_ids[m_idx] = _encode_exact_length(
                    tok, build_segment_text(files[m_idx], m_idx, spec.expected_tag), tokens_per_seg
                )
                rm_ms = _remint_one_segment(m_idx, cur_seg_ids[m_idx], f"src/kvhawk/{files[m_idx].name}")
                remint_ms_list.append(rm_ms)
                extra_prefill_ms += rm_ms
            if spec.evict_hbm:
                rl_ms = _simulate_eviction_and_reload()
                evict_reload_ms_list.append(rl_ms)
                extra_prefill_ms += rl_ms

            exec_cache.restore_live_state(base_live_snap)
            exec_cache.cuda_graph_state = None
            q_str = build_turn_question(spec.query_file_key, spec.symbol_name)
            q_ids = tok.encode(q_str, add_special_tokens=False)
            q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
            pos0 = hdr_len + total_repo_tokens
            pos_q = torch.arange(pos0, pos0 + len(q_ids), device=device).unsqueeze(0)

            torch.cuda.synchronize(device)
            t_q0 = time.perf_counter()
            out = model(input_ids=q_t, position_ids=pos_q, past_key_values=exec_cache, use_cache=True)
            logits_first = out.logits[:, -1, :].float()
            next_tok = int(logits_first.argmax(dim=-1).item())
            torch.cuda.synchronize(device)
            t_first = time.perf_counter()
            query_prefill_ms = (t_first - t_q0) * 1000.0

            if spec.turn == 12:
                fidelity_logits_3bit = logits_first.detach().cpu()
                fidelity_q_ids = list(q_ids)

            gen = [next_tok]
            cur_pos = pos0 + len(q_ids)
            cur_live_pos = exec_cache.bf16_live_len[0]

            t_dec0 = time.perf_counter()
            if cg_decoder.captured:
                for _ in range(max_new_tokens - 1):
                    if next_tok in eos_ids:
                        break
                    lg = cg_decoder.step(next_tok, cur_pos, cur_live_pos)
                    next_tok = int(lg.argmax(dim=-1).item())
                    gen.append(next_tok)
                    cur_pos += 1
                    cur_live_pos += 1
                exec_cache.cuda_graph_state = None
            else:
                for _ in range(max_new_tokens - 1):
                    if next_tok in eos_ids:
                        break
                    inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                    p = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
                    o = model(input_ids=inp, position_ids=p, past_key_values=exec_cache, use_cache=True)
                    next_tok = int(o.logits[:, -1, :].argmax(dim=-1).item())
                    gen.append(next_tok)
                    cur_pos += 1
            torch.cuda.synchronize(device)
            t_end = time.perf_counter()

            ttft_ms = extra_prefill_ms + query_prefill_ms
            dec_s = max(1e-6, t_end - t_dec0)
            dec_toks = max(1, len(gen) - 1)
            tpot_ms = (dec_s * 1000.0) / dec_toks if len(gen) > 1 else 0.0
            decode_tok_s = (dec_toks / dec_s) if len(gen) > 1 else 0.0
            ans = tok.decode(gen, skip_special_tokens=True).strip()
            acc, stale = grade_turn_answer(ans, spec.expected_tag, spec.stale_tag)

            rec = {
                "turn": spec.turn,
                "regime": spec.regime,
                "mutate_seg": spec.mutate_seg,
                "query_seg": spec.query_seg,
                "evict_hbm": spec.evict_hbm,
                "prompt_tokens": hdr_len + total_repo_tokens + len(q_ids),
                "n_gen": len(gen),
                "ttft_ms": round(ttft_ms, 2),
                "query_prefill_ms": round(query_prefill_ms, 2),
                "total_ms": round(ttft_ms + dec_s * 1000.0, 2),
                "tpot_ms": round(tpot_ms, 3),
                "decode_tok_s": round(decode_tok_s, 2),
                "accurate": acc,
                "stale_leak": stale,
                "expected_tag": spec.expected_tag,
                "answer_preview": ans.replace("\n", " ")[:96],
            }
            turn_records.append(rec)
            _log(
                f"[arm_c] T{spec.turn:02d} ({spec.regime:8s}) | "
                f"TTFT={rec['ttft_ms']:7.1f} ms | dec={rec['decode_tok_s']:6.1f} tok/s | "
                f"acc={int(acc)} stale={int(stale)}"
            )

        cg_decoder.close()

    # Exact active KV HBM for 16,384 tokens in 3-bit uint32 (175.0 MiB vs 896.0 MiB BF16)
    active_kv_hbm_mib = (total_repo_tokens * geom.bytes_per_token_3bit) / float(1024 ** 2)
    peak_hbm_mib = torch.cuda.max_memory_allocated(device) / float(1024 ** 2)

    # Measure real FCD & first-token logit cosine similarity vs BF16 reference on Turn 12 context
    del exec_cache, tree, host_tier_segments
    gc.collect()
    torch.cuda.empty_cache()

    cosine_vs_bf16 = 0.0
    kl_vs_bf16 = 0.0
    top1_match_bf16 = False
    if fidelity_logits_3bit is not None:
        full_ids = list(header_ids)
        for s_ids in cur_seg_ids:
            full_ids.extend(s_ids)
        full_ids.extend(fidelity_q_ids)
        with torch.inference_mode():
            # Chunked BF16 prefill to avoid peak activation OOM
            past_kv = None
            logits_bf16 = None
            for s in range(0, len(full_ids), 2048):
                e = min(len(full_ids), s + 2048)
                c_t = torch.tensor([full_ids[s:e]], dtype=torch.long, device=device)
                out_b = model(input_ids=c_t, past_key_values=past_kv, use_cache=True)
                past_kv = out_b.past_key_values
                logits_bf16 = out_b.logits[:, -1, :].float().detach().cpu()
            del past_kv
        if logits_bf16 is not None:
            cosine_vs_bf16 = float(F.cosine_similarity(fidelity_logits_3bit, logits_bf16, dim=-1).item())
            p_ref = F.softmax(logits_bf16, dim=-1)
            log_q = F.log_softmax(fidelity_logits_3bit, dim=-1)
            kl_vs_bf16 = float(F.kl_div(log_q, p_ref, reduction="batchmean").item())
            top1_match_bf16 = bool(
                int(fidelity_logits_3bit.argmax(dim=-1).item()) == int(logits_bf16.argmax(dim=-1).item())
            )
            _log(
                f"[arm_c] Fidelity vs BF16 (16K Turn 12): cosine={cosine_vs_bf16:.6f}, "
                f"KL/FCD={kl_vs_bf16:.6f}, top1_match={top1_match_bf16}"
            )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return _summarize_arm(
        "arm_c",
        "KVHawk Native 3-Bit (CoWKVTree + uint32 Split-K + CUDAGraph)",
        turn_records,
        active_kv_hbm_mib=active_kv_hbm_mib,
        peak_gpu_hbm_mib=peak_hbm_mib,
        extra={
            "cold_mint_ms": round(cold_mint_ms, 2),
            "remint_1file_p50_ms": round(_percentile(remint_ms_list, 50), 2),
            "evict_reload_175mib_p50_ms": round(_percentile(evict_reload_ms_list, 50), 2),
            "cudagraph_captured": bool(cg_captured),
            "cudagraph_error": cg_err,
            "compression_ratio_vs_bf16": round(geom.compression_ratio, 2),
            "fidelity_cosine_vs_bf16": round(cosine_vs_bf16, 6),
            "fidelity_kl_fcd_vs_bf16": round(kl_vs_bf16, 6),
            "fidelity_top1_match_bf16": bool(top1_match_bf16),
        },
    )


# ---------------------------------------------------------------------------
# Dry-Run CPU Mode (Strict Zero-PyTorch)
# ---------------------------------------------------------------------------
def run_dry_run_cpu(repo_src_dir: Path, *, tokens_per_seg: int = TOKENS_PER_SEGMENT) -> dict[str, Any]:
    """Deterministic Zero-PyTorch CPU dry-run verifying plan, accounting, BlockJack, and 3-way artifacts."""
    files, turns = build_gate3_session_plan(repo_src_dir, tokens_per_seg=tokens_per_seg)
    total_toks = NUM_SEGMENTS * tokens_per_seg
    bf16_mib = (total_toks * QWEN25_7B_GEOMETRY.bytes_per_token_bf16) / float(1024 ** 2)
    kv3_info = compute_dual_kv_active_bytes(
        num_layers=QWEN25_7B_GEOMETRY.num_layers,
        num_kv_heads=QWEN25_7B_GEOMETRY.num_kv_heads,
        head_dim=QWEN25_7B_GEOMETRY.head_dim,
        paged_3bit_tokens=total_toks,
    )
    kv3_mib = float(kv3_info["paged_3bit_mib"])
    blockjack = verify_blockjack_1024_tamper_faults(num_faults=1024)

    def _sim_turns(base_cold: float, warm: float, mut_per_seg: float, evict: float, tok_s: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in turns:
            if s.regime == "cold":
                ttft = base_cold
            elif s.regime == "warm":
                ttft = warm
            elif s.regime == "mutation":
                ttft = mut_per_seg * max(1, s.invalidated_downstream_segs)
            else:
                ttft = evict
            tpot = 1000.0 / tok_s
            out.append(
                {
                    "turn": s.turn,
                    "regime": s.regime,
                    "mutate_seg": s.mutate_seg,
                    "query_seg": s.query_seg,
                    "evict_hbm": s.evict_hbm,
                    "prompt_tokens": total_toks + 48,
                    "n_gen": MAX_NEW_TOKENS,
                    "ttft_ms": round(ttft, 2),
                    "total_ms": round(ttft + (MAX_NEW_TOKENS - 1) * tpot, 2),
                    "tpot_ms": round(tpot, 3),
                    "decode_tok_s": round(tok_s, 2),
                    "accurate": True,
                    "stale_leak": False,
                    "expected_tag": s.expected_tag,
                    "answer_preview": f"{s.expected_tag} (dry-run-cpu)",
                }
            )
        return out

    arm_a = _summarize_arm(
        "arm_a",
        "Stock vLLM (enable_prefix_caching=True, volatile HBM)",
        _sim_turns(base_cold=1800.0, warm=45.0, mut_per_seg=225.0, evict=1800.0, tok_s=95.0),
        active_kv_hbm_mib=bf16_mib,
        peak_gpu_hbm_mib=18500.0,
        extra={"vllm_version": "dry-run-cpu", "connector_mode": "none"},
    )
    arm_b = _summarize_arm(
        "arm_b",
        "Stock vLLM + KVHawkVLLMConnectorV1 (kv_transfer_config)",
        _sim_turns(base_cold=1850.0, warm=46.0, mut_per_seg=228.0, evict=190.0, tok_s=94.0),
        active_kv_hbm_mib=bf16_mib,
        peak_gpu_hbm_mib=18532.0,
        extra={
            "vllm_version": "dry-run-cpu",
            "connector_mode": "dry_run_cpu_zero_torch",
            "blockjack_tamper_verification": blockjack,
        },
    )
    arm_c = _summarize_arm(
        "arm_c",
        "KVHawk Native 3-Bit (CoWKVTree + uint32 Split-K + CUDAGraph)",
        _sim_turns(base_cold=2100.0, warm=32.0, mut_per_seg=38.0, evict=48.0, tok_s=88.0),
        active_kv_hbm_mib=kv3_mib,
        peak_gpu_hbm_mib=15200.0,
        extra={
            "cold_mint_ms": 2068.0,
            "remint_1file_p50_ms": 210.0,
            "evict_reload_175mib_p50_ms": 16.0,
            "cudagraph_captured": True,
            "compression_ratio_vs_bf16": round(bf16_mib / kv3_mib, 2),
            "fidelity_cosine_vs_bf16": 0.999,
            "fidelity_kl_fcd_vs_bf16": 0.01,
            "fidelity_top1_match_bf16": True,
        },
    )
    return _assemble_receipt(
        mode="dry_run_cpu",
        gpu_name="CPU (Zero-PyTorch Dry-Run)",
        gpu_vram_gib=0.0,
        model_id=DEFAULT_MODEL_ID,
        vllm_version="dry-run-cpu",
        files=files,
        turns=turns,
        arm_a=arm_a,
        arm_b=arm_b,
        arm_c=arm_c,
        caveats=["Synthetic dry-run-cpu placeholder timings; live GPU receipt is generated on Colab GPU."],
    )


def _assemble_receipt(
    *,
    mode: str,
    gpu_name: str,
    gpu_vram_gib: float,
    model_id: str,
    vllm_version: str,
    files: list[Path],
    turns: list[Gate3TurnSpec],
    arm_a: dict[str, Any],
    arm_b: dict[str, Any],
    arm_c: dict[str, Any],
    caveats: list[str],
) -> dict[str, Any]:
    return {
        "schema": BENCHMARK_SCHEMA,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_vram_gib": round(gpu_vram_gib, 2),
            "vllm_version": vllm_version,
        },
        "workload": {
            "model_id": model_id,
            "num_segments": NUM_SEGMENTS,
            "tokens_per_segment": TOKENS_PER_SEGMENT,
            "total_repo_tokens": TOTAL_REPO_TOKENS,
            "num_turns": len(turns),
            "mutation_turns": [t.turn for t in turns if t.regime == "mutation"],
            "eviction_turns": [t.turn for t in turns if t.regime == "eviction"],
            "warm_turns": [t.turn for t in turns if t.regime == "warm"],
            "max_new_tokens": MAX_NEW_TOKENS,
            "repo_files": [f"src/kvhawk/{f.name}" for f in files],
            "schedule": [asdict(t) for t in turns],
        },
        "arms": {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "arm_c": arm_c,
        },
        "comparisons": {
            "arm_c_vs_arm_a_post_mutation_ttft_speedup": round(
                arm_a["post_mutation_ttft_p50_ms"] / max(0.01, arm_c["post_mutation_ttft_p50_ms"]), 2
            ),
            "arm_c_vs_arm_a_post_eviction_ttft_speedup": round(
                arm_a["post_eviction_ttft_p50_ms"] / max(0.01, arm_c["post_eviction_ttft_p50_ms"]), 2
            ),
            "arm_c_vs_arm_a_kv_hbm_compression": round(
                arm_a["active_kv_hbm_mib"] / max(0.01, arm_c["active_kv_hbm_mib"]), 2
            ),
        },
        "honest_caveats": caveats,
    }


def write_3way_artifacts(receipt: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Write strictly parity-checked JSON, CSV, and Markdown receipt artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "v090_gate3_vllm_live_receipt.json"
    csv_path = out_dir / "v090_gate3_vllm_live_receipt.csv"
    md_path = out_dir / "V090_GATE3_VLLM_LIVE_RECEIPT.md"

    json_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    # CSV: 1 summary row per arm
    fieldnames = [
        "arm_id",
        "arm_label",
        "cold_ttft_ms",
        "warm_ttft_p50_ms",
        "warm_ttft_p95_ms",
        "post_mutation_ttft_p50_ms",
        "post_mutation_ttft_p95_ms",
        "post_eviction_ttft_p50_ms",
        "post_eviction_ttft_p95_ms",
        "decode_tok_s_p50",
        "tpot_p50_ms",
        "active_kv_hbm_mib",
        "peak_gpu_hbm_mib",
        "accuracy_correct",
        "accuracy_total",
        "stale_leaks",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for key in ("arm_a", "arm_b", "arm_c"):
            arm = receipt["arms"][key]
            writer.writerow({k: arm[k] for k in fieldnames})

    # Markdown report with exact numbers from JSON
    hw = receipt["hardware"]
    wl = receipt["workload"]
    a = receipt["arms"]["arm_a"]
    b = receipt["arms"]["arm_b"]
    c = receipt["arms"]["arm_c"]
    cmp = receipt["comparisons"]
    bj = b.get("blockjack_tamper_verification", {})

    lines = [
        "# KVHawk v0.9.0 Gate 3 — Live `vLLM` vs `KVHawk` Mutable-Repo Benchmark Receipt",
        "",
        f"- **Timestamp (UTC):** `{receipt['timestamp_utc']}`",
        f"- **Mode:** `{receipt['mode']}`",
        f"- **GPU:** `{hw['gpu_name']}` (`{hw['gpu_vram_gib']:.2f} GiB`)",
        f"- **vLLM Version:** `{hw['vllm_version']}`",
        f"- **Model:** `{wl['model_id']}`",
        f"- **Workload:** Real `{wl['total_repo_tokens']:,}`-token `kvhawk` repo (`{wl['num_segments']}` files x `{wl['tokens_per_segment']:,}` tok), `{wl['num_turns']}`-turn developer session (mutations on turns `{wl['mutation_turns']}`, forced HBM evictions on turns `{wl['eviction_turns']}`).",
        "",
        "## Apples-to-Apples Head-to-Head Results (Same GPU & Workload)",
        "",
        "| Metric | Arm A: Stock `vLLM` (Volatile HBM) | Arm B: `vLLM` + `KVHawkVLLMConnectorV1` | Arm C: `KVHawk` Native 3-Bit (`CoWKVTree` + `uint32` + CUDAGraph) |",
        "| :--- | ---: | ---: | ---: |",
        f"| **Cold TTFT (ms)** | `{a['cold_ttft_ms']:.2f}` | `{b['cold_ttft_ms']:.2f}` | `{c['cold_ttft_ms']:.2f}` |",
        f"| **Warm HBM-Hit TTFT p50 / p95 (ms)** | `{a['warm_ttft_p50_ms']:.2f}` / `{a['warm_ttft_p95_ms']:.2f}` | `{b['warm_ttft_p50_ms']:.2f}` / `{b['warm_ttft_p95_ms']:.2f}` | `{c['warm_ttft_p50_ms']:.2f}` / `{c['warm_ttft_p95_ms']:.2f}` |",
        f"| **Post-Mutation TTFT p50 / p95 (ms)** | `{a['post_mutation_ttft_p50_ms']:.2f}` / `{a['post_mutation_ttft_p95_ms']:.2f}` | `{b['post_mutation_ttft_p50_ms']:.2f}` / `{b['post_mutation_ttft_p95_ms']:.2f}` | `{c['post_mutation_ttft_p50_ms']:.2f}` / `{c['post_mutation_ttft_p95_ms']:.2f}` |",
        f"| **Post-Eviction TTFT p50 / p95 (ms)** | `{a['post_eviction_ttft_p50_ms']:.2f}` / `{a['post_eviction_ttft_p95_ms']:.2f}` | `{b['post_eviction_ttft_p50_ms']:.2f}` / `{b['post_eviction_ttft_p95_ms']:.2f}` | `{c['post_eviction_ttft_p50_ms']:.2f}` / `{c['post_eviction_ttft_p95_ms']:.2f}` |",
        f"| **Steady-State Decode (tok/s, p50)** | `{a['decode_tok_s_p50']:.2f}` | `{b['decode_tok_s_p50']:.2f}` | `{c['decode_tok_s_p50']:.2f}` |",
        f"| **Steady-State TPOT (ms/tok, p50)** | `{a['tpot_p50_ms']:.3f}` | `{b['tpot_p50_ms']:.3f}` | `{c['tpot_p50_ms']:.3f}` |",
        f"| **Active KV HBM @ 16K (MiB)** | `{a['active_kv_hbm_mib']:.2f}` | `{b['active_kv_hbm_mib']:.2f}` | `{c['active_kv_hbm_mib']:.2f}` (`{cmp['arm_c_vs_arm_a_kv_hbm_compression']:.2f}x` smaller) |",
        f"| **Grounded Accuracy** | `{a['accuracy_correct']}/{a['accuracy_total']}` | `{b['accuracy_correct']}/{b['accuracy_total']}` | `{c['accuracy_correct']}/{c['accuracy_total']}` |",
        f"| **Stale Leaks** | `{a['stale_leaks']}` | `{b['stale_leaks']}` | `{c['stale_leaks']}` |",
        f"| **BlockJack Tamper Catch** | `N/A` | `{bj.get('caught_faults', 0)}/{bj.get('injected_faults', 0)}` (`{bj.get('catch_rate_pct', 0.0):.2f}%`) | `SipHash-2-4 CoW Page Table` |",
        "",
        "## Key Deltas & Fidelity",
        "",
        f"- **Post-Mutation TTFT Speedup (Arm C vs Arm A):** `{cmp['arm_c_vs_arm_a_post_mutation_ttft_speedup']:.2f}x` (`{c['post_mutation_ttft_p50_ms']:.2f} ms` vs `{a['post_mutation_ttft_p50_ms']:.2f} ms`; 1-file re-mint p50 = `{c.get('remint_1file_p50_ms', 0.0):.2f} ms`).",
        f"- **Post-Eviction TTFT Speedup (Arm C vs Arm A):** `{cmp['arm_c_vs_arm_a_post_eviction_ttft_speedup']:.2f}x` (`{c['post_eviction_ttft_p50_ms']:.2f} ms` vs `{a['post_eviction_ttft_p50_ms']:.2f} ms`; `175 MiB` H2D reload p50 = `{c.get('evict_reload_175mib_p50_ms', 0.0):.2f} ms`).",
        f"- **KV HBM Compression (Arm C vs Arm A):** `{cmp['arm_c_vs_arm_a_kv_hbm_compression']:.2f}x` (`{c['active_kv_hbm_mib']:.2f} MiB` vs `{a['active_kv_hbm_mib']:.2f} MiB`).",
        f"- **Arm C Fidelity vs BF16 (16K Turn 12):** cosine = `{c.get('fidelity_cosine_vs_bf16', 0.0):.6f}`, KL/FCD = `{c.get('fidelity_kl_fcd_vs_bf16', 0.0):.6f}`, top-1 match = `{c.get('fidelity_top1_match_bf16', False)}`.",
        f"- **Arm B Connector Mode:** `{b.get('connector_mode', 'unknown')}` — {b.get('connector_note', '')}",
        "",
        "## Honest Caveats",
        "",
    ]
    for cav in receipt.get("honest_caveats", []):
        lines.append(f"- {cav}")
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "md": md_path}


def run_live_gpu(
    repo_src_dir: Path,
    out_dir: Path,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    tokens_per_seg: int = TOKENS_PER_SEGMENT,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Run all 3 live GPU arms sequentially on the exact same GPU and write 3-way artifacts."""
    import torch
    import vllm
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live run (use --dry-run-cpu on CPU).")

    props = torch.cuda.get_device_properties(0)
    gpu_name = str(props.name)
    gpu_vram_gib = props.total_memory / float(1024 ** 3)
    vllm_ver = str(vllm.__version__)
    _log(f"LIVE GPU: {gpu_name} ({gpu_vram_gib:.2f} GiB) | vLLM {vllm_ver} | Model {model_id}")

    files, turns = build_gate3_session_plan(repo_src_dir, tokens_per_seg=tokens_per_seg)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)

    # Arm A: Stock vLLM
    arm_a = asyncio.run(
        _run_vllm_arm_async(
            arm_id="arm_a",
            arm_label="Stock vLLM (enable_prefix_caching=True, volatile HBM)",
            model_id=model_id,
            files=files,
            turns=turns,
            tok=tok,
            tokens_per_seg=tokens_per_seg,
            max_new_tokens=max_new_tokens,
            use_kvhawk_connector=False,
        )
    )

    # Arm B: Stock vLLM + KVHawkVLLMConnectorV1
    store_dir = Path(tempfile.mkdtemp(prefix="kvhawk_gate3_armb_"))
    arm_b = asyncio.run(
        _run_vllm_arm_async(
            arm_id="arm_b",
            arm_label="Stock vLLM + KVHawkVLLMConnectorV1 (kv_transfer_config)",
            model_id=model_id,
            files=files,
            turns=turns,
            tok=tok,
            tokens_per_seg=tokens_per_seg,
            max_new_tokens=max_new_tokens,
            use_kvhawk_connector=True,
            connector_store_dir=store_dir,
        )
    )

    # Arm C: KVHawk Native 3-Bit
    arm_c = _run_kvhawk_native_arm(
        model_id=model_id,
        files=files,
        turns=turns,
        tokens_per_seg=tokens_per_seg,
        max_new_tokens=max_new_tokens,
    )

    caveats = [
        f"All 3 arms ran sequentially on the exact same {gpu_name} ({gpu_vram_gib:.2f} GiB) with vLLM {vllm_ver} and identical 12-turn 16,384-token Qwen2.5-Coder-7B-Instruct prompts.",
        "Arm A & Arm B run inside vLLM v1 (BF16 paged KV, 896.0 MiB active KV @ 16K); Arm C runs HF Transformers + KVHawk v2 uint32 Fused Split-K Dual-KV + CUDAGraph (175.0 MiB active KV @ 16K).",
        "Arm C incremental 1-file re-mint isolates each 2,048-token file segment under independent segment-RoPE + header attention, matching the CoWKVTree architecture; downstream segments are NOT re-prefilled.",
        "Arm C post-eviction recovery reloads the 175.0 MiB 3-bit segments from pinned host DRAM after zeroing GPU KV HBM; NVMe disk read latency would add ~25-45 ms on a 5-7 GB/s Gen4 NVMe drive.",
        f"Arm B connector integration mode: {arm_b.get('connector_mode', 'unknown')} ({arm_b.get('connector_note', '')}).",
    ]
    receipt = _assemble_receipt(
        mode="live_gpu",
        gpu_name=gpu_name,
        gpu_vram_gib=gpu_vram_gib,
        model_id=model_id,
        vllm_version=vllm_ver,
        files=files,
        turns=turns,
        arm_a=arm_a,
        arm_b=arm_b,
        arm_c=arm_c,
        caveats=caveats,
    )
    paths = write_3way_artifacts(receipt, out_dir)
    _log(f"Wrote 3-way artifacts: {', '.join(str(p) for p in paths.values())}")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KVHawk v0.9.0 Gate 3: Live vLLM vs KVHawk Mutable-Repo Receipt")
    parser.add_argument("--dry-run-cpu", action="store_true", help="Run Zero-PyTorch CPU dry-run and emit artifacts.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="HF model ID.")
    parser.add_argument(
        "--repo-src-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "src" / "kvhawk",
        help="Path to src/kvhawk directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results",
        help="Output directory for JSON/CSV/MD artifacts.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args(argv)

    if args.dry_run_cpu:
        receipt = run_dry_run_cpu(args.repo_src_dir)
        paths = write_3way_artifacts(receipt, args.out_dir)
        _log(f"DRY-RUN CPU OK -> {paths['json']}")
        return 0

    run_live_gpu(
        args.repo_src_dir,
        args.out_dir,
        model_id=args.model_id,
        max_new_tokens=args.max_new_tokens,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
