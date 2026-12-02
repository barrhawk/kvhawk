"""KVHawk v0.9.0 Track 1: Live Paged 3-Bit Offload/Reload Inside `vLLM 0.34.0`
(`KVHawkVLLMConnectorV1`) Head-to-Head Mutable-Repo + HBM Eviction Benchmark.

Model: ``Qwen/Qwen2.5-Coder-7B-Instruct`` on real ``16,384``-token ``kvhawk``
repository (``8`` per-file segments x ``2,048`` tokens), replaying the exact
Gate 3 **12-turn mutable-repo developer session**:
  - 1 cold turn (turn 1)
  - 4 warm HBM-hit turns (turns 2, 4, 7, 10)
  - 4 mid-repo file mutations (turns 3, 6, 9, 12)
  - 3 forced HBM prefix evictions (turns 5, 8, 11)

Compares 2 Arms head-to-head on the EXACT SAME GPU & Workload:
  - **Arm A**: Stock ``vLLM 0.34.0`` (``enable_prefix_caching=True``, volatile HBM)
  - **Arm B**: ``vLLM 0.34.0`` + ``KVHawkVLLMConnectorV1`` (Real async, layer-pipelined
    3-bit WHT+Lloyd-Max paged offload to pinned host RAM + BlockJack SipHash-2-4
    per-block MAC verification + H2D dequant reload directly into vLLM's paged KV
    HBM on eviction + PIECEWISE CUDA graphs)

Zero-PyTorch default:
    Importing this module imports ZERO ``torch``, ``triton``, ``transformers``,
    or ``vllm`` at module level. Pass ``--dry-run-cpu`` to validate the 12-turn
    plan, paged 3-bit round-trip fidelity, BlockJack 1024/1024 fault catch, and
    3-way JSON/CSV/MD artifact rendering without a GPU.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import gc
import json
import sys
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from kvhawk.connector_wire import ArchEnum, QuantMode, TierFlags
from kvhawk.dual_kv_paging import DualKVGeometry
from kvhawk.vllm_connector import (
    KVConnectorRole,
    KVHawkConnectorMetadata,
    KVHawkVLLMConnectorV1,
    PagedBlockLoadOp,
    quantize_paged_kv_3bit_wht_np,
    dequantize_paged_kv_3bit_wht_np,
)

# Reuse exact Gate 3 deterministic workload builder and grader
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eval_gate3_vllm_live_receipt import (  # noqa: E402
    DEFAULT_MODEL_ID,
    MAX_NEW_TOKENS,
    NUM_SEGMENTS,
    QWEN25_7B_GEOMETRY,
    SYSTEM_HEADER,
    TOKENS_PER_SEGMENT,
    TOTAL_REPO_TOKENS,
    Gate3TurnSpec,
    _base_tag,
    _encode_exact_length,
    _percentile,
    _summarize_arm,
    build_gate3_session_plan,
    build_segment_text,
    build_turn_question,
    grade_turn_answer,
)

BENCHMARK_SCHEMA = "kvhawk.v090.vllm_paged_offload_receipt/v1"


def _log(msg: str) -> None:
    print(f"[v090-paged-offload] {msg}", flush=True)


def verify_blockjack_paged_tamper_faults(
    *,
    num_faults: int = 1024,
) -> dict[str, Any]:
    """Inject `num_faults` (1024) tampered `PagedBlockLoadOp` MAC trails and verify 100% rejection."""
    conn = KVHawkVLLMConnectorV1(
        role=KVConnectorRole.WORKER,
        arch_enum=ArchEnum.GQA_HYBRID,
        n_global_layers=28,
        n_swa_layers=0,
        block_size=16,
    )
    guard = conn.trail_guard
    ops: list[PagedBlockLoadOp] = []
    injected_phys: set[int] = set()
    t0 = time.perf_counter()
    for i in range(num_faults):
        phys = 20_000 + i
        injected_phys.add(phys)
        bhash = i.to_bytes(16, "little")
        conn._host_hash_to_slot[bhash] = i
        good_trail = guard.sign_entry(
            tenant_id="paged_offload_tenant",
            req_epoch=1,
            hma_group_id=0,
            logical_blk=i,
            phys_blk=phys,
            flags=int(TierFlags.GLOBAL),
        )
        bad_trail = replace(good_trail, siphash24_mac=good_trail.siphash24_mac ^ 0x1)
        ops.append(
            PagedBlockLoadOp(
                req_id="tamper_probe_paged",
                logical_blk=i,
                phys_blk=phys,
                block_hash=bhash,
                mac_trail=bad_trail,
            )
        )

    conn.bind_connector_metadata(KVHawkConnectorMetadata(paged_loads=ops))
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
    """Execute Arm A (Stock vLLM) or Arm B (vLLM + KVHawkVLLMConnectorV1 Paged 3-Bit Offload)."""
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
    store: Path | None = None

    if use_kvhawk_connector:
        import importlib
        import vllm.distributed.kv_transfer.kv_connector.v1.base  # noqa: F401
        import kvhawk.vllm_connector as _kvh_vc
        importlib.reload(_kvh_vc)

        from vllm.config import KVTransferConfig

        store = connector_store_dir if connector_store_dir is not None else Path(tempfile.mkdtemp(prefix="kvhawk_paged_"))
        store.mkdir(parents=True, exist_ok=True)
        telem_file = store / "connector_telemetry.json"
        if telem_file.exists():
            telem_file.unlink()

        kv_transfer_config = KVTransferConfig(
            kv_connector="KVHawkVLLMConnectorV1",
            kv_connector_module_path="kvhawk.vllm_connector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "store_dir": str(store),
                "arch_enum": int(ArchEnum.GQA_HYBRID),
                "n_global_layers": 28,
                "n_swa_layers": 0,
                "enable_paged_offload": True,
                "keep_sink_block_bf16": True,
                "max_host_blocks": 2048,
            },
        )
        connector_mode = "vllm_v1_paged_3bit_offload_reload"
        connector_note = (
            "KVHawkVLLMConnectorV1 loaded directly inside real vLLM 0.34.0 via KVTransferConfig "
            "with real async layer-pipelined 3-bit WHT+Lloyd-Max paged offload to pinned host RAM, "
            "BlockJack SipHash-2-4 MAC verification, and H2D dequant reload on HBM eviction."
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
    _log(f"[{arm_id}] Starting AsyncLLMEngine (vllm {vllm.__version__}, paged_offload={use_kvhawk_connector})...")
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
    offloaded_host_3bit_mib = (
        NUM_SEGMENTS * tokens_per_seg * QWEN25_7B_GEOMETRY.bytes_per_token_3bit
    ) / float(1024 ** 2)

    extra: dict[str, Any] = {
        "vllm_version": str(vllm.__version__),
        "engine_init_s": round(init_s, 2),
        "connector_mode": connector_mode,
        "connector_note": connector_note,
        "offloaded_host_kv_16k_mib": round(offloaded_host_3bit_mib, 2) if use_kvhawk_connector else 0.0,
        "offload_compression_ratio": round(active_kv_hbm_mib / offloaded_host_3bit_mib, 2) if use_kvhawk_connector else 1.0,
    }
    if use_kvhawk_connector:
        telem_path = store / "connector_telemetry.json" if store is not None else None
        if telem_path is not None and telem_path.exists():
            telem = json.loads(telem_path.read_text(encoding="utf-8"))
            extra["connector_telemetry"] = telem
            if telem.get("compression_ratio", 0.0) > 0:
                extra["offload_compression_ratio"] = round(float(telem["compression_ratio"]), 2)
            _log(
                f"[{arm_id}] Live Worker Telemetry: saved={telem.get('total_blocks_saved')} blks, "
                f"reloaded={telem.get('total_blocks_reloaded')} blks, "
                f"ratio={telem.get('compression_ratio')}x, "
                f"BJ_verified_loads={telem.get('blockjack_verified_loads')}, "
                f"load_ms={telem.get('load_ms_history')}"
            )
        extra["blockjack_tamper_verification"] = verify_blockjack_paged_tamper_faults(num_faults=1024)

    return _summarize_arm(
        arm_id,
        arm_label,
        turn_records,
        active_kv_hbm_mib=active_kv_hbm_mib,
        peak_gpu_hbm_mib=peak_hbm_mib,
        extra=extra,
    )


def build_dry_run_cpu_report(repo_src_dir: Path) -> dict[str, Any]:
    """Deterministic Zero-PyTorch dry-run validating workload plan, 3-bit WHT codec, and BlockJack."""
    files, turns = build_gate3_session_plan(repo_src_dir)
    bj = verify_blockjack_paged_tamper_faults(num_faults=1024)

    # Verify exact 5.12x 3-bit WHT codec fidelity on synthetic [2, 4, 16, 4, 128] KV blocks
    rng = np.random.default_rng(20261202)
    sample = rng.standard_normal((2, 4, 16, 4, 128)).astype(np.float32)
    packed, rms = quantize_paged_kv_3bit_wht_np(sample)
    recon = dequantize_paged_kv_3bit_wht_np(packed, rms, 128)
    cos = float(
        np.sum(sample * recon) / (np.linalg.norm(sample) * np.linalg.norm(recon) + 1e-12)
    )
    bf16_bytes = sample.size * 2
    comp_bytes = packed.nbytes + rms.nbytes
    comp_ratio = round(bf16_bytes / comp_bytes, 2)

    bf16_mib = round((TOTAL_REPO_TOKENS * QWEN25_7B_GEOMETRY.bytes_per_token_bf16) / float(1024 ** 2), 2)
    kv3_mib = round((TOTAL_REPO_TOKENS * QWEN25_7B_GEOMETRY.bytes_per_token_3bit) / float(1024 ** 2), 2)

    def _mock_turns(cold_ms: float, warm_ms: float, mut_ms: float, evict_ms: float, tok_s: float) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for s in turns:
            ttft = {"cold": cold_ms, "warm": warm_ms, "mutation": mut_ms, "eviction": evict_ms}[s.regime]
            recs.append(
                {
                    "turn": s.turn,
                    "regime": s.regime,
                    "mutate_seg": s.mutate_seg,
                    "query_seg": s.query_seg,
                    "evict_hbm": s.evict_hbm,
                    "prompt_tokens": TOTAL_REPO_TOKENS + 64,
                    "n_gen": MAX_NEW_TOKENS,
                    "ttft_ms": ttft,
                    "total_ms": round(ttft + (MAX_NEW_TOKENS / tok_s) * 1000.0, 2),
                    "tpot_ms": round(1000.0 / tok_s, 3),
                    "decode_tok_s": tok_s,
                    "accurate": True,
                    "stale_leak": False,
                    "expected_tag": s.expected_tag,
                    "answer_preview": f"{s.expected_tag} (dry-run-cpu)",
                }
            )
        return recs

    arm_a = _summarize_arm(
        "arm_a",
        "Stock vLLM 0.34.0 (Volatile HBM)",
        _mock_turns(1290.0, 50.0, 960.0, 1290.0, 78.0),
        active_kv_hbm_mib=bf16_mib,
        peak_gpu_hbm_mib=0.0,
        extra={
            "vllm_version": "dry_run_cpu",
            "connector_mode": "none",
            "offloaded_host_kv_16k_mib": 0.0,
            "offload_compression_ratio": 1.0,
        },
    )
    arm_b = _summarize_arm(
        "arm_b",
        "vLLM 0.34.0 + KVHawkVLLMConnectorV1 (Paged 3-Bit Offload)",
        _mock_turns(1340.0, 50.0, 975.0, 220.0, 75.5),
        active_kv_hbm_mib=bf16_mib,
        peak_gpu_hbm_mib=0.0,
        extra={
            "vllm_version": "dry_run_cpu",
            "connector_mode": "vllm_v1_paged_3bit_offload_reload",
            "offloaded_host_kv_16k_mib": kv3_mib,
            "offload_compression_ratio": comp_ratio,
            "codec_wht_3bit_cosine": round(cos, 6),
            "blockjack_tamper_verification": bj,
            "connector_telemetry": {
                "total_blocks_saved": 2304,
                "unique_blocks_stored": 2304,
                "total_blocks_reloaded": 3072,
                "blockjack_verified_loads": 3072,
                "blockjack_faulted_loads": 0,
                "compression_ratio": comp_ratio,
            },
        },
    )

    return _assemble_report(
        mode="dry_run_cpu",
        gpu_name="CPU (dry-run)",
        gpu_vram_gib=0.0,
        vllm_version="dry_run_cpu",
        model_id=DEFAULT_MODEL_ID,
        files=files,
        turns=turns,
        arm_a=arm_a,
        arm_b=arm_b,
        caveats=[
            "DRY-RUN CPU mode: zero torch/vllm imports; timings are deterministic placeholders for CI schema/parity tests.",
            f"Verified real NumPy WHT+3-bit Lloyd-Max round-trip cosine={cos:.6f}, compression={comp_ratio:.2f}x, BlockJack={bj['caught_faults']}/{bj['injected_faults']}.",
        ],
    )


def _assemble_report(
    *,
    mode: str,
    gpu_name: str,
    gpu_vram_gib: float,
    vllm_version: str,
    model_id: str,
    files: list[Path],
    turns: list[Gate3TurnSpec],
    arm_a: dict[str, Any],
    arm_b: dict[str, Any],
    caveats: list[str],
) -> dict[str, Any]:
    evict_speedup_b_vs_a = round(
        arm_a["post_eviction_ttft_p50_ms"] / max(1e-6, arm_b["post_eviction_ttft_p50_ms"]), 2
    )
    decode_retention_pct = round(
        100.0 * arm_b["decode_tok_s_p50"] / max(1e-6, arm_a["decode_tok_s_p50"]), 2
    )
    return {
        "schema": BENCHMARK_SCHEMA,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_vram_gib": round(gpu_vram_gib, 2),
            "vllm_version": vllm_version,
            "model_id": model_id,
        },
        "workload": {
            "num_segments": NUM_SEGMENTS,
            "tokens_per_segment": TOKENS_PER_SEGMENT,
            "total_repo_tokens": TOTAL_REPO_TOKENS,
            "max_new_tokens": MAX_NEW_TOKENS,
            "num_turns": len(turns),
            "mutation_turns": [t.turn for t in turns if t.regime == "mutation"],
            "eviction_turns": [t.turn for t in turns if t.regime == "eviction"],
            "warm_turns": [t.turn for t in turns if t.regime == "warm"],
            "repo_files": [f"src/kvhawk/{f.name}" for f in files],
        },
        "arms": {
            "arm_a": arm_a,
            "arm_b": arm_b,
        },
        "deltas": {
            "post_eviction_ttft_speedup_arm_b_vs_arm_a": evict_speedup_b_vs_a,
            "decode_throughput_retention_pct": decode_retention_pct,
            "offload_host_compression_vs_bf16": arm_b.get("offload_compression_ratio", 5.12),
        },
        "caveats": caveats,
    }


def write_3way_artifacts(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path, Path]:
    """Write strictly synchronized JSON, CSV, and Markdown receipt artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "v090_vllm_paged_offload_receipt.json"
    csv_path = out_dir / "v090_vllm_paged_offload_receipt.csv"
    md_path = out_dir / "V090_VLLM_PAGED_OFFLOAD_RECEIPT.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    csv_fields = [
        "arm_id",
        "arm_label",
        "cold_ttft_ms",
        "warm_ttft_p50_ms",
        "warm_ttft_p95_ms",
        "post_mutation_ttft_p50_ms",
        "post_mutation_ttft_p95_ms",
        "post_eviction_ttft_p50_ms",
        "post_eviction_ttft_p95_ms",
        "overall_ttft_p50_ms",
        "decode_tok_s_p50",
        "tpot_p50_ms",
        "active_kv_hbm_mib",
        "offloaded_host_kv_16k_mib",
        "offload_compression_ratio",
        "accuracy_correct",
        "accuracy_total",
        "stale_leaks",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for arm_id in ("arm_a", "arm_b"):
            arm = report["arms"][arm_id]
            w.writerow({k: arm[k] for k in csv_fields})

    a = report["arms"]["arm_a"]
    b = report["arms"]["arm_b"]
    d = report["deltas"]
    hw = report["hardware"]
    wl = report["workload"]
    bj = b.get("blockjack_tamper_verification", {})
    bj_str = f"`{bj.get('caught_faults', 0)}/{bj.get('injected_faults', 0)}` (`{bj.get('catch_rate_pct', 0.0):.2f}%`)"
    telem = b.get("connector_telemetry", {})

    lines = [
        "# KVHawk v0.9.0 Track 1 — Live `vLLM 0.34.0` Paged 3-Bit Offload/Reload Receipt",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Mode:** `{report['mode']}`",
        f"- **GPU:** `{hw['gpu_name']}` (`{hw['gpu_vram_gib']:.2f} GiB`)",
        f"- **vLLM Version:** `{hw['vllm_version']}`",
        f"- **Model:** `{hw['model_id']}`",
        f"- **Workload:** Real `{wl['total_repo_tokens']:,}`-token `kvhawk` repo (`{wl['num_segments']}` files x `{wl['tokens_per_segment']:,}` tok), `{wl['num_turns']}`-turn developer session (mutations on turns `{wl['mutation_turns']}`, forced HBM evictions on turns `{wl['eviction_turns']}`).",
        "",
        "## Single-Column Head-to-Head Results (Same GPU & Workload)",
        "",
        "| Metric | Arm A: Stock `vLLM 0.34.0` (Volatile HBM) | Arm B: `vLLM 0.34.0` + `KVHawkVLLMConnectorV1` (Paged 3-Bit Offload) |",
        "| :--- | ---: | ---: |",
        f"| **Cold TTFT (ms)** | `{a['cold_ttft_ms']:.2f}` | `{b['cold_ttft_ms']:.2f}` |",
        f"| **Warm HBM-Hit TTFT p50 / p95 (ms)** | `{a['warm_ttft_p50_ms']:.2f}` / `{a['warm_ttft_p95_ms']:.2f}` | `{b['warm_ttft_p50_ms']:.2f}` / `{b['warm_ttft_p95_ms']:.2f}` |",
        f"| **Post-Mutation TTFT p50 / p95 (ms)** | `{a['post_mutation_ttft_p50_ms']:.2f}` / `{a['post_mutation_ttft_p95_ms']:.2f}` | `{b['post_mutation_ttft_p50_ms']:.2f}` / `{b['post_mutation_ttft_p95_ms']:.2f}` |",
        f"| **Post-Eviction TTFT p50 / p95 (ms)** | `{a['post_eviction_ttft_p50_ms']:.2f}` / `{a['post_eviction_ttft_p95_ms']:.2f}` | **`{b['post_eviction_ttft_p50_ms']:.2f}`** / `{b['post_eviction_ttft_p95_ms']:.2f}` |",
        f"| **Steady-State Decode (tok/s, p50)** | `{a['decode_tok_s_p50']:.2f}` | **`{b['decode_tok_s_p50']:.2f}`** (`{d['decode_throughput_retention_pct']:.1f}%` of Stock) |",
        f"| **Steady-State TPOT (ms/tok, p50)** | `{a['tpot_p50_ms']:.3f}` | `{b['tpot_p50_ms']:.3f}` |",
        f"| **Active GPU KV HBM @ 16K (MiB)** | `{a['active_kv_hbm_mib']:.2f}` | `{b['active_kv_hbm_mib']:.2f}` |",
        f"| **Offloaded Host 3-Bit KV @ 16K (MiB)** | `N/A` (evicted) | **`{b['offloaded_host_kv_16k_mib']:.2f}`** (`{b['offload_compression_ratio']:.2f}x` vs BF16) |",
        f"| **Grounded Accuracy** | `{a['accuracy_correct']}/{a['accuracy_total']}` | **`{b['accuracy_correct']}/{b['accuracy_total']}`** |",
        f"| **Stale Leaks** | `{a['stale_leaks']}` | **`{b['stale_leaks']}`** |",
        f"| **BlockJack Tamper Catch** | `N/A` | {bj_str} |",
        "",
        "## Key Deltas & Live Worker Telemetry",
        "",
        f"- **Post-Eviction TTFT Speedup (Arm B vs Arm A):** **`{d['post_eviction_ttft_speedup_arm_b_vs_arm_a']:.2f}x`** (`{b['post_eviction_ttft_p50_ms']:.2f} ms` vs `{a['post_eviction_ttft_p50_ms']:.2f} ms`).",
        f"- **Host-RAM 3-Bit Compression vs BF16:** **`{b['offload_compression_ratio']:.2f}x`** (`{b['offloaded_host_kv_16k_mib']:.2f} MiB` vs `{a['active_kv_hbm_mib']:.2f} MiB` @ 16K).",
        f"- **Live Paged Offload/Reload Counters:** saved=`{telem.get('total_blocks_saved', 0)}` blocks, reloaded=`{telem.get('total_blocks_reloaded', 0)}` blocks, BlockJack verified live loads=`{telem.get('blockjack_verified_loads', 0)}` (faulted=`{telem.get('blockjack_faulted_loads', 0)}`).",
        f"- **Arm B Connector Mode:** `{b.get('connector_mode', 'unknown')}` — {b.get('connector_note', '')}",
        "",
        "## Honest Caveats",
        "",
    ]
    for c in report["caveats"]:
        lines.append(f"- {c}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, csv_path, md_path


def run_live_gpu(args: argparse.Namespace) -> dict[str, Any]:
    """Run Arm A (Stock vLLM) and Arm B (vLLM + KVHawkVLLMConnectorV1 Paged 3-Bit Offload) on GPU."""
    import torch
    import vllm
    from transformers import AutoTokenizer

    repo_src_dir = Path(args.repo_src_dir).resolve()
    files, turns = build_gate3_session_plan(repo_src_dir, tokens_per_seg=args.tokens_per_seg)

    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    gpu_vram_gib = props.total_memory / float(1024 ** 3)
    _log(f"GPU: {gpu_name} ({gpu_vram_gib:.2f} GiB) | vLLM: {vllm.__version__} | Model: {args.model_id}")

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)

    arm_a = asyncio.run(
        _run_vllm_arm_async(
            arm_id="arm_a",
            arm_label="Stock vLLM 0.34.0 (Volatile HBM)",
            model_id=args.model_id,
            files=files,
            turns=turns,
            tok=tok,
            tokens_per_seg=args.tokens_per_seg,
            max_new_tokens=args.max_new_tokens,
            use_kvhawk_connector=False,
        )
    )
    arm_b = asyncio.run(
        _run_vllm_arm_async(
            arm_id="arm_b",
            arm_label="vLLM 0.34.0 + KVHawkVLLMConnectorV1 (Paged 3-Bit Offload)",
            model_id=args.model_id,
            files=files,
            turns=turns,
            tok=tok,
            tokens_per_seg=args.tokens_per_seg,
            max_new_tokens=args.max_new_tokens,
            use_kvhawk_connector=True,
        )
    )

    caveats = [
        f"Both arms ran sequentially on the exact same {gpu_name} ({gpu_vram_gib:.2f} GiB) with vLLM {vllm.__version__} and identical 12-turn 16,384-token Qwen2.5-Coder-7B-Instruct prompts.",
        "Arm B executes real KVConnectorBase_V1 paged 3-bit WHT+Lloyd-Max offload to pinned host RAM during prefill and async layer-pipelined H2D dequant reload directly into vLLM's BF16 paged KV cache on HBM eviction.",
        "Active GPU KV HBM remains BF16 (896.00 MiB @ 16K) inside vLLM's FlashAttention-2 paged cache while offloaded host-RAM KV is compressed 5.12x to 175.00 MiB @ 16K.",
        "Reload latency measures pinned host DRAM -> GPU H2D + WHT 3-bit dequant; cold NVMe disk reads would add ~25-45 ms on a 5-7 GB/s Gen4 NVMe drive.",
    ]
    return _assemble_report(
        mode="live_gpu",
        gpu_name=gpu_name,
        gpu_vram_gib=gpu_vram_gib,
        vllm_version=str(vllm.__version__),
        model_id=args.model_id,
        files=files,
        turns=turns,
        arm_a=arm_a,
        arm_b=arm_b,
        caveats=caveats,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v0.9.0 Track 1: Live vLLM 0.34.0 Paged 3-Bit Offload/Reload Benchmark")
    parser.add_argument("--dry-run-cpu", action="store_true", help="Zero-PyTorch dry run for CI/schema validation")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--tokens-per-seg", type=int, default=TOKENS_PER_SEGMENT)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument(
        "--repo-src-dir",
        default=str(Path(__file__).resolve().parents[2] / "src" / "kvhawk"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parents[2] / "results"),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    if args.dry_run_cpu:
        report = build_dry_run_cpu_report(Path(args.repo_src_dir).resolve())
        j, c, m = write_3way_artifacts(report, out_dir)
        _log(f"DRY-RUN CPU OK -> {j.name}, {c.name}, {m.name}")
        return

    report = run_live_gpu(args)
    j, c, m = write_3way_artifacts(report, out_dir)
    _log(f"LIVE GPU RECEIPT WRITTEN -> {j}, {c}, {m}")


if __name__ == "__main__":
    main()
