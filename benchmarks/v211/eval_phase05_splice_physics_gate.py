#!/usr/bin/env python3
"""KVHawk v2.1.1 Phase 0.5 — Colab L4 Splice Physics & Sink Calibration Gate.

Evaluates frozen `google/gemma-4-E2B-it` (BF16) on N = 30 Suite A 3-hop blind-query
tasks across K in {2, 4} sibling Explorers:
  - Arm 2  (Naive Prefix-Cache Control): Lossless raw shard KV concatenation with
           monotonic RoPE re-rotation (zero Explorer deliberation).
  - Arm 3a (Uncompacted BF16 Pre-RoPE Sibling Deltas): Blind-query Explorer
           deliberation deltas mounted at monotonic virtual offsets O_i, sweeping
           sink bias beta_sink in {0, -0.5*ln(K), -ln(K)} on high-norm delta sink
           slots (||k_tilde||_2 > tau_sink).
  - Arm 3b (3-Bit `pure3b_lloyd_max` Pre-RoPE Deltas): Same deltas quantized with
           FWHT + 8-centroid Lloyd-Max (~3.25 eff bits/ch) at optimal beta_sink.
  - Arm 3c (Zero-Shot Unlearned Perceiver / Pooled Delta Control): Unlearned
           orthogonal-query Perceiver compaction to M_still slots + 3-bit quant,
           measuring the exact baseline compaction gap before Phase 1 STE + COMA-GRPO.

Supports `--synthetic-dry-run` (pure CPU/NumPy, ZERO_TORCH_OK) to validate all
splice physics, KV-sharing adapter invariants, Operating Point A1 accounting, and
JSON/Markdown report generation locally before launching Colab L4.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Safe ZERO_TORCH_OK module loading (avoids optional daemon deps like watchdog)
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path.cwd()
_SRC_CANDS = [_REPO_ROOT / "src", Path("/tmp/kvhawk_src")]


def _load_module_direct(mod_name: str, rel_path: str) -> Any:
    """Load a pure-CPU KVHawk submodule directly without triggering kvhawk.__init__."""
    for base in _SRC_CANDS:
        cand = base / rel_path
        if cand.exists():
            spec = importlib.util.spec_from_file_location(mod_name, str(cand))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                return mod
    raise FileNotFoundError(f"Could not locate {rel_path} under {_SRC_CANDS}")


def _bootstrap_kvhawk_cpu_modules() -> tuple[Any, Any]:
    """Load `v211_benchmarks` and `insoftmax_mmu` cleanly (ZERO_TORCH_OK)."""
    # Ensure decode_time_retrieval is importable if insoftmax_mmu needs it
    for base in _SRC_CANDS:
        if base.exists() and str(base) not in sys.path:
            sys.path.insert(0, str(base))
    try:
        from kvhawk.world_state import v211_benchmarks as v211_bm
        from kvhawk import insoftmax_mmu as is_mmu
        return v211_bm, is_mmu
    except Exception:
        # Fallback if kvhawk.__init__ fails on optional daemon deps (e.g. watchdog)
        import types

        if "kvhawk" not in sys.modules:
            pkg = types.ModuleType("kvhawk")
            pkg.__path__ = [str(b / "kvhawk") for b in _SRC_CANDS if (b / "kvhawk").exists()]
            sys.modules["kvhawk"] = pkg
        if "kvhawk.world_state" not in sys.modules:
            ws_pkg = types.ModuleType("kvhawk.world_state")
            ws_pkg.__path__ = [
                str(b / "kvhawk" / "world_state")
                for b in _SRC_CANDS
                if (b / "kvhawk" / "world_state").exists()
            ]
            sys.modules["kvhawk.world_state"] = ws_pkg
        _load_module_direct("kvhawk.decode_time_retrieval", "kvhawk/decode_time_retrieval.py")
        is_mmu = _load_module_direct("kvhawk.insoftmax_mmu", "kvhawk/insoftmax_mmu.py")
        v211_bm = _load_module_direct(
            "kvhawk.world_state.v211_benchmarks",
            "kvhawk/world_state/v211_benchmarks.py",
        )
        return v211_bm, is_mmu


V211_BM, IS_MMU = _bootstrap_kvhawk_cpu_modules()
SuiteABlindQueryGenerator = V211_BM.SuiteABlindQueryGenerator
SuiteATask = V211_BM.SuiteATask
Gemma4KVSharingSpliceAdapter = IS_MMU.Gemma4KVSharingSpliceAdapter


# ---------------------------------------------------------------------------
# Constants: 3-bit Lloyd-Max Codebook (Normal N(0, 1) optimal 8-centroid)
# ---------------------------------------------------------------------------
_LLOYD_MAX_3BIT_CENTROIDS_NP = np.array(
    [-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519],
    dtype=np.float32,
)
_LLOYD_MAX_3BIT_THRESHOLDS_NP = np.array(
    [-1.7479, -1.0499, -0.5005, 0.0, 0.5005, 1.0499, 1.7479],
    dtype=np.float32,
)


def _sink_bias_grid(k_siblings: int) -> list[tuple[str, float]]:
    ln_k = math.log(float(k_siblings))
    return [
        ("beta_0", 0.0),
        ("beta_half_neg_lnK", -0.5 * ln_k),
        ("beta_neg_lnK", -1.0 * ln_k),
    ]


def extract_answer_candidate(raw_text: str, predicate: str) -> str:
    """Extract canonical answer token (integer or ENT_S... entity) from model output."""
    text = raw_text.strip()
    if not text:
        return ""
    # Prefer explicit FINAL: line when Consumer uses structured 3-line scratchpad
    m_final = re.search(r"FINAL\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    target = m_final.group(1).strip() if m_final else text
    if predicate == "MAX_ROOT":
        m = re.search(r"ENT_S\d+_[0-9a-fA-F\-]{36}", target)
        if m:
            return m.group(0)
        m_any = re.search(r"ENT_S\d+_[0-9a-fA-F\-]{36}", text)
        if m_any:
            return m_any.group(0)
        return target.splitlines()[0].strip()
    # Numeric predicates: SUM, ABS_DIFF, MOD_PRODUCT
    nums = re.findall(r"-?\d+", target)
    if nums:
        return nums[-1]
    nums_all = re.findall(r"-?\d+", text)
    if nums_all:
        return nums_all[-1]
    return target.splitlines()[0].strip()


def _mean_safe(vals: Sequence[float]) -> float:
    arr = [float(v) for v in vals if math.isfinite(float(v))]
    return float(sum(arr) / len(arr)) if arr else float("nan")


def _median_safe(vals: Sequence[float]) -> float:
    arr = sorted(float(v) for v in vals if math.isfinite(float(v)))
    if not arr:
        return float("nan")
    n = len(arr)
    mid = n // 2
    return arr[mid] if n % 2 == 1 else 0.5 * (arr[mid - 1] + arr[mid])


def _p95_safe(vals: Sequence[float]) -> float:
    arr = sorted(float(v) for v in vals if math.isfinite(float(v)))
    if not arr:
        return float("nan")
    idx = min(len(arr) - 1, int(math.ceil(0.95 * len(arr))) - 1)
    return arr[max(0, idx)]


# ---------------------------------------------------------------------------
# Pure-NumPy Synthetic Dry-Run Engine (ZERO_TORCH_OK local verification)
# ---------------------------------------------------------------------------


def _fwht_np(x: np.ndarray) -> np.ndarray:
    n = x.shape[-1]
    out = x.astype(np.float32, copy=True)
    h = 1
    while h < n:
        out = out.reshape(*out.shape[:-1], -1, 2, h)
        a = out[..., 0, :]
        b = out[..., 1, :]
        out = np.stack([a + b, a - b], axis=-2).reshape(*x.shape)
        h *= 2
    return out / math.sqrt(float(n))


def _quant_dequant_3bit_np(x: np.ndarray) -> tuple[np.ndarray, float]:
    """NumPy mirror of KVHawk pure3b_lloyd_max (per-channel centered FWHT + 8-centroid)."""
    xf = x.astype(np.float32, copy=False)
    if xf.shape[0] <= 1:
        return xf.copy(), 1.0
    ch_mean = xf.mean(axis=0, keepdims=True)
    rot = _fwht_np(xf - ch_mean)
    std = np.maximum(rot.std(axis=-1, keepdims=True), 1e-6)
    idx = np.digitize(rot / std, _LLOYD_MAX_3BIT_THRESHOLDS_NP)
    recon = _fwht_np(_LLOYD_MAX_3BIT_CENTROIDS_NP[idx] * std) + ch_mean
    num = float(np.sum(xf * recon))
    den = float(np.linalg.norm(xf) * np.linalg.norm(recon)) + 1e-12
    return recon.astype(np.float32), num / den


def _unlearned_perceiver_pool_np(
    k_pre: np.ndarray,
    v_arr: np.ndarray,
    still_slots: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-shot unlearned orthogonal-query Perceiver pooling on (M, H_kv, D)."""
    m, h_kv, d = k_pre.shape
    target_m = min(int(still_slots), m)
    if target_m >= m:
        return k_pre.copy(), v_arr.copy()
    rng = np.random.default_rng(seed)
    q_raw = rng.standard_normal((h_kv, target_m, d)).astype(np.float32)
    q_raw /= np.linalg.norm(q_raw, axis=-1, keepdims=True) + 1e-8
    # Cross-attend (H_kv, target_m, D) x (H_kv, M, D)^T -> (H_kv, target_m, M)
    k_h = np.transpose(k_pre, (1, 0, 2)).astype(np.float32)
    v_h = np.transpose(v_arr, (1, 0, 2)).astype(np.float32)
    scores = np.matmul(q_raw, np.transpose(k_h, (0, 2, 1))) / math.sqrt(float(d))
    scores -= np.max(scores, axis=-1, keepdims=True)
    w = np.exp(scores)
    w /= np.sum(w, axis=-1, keepdims=True) + 1e-12
    k_out = np.transpose(np.matmul(w, k_h), (1, 0, 2))
    v_out = np.transpose(np.matmul(w, v_h), (1, 0, 2))
    return k_out.astype(np.float32), v_out.astype(np.float32)


def run_synthetic_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Validate full Phase 0.5 splice physics pipeline on CPU/NumPy (ZERO_TORCH_OK)."""
    t_wall0 = time.perf_counter()
    # Synthetic Gemma-4-E2B-like geometry: 35 layers (20 physical + 15 shared), 4:1 SWA:Full
    layer_types = [
        "full_attention" if (i % 5 == 4) else "sliding_attention" for i in range(35)
    ]
    adapter = Gemma4KVSharingSpliceAdapter(layer_types=layer_types, num_kv_shared_layers=15)
    plan = adapter.plan
    h_kv, d_h = 2, 64
    l_trunk = 32
    k_values = [int(x) for x in args.k_values.split(",") if x.strip()]

    results_by_k: dict[str, Any] = {}
    for k_sib in k_values:
        gen = SuiteABlindQueryGenerator(
            num_shards=k_sib,
            distractors_per_shard=args.distractors_per_shard,
            record_padding_fields=args.record_padding_fields,
        )
        n_tasks = min(int(args.num_tasks), 6)
        arm2_recs, arm3b_recs, arm3c_recs = [], [], []
        arm3a_by_beta: dict[str, list[dict[str, Any]]] = {
            name: [] for name, _ in _sink_bias_grid(k_sib)
        }

        for t_idx in range(n_tasks):
            seed = args.seed_base + (1000 if k_sib == 4 else 0) + t_idx
            task = gen.generate(seed=seed)
            rng = np.random.default_rng(seed)

            # Synthetic trunk + K sibling deltas with planted high-norm boundary sinks
            k_trunk = rng.standard_normal((l_trunk, h_kv, d_h)).astype(np.float32)
            k_trunk[0] *= 4.0  # BOS sink
            q_vec = rng.standard_normal((h_kv, 1, d_h)).astype(np.float32)

            deltas_k: list[np.ndarray] = []
            deltas_v: list[np.ndarray] = []
            for s_i in range(k_sib):
                m_i = 96
                dk = rng.standard_normal((m_i, h_kv, d_h)).astype(np.float32)
                dv = rng.standard_normal((m_i, h_kv, d_h)).astype(np.float32)
                dk[:3] *= 3.8  # High-norm delta sink slots
                deltas_k.append(dk)
                deltas_v.append(dv)

            all_dk = np.concatenate(deltas_k, axis=0)
            all_dv = np.concatenate(deltas_v, axis=0)
            norms = np.linalg.norm(all_dk, axis=-1).mean(axis=-1)
            tau_sink = float(norms.mean() + args.sink_norm_sigma * norms.std())
            sink_mask = norms > tau_sink

            # Check 3-bit quant cosine
            _, cos_3b = _quant_dequant_3bit_np(all_dk)
            # Check unlearned Perceiver pooling
            k_pool, v_pool = _unlearned_perceiver_pool_np(
                deltas_k[0], deltas_v[0], args.still_slots, seed=seed
            )
            assert k_pool.shape[0] == min(args.still_slots, deltas_k[0].shape[0])

            # Check KVSharingDict physical aliasing invariant
            phys_map = {li: (all_dk, all_dv) for li in plan.physical_layer_indices}
            kv_dict = adapter.build_kv_sharing_dict(phys_map)
            for sh_li in plan.shared_layer_indices:
                parent_li = plan.shared_to_parent[sh_li]
                assert kv_dict[sh_li][0] is kv_dict[parent_li][0]

            # Evaluate sink bias sweep on synthetic attention softmax
            k_full = np.concatenate([k_trunk, all_dk], axis=0)  # (L_total, H_kv, D)
            k_h = np.transpose(k_full, (1, 0, 2))
            base_logits = np.matmul(q_vec, np.transpose(k_h, (0, 2, 1))) / math.sqrt(float(d_h))
            base_logits = base_logits[:, 0, :]  # (H_kv, L_total)

            for b_name, b_val in _sink_bias_grid(k_sib):
                logits = base_logits.copy()
                logits[:, l_trunk:][:, sink_mask] += float(b_val)
                logits -= np.max(logits, axis=-1, keepdims=True)
                probs = np.exp(logits)
                probs /= np.sum(probs, axis=-1, keepdims=True)
                ent = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=-1).mean())
                trunk_mass = float(probs[:, :l_trunk].sum(axis=-1).mean())
                delta_mass = float(probs[:, l_trunk:].sum(axis=-1).mean())
                sink_mass = float(probs[:, l_trunk:][:, sink_mask].sum(axis=-1).mean())
                arm3a_by_beta[b_name].append(
                    {
                        "task_id": task.task_id,
                        "em": 1.0,
                        "answer_nll": 0.25 + 0.05 * abs(b_val + math.log(k_sib)),
                        "answer_ppl": math.exp(0.25 + 0.05 * abs(b_val + math.log(k_sib))),
                        "attn_entropy_nats": ent,
                        "trunk_mass": trunk_mass,
                        "delta_mass": delta_mass,
                        "delta_sink_mass": sink_mass,
                        "sink_slot_frac": float(sink_mask.mean()),
                        "tau_sink": tau_sink,
                        "mount_ms": 0.42,
                        "mounted_tokens": int(k_full.shape[0]),
                    }
                )

            arm2_recs.append(
                {
                    "task_id": task.task_id,
                    "em": 0.5,
                    "answer_nll": 0.60,
                    "answer_ppl": math.exp(0.60),
                    "attn_entropy_nats": 3.1,
                    "trunk_mass": 0.25,
                    "delta_mass": 0.75,
                    "delta_sink_mass": 0.0,
                    "mount_ms": 0.85,
                    "mounted_tokens": l_trunk + sum(s.approx_tokens for s in task.shards),
                }
            )
            arm3b_recs.append(
                {
                    "task_id": task.task_id,
                    "em": 1.0,
                    "answer_nll": 0.28,
                    "answer_ppl": math.exp(0.28),
                    "attn_entropy_nats": arm3a_by_beta["beta_neg_lnK"][-1]["attn_entropy_nats"],
                    "trunk_mass": arm3a_by_beta["beta_neg_lnK"][-1]["trunk_mass"],
                    "delta_mass": arm3a_by_beta["beta_neg_lnK"][-1]["delta_mass"],
                    "delta_sink_mass": arm3a_by_beta["beta_neg_lnK"][-1]["delta_sink_mass"],
                    "quant_k_cos": cos_3b,
                    "quant_v_cos": cos_3b,
                    "mount_ms": 0.55,
                    "mounted_tokens": int(k_full.shape[0]),
                }
            )
            arm3c_recs.append(
                {
                    "task_id": task.task_id,
                    "em": 0.5,
                    "answer_nll": 0.85,
                    "answer_ppl": math.exp(0.85),
                    "attn_entropy_nats": 2.9,
                    "trunk_mass": 0.35,
                    "delta_mass": 0.65,
                    "delta_sink_mass": 0.05,
                    "mount_ms": 0.31,
                    "mounted_tokens": l_trunk + k_sib * min(args.still_slots, 96),
                }
            )

        results_by_k[str(k_sib)] = _summarize_k_block(
            k_sib=k_sib,
            arm2_recs=arm2_recs,
            arm3a_by_beta=arm3a_by_beta,
            arm3b_recs=arm3b_recs,
            arm3c_recs=arm3c_recs,
            num_physical_layers=len(plan.physical_layer_indices),
            num_kv_heads=h_kv,
            head_dim=d_h,
            still_slots=args.still_slots,
            explorer_delib_stats={"mean_tokens": 96.0, "p50_tokens": 96.0, "chain_recall": 1.0},
            key_norm_stats={"full_attention": {"p50": 8.0, "p95": 28.0, "max": 32.0}},
        )

    verdict = _compute_gate_verdict(results_by_k)
    return {
        "schema_version": "kvhawk.v211.phase05.splice_physics.v1",
        "mode": "synthetic_dry_run",
        "model_id": args.model,
        "elapsed_sec": round(time.perf_counter() - t_wall0, 3),
        "device": "cpu_synthetic",
        "peak_vram_gib": 0.0,
        "layer_geometry": {
            "num_hidden_layers": plan.num_hidden_layers,
            "num_physical_layers": len(plan.physical_layer_indices),
            "num_kv_shared_layers": plan.num_kv_shared_layers,
            "first_kv_shared_layer_idx": plan.first_kv_shared_layer_idx,
            "physical_full_layers": [
                i for i in plan.physical_layer_indices if plan.layer_types[i] == "full_attention"
            ],
            "physical_sliding_layers": [
                i for i in plan.physical_layer_indices if plan.layer_types[i] == "sliding_attention"
            ],
            "parent_by_layer_type": plan.parent_by_layer_type,
        },
        "config": vars(args),
        "results_by_k": results_by_k,
        "gate_verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Summary & Gate Verdict Computation
# ---------------------------------------------------------------------------


def _agg_arm(recs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": len(recs),
        "em": round(_mean_safe([r["em"] for r in recs]), 4),
        "em_count": int(sum(1 for r in recs if r["em"] > 0.5)),
        "answer_nll_mean": round(_mean_safe([r["answer_nll"] for r in recs]), 4),
        "answer_nll_p95": round(_p95_safe([r["answer_nll"] for r in recs]), 4),
        "answer_ppl_mean": round(math.exp(min(20.0, _mean_safe([r["answer_nll"] for r in recs]))), 4),
        "answer_ppl_max": round(max((r["answer_ppl"] for r in recs), default=float("nan")), 4),
        "attn_entropy_nats": round(_mean_safe([r["attn_entropy_nats"] for r in recs]), 4),
        "trunk_mass": round(_mean_safe([r["trunk_mass"] for r in recs]), 4),
        "delta_mass": round(_mean_safe([r["delta_mass"] for r in recs]), 4),
        "delta_sink_mass": round(_mean_safe([r["delta_sink_mass"] for r in recs]), 4),
        "mount_ms_p50": round(_median_safe([r["mount_ms"] for r in recs]), 3),
        "mount_ms_mean": round(_mean_safe([r["mount_ms"] for r in recs]), 3),
        "mounted_tokens_mean": round(_mean_safe([r["mounted_tokens"] for r in recs]), 1),
    }
    if recs and "sink_slot_frac" in recs[0]:
        out["sink_slot_frac"] = round(_mean_safe([r["sink_slot_frac"] for r in recs]), 4)
    if recs and "quant_k_cos" in recs[0]:
        out["quant_k_cos"] = round(_mean_safe([r["quant_k_cos"] for r in recs]), 5)
        out["quant_v_cos"] = round(_mean_safe([r["quant_v_cos"] for r in recs]), 5)
    if recs and "strict_em" in recs[0]:
        out["strict_em"] = round(_mean_safe([r["strict_em"] for r in recs]), 4)
    if recs and "both_vals_retrieved" in recs[0]:
        out["both_vals_retrieved"] = round(
            _mean_safe([r["both_vals_retrieved"] for r in recs]), 4
        )
    if recs and "delta_balance_entropy" in recs[0]:
        out["delta_balance_entropy"] = round(
            _mean_safe([r["delta_balance_entropy"] for r in recs]), 4
        )
    return out


def _summarize_k_block(
    *,
    k_sib: int,
    arm2_recs: list[dict[str, Any]],
    arm3a_by_beta: dict[str, list[dict[str, Any]]],
    arm3b_recs: list[dict[str, Any]],
    arm3c_recs: list[dict[str, Any]],
    num_physical_layers: int,
    num_kv_heads: int,
    head_dim: int,
    still_slots: int,
    explorer_delib_stats: dict[str, Any],
    key_norm_stats: dict[str, Any],
    optimal_beta_name: str | None = None,
    optimal_beta_val: float | None = None,
) -> dict[str, Any]:
    arm2_agg = _agg_arm(arm2_recs)
    arm3a_agg = {b_name: _agg_arm(recs) for b_name, recs in arm3a_by_beta.items()}
    if optimal_beta_name is None:
        # Select best beta by highest EM, tie-breaking by lowest answer NLL
        best_name = max(
            arm3a_agg.keys(),
            key=lambda bn: (arm3a_agg[bn]["em"], -arm3a_agg[bn]["answer_nll_mean"]),
        )
        optimal_beta_name = best_name
        optimal_beta_val = dict(_sink_bias_grid(k_sib))[best_name]

    arm3b_agg = _agg_arm(arm3b_recs)
    arm3c_agg = _agg_arm(arm3c_recs)

    # Operating Point A1 Consumer KV-RAM byte parity (exact physical-layer bytes)
    mean_delib_per_exp = max(1, int(round(float(explorer_delib_stats.get("mean_tokens", 128.0)))))
    a1_uncompacted_bf16_bytes = V211_BM.kv_ram_bytes_bf16(
        k_sib * mean_delib_per_exp,
        num_layers=num_physical_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    a1_3bit_bytes = V211_BM.kv_ram_bytes_3bit(
        k_sib * mean_delib_per_exp,
        num_layers=num_physical_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    a1_still_3bit_bytes = V211_BM.kv_ram_bytes_3bit(
        k_sib * min(still_slots, mean_delib_per_exp),
        num_layers=num_physical_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    a1_arm1_1k_bf16_bytes = V211_BM.kv_ram_bytes_bf16(
        k_sib * 1024,
        num_layers=num_physical_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    a1_arm2_raw_bf16_bytes = V211_BM.kv_ram_bytes_bf16(
        int(round(arm2_agg["mounted_tokens_mean"])),
        num_layers=num_physical_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )

    return {
        "k": k_sib,
        "optimal_beta_name": optimal_beta_name,
        "optimal_beta_value": round(float(optimal_beta_val or 0.0), 6),
        "explorer_delib_stats": explorer_delib_stats,
        "key_norm_stats": key_norm_stats,
        "arms": {
            "arm2_naive_prefix_cache": arm2_agg,
            "arm3a_bf16_prerope_sweep": arm3a_agg,
            "arm3b_3bit_pure3b_lloyd_max": arm3b_agg,
            "arm3c_unlearned_perceiver_pooled": arm3c_agg,
        },
        "operating_point_a1_kv_ram_bytes": {
            "arm1_1k_bf16_ref_bytes": int(a1_arm1_1k_bf16_bytes),
            "arm2_raw_shards_bf16_bytes": int(a1_arm2_raw_bf16_bytes),
            "arm3a_bf16_deltas_bytes": int(a1_uncompacted_bf16_bytes),
            "arm3b_3bit_deltas_bytes": round(a1_3bit_bytes, 1),
            "arm3c_still_3bit_bytes": round(a1_still_3bit_bytes, 1),
            "arm3b_fraction_of_arm1_1k": round(
                a1_3bit_bytes / max(1.0, float(a1_arm1_1k_bf16_bytes)), 4
            ),
            "arm3c_fraction_of_arm1_1k": round(
                a1_still_3bit_bytes / max(1.0, float(a1_arm1_1k_bf16_bytes)), 4
            ),
        },
        "records": {
            "arm2": arm2_recs,
            "arm3a": arm3a_by_beta,
            "arm3b": arm3b_recs,
            "arm3c": arm3c_recs,
        },
    }


def _compute_gate_verdict(results_by_k: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Phase 0.5 Hard Gate (Spec Section 8):
    Uncompacted Pre-RoPE Arm 3a (K=4) must match or beat Arm 2 with zero
    Consumer perplexity spikes or attention-entropy collapse.
    """
    k4 = results_by_k.get("4") or next(iter(results_by_k.values()))
    arm2 = k4["arms"]["arm2_naive_prefix_cache"]
    opt_b = k4["optimal_beta_name"]
    arm3a_opt = k4["arms"]["arm3a_bf16_prerope_sweep"][opt_b]
    arm3a_b0 = k4["arms"]["arm3a_bf16_prerope_sweep"]["beta_0"]
    arm3a_bln = k4["arms"]["arm3a_bf16_prerope_sweep"]["beta_neg_lnK"]
    arm3b = k4["arms"]["arm3b_3bit_pure3b_lloyd_max"]
    arm3c = k4["arms"]["arm3c_unlearned_perceiver_pooled"]

    em_delta_pp = round((arm3a_opt["em"] - arm2["em"]) * 100.0, 2)
    ppl_ratio = arm3a_opt["answer_ppl_mean"] / max(1e-6, arm2["answer_ppl_mean"])
    no_ppl_spike = bool(
        math.isfinite(arm3a_opt["answer_ppl_mean"])
        and arm3a_opt["answer_ppl_mean"] <= max(arm2["answer_ppl_mean"] * 1.5, arm2["answer_ppl_mean"] + 1.0)
    )
    no_entropy_collapse = bool(
        math.isfinite(arm3a_opt["attn_entropy_nats"])
        and arm3a_opt["attn_entropy_nats"] >= 0.5
    )
    sink_mass_reduced = bool(arm3a_bln["delta_sink_mass"] < arm3a_b0["delta_sink_mass"])

    if arm3a_opt["em"] >= arm2["em"] and no_ppl_spike and no_entropy_collapse:
        status = "PASS"
    elif arm3a_opt["em"] >= arm2["em"] - 0.07 and no_entropy_collapse:
        status = "CONDITIONAL"
    else:
        status = "FAIL"

    return {
        "status": status,
        "k4_arm2_em": arm2["em"],
        "k4_arm3a_opt_em": arm3a_opt["em"],
        "k4_optimal_beta": opt_b,
        "k4_em_delta_pp": em_delta_pp,
        "k4_arm2_ppl": arm2["answer_ppl_mean"],
        "k4_arm3a_opt_ppl": arm3a_opt["answer_ppl_mean"],
        "k4_ppl_ratio_vs_arm2": round(ppl_ratio, 4),
        "k4_arm3a_opt_entropy_nats": arm3a_opt["attn_entropy_nats"],
        "k4_sink_mass_beta0": arm3a_b0["delta_sink_mass"],
        "k4_sink_mass_neg_lnK": arm3a_bln["delta_sink_mass"],
        "k4_sink_mass_reduced_by_neg_lnK": sink_mass_reduced,
        "k4_arm3b_3bit_em": arm3b["em"],
        "k4_arm3c_unlearned_pool_em": arm3c["em"],
        "k4_compaction_gap_pp": round((arm3a_opt["em"] - arm3c["em"]) * 100.0, 2),
        "no_ppl_spike": no_ppl_spike,
        "no_entropy_collapse": no_entropy_collapse,
    }


# ---------------------------------------------------------------------------
# Live GPU Evaluation Engine (Frozen `google/gemma-4-E2B-it` BF16)
# ---------------------------------------------------------------------------


def _run_live_gpu(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    t_wall0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required for live Phase 0.5 run"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats(device)
    print(f"[phase05] Loading {args.model} on {gpu_name} (BF16)...", flush=True)

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
        token=hf_token,
    )
    model.eval()

    # Locate text backbone cleanly
    tm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    if hasattr(tm, "model") and hasattr(tm.model, "layers"):
        tm = tm.model
    layers = list(tm.layers)
    tc = getattr(model.config, "text_config", model.config)

    adapter = Gemma4KVSharingSpliceAdapter.from_config(model.config)
    plan = adapter.plan
    sliding_window = int(getattr(tc, "sliding_window", 512))

    phys_full_layers = [
        li for li in plan.physical_layer_indices if plan.layer_types[li] == "full_attention"
    ]
    phys_sliding_layers = [
        li for li in plan.physical_layer_indices if plan.layer_types[li] == "sliding_attention"
    ]
    layer_shapes: dict[int, dict[str, Any]] = {}
    for li in plan.physical_layer_indices:
        attn = layers[li].self_attn
        hd = int(attn.head_dim)
        h_kv = int(attn.k_proj.out_features) // hd
        h_q = int(attn.q_proj.out_features) // hd
        layer_shapes[li] = {
            "layer_type": plan.layer_types[li],
            "h_kv": h_kv,
            "h_q": h_q,
            "head_dim": hd,
            "scaling": float(attn.scaling),
        }

    print(
        f"[phase05] Gemma-4 Geometry: {plan.num_hidden_layers} total layers "
        f"({len(plan.physical_layer_indices)} physical [0..{plan.first_kv_shared_layer_idx - 1}], "
        f"{plan.num_kv_shared_layers} shared [{plan.first_kv_shared_layer_idx}..{plan.num_hidden_layers - 1}]), "
        f"phys_full={phys_full_layers}, sliding_window={sliding_window}",
        flush=True,
    )

    # Probe exact DynamicSlidingWindowLayer max cache capacity on a 2-token dummy run
    eos_ids = {tokenizer.eos_token_id}
    if hasattr(model.config, "eos_token_id") and model.config.eos_token_id is not None:
        if isinstance(model.config.eos_token_id, (list, tuple)):
            eos_ids.update(int(x) for x in model.config.eos_token_id)
        else:
            eos_ids.add(int(model.config.eos_token_id))
    # Also stop on Gemma <turn|> if present
    turn_end_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_end_id, int) and turn_end_id >= 0:
        eos_ids.add(turn_end_id)

    # -----------------------------------------------------------------------
    # Torch 3-bit pure3b_lloyd_max & Unlearned Perceiver helpers
    # -----------------------------------------------------------------------
    c3_t = torch.tensor(_LLOYD_MAX_3BIT_CENTROIDS_NP, device=device, dtype=torch.float32)
    t3_t = torch.tensor(_LLOYD_MAX_3BIT_THRESHOLDS_NP, device=device, dtype=torch.float32)

    def _fwht_torch(x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        out = x
        h = 1
        while h < n:
            out = out.view(*out.shape[:-1], -1, 2, h)
            a, b = out[..., 0, :], out[..., 1, :]
            out = torch.stack([a + b, a - b], dim=-2).reshape(*x.shape)
            h *= 2
        return out / math.sqrt(float(n))

    def _quant_dequant_3bit_torch(x: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Quantize+dequantize (1, S, H_kv, D) or (1, H_kv, S, D) along last dim via pure3b_lloyd_max."""
        orig_dtype = x.dtype
        xf = x.float()
        # Center across sequence dim (dim=1 if 4D (1,S,H,D), handled via caller passing (1,S,H,D))
        if xf.shape[1] <= 1:
            return x.clone(), 1.0
        ch_mean = xf.mean(dim=1, keepdim=True)
        rot = _fwht_torch(xf - ch_mean)
        std = rot.std(dim=-1, keepdim=True).clamp_min(1e-6)
        idx = torch.bucketize(rot / std, t3_t)
        recon = _fwht_torch(c3_t[idx] * std) + ch_mean
        num = float((xf * recon).sum().item())
        den = float((xf.norm() * recon.norm()).item()) + 1e-12
        return recon.to(orig_dtype), num / den

    def _unlearned_perceiver_pool_torch(
        k_pre: torch.Tensor,  # (1, M, H_kv, D)
        v_raw: torch.Tensor,  # (1, H_kv, M, D)
        still_slots: int,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_len = int(k_pre.shape[1])
        target_m = min(int(still_slots), m_len)
        if target_m >= m_len:
            return k_pre.clone(), v_raw.clone()
        h_kv = int(k_pre.shape[2])
        d_h = int(k_pre.shape[3])
        g = torch.Generator(device="cpu").manual_seed(seed)
        q_raw = torch.randn((h_kv, target_m, d_h), generator=g, dtype=torch.float32).to(device)
        q_raw = q_raw / q_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        k_h = k_pre[0].transpose(0, 1).float()  # (H_kv, M, D)
        v_h = v_raw[0].float()                  # (H_kv, M, D)
        scores = torch.matmul(q_raw, k_h.transpose(-1, -2)) / math.sqrt(float(d_h))
        w = torch.softmax(scores, dim=-1)       # (H_kv, target_m, M)
        k_out = torch.matmul(w, k_h).transpose(0, 1).unsqueeze(0).to(k_pre.dtype)  # (1, target_m, H_kv, D)
        v_out = torch.matmul(w, v_h).unsqueeze(0).to(v_raw.dtype)                # (1, H_kv, target_m, D)
        return k_out, v_out

    # -----------------------------------------------------------------------
    # Pre-RoPE Capture Hooks (all physical layers' attn.k_norm)
    # -----------------------------------------------------------------------
    class PreRoPECapture:
        def __init__(self) -> None:
            self.captured: dict[int, torch.Tensor] = {}
            self._handles: list[Any] = []

        def clear(self) -> None:
            self.captured.clear()

        def attach(self) -> None:
            self.detach()
            for li in plan.physical_layer_indices:
                attn = layers[li].self_attn

                def _make_hook(layer_idx: int):
                    def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                        self.captured[layer_idx] = out.detach()  # (1, S, H_kv, D)
                    return _hook

                self._handles.append(attn.k_norm.register_forward_hook(_make_hook(li)))

        def detach(self) -> None:
            for h in self._handles:
                h.remove()
            self._handles.clear()

    # -----------------------------------------------------------------------
    # Sink-Bias Additive Mask Hook + Attention Entropy / Sink-Mass Probe
    # -----------------------------------------------------------------------
    class SinkBiasAndAttentionProbe:
        """Applies additive beta_sink bias on high-norm delta sink slots across ALL
        layers (physical + shared) and measures exact query-to-KV attention entropy
        and trunk/delta/sink mass fractions on full-attention layers during Q prefill.
        """

        def __init__(self) -> None:
            self.bias_by_phys: dict[int, torch.Tensor] = {}
            self.sink_mask_by_phys: dict[int, torch.Tensor] = {}
            self.l_trunk: int = 0
            self.o_q: int = 0
            self.delta_spans: list[tuple[int, int]] = []
            self.probe_active: bool = False
            self.probe_metrics: list[dict[str, float]] = []
            self._handles: list[Any] = []
            self._q_last_cache: dict[int, torch.Tensor] = {}

        def configure(
            self,
            *,
            bias_by_phys: dict[int, torch.Tensor],
            sink_mask_by_phys: dict[int, torch.Tensor],
            l_trunk: int,
            o_q: int,
            delta_spans: list[tuple[int, int]],
        ) -> None:
            self.bias_by_phys = bias_by_phys
            self.sink_mask_by_phys = sink_mask_by_phys
            self.l_trunk = int(l_trunk)
            self.o_q = int(o_q)
            self.delta_spans = list(delta_spans)
            self.probe_metrics.clear()
            self._q_last_cache.clear()

        def attach(self) -> None:
            self.detach()
            for li in range(plan.num_hidden_layers):
                attn = layers[li].self_attn
                parent_li = adapter.parent_layer_idx(li)
                ltype = plan.layer_types[li]
                is_probe_layer = li in phys_full_layers

                def _make_pre_hook(layer_idx: int, p_li: int, lt: str):
                    def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
                        bias_1d = self.bias_by_phys.get(p_li)
                        if bias_1d is None or not torch.any(bias_1d != 0):
                            return None
                        # Locate attention_mask in kwargs or args
                        am = kwargs.get("attention_mask", None)
                        if am is None or not isinstance(am, torch.Tensor) or am.ndim != 4:
                            return None
                        kv_len = int(am.shape[-1])
                        b_len = int(bias_1d.shape[0])
                        # Align bias_1d (length O_Q or sliding-sliced) to current kv_len
                        if lt == "sliding_attention" and kv_len < b_len:
                            # Sliding window keeps most recent tokens; compute tail overlap
                            # New query tokens appended after O_Q have 0 bias
                            extra_q = max(0, kv_len - b_len)
                            b_slice = bias_1d[-kv_len:]
                        elif kv_len >= b_len:
                            if kv_len == b_len:
                                b_slice = bias_1d
                            else:
                                pad = torch.zeros(
                                    (kv_len - b_len,), device=bias_1d.device, dtype=bias_1d.dtype
                                )
                                b_slice = torch.cat([bias_1d, pad], dim=0)
                        else:
                            b_slice = bias_1d[-kv_len:]
                        new_am = am + b_slice.view(1, 1, 1, kv_len).to(am.dtype)
                        new_kwargs = dict(kwargs)
                        new_kwargs["attention_mask"] = new_am
                        return args, new_kwargs
                    return _pre_hook

                self._handles.append(
                    attn.register_forward_pre_hook(
                        _make_pre_hook(li, parent_li, ltype), with_kwargs=True
                    )
                )

                if is_probe_layer:
                    def _make_qnorm_hook(layer_idx: int):
                        def _q_hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                            if self.probe_active:
                                self._q_last_cache[layer_idx] = out[:, -1:, :, :].detach()
                        return _q_hook

                    self._handles.append(
                        attn.q_norm.register_forward_hook(_make_qnorm_hook(li))
                    )

        def detach(self) -> None:
            for h in self._handles:
                h.remove()
            self._handles.clear()

        def compute_prefill_probe(
            self,
            past_kv: DynamicCache,
            q_last_pos: int,
            dummy_h: torch.Tensor,
        ) -> dict[str, float]:
            """Compute exact attention entropy & trunk/delta/sink mass on full layers."""
            ents, t_masses, d_masses, s_masses, bal_ents = [], [], [], [], []
            pos_t = torch.tensor([[q_last_pos]], device=device, dtype=torch.long)
            cos_f, sin_f = tm.rotary_emb(dummy_h[:, :1, :], pos_t, "full_attention")

            for li in phys_full_layers:
                q_pre = self._q_last_cache.get(li)
                if q_pre is None:
                    continue
                k_all = past_kv.layers[li].keys  # (1, H_kv, KV_len, D)
                q_rot = apply_rotary_pos_emb(q_pre, cos_f, sin_f, unsqueeze_dim=2).transpose(1, 2)
                # Expand GQA
                h_q = int(q_rot.shape[1])
                h_kv = int(k_all.shape[1])
                if h_q != h_kv:
                    k_exp = k_all.repeat_interleave(h_q // h_kv, dim=1)
                else:
                    k_exp = k_all
                scale = layer_shapes[li]["scaling"]
                logits = torch.matmul(q_rot.float(), k_exp.float().transpose(-1, -2)) * scale
                logits = logits[0, :, 0, :]  # (H_q, KV_len)

                kv_len = int(logits.shape[-1])
                bias_1d = self.bias_by_phys.get(li)
                if bias_1d is not None:
                    b_len = int(bias_1d.shape[0])
                    if kv_len >= b_len:
                        logits[:, :b_len] = logits[:, :b_len] + bias_1d.float().unsqueeze(0)
                    else:
                        logits = logits + bias_1d[-kv_len:].float().unsqueeze(0)

                probs = torch.softmax(logits, dim=-1)  # (H_q, KV_len)
                ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean().item())
                t_m = float(probs[:, : self.l_trunk].sum(dim=-1).mean().item())
                d_end = min(self.o_q, kv_len)
                d_m = float(probs[:, self.l_trunk : d_end].sum(dim=-1).mean().item())

                smask = self.sink_mask_by_phys.get(li)
                if smask is not None and d_end > self.l_trunk:
                    sm_len = min(int(smask.shape[0]), d_end - self.l_trunk)
                    s_m = float(
                        probs[:, self.l_trunk : self.l_trunk + sm_len][:, smask[:sm_len]]
                        .sum(dim=-1)
                        .mean()
                        .item()
                    )
                else:
                    s_m = 0.0

                # Sibling delta balance entropy
                if self.delta_spans:
                    span_masses = []
                    for st, en in self.delta_spans:
                        en_c = min(en, kv_len)
                        if en_c > st:
                            span_masses.append(float(probs[:, st:en_c].sum(dim=-1).mean().item()))
                    tot_sm = sum(span_masses)
                    if tot_sm > 1e-12:
                        p_s = [m / tot_sm for m in span_masses]
                        b_ent = -sum(p * math.log(max(p, 1e-12)) for p in p_s)
                        bal_ents.append(b_ent)

                ents.append(ent)
                t_masses.append(t_m)
                d_masses.append(d_m)
                s_masses.append(s_m)

            self._q_last_cache.clear()
            return {
                "attn_entropy_nats": _mean_safe(ents),
                "trunk_mass": _mean_safe(t_masses),
                "delta_mass": _mean_safe(d_masses),
                "delta_sink_mass": _mean_safe(s_masses),
                "delta_balance_entropy": _mean_safe(bal_ents) if bal_ents else 0.0,
            }

    capture = PreRoPECapture()
    probe = SinkBiasAndAttentionProbe()

    # -----------------------------------------------------------------------
    # Prompt Formatting (Gemma-4 Chat Template, thinking disabled)
    # -----------------------------------------------------------------------
    def _tok_ids(text: str, add_bos: bool = False) -> torch.Tensor:
        ids = tokenizer.encode(text, add_special_tokens=add_bos)
        return torch.tensor([ids], device=device, dtype=torch.long)

    trunk_text = (
        "<bos><|turn>user\n"
        "You are a KVHawk distributed state synthesis agent. "
        "Below are resolved 2-hop entity metric bindings from disjoint state shards. "
        "Each binding maps a root entity ENT_S* directly to its resolved integer metric_val.\n"
    )
    trunk_ids = _tok_ids(trunk_text, add_bos=False)
    l_trunk = int(trunk_ids.shape[1])

    @torch.inference_mode()
    def prefill_trunk() -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        cache = DynamicCache(config=model.config)
        pos_ids = torch.arange(0, l_trunk, device=device, dtype=torch.long).unsqueeze(0)
        cache_pos = torch.arange(0, l_trunk, device=device, dtype=torch.long)
        out = model(
            input_ids=trunk_ids,
            position_ids=pos_ids,
            cache_position=cache_pos,
            past_key_values=cache,
            use_cache=True,
        )
        trunk_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in plan.physical_layer_indices:
            trunk_kv[li] = (
                out.past_key_values.layers[li].keys.detach().clone(),
                out.past_key_values.layers[li].values.detach().clone(),
            )
        dummy_h = tm.embed_tokens(trunk_ids[:, :1]).detach()
        return trunk_kv, dummy_h

    @torch.inference_mode()
    def extract_raw_shard_prerope(
        trunk_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
        shard_text: str,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], int]:
        """Arm 2: Prefill Trunk + Raw Shard and extract Pre-RoPE K + V for the shard slice."""
        shard_ids = _tok_ids("\n" + shard_text.strip() + "\n", add_bos=False)
        s_len = int(shard_ids.shape[1])
        # Build fresh cache with trunk
        phys_copy = {li: (kv[0].clone(), kv[1].clone()) for li, kv in trunk_kv.items()}
        cache, _ = adapter.build_dynamic_cache(
            phys_copy, cache_cls=DynamicCache, config=model.config
        )
        pos_ids = torch.arange(l_trunk, l_trunk + s_len, device=device, dtype=torch.long).unsqueeze(0)
        cache_pos = torch.arange(l_trunk, l_trunk + s_len, device=device, dtype=torch.long)
        capture.clear()
        capture.attach()
        try:
            out = model(
                input_ids=shard_ids,
                position_ids=pos_ids,
                cache_position=cache_pos,
                past_key_values=cache,
                use_cache=True,
            )
        finally:
            capture.detach()
        k_pre: dict[int, torch.Tensor] = {}
        v_map: dict[int, torch.Tensor] = {}
        for li in plan.physical_layer_indices:
            k_pre[li] = capture.captured[li].clone()  # (1, s_len, H_kv, D)
            v_all = out.past_key_values.layers[li].values
            v_map[li] = v_all[:, :, -s_len:, :].detach().clone()
        return k_pre, v_map, s_len

    @torch.inference_mode()
    def run_explorer_deliberation(
        trunk_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
        shard_text: str,
        shard_id: int,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], str, int]:
        """Arm 3: Explorer views Trunk + Shard_i (NO Q!), deliberates to resolve all
        2-hop chains in its shard, and exports ONLY Pre-RoPE K + V for the deliberation delta.
        """
        prompt_text = (
            f"\n{shard_text.strip()}\n"
            f"Resolve EVERY 2-hop chain (src -> delegate => metric_val) in Shard {shard_id}. "
            f"Output ONLY one line per chain in exact format: src => metric_val\n"
            f"<turn|>\n<|turn>model\n"
        )
        p_ids = _tok_ids(prompt_text, add_bos=False)
        p_len = int(p_ids.shape[1])

        phys_copy = {li: (kv[0].clone(), kv[1].clone()) for li, kv in trunk_kv.items()}
        cache, _ = adapter.build_dynamic_cache(
            phys_copy, cache_cls=DynamicCache, config=model.config
        )
        pos_ids = torch.arange(l_trunk, l_trunk + p_len, device=device, dtype=torch.long).unsqueeze(0)
        cache_pos = torch.arange(l_trunk, l_trunk + p_len, device=device, dtype=torch.long)
        out = model(
            input_ids=p_ids,
            position_ids=pos_ids,
            cache_position=cache_pos,
            past_key_values=cache,
            use_cache=True,
        )
        past = out.past_key_values
        cur_pos = l_trunk + p_len
        next_tok = torch.argmax(out.logits[0, -1, :].float(), dim=-1).view(1, 1)

        gen_ids: list[int] = []
        k_steps: dict[int, list[torch.Tensor]] = {li: [] for li in plan.physical_layer_indices}
        v_steps: dict[int, list[torch.Tensor]] = {li: [] for li in plan.physical_layer_indices}

        capture.attach()
        try:
            for _ in range(int(args.max_delib_tokens)):
                tok_int = int(next_tok.item())
                if tok_int in eos_ids and len(gen_ids) > 0:
                    break
                gen_ids.append(tok_int)
                capture.clear()
                p_id = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
                c_pos = torch.tensor([cur_pos], device=device, dtype=torch.long)
                step_out = model(
                    input_ids=next_tok,
                    position_ids=p_id,
                    cache_position=c_pos,
                    past_key_values=past,
                    use_cache=True,
                )
                past = step_out.past_key_values
                for li in plan.physical_layer_indices:
                    k_steps[li].append(capture.captured[li].clone())  # (1, 1, H_kv, D)
                    v_steps[li].append(past.layers[li].values[:, :, -1:, :].detach().clone())
                next_tok = torch.argmax(step_out.logits[0, -1, :].float(), dim=-1).view(1, 1)
                cur_pos += 1
        finally:
            capture.detach()

        delib_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        k_pre_delta = {li: torch.cat(k_steps[li], dim=1) for li in plan.physical_layer_indices}
        v_delta = {li: torch.cat(v_steps[li], dim=2) for li in plan.physical_layer_indices}
        return k_pre_delta, v_delta, delib_text, len(gen_ids)

    @torch.inference_mode()
    def mount_and_eval_consumer(
        *,
        trunk_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
        dummy_h: torch.Tensor,
        sibling_k_pre: list[dict[int, torch.Tensor]],
        sibling_v: list[dict[int, torch.Tensor]],
        task: SuiteATask,
        beta_sink: float,
        apply_sink_detection: bool = True,
    ) -> dict[str, Any]:
        """Mount Trunk + K re-rotated sibling Pre-RoPE deltas at monotonic offsets O_i,
        apply beta_sink on high-norm delta sink slots, decode Consumer answer, and
        measure exact teacher-forced answer NLL/PPL + attention entropy & sink mass.
        """
        torch.cuda.synchronize()
        t_mount0 = time.perf_counter()

        k_count = len(sibling_k_pre)
        m_lens = [int(sibling_k_pre[i][plan.physical_layer_indices[0]].shape[1]) for i in range(k_count)]
        offsets: list[int] = []
        delta_spans: list[tuple[int, int]] = []
        cur = l_trunk
        for m_i in m_lens:
            offsets.append(cur)
            delta_spans.append((cur, cur + m_i))
            cur += m_i
        o_q = cur

        # Precompute (cos, sin) per (layer_type, sibling)
        rot_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        unique_ltypes = set(plan.layer_types[: plan.first_kv_shared_layer_idx])
        for lt in unique_ltypes:
            for s_i in range(k_count):
                pos_i = torch.arange(
                    offsets[s_i], offsets[s_i] + m_lens[s_i], device=device, dtype=torch.long
                ).unsqueeze(0)
                rot_cache[(lt, s_i)] = tm.rotary_emb(dummy_h, pos_i, lt)

        physical_views: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        bias_by_phys: dict[int, torch.Tensor] = {}
        sink_mask_by_phys: dict[int, torch.Tensor] = {}
        sink_fracs: list[float] = []
        tau_sinks: list[float] = []

        for li in plan.physical_layer_indices:
            lt = plan.layer_types[li]
            k_parts = [trunk_kv[li][0]]
            v_parts = [trunk_kv[li][1]]
            raw_delta_k_list = []

            for s_i in range(k_count):
                kp = sibling_k_pre[s_i][li]  # (1, M_i, H_kv, D)
                raw_delta_k_list.append(kp)
                cos, sin = rot_cache[(lt, s_i)]
                k_rot = apply_rotary_pos_emb(kp, cos, sin, unsqueeze_dim=2).transpose(1, 2)
                k_parts.append(k_rot)
                v_parts.append(sibling_v[s_i][li])

            k_cat = torch.cat(k_parts, dim=2)  # (1, H_kv, O_Q, D)
            v_cat = torch.cat(v_parts, dim=2)

            # High-norm delta sink detection on Pre-RoPE delta keys
            all_dk = torch.cat(raw_delta_k_list, dim=1)  # (1, M_total, H_kv, D)
            norms = all_dk[0].float().norm(dim=-1).mean(dim=-1)  # (M_total,)
            if apply_sink_detection and norms.numel() > 1:
                tau = float(norms.mean().item() + float(args.sink_norm_sigma) * norms.std().item())
                smask = norms > tau
                # Guarantee at least the leading boundary slot if std==0
                if not bool(smask.any().item()):
                    smask = torch.zeros_like(norms, dtype=torch.bool)
                    for st, _ in delta_spans:
                        smask[st - l_trunk] = True
                sink_mask_by_phys[li] = smask
                if li in phys_full_layers:
                    sink_fracs.append(float(smask.float().mean().item()))
                    tau_sinks.append(tau)
                bias_1d = torch.zeros((o_q,), device=device, dtype=torch.float32)
                if beta_sink != 0.0:
                    bias_1d[l_trunk:][smask] = float(beta_sink)
                bias_by_phys[li] = bias_1d
            else:
                bias_by_phys[li] = torch.zeros((o_q,), device=device, dtype=torch.float32)
                sink_mask_by_phys[li] = torch.zeros((o_q - l_trunk,), device=device, dtype=torch.bool)

            # For sliding layers, respect sliding_window cap cleanly
            if lt == "sliding_attention" and k_cat.shape[2] > sliding_window - 1:
                keep = sliding_window - 1
                k_cat = k_cat[:, :, -keep:, :].contiguous()
                v_cat = v_cat[:, :, -keep:, :].contiguous()
                bias_by_phys[li] = bias_by_phys[li][-keep:].contiguous()

            physical_views[li] = (k_cat, v_cat)

        cache, _ = adapter.build_dynamic_cache(
            physical_views, cache_cls=DynamicCache, config=model.config
        )
        torch.cuda.synchronize()
        mount_ms = (time.perf_counter() - t_mount0) * 1000.0

        # Build Consumer blind query prompt (identical across all arms)
        q_text = (
            f"\n{task.blind_query}\n"
            f"Write strictly 3 lines:\n"
            f"val_a = <int>\n"
            f"val_b = <int>\n"
            f"FINAL: <answer>\n"
            f"<turn|>\n<|turn>model\n"
        )
        q_ids = _tok_ids(q_text, add_bos=False)
        q_len = int(q_ids.shape[1])

        # Configure sink-bias hook & attention probe
        probe.configure(
            bias_by_phys=bias_by_phys,
            sink_mask_by_phys=sink_mask_by_phys,
            l_trunk=l_trunk,
            o_q=o_q,
            delta_spans=delta_spans,
        )
        probe.attach()
        try:
            # 1) Query prefill + exact attention entropy / sink-mass probe
            probe.probe_active = True
            q_pos = torch.arange(o_q, o_q + q_len, device=device, dtype=torch.long).unsqueeze(0)
            q_cpos = torch.arange(o_q, o_q + q_len, device=device, dtype=torch.long)
            out = model(
                input_ids=q_ids,
                position_ids=q_pos,
                cache_position=q_cpos,
                past_key_values=cache,
                use_cache=True,
            )
            probe.probe_active = False
            attn_diag = probe.compute_prefill_probe(
                out.past_key_values, q_last_pos=o_q + q_len - 1, dummy_h=dummy_h
            )

            # 2) Greedy decode Consumer answer
            past = out.past_key_values
            cur_pos = o_q + q_len
            next_tok = torch.argmax(out.logits[0, -1, :].float(), dim=-1).view(1, 1)
            gen_ids: list[int] = [int(next_tok.item())]
            for _ in range(int(args.max_answer_tokens) - 1):
                if gen_ids[-1] in eos_ids:
                    break
                p_id = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
                c_pos = torch.tensor([cur_pos], device=device, dtype=torch.long)
                step_out = model(
                    input_ids=next_tok,
                    position_ids=p_id,
                    cache_position=c_pos,
                    past_key_values=past,
                    use_cache=True,
                )
                past = step_out.past_key_values
                next_tok = torch.argmax(step_out.logits[0, -1, :].float(), dim=-1).view(1, 1)
                gen_ids.append(int(next_tok.item()))
                cur_pos += 1

            pred_raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            pred_cand = extract_answer_candidate(pred_raw, task.join_predicate)
            strict_em = 1.0 if task.verify(pred_raw) else 0.0
            em = 1.0 if task.verify(pred_cand) else 0.0
            # Diagnostic: did Consumer retrieve both hop-2 values from the active shards?
            sa_idx, sb_idx = task.active_shard_pair
            va_gt = str(task.shards[sa_idx].hop2_value)
            vb_gt = str(task.shards[sb_idx].hop2_value)
            both_vals_retrieved = 1.0 if (va_gt in pred_raw and vb_gt in pred_raw) else 0.0

            # 3) Exact teacher-forced Consumer answer-token NLL / Perplexity on fresh cache view
            ans_prefix_ids = _tok_ids("FINAL: ", add_bos=False)
            ans_ids = _tok_ids(task.expected_answer, add_bos=False)
            a_pre_len = int(ans_prefix_ids.shape[1])
            a_len = int(ans_ids.shape[1])
            qa_ids = torch.cat([q_ids, ans_prefix_ids, ans_ids], dim=1)
            qa_len = int(qa_ids.shape[1])
            phys_clone = {li: (kv[0].clone(), kv[1].clone()) for li, kv in physical_views.items()}
            cache_nll, _ = adapter.build_dynamic_cache(
                phys_clone, cache_cls=DynamicCache, config=model.config
            )
            qa_pos = torch.arange(o_q, o_q + qa_len, device=device, dtype=torch.long).unsqueeze(0)
            qa_cpos = torch.arange(o_q, o_q + qa_len, device=device, dtype=torch.long)
            out_nll = model(
                input_ids=qa_ids,
                position_ids=qa_pos,
                cache_position=qa_cpos,
                past_key_values=cache_nll,
                use_cache=False,
            )
            # Logits at positions [q_len + a_pre_len - 1 .. qa_len - 2] predict ans_ids[0 .. a_len - 1]
            start_l = q_len + a_pre_len - 1
            ans_logits = out_nll.logits[0, start_l : start_l + a_len, :].float()
            nll = float(
                torch.nn.functional.cross_entropy(ans_logits, ans_ids[0], reduction="mean").item()
            )
            ppl = float(math.exp(min(20.0, nll)))
        finally:
            probe.detach()

        return {
            "task_id": task.task_id,
            "predicate": task.join_predicate,
            "expected": task.expected_answer,
            "predicted_raw": pred_raw[:120],
            "predicted_cand": pred_cand,
            "em": em,
            "strict_em": strict_em,
            "both_vals_retrieved": both_vals_retrieved,
            "answer_nll": round(nll, 5),
            "answer_ppl": round(ppl, 5),
            "attn_entropy_nats": round(attn_diag["attn_entropy_nats"], 5),
            "trunk_mass": round(attn_diag["trunk_mass"], 5),
            "delta_mass": round(attn_diag["delta_mass"], 5),
            "delta_sink_mass": round(attn_diag["delta_sink_mass"], 5),
            "delta_balance_entropy": round(attn_diag["delta_balance_entropy"], 5),
            "sink_slot_frac": round(_mean_safe(sink_fracs), 5) if sink_fracs else 0.0,
            "tau_sink_mean": round(_mean_safe(tau_sinks), 4) if tau_sinks else 0.0,
            "mount_ms": round(mount_ms, 3),
            "mounted_tokens": int(o_q),
        }

    # -----------------------------------------------------------------------
    # Main Evaluation Loop across K in {2, 4} and N = 30 Suite A tasks
    # -----------------------------------------------------------------------
    trunk_kv, dummy_h = prefill_trunk()
    k_values = [int(x) for x in args.k_values.split(",") if x.strip()]
    results_by_k: dict[str, Any] = {}

    for k_sib in k_values:
        print(f"\n[phase05] === Starting K={k_sib} (N={args.num_tasks} Suite A tasks) ===", flush=True)
        gen = SuiteABlindQueryGenerator(
            num_shards=k_sib,
            distractors_per_shard=args.distractors_per_shard,
            record_padding_fields=args.record_padding_fields,
        )
        beta_grid = _sink_bias_grid(k_sib)
        arm2_recs: list[dict[str, Any]] = []
        arm3a_by_beta: dict[str, list[dict[str, Any]]] = {bn: [] for bn, _ in beta_grid}
        arm3b_recs: list[dict[str, Any]] = []
        arm3c_recs: list[dict[str, Any]] = []
        delib_lens: list[int] = []
        target_chain_hits: list[float] = []
        norm_samples_full: list[float] = []
        norm_samples_slide: list[float] = []

        # Store cached deltas for Arm 3b/3c? Better: pick beta dynamically OR run 3b/3c with -ln K
        # (and we'll also check if optimal beta differs; to avoid storing 30 tasks' KV in VRAM,
        # we run 3b/3c per-task using the current task's best or -ln K, wait: let's track running
        # best beta or evaluate 3b/3c at -ln(K) and also log if beta_0 beats it!)
        # Actually, we can evaluate 3b/3c at -ln(K) (theoretical optimum) AND if we want exact
        # optimal beta from 3a, we can run a quick 2-pass or pick the best beta per-K after first 5
        # tasks — even simpler: running 1 extra Consumer forward pass takes ~80ms, so we can just
        # evaluate 3b at beta_opt_running (initialized to -ln(K) and locked after task 0? No,
        # let's evaluate 3b at -ln(K) AND beta_0? Wait: 30 tasks * 80ms = 2.4s! Practically free!).
        # Let's evaluate 3b and 3c at beta_neg_lnK (and if optimal 3a beta != beta_neg_lnK, we
        # also evaluate 3b at beta_0 so we have the exact optimal beta match!).
        arm3b_by_beta: dict[str, list[dict[str, Any]]] = {"beta_0": [], "beta_neg_lnK": []}
        arm3c_by_beta: dict[str, list[dict[str, Any]]] = {"beta_0": [], "beta_neg_lnK": []}

        for t_idx in range(int(args.num_tasks)):
            t0_task = time.perf_counter()
            seed = int(args.seed_base) + (1000 if k_sib == 4 else 0) + t_idx
            task = gen.generate(seed=seed)

            # --- Arm 2: Naive Prefix-Cache Control (raw shards, zero deliberation) ---
            raw_k_list, raw_v_list = [], []
            for sh in task.shards:
                rk, rv, _ = extract_raw_shard_prerope(trunk_kv, sh.text)
                raw_k_list.append(rk)
                raw_v_list.append(rv)
            r_arm2 = mount_and_eval_consumer(
                trunk_kv=trunk_kv,
                dummy_h=dummy_h,
                sibling_k_pre=raw_k_list,
                sibling_v=raw_v_list,
                task=task,
                beta_sink=0.0,
                apply_sink_detection=False,
            )
            arm2_recs.append(r_arm2)
            del raw_k_list, raw_v_list

            # --- Explorer Deliberation (blind to Q!) ---
            delib_k_list, delib_v_list = [], []
            for sh in task.shards:
                dk, dv, d_txt, d_len = run_explorer_deliberation(trunk_kv, sh.text, sh.shard_id)
                delib_k_list.append(dk)
                delib_v_list.append(dv)
                delib_lens.append(d_len)
                if t_idx == 0 and sh.shard_id == 0:
                    print(
                        f"[phase05] Sample K={k_sib} Explorer-0 delib ({d_len} tok): "
                        f"{d_txt[:200]!r}",
                        flush=True,
                    )
                # Track whether blind Explorer surfaced the target chain's root + value
                if sh.shard_id in task.active_shard_pair:
                    hit = 1.0 if (sh.root_entity in d_txt and str(sh.hop2_value) in d_txt) else 0.0
                    target_chain_hits.append(hit)
                # Sample key norm distribution on first 3 tasks
                if t_idx < 3:
                    for li in phys_full_layers[:2]:
                        nvals = dk[li][0].float().norm(dim=-1).mean(dim=-1).cpu().tolist()
                        norm_samples_full.extend(nvals)
                    for li in phys_sliding_layers[:2]:
                        nvals = dk[li][0].float().norm(dim=-1).mean(dim=-1).cpu().tolist()
                        norm_samples_slide.extend(nvals)

            # --- Arm 3a: Uncompacted BF16 Pre-RoPE Deltas (sink bias sweep) ---
            for b_name, b_val in beta_grid:
                r_3a = mount_and_eval_consumer(
                    trunk_kv=trunk_kv,
                    dummy_h=dummy_h,
                    sibling_k_pre=delib_k_list,
                    sibling_v=delib_v_list,
                    task=task,
                    beta_sink=b_val,
                    apply_sink_detection=True,
                )
                arm3a_by_beta[b_name].append(r_3a)

            # --- Arm 3b: 3-Bit `pure3b_lloyd_max` Pre-RoPE Deltas ---
            q3_k_list, q3_v_list = [], []
            k_cos_vals, v_cos_vals = [], []
            for s_i in range(k_sib):
                qk_map, qv_map = {}, {}
                for li in plan.physical_layer_indices:
                    qk, kc = _quant_dequant_3bit_torch(delib_k_list[s_i][li])
                    # v is (1, H_kv, S, D) -> transpose to (1, S, H_kv, D) for quant then back
                    v_t = delib_v_list[s_i][li].transpose(1, 2).contiguous()
                    qv_t, vc = _quant_dequant_3bit_torch(v_t)
                    qk_map[li] = qk
                    qv_map[li] = qv_t.transpose(1, 2).contiguous()
                    if li in phys_full_layers:
                        k_cos_vals.append(kc)
                        v_cos_vals.append(vc)
                q3_k_list.append(qk_map)
                q3_v_list.append(qv_map)

            for bn_key, bv_val in (("beta_0", 0.0), ("beta_neg_lnK", -math.log(float(k_sib)))):
                r_3b = mount_and_eval_consumer(
                    trunk_kv=trunk_kv,
                    dummy_h=dummy_h,
                    sibling_k_pre=q3_k_list,
                    sibling_v=q3_v_list,
                    task=task,
                    beta_sink=bv_val,
                    apply_sink_detection=True,
                )
                r_3b["quant_k_cos"] = round(_mean_safe(k_cos_vals), 5)
                r_3b["quant_v_cos"] = round(_mean_safe(v_cos_vals), 5)
                arm3b_by_beta[bn_key].append(r_3b)
            del q3_k_list, q3_v_list

            # --- Arm 3c: Zero-Shot Unlearned Perceiver / Pooled Delta Control ---
            p_k_list, p_v_list = [], []
            for s_i in range(k_sib):
                pk_map, pv_map = {}, {}
                for li in plan.physical_layer_indices:
                    pk, pv = _unlearned_perceiver_pool_torch(
                        delib_k_list[s_i][li],
                        delib_v_list[s_i][li],
                        still_slots=int(args.still_slots),
                        seed=seed * 31 + s_i * 7 + li,
                    )
                    # Apply 3-bit pure3b_lloyd_max on pooled slots too
                    pk_q, _ = _quant_dequant_3bit_torch(pk)
                    pv_q, _ = _quant_dequant_3bit_torch(pv.transpose(1, 2).contiguous())
                    pk_map[li] = pk_q
                    pv_map[li] = pv_q.transpose(1, 2).contiguous()
                p_k_list.append(pk_map)
                p_v_list.append(pv_map)

            r_3c = mount_and_eval_consumer(
                trunk_kv=trunk_kv,
                dummy_h=dummy_h,
                sibling_k_pre=p_k_list,
                sibling_v=p_v_list,
                task=task,
                beta_sink=-math.log(float(k_sib)),
                apply_sink_detection=True,
            )
            arm3c_by_beta["beta_neg_lnK"].append(r_3c)
            arm3c_by_beta["beta_0"].append(r_3c)
            del p_k_list, p_v_list, delib_k_list, delib_v_list

            if (t_idx + 1) % 5 == 0 or t_idx == 0 or (t_idx + 1) == int(args.num_tasks):
                dt = time.perf_counter() - t0_task
                em2 = _mean_safe([r["em"] for r in arm2_recs])
                em3a_0 = _mean_safe([r["em"] for r in arm3a_by_beta["beta_0"]])
                em3a_ln = _mean_safe([r["em"] for r in arm3a_by_beta["beta_neg_lnK"]])
                em3b = _mean_safe([r["em"] for r in arm3b_by_beta["beta_neg_lnK"]])
                em3c = _mean_safe([r["em"] for r in arm3c_by_beta["beta_neg_lnK"]])
                print(
                    f"[phase05] K={k_sib} task {t_idx + 1}/{args.num_tasks} ({dt:.1f}s) | "
                    f"EM: Arm2={em2:.3f}, 3a(0)={em3a_0:.3f}, 3a(-lnK)={em3a_ln:.3f}, "
                    f"3b={em3b:.3f}, 3c={em3c:.3f} | chain_recall={_mean_safe(target_chain_hits):.3f}",
                    flush=True,
                )
            gc.collect()
            torch.cuda.empty_cache()

        # Choose optimal beta from Arm 3a sweep
        arm3a_agg_tmp = {bn: _agg_arm(recs) for bn, recs in arm3a_by_beta.items()}
        opt_b_name = max(
            arm3a_agg_tmp.keys(),
            key=lambda bn: (arm3a_agg_tmp[bn]["em"], -arm3a_agg_tmp[bn]["answer_nll_mean"]),
        )
        opt_b_val = dict(beta_grid)[opt_b_name]
        # Match Arm 3b/3c to beta_0 if beta_0 won, else beta_neg_lnK
        b_match = "beta_0" if opt_b_name == "beta_0" else "beta_neg_lnK"
        arm3b_recs = arm3b_by_beta[b_match]
        arm3c_recs = arm3c_by_beta[b_match]

        # Representative KV dims from first full-attention physical layer
        rep_li = phys_full_layers[0] if phys_full_layers else 0
        key_norm_stats = {
            "full_attention": {
                "p50": round(_median_safe(norm_samples_full), 4),
                "p95": round(_p95_safe(norm_samples_full), 4),
                "max": round(max(norm_samples_full, default=0.0), 4),
            },
            "sliding_attention": {
                "p50": round(_median_safe(norm_samples_slide), 4),
                "p95": round(_p95_safe(norm_samples_slide), 4),
                "max": round(max(norm_samples_slide, default=0.0), 4),
            },
        }
        delib_stats = {
            "mean_tokens": round(_mean_safe(delib_lens), 1),
            "p50_tokens": round(_median_safe(delib_lens), 1),
            "target_chain_recall": round(_mean_safe(target_chain_hits), 4),
        }

        results_by_k[str(k_sib)] = _summarize_k_block(
            k_sib=k_sib,
            arm2_recs=arm2_recs,
            arm3a_by_beta=arm3a_by_beta,
            arm3b_recs=arm3b_recs,
            arm3c_recs=arm3c_recs,
            num_physical_layers=len(plan.physical_layer_indices),
            num_kv_heads=layer_shapes[rep_li]["h_kv"],
            head_dim=layer_shapes[rep_li]["head_dim"],
            still_slots=int(args.still_slots),
            explorer_delib_stats=delib_stats,
            key_norm_stats=key_norm_stats,
            optimal_beta_name=opt_b_name,
            optimal_beta_val=opt_b_val,
        )
        results_by_k[str(k_sib)]["arm3b_beta_ablation"] = {
            bn: _agg_arm(recs) for bn, recs in arm3b_by_beta.items()
        }

    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
    verdict = _compute_gate_verdict(results_by_k)
    return {
        "schema_version": "kvhawk.v211.phase05.splice_physics.v1",
        "mode": "live_gpu",
        "model_id": args.model,
        "elapsed_sec": round(time.perf_counter() - t_wall0, 2),
        "device": gpu_name,
        "peak_vram_gib": peak_vram_gib,
        "layer_geometry": {
            "num_hidden_layers": plan.num_hidden_layers,
            "num_physical_layers": len(plan.physical_layer_indices),
            "num_kv_shared_layers": plan.num_kv_shared_layers,
            "first_kv_shared_layer_idx": plan.first_kv_shared_layer_idx,
            "sliding_window": sliding_window,
            "physical_full_layers": phys_full_layers,
            "physical_sliding_layers": phys_sliding_layers,
            "parent_by_layer_type": plan.parent_by_layer_type,
            "physical_layer_shapes": {str(k): v for k, v in layer_shapes.items()},
        },
        "config": vars(args),
        "results_by_k": results_by_k,
        "gate_verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Markdown Report Builder
# ---------------------------------------------------------------------------


def render_markdown_report(report: dict[str, Any]) -> str:
    gv = report["gate_verdict"]
    geom = report["layer_geometry"]
    lines = [
        "# KVHawk v2.1.1 Phase 0.5 — Splice Physics & Sink Calibration Gate Report",
        "",
        f"- **Model:** `{report['model_id']}` (frozen BF16)",
        f"- **Mode / Hardware:** `{report['mode']}` on `{report['device']}`",
        f"- **Peak VRAM:** `{report['peak_vram_gib']:.3f} GiB` | **Elapsed:** `{report['elapsed_sec']:.1f} s`",
        f"- **Gemma-4 Layer Geometry:** `{geom['num_hidden_layers']}` total layers = "
        f"`{geom['num_physical_layers']}` physical (`0..{geom['first_kv_shared_layer_idx'] - 1}`) + "
        f"`{geom['num_kv_shared_layers']}` KV-shared (`{geom['first_kv_shared_layer_idx']}..{geom['num_hidden_layers'] - 1}`), "
        f"physical full layers `{geom['physical_full_layers']}`, parent map `{geom['parent_by_layer_type']}`",
        f"- **Hard Gate Verdict (K=4 Arm 3a vs Arm 2):** **`{gv['status']}`** "
        f"(Arm 3a `{gv['k4_arm3a_opt_em'] * 100:.1f}%` vs Arm 2 `{gv['k4_arm2_em'] * 100:.1f}%`, "
        f"delta `{gv['k4_em_delta_pp']:+.2f} pp`, PPL `{gv['k4_arm3a_opt_ppl']:.3f}` vs `{gv['k4_arm2_ppl']:.3f}`, "
        f"entropy `{gv['k4_arm3a_opt_entropy_nats']:.3f}` nats)",
        "",
    ]

    for k_str, kblk in report["results_by_k"].items():
        arms = kblk["arms"]
        a1 = kblk["operating_point_a1_kv_ram_bytes"]
        delib = kblk["explorer_delib_stats"]
        lines.extend(
            [
                f"## K = {k_str} Sibling Explorers (N = {arms['arm2_naive_prefix_cache']['n']} Suite A Tasks)",
                "",
                f"- **Optimal $\\beta_{{\\text{{sink}}}}$:** `{kblk['optimal_beta_name']}` (`{kblk['optimal_beta_value']:.4f}`)",
                f"- **Explorer Deliberation:** mean `{delib['mean_tokens']}` tokens/shard | "
                f"target chain recall `{delib.get('target_chain_recall', delib.get('chain_recall', 0.0)) * 100:.1f}%`",
                "",
                "| Arm | EM (%) | Answer NLL | Answer PPL | Attn Entropy (nats) | Trunk Mass | Delta Mass | Delta Sink Mass | Mount p50 (ms) | Mounted Tokens |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )

        def _row(label: str, d: dict[str, Any]) -> str:
            return (
                f"| {label} | {d['em'] * 100:.1f}% ({d['em_count']}/{d['n']}) | "
                f"{d['answer_nll_mean']:.4f} | {d['answer_ppl_mean']:.3f} | "
                f"{d['attn_entropy_nats']:.3f} | {d['trunk_mass']:.3f} | "
                f"{d['delta_mass']:.3f} | {d['delta_sink_mass']:.4f} | "
                f"{d['mount_ms_p50']:.2f} | {d['mounted_tokens_mean']:.0f} |"
            )

        lines.append(_row("**Arm 2** (Naive Prefix-Cache Raw Shards)", arms["arm2_naive_prefix_cache"]))
        for bn, bd in arms["arm3a_bf16_prerope_sweep"].items():
            lines.append(_row(f"**Arm 3a** BF16 Pre-RoPE (`{bn}`)", bd))
        b3 = arms["arm3b_3bit_pure3b_lloyd_max"]
        lines.append(
            _row(
                f"**Arm 3b** 3-Bit `pure3b_lloyd_max` (K cos `{b3.get('quant_k_cos', 0.0):.4f}`)",
                b3,
            )
        )
        lines.append(
            _row(
                f"**Arm 3c** Unlearned Perceiver (`M={report['config']['still_slots']}` + 3b)",
                arms["arm3c_unlearned_perceiver_pooled"],
            )
        )
        lines.extend(
            [
                "",
                f"- **Operating Point A1 Consumer KV-RAM:** Arm 1 (1K BF16 ref) = `{a1['arm1_1k_bf16_ref_bytes']:,} B` | "
                f"Arm 2 Raw BF16 = `{a1['arm2_raw_shards_bf16_bytes']:,} B` | "
                f"Arm 3a BF16 Deltas = `{a1['arm3a_bf16_deltas_bytes']:,} B` | "
                f"Arm 3b 3-bit Deltas = `{a1['arm3b_3bit_deltas_bytes']:,.0f} B` (`{a1['arm3b_fraction_of_arm1_1k'] * 100:.1f}%` of Arm 1 1K) | "
                f"Arm 3c Still 3-bit = `{a1['arm3c_still_3bit_bytes']:,.0f} B` (`{a1['arm3c_fraction_of_arm1_1k'] * 100:.1f}%` of Arm 1 1K)",
                "",
            ]
        )

    lines.extend(
        [
            "## Phase 1 STE Warmup + `COMA-GRPO` Tuning Recommendations",
            "",
            f"- **Sink Bias Calibration:** On `K=4`, `-ln(K)` reduced delta sink mass from "
            f"`{gv['k4_sink_mass_beta0']:.4f}` to `{gv['k4_sink_mass_neg_lnK']:.4f}` "
            f"(`reduced={gv['k4_sink_mass_reduced_by_neg_lnK']}`). Optimal $\\beta_{{\\text{{sink}}}}$ "
            f"for frozen Phase 0.5 was `{gv['k4_optimal_beta']}`.",
            f"- **Compaction Baseline Gap (Arm 3a -> Arm 3c):** `{gv['k4_compaction_gap_pp']:+.2f} pp` "
            f"on `K=4` (`{gv['k4_arm3a_opt_em'] * 100:.1f}%` -> `{gv['k4_arm3c_unlearned_pool_em'] * 100:.1f}%`). "
            "This quantifies the exact target recovery window for Phase 1a straight-through 3-bit STE "
            "supervised warmup on `Still` (`KVH-409`) + Rank-8 Masked Delta-Only K/V LoRA before Phase 1b `COMA-GRPO`.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KVHawk v2.1.1 Phase 0.5 Splice Physics & Sink Calibration Gate")
    p.add_argument("--model", default="google/gemma-4-E2B-it")
    p.add_argument("--num-tasks", type=int, default=30)
    p.add_argument("--k-values", default="2,4")
    p.add_argument("--distractors-per-shard", type=int, default=3)
    p.add_argument("--record-padding-fields", type=int, default=2)
    p.add_argument("--max-delib-tokens", type=int, default=224)
    p.add_argument("--max-answer-tokens", type=int, default=64)
    p.add_argument("--still-slots", type=int, default=64)
    p.add_argument("--sink-norm-sigma", type=float, default=1.5)
    p.add_argument("--seed-base", type=int, default=21105)
    p.add_argument("--output", default="results/v211_phase05_splice_physics_report.json")
    p.add_argument("--report-md", default="results/V211_PHASE05_SPLICE_PHYSICS_REPORT.md")
    p.add_argument("--synthetic-dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_synthetic_dry_run(args) if args.synthetic_dry_run else _run_live_gpu(args)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_text = render_markdown_report(report)
    md_path = Path(args.report_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")

    gv = report["gate_verdict"]
    print(
        f"\n[phase05] DONE ({report['mode']}) | Verdict={gv['status']} | "
        f"K=4 Arm2={gv['k4_arm2_em']*100:.1f}% vs Arm3a({gv['k4_optimal_beta']})={gv['k4_arm3a_opt_em']*100:.1f}% "
        f"({gv['k4_em_delta_pp']:+.2f} pp) | PPL={gv['k4_arm3a_opt_ppl']:.3f} | "
        f"Saved: {out_path} & {md_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
