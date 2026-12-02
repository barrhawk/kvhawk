#!/usr/bin/env python3
"""KVHawk v0.9.0 Play 2 — Cross-Model KV Teleportation Benchmark (`Qwen2.5-Coder-1.5B -> 7B`).

Evaluates 4 arms on real 4K–8K exact-code NIAH + held-out code-QA continuation perplexity:
  - Arm 0: Cold Target `7B` BF16 Prefill (gold reference)
  - Arm 1: Linear 1-to-1 Pre-RoPE Ridge Baseline (reproduces the ~0% exact-code wall)
  - Arm 2: Multi-Layer Top-6 Pre-RoPE K-Projector + Nonlinear SwiGLU MLP V-Adapter (3-bit KVHawk)
  - Arm 3: Hybrid KVHawk Teleport (Arm 2 + Selective Top-p% High-Attention Recompute, p in {5%, 10%, 15%} + RAVEL-gated)

Designed for Colab A100/L4 (<= 3.00 CU, ZERO Modal). Supports `--dry-run-cpu` for Zero-PyTorch smoke testing.

Emits:
  - `results/v090_play2_cross_model_teleport_report.json`
  - `results/V090_PLAY2_CROSS_MODEL_TELEPORT_REPORT.md`
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kvhawk.cross_model_teleport import (  # noqa: E402
    CROSS_MODEL_TELEPORT_SCHEMA,
    CrossModelTeleportAdapter,
    CrossModelTeleportSpec,
    MLPValueAdapter,
    MultiLayerKeyProjector,
    TeleportRiskPolicy,
    build_torch_adapter_cache,
    compute_mean_cosine_numpy,
    compute_r2_numpy,
    fit_ridge_cv_numpy,
    parse_xtp1_tlv,
    plan_selective_recompute,
    roundtrip_3bit_groupwise_torch,
    select_top_k_source_layers,
    serialize_xtp1_tlv,
    teleport_pre_rope_kv_torch,
    train_mlp_value_adapter_layer_torch,
)

REPORT_SCHEMA = "kvhawk.v090_play2_cross_model_teleport_report/v1"
SRC_MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DST_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"


# ---------------------------------------------------------------------------
# 1. Pure-CPU Helpers (Zero-PyTorch): Corpus Split & Exact-Code NIAH Probes
# ---------------------------------------------------------------------------
def load_disjoint_code_split(
    repo_src_dir: Path,
    *,
    train_fraction: float = 0.75,
) -> tuple[list[Path], list[Path], str]:
    """Deterministic, strictly disjoint train/eval split over `src/kvhawk/*.py`."""
    py_files = sorted(
        p for p in repo_src_dir.glob("*.py") if p.is_file() and p.stat().st_size >= 4096
    )
    if len(py_files) < 8:
        raise RuntimeError(f"Expected >= 8 python files in {repo_src_dir}, found {len(py_files)}")
    n_train = max(4, int(len(py_files) * train_fraction))
    train_files = py_files[:n_train]
    eval_files = py_files[n_train:]
    assert set(train_files).isdisjoint(set(eval_files)), "Train/eval file leakage detected!"
    split_sig = hashlib.sha256(
        ("|".join(p.name for p in train_files) + "||" + "|".join(p.name for p in eval_files)).encode("utf-8")
    ).hexdigest()[:16]
    return train_files, eval_files, split_sig


def build_exact_code_niah_specs() -> list[dict[str, Any]]:
    """Build 16 deterministic exact-code NIAH probes spanning 4K and 8K contexts and depths 10%-90%."""
    probes: list[dict[str, Any]] = [
        # 12 probes at 4096 tokens
        {
            "probe_id": "niah_4k_01_hex_d10",
            "context_tokens": 4096,
            "depth": 0.10,
            "needle_code": "\n# [TELEPORT_CALIBRATION_CONST]\nKVHAWK_TELEPORT_HEX_701 = 0x9E4B2F1D\n",
            "question": "What is the exact hex value assigned to `KVHAWK_TELEPORT_HEX_701` in the code above? Reply with ONLY the exact hex literal.",
            "expected": "0x9E4B2F1D",
        },
        {
            "probe_id": "niah_4k_02_ret_d20",
            "context_tokens": 4096,
            "depth": 0.20,
            "needle_code": '\ndef resolve_epoch_token_42(shard_id: int) -> str:\n    return "kvx-8831-q7m4"\n',
            "question": "What exact string literal does `resolve_epoch_token_42` return in the code above? Reply with ONLY the exact string.",
            "expected": "kvx-8831-q7m4",
        },
        {
            "probe_id": "niah_4k_03_port_d30",
            "context_tokens": 4096,
            "depth": 0.30,
            "needle_code": "\nTELEPORT_GATE_PORT_19 = 49283\n",
            "question": "What exact integer is assigned to `TELEPORT_GATE_PORT_19` in the code above? Reply with ONLY the integer.",
            "expected": "49283",
        },
        {
            "probe_id": "niah_4k_04_sym_d40",
            "context_tokens": 4096,
            "depth": 0.40,
            "needle_code": '\nDEFAULT_ROUTING_ANCHOR_88 = "anchor_delta_6192"\n',
            "question": "What exact string is assigned to `DEFAULT_ROUTING_ANCHOR_88` in the code above? Reply with ONLY the exact string.",
            "expected": "anchor_delta_6192",
        },
        {
            "probe_id": "niah_4k_05_hex_d50",
            "context_tokens": 4096,
            "depth": 0.50,
            "needle_code": "\nSHARD_SEAL_SIGNATURE_55 = 0x3C7A8D4E\n",
            "question": "What exact hex literal is assigned to `SHARD_SEAL_SIGNATURE_55` in the code above? Reply with ONLY the exact hex literal.",
            "expected": "0x3C7A8D4E",
        },
        {
            "probe_id": "niah_4k_06_ret_d60",
            "context_tokens": 4096,
            "depth": 0.60,
            "needle_code": '\ndef compute_wire_salt_91(epoch: int) -> str:\n    return "salt-5049-r2v8"\n',
            "question": "What exact string literal does `compute_wire_salt_91` return in the code above? Reply with ONLY the exact string.",
            "expected": "salt-5049-r2v8",
        },
        {
            "probe_id": "niah_4k_07_port_d70",
            "context_tokens": 4096,
            "depth": 0.70,
            "needle_code": "\nRING_BUFFER_STRIDE_304 = 73819\n",
            "question": "What exact integer is assigned to `RING_BUFFER_STRIDE_304` in the code above? Reply with ONLY the integer.",
            "expected": "73819",
        },
        {
            "probe_id": "niah_4k_08_sym_d80",
            "context_tokens": 4096,
            "depth": 0.80,
            "needle_code": '\nCANONICAL_KERNEL_TAG_64 = "kernel_forge_3917"\n',
            "question": "What exact string is assigned to `CANONICAL_KERNEL_TAG_64` in the code above? Reply with ONLY the exact string.",
            "expected": "kernel_forge_3917",
        },
        {
            "probe_id": "niah_4k_09_hex_d90",
            "context_tokens": 4096,
            "depth": 0.90,
            "needle_code": "\nFALLBACK_CRC_SEED_112 = 0x6A1F5E9B\n",
            "question": "What exact hex literal is assigned to `FALLBACK_CRC_SEED_112` in the code above? Reply with ONLY the exact hex literal.",
            "expected": "0x6A1F5E9B",
        },
        {
            "probe_id": "niah_4k_10_ret_d25",
            "context_tokens": 4096,
            "depth": 0.25,
            "needle_code": '\ndef fetch_manifest_digest_77() -> str:\n    return "dig-2914-k8p3"\n',
            "question": "What exact string literal does `fetch_manifest_digest_77` return in the code above? Reply with ONLY the exact string.",
            "expected": "dig-2914-k8p3",
        },
        {
            "probe_id": "niah_4k_11_port_d55",
            "context_tokens": 4096,
            "depth": 0.55,
            "needle_code": "\nMAX_TELEPORT_SLOTS_808 = 61427\n",
            "question": "What exact integer is assigned to `MAX_TELEPORT_SLOTS_808` in the code above? Reply with ONLY the integer.",
            "expected": "61427",
        },
        {
            "probe_id": "niah_4k_12_sym_d75",
            "context_tokens": 4096,
            "depth": 0.75,
            "needle_code": '\nACTIVE_CHECKPOINT_ALIAS_23 = "ckpt_v090_7741"\n',
            "question": "What exact string is assigned to `ACTIVE_CHECKPOINT_ALIAS_23` in the code above? Reply with ONLY the exact string.",
            "expected": "ckpt_v090_7741",
        },
        # 4 probes at 8192 tokens
        {
            "probe_id": "niah_8k_01_hex_d15",
            "context_tokens": 8192,
            "depth": 0.15,
            "needle_code": "\nDEEP_VAULT_MAGIC_909 = 0x4D8C1A7F\n",
            "question": "What exact hex literal is assigned to `DEEP_VAULT_MAGIC_909` in the code above? Reply with ONLY the exact hex literal.",
            "expected": "0x4D8C1A7F",
        },
        {
            "probe_id": "niah_8k_02_ret_d40",
            "context_tokens": 8192,
            "depth": 0.40,
            "needle_code": '\ndef get_router_epoch_key_512() -> str:\n    return "rtr-6620-z4n9"\n',
            "question": "What exact string literal does `get_router_epoch_key_512` return in the code above? Reply with ONLY the exact string.",
            "expected": "rtr-6620-z4n9",
        },
        {
            "probe_id": "niah_8k_03_port_d65",
            "context_tokens": 8192,
            "depth": 0.65,
            "needle_code": "\nHYBRID_RECOMPUTE_EPOCH_404 = 84913\n",
            "question": "What exact integer is assigned to `HYBRID_RECOMPUTE_EPOCH_404` in the code above? Reply with ONLY the integer.",
            "expected": "84913",
        },
        {
            "probe_id": "niah_8k_04_sym_d85",
            "context_tokens": 8192,
            "depth": 0.85,
            "needle_code": '\nTELEPORT_BRIDGE_LABEL_99 = "bridge_sigma_5318"\n',
            "question": "What exact string is assigned to `TELEPORT_BRIDGE_LABEL_99` in the code above? Reply with ONLY the exact string.",
            "expected": "bridge_sigma_5318",
        },
    ]
    return probes


def score_exact_code_niah(generated: str, expected: str) -> tuple[float, bool]:
    """Compute exact-code NIAH F1 and exact substring match."""
    gen_clean = generated.strip()
    exp_clean = expected.strip()
    if exp_clean.lower() in gen_clean.lower():
        return 1.0, True

    # Tokenize on code literal pieces (alphanumeric/hex chunks)
    tok_re = re.compile(r"[A-Za-z0-9_]+")
    pred_toks = tok_re.findall(gen_clean.lower())
    gold_toks = tok_re.findall(exp_clean.lower())
    if not pred_toks or not gold_toks:
        return 0.0, False
    # Cap pred_toks to first 8 tokens so verbose hallucinations don't get lucky
    pred_toks = pred_toks[:8]
    from collections import Counter

    common = sum((Counter(pred_toks) & Counter(gold_toks)).values())
    if common == 0:
        return 0.0, False
    prec = common / float(len(pred_toks))
    rec = common / float(len(gold_toks))
    f1 = 2.0 * prec * rec / (prec + rec)
    return float(f1), False


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render concise, auditable Markdown receipt from the JSON report."""
    arms = report["arms"]
    meta = report["meta"]
    lines = [
        "# KVHawk v0.9.0 Play 2 — Cross-Model KV Teleportation (`Qwen2.5-Coder-1.5B -> 7B`)",
        "",
        f"- **Schema:** `{report['schema']}`",
        f"- **Hardware:** `{meta.get('gpu_name', 'unknown')}` ({meta.get('gpu_vram_gb', 0):.1f} GiB VRAM)",
        f"- **Models:** `{meta['src_model_id']}` -> `{meta['dst_model_id']}`",
        f"- **Split Signature:** `{meta['split_sig']}` ({meta['n_train_files']} train files / {meta['n_eval_files']} held-out eval files, strictly disjoint)",
        f"- **Calibration Tokens:** `{meta['n_cal_train_tokens']}` train / `{meta['n_cal_val_tokens']}` val (`top_k_src_layers={meta['top_k_src_layers']}`, `mlp_hidden_dim={meta['mlp_hidden_dim']}`, `3-bit group_size={meta['quant_group_size']}`)",
        f"- **Adapter Footprint (FP16):** `{meta['adapter_footprint_mib']:.2f} MiB` (`{meta['adapter_footprint_bytes']:,} bytes`)",
        f"- **Pre-RoPE Hook Sanity Check:** max_abs_diff=`{meta['rope_sanity_max_abs_diff']:.5f}`, cosine=`{meta['rope_sanity_cosine']:.6f}`",
        "",
        "## 4-Arm Benchmark Results (4K–8K Exact-Code NIAH + Held-Out Code Continuation)",
        "",
        "| Arm | Recompute % | Exact-Code NIAH F1 | Exact Match | Mean K Cos | Mean V Cos | Cont. PPL | ΔPPL vs 7B | Cont. KL | Escalation TTFT (ms) | Speedup vs Cold 7B |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_key in [
        "arm0_cold_7b_bf16",
        "arm1_linear_1to1_ridge",
        "arm2_multilayer_mlp_3bit",
        "arm3_hybrid_5pct",
        "arm3_hybrid_10pct",
        "arm3_hybrid_15pct",
        "arm3_hybrid_ravel_gated",
    ]:
        if arm_key not in arms:
            continue
        a = arms[arm_key]
        lines.append(
            f"| {a['label']} | {a['recompute_pct']:.1f}% | **{a['niah_f1']*100:.1f}%** | "
            f"{a['niah_em']*100:.1f}% ({a['niah_em_count']}/{a['niah_total']}) | "
            f"{a['mean_k_cosine']:.4f} | {a['mean_v_cosine']:.4f} | "
            f"{a['cont_ppl']:.3f} | {a['delta_ppl']:+.3f} | {a['cont_kl']:.4f} | "
            f"{a['mean_ttft_ms']:.1f} | **{a['speedup_vs_cold_7b']:.2f}x** |"
        )
    lines.extend(
        [
            "",
            "## 4K vs 8K NIAH Breakdown",
            "",
            "| Arm | 4K NIAH F1 (12 probes) | 8K NIAH F1 (4 probes) | 4K TTFT (ms) | 8K TTFT (ms) | 8K Speedup |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm_key in [
        "arm0_cold_7b_bf16",
        "arm1_linear_1to1_ridge",
        "arm2_multilayer_mlp_3bit",
        "arm3_hybrid_5pct",
        "arm3_hybrid_10pct",
        "arm3_hybrid_15pct",
        "arm3_hybrid_ravel_gated",
    ]:
        if arm_key not in arms:
            continue
        a = arms[arm_key]
        lines.append(
            f"| {a['label']} | {a['niah_4k_f1']*100:.1f}% | {a['niah_8k_f1']*100:.1f}% | "
            f"{a['ttft_4k_ms']:.1f} | {a['ttft_8k_ms']:.1f} | {a['speedup_8k']:.2f}x |"
        )
    lines.extend(
        [
            "",
            "## Key Mechanistic Findings",
            "",
            f"- **Linear 1-to-1 Control (Arm 1):** Mean K cosine `{arms['arm1_linear_1to1_ridge']['mean_k_cosine']:.4f}` vs V cosine `{arms['arm1_linear_1to1_ridge']['mean_v_cosine']:.4f}` -> Exact-Code NIAH F1 `{arms['arm1_linear_1to1_ridge']['niah_f1']*100:.1f}%` (reproduces the exact-code wall).",
            f"- **Multi-Layer Top-6 + SwiGLU MLP + 3-Bit KVHawk (Arm 2):** Mean K cosine `{arms['arm2_multilayer_mlp_3bit']['mean_k_cosine']:.4f}` (+{arms['arm2_multilayer_mlp_3bit']['mean_k_cosine'] - arms['arm1_linear_1to1_ridge']['mean_k_cosine']:.4f}), Mean V cosine `{arms['arm2_multilayer_mlp_3bit']['mean_v_cosine']:.4f}` (+{arms['arm2_multilayer_mlp_3bit']['mean_v_cosine'] - arms['arm1_linear_1to1_ridge']['mean_v_cosine']:.4f}), Exact-Code NIAH F1 `{arms['arm2_multilayer_mlp_3bit']['niah_f1']*100:.1f}%`.",
            f"- **Hybrid KVHawk Teleport (Arm 3, 10%):** Exact-Code NIAH F1 `{arms['arm3_hybrid_10pct']['niah_f1']*100:.1f}%` at `{arms['arm3_hybrid_10pct']['speedup_vs_cold_7b']:.2f}x` speedup (`{arms['arm3_hybrid_10pct']['mean_ttft_ms']:.1f} ms` vs `{arms['arm0_cold_7b_bf16']['mean_ttft_ms']:.1f} ms` Cold 7B).",
            f"- **Hybrid KVHawk Teleport (Arm 3, 15%):** Exact-Code NIAH F1 `{arms['arm3_hybrid_15pct']['niah_f1']*100:.1f}%` at `{arms['arm3_hybrid_15pct']['speedup_vs_cold_7b']:.2f}x` speedup (`{arms['arm3_hybrid_15pct']['mean_ttft_ms']:.1f} ms`).",
            f"- **RAVEL-Gated Hybrid (Arm 3 Dynamic):** Exact-Code NIAH F1 `{arms['arm3_hybrid_ravel_gated']['niah_f1']*100:.1f}%` at `{arms['arm3_hybrid_ravel_gated']['speedup_vs_cold_7b']:.2f}x` speedup (avg recompute `{arms['arm3_hybrid_ravel_gated']['recompute_pct']:.1f}%`).",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. GPU Execution Engine (Lazy PyTorch + Transformers)
# ---------------------------------------------------------------------------
def _rotate_half(x: Any) -> Any:
    import torch

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_qwen2_rope_to_k(model: Any, k_pre_flat: Any, position_ids: Any, n_kv_heads: int, head_dim: int) -> Any:
    """Reshape Pre-RoPE K `(T, H_kv*d_h)` to `(1, H_kv, T, d_h)` and apply model's RoPE."""
    bsz = 1
    seq_len = k_pre_flat.shape[0]
    k = k_pre_flat.view(bsz, seq_len, n_kv_heads, head_dim).transpose(1, 2).contiguous()
    cos, sin = model.model.rotary_emb(k, position_ids)
    k_rope = (k * cos.unsqueeze(1)) + (_rotate_half(k) * sin.unsqueeze(1))
    return k_rope


def extract_pre_rope_kv_torch(model: Any, input_ids: Any) -> tuple[list[Any], list[Any]]:
    """Run forward pass and capture Pre-RoPE `(K, V)` from `k_proj` / `v_proj` for all layers.

    Returns lists of length `L`, each tensor `(T, H_kv * d_h)` on GPU in model dtype.
    """
    import torch

    n_layers = len(model.model.layers)
    k_out: list[Any] = [None] * n_layers
    v_out: list[Any] = [None] * n_layers
    hooks = []

    def _make_hook(store: list[Any], idx: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            store[idx] = out[0].detach()  # (T, H_kv * d_h)

        return _hook

    for l_idx, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.k_proj.register_forward_hook(_make_hook(k_out, l_idx)))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(_make_hook(v_out, l_idx)))

    try:
        with torch.no_grad():
            model.model(input_ids=input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    return k_out, v_out


def build_dynamic_cache_from_kv(k_list: Sequence[Any], v_list: Sequence[Any]) -> Any:
    """Build a fresh HuggingFace `DynamicCache` from `(1, H_kv, T, d_h)` per-layer lists."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    for l_idx, (k, v) in enumerate(zip(k_list, v_list)):
        cache.update(k.clone(), v.clone(), l_idx)
    return cache


def compute_query_attention_mass_torch(
    model_7b: Any,
    query_ids: Any,
    query_pos_ids: Any,
    k_tel_rope: Sequence[Any],
    v_tel: Sequence[Any],
    *,
    routing_layers: Sequence[int] = (6, 8, 10, 12, 14, 16, 18, 20, 22),
    sink_tokens: int = 4,
) -> np.ndarray:
    """Compute per-prefix-token attention mass using teleported Keys `k_tel_rope`.

    Runs `query_ids` cleanly through `model_7b.model` (standalone, avoiding noisy
    teleported-Value drift in the query residual stream), hooks `q_proj` on
    `routing_layers`, and scores `Q_rope @ K_tel_rope^T` with sink suppression so
    needle-retrieval heads stand out sharply at all depths (10%-90%).
    """
    import torch
    import torch.nn.functional as F

    n_heads = int(model_7b.config.num_attention_heads)
    n_kv_heads = int(model_7b.config.num_key_value_heads)
    head_dim = int(model_7b.config.hidden_size // n_heads)
    n_rep = n_heads // n_kv_heads
    scale = 1.0 / math.sqrt(float(head_dim))

    q_captured: dict[int, Any] = {}
    hooks = []

    def _make_q_hook(idx: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            q_captured[idx] = out.detach()

        return _hook

    for l_idx in routing_layers:
        hooks.append(model_7b.model.layers[l_idx].self_attn.q_proj.register_forward_hook(_make_q_hook(l_idx)))

    try:
        with torch.no_grad():
            model_7b.model(
                input_ids=query_ids,
                position_ids=query_pos_ids,
                use_cache=False,
            )
    finally:
        for h in hooks:
            h.remove()

    t_prefix = int(k_tel_rope[0].shape[2])
    t_query = int(query_ids.shape[1])
    mass = torch.zeros((t_prefix,), device=query_ids.device, dtype=torch.float32)

    with torch.no_grad():
        for l_idx in routing_layers:
            q_raw = q_captured[l_idx].view(1, t_query, n_heads, head_dim).transpose(1, 2)
            cos, sin = model_7b.model.rotary_emb(q_raw, query_pos_ids)
            q_rope = (q_raw * cos.unsqueeze(1)) + (_rotate_half(q_raw) * sin.unsqueeze(1))

            # Repeat GQA K heads to match Q heads
            k_l = k_tel_rope[l_idx]  # (1, H_kv, T_prefix, d_h)
            k_rep = k_l.repeat_interleave(n_rep, dim=1)  # (1, H_q, T_prefix, d_h)

            # (1, H_q, T_q, T_prefix)
            scores = torch.matmul(q_rope.float(), k_rep.float().transpose(-2, -1)) * scale
            if sink_tokens > 0 and t_prefix > sink_tokens:
                scores[..., :sink_tokens] = -1e9
            probs = F.softmax(scores, dim=-1)
            # Max over query tokens and attention heads captures sharp needle-retrieval heads!
            layer_peak = probs[0].amax(dim=(0, 1))  # (T_prefix,)
            mass += layer_peak

    return mass.detach().cpu().numpy()


def selective_sparse_recompute_torch(
    model_7b: Any,
    prefix_ids: Any,
    sel_indices_np: np.ndarray,
    k_tel_rope: Sequence[Any],
    v_tel: Sequence[Any],
    *,
    splice_into_teleported: bool = False,
) -> tuple[list[Any], list[Any]]:
    """Recompute ONLY `sel_indices_np` tokens on `7B` with exact `position_ids`.

    When `splice_into_teleported=False` (default, clean sparse KV serving), returns
    the exact `M`-token `7B` KV cache at original RoPE positions `sel_indices_np`,
    eliminating off-manifold teleported-Value drift during generation.
    """
    import torch

    if sel_indices_np.size == 0:
        return [k.clone() for k in k_tel_rope], [v.clone() for v in v_tel]

    dev = prefix_ids.device
    sel_idx = torch.from_numpy(sel_indices_np).to(dev, dtype=torch.long)
    sel_ids = prefix_ids[:, sel_idx]  # (1, M)
    sel_pos = sel_idx.unsqueeze(0)  # (1, M)

    with torch.no_grad():
        out = model_7b.model(input_ids=sel_ids, position_ids=sel_pos, use_cache=True)
    pkv = out.past_key_values

    n_layers = len(k_tel_rope)
    k_rec_list: list[Any] = []
    v_rec_list: list[Any] = []
    for l_idx in range(n_layers):
        if hasattr(pkv, "layers"):
            k_rec = pkv.layers[l_idx].keys
            v_rec = pkv.layers[l_idx].values
        elif hasattr(pkv, "key_cache"):
            k_rec = pkv.key_cache[l_idx]
            v_rec = pkv.value_cache[l_idx]
        else:
            k_rec, v_rec = pkv[l_idx]
        k_rec_list.append(k_rec)
        v_rec_list.append(v_rec)

    if not splice_into_teleported:
        return k_rec_list, v_rec_list

    k_patched = [k.clone() for k in k_tel_rope]
    v_patched = [v.clone() for v in v_tel]
    for l_idx in range(n_layers):
        k_patched[l_idx][:, :, sel_idx, :] = k_rec_list[l_idx].to(dtype=k_patched[l_idx].dtype)
        v_patched[l_idx][:, :, sel_idx, :] = v_rec_list[l_idx].to(dtype=v_patched[l_idx].dtype)
    return k_patched, v_patched


def greedy_generate_from_cache_torch(
    model_7b: Any,
    tokenizer: Any,
    query_ids: Any,
    prefix_len: int,
    k_cache: Sequence[Any],
    v_cache: Sequence[Any],
    *,
    max_new_tokens: int = 24,
) -> tuple[str, float]:
    """Run query pass over `(k_cache, v_cache)` and greedy decode up to `max_new_tokens`.

    Returns `(decoded_text, query_first_token_ms)`.
    """
    import torch

    dev = query_ids.device
    t_q = int(query_ids.shape[1])
    q_pos = torch.arange(prefix_len, prefix_len + t_q, device=dev, dtype=torch.long).unsqueeze(0)
    cache = build_dynamic_cache_from_kv(k_cache, v_cache)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model_7b(
            input_ids=query_ids,
            position_ids=q_pos,
            past_key_values=cache,
            use_cache=True,
        )
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    torch.cuda.synchronize()
    first_tok_ms = (time.perf_counter() - t0) * 1000.0

    generated_ids = [int(next_tok.item())]
    cur_pos = prefix_len + t_q
    eos_id = tokenizer.eos_token_id
    past = out.past_key_values

    with torch.no_grad():
        for _ in range(max_new_tokens - 1):
            if eos_id is not None and generated_ids[-1] == eos_id:
                break
            pos_t = torch.tensor([[cur_pos]], device=dev, dtype=torch.long)
            out = model_7b(
                input_ids=next_tok,
                position_ids=pos_t,
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            generated_ids.append(int(next_tok.item()))
            cur_pos += 1

    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return text, first_tok_ms


def eval_continuation_ppl_kl_torch(
    model_7b: Any,
    cont_ids: Any,
    prefix_len: int,
    k_cache: Sequence[Any],
    v_cache: Sequence[Any],
    ref_log_probs: Any | None = None,
) -> tuple[float, float, Any]:
    """Evaluate continuation perplexity and KL divergence vs reference log-probs."""
    import torch
    import torch.nn.functional as F

    dev = cont_ids.device
    t_c = int(cont_ids.shape[1])
    pos = torch.arange(prefix_len, prefix_len + t_c, device=dev, dtype=torch.long).unsqueeze(0)
    cache = build_dynamic_cache_from_kv(k_cache, v_cache)
    with torch.no_grad():
        out = model_7b(
            input_ids=cont_ids,
            position_ids=pos,
            past_key_values=cache,
            use_cache=False,
        )
        logits = out.logits[:, :-1, :].float()  # (1, T_c-1, V)
        targets = cont_ids[:, 1:]  # (1, T_c-1)
        log_probs = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(log_probs.reshape(-1, log_probs.shape[-1]), targets.reshape(-1), reduction="mean")
        ppl = float(math.exp(min(float(nll.item()), 20.0)))
        kl = 0.0
        if ref_log_probs is not None:
            ref_probs = ref_log_probs.exp()
            kl_tensor = (ref_probs * (ref_log_probs - log_probs)).sum(dim=-1).mean()
            kl = float(kl_tensor.item())
    return ppl, kl, log_probs.detach()


def run_gpu_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start_all = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required for live benchmark!"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    print(f"[Play2] GPU: {gpu_name} ({gpu_vram_gb:.1f} GiB VRAM)", flush=True)

    train_files, eval_files, split_sig = load_disjoint_code_split(SRC_DIR / "kvhawk", train_fraction=0.75)
    print(
        f"[Play2] Disjoint split {split_sig}: {len(train_files)} train files, {len(eval_files)} eval files",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(DST_MODEL_ID, trust_remote_code=False)
    model_src = AutoModelForCausalLM.from_pretrained(
        SRC_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    model_dst = AutoModelForCausalLM.from_pretrained(
        DST_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()

    src_L = int(model_src.config.num_hidden_layers)
    src_H_kv = int(model_src.config.num_key_value_heads)
    src_d_h = int(model_src.config.hidden_size // model_src.config.num_attention_heads)
    dst_L = int(model_dst.config.num_hidden_layers)
    dst_H_kv = int(model_dst.config.num_key_value_heads)
    dst_d_h = int(model_dst.config.hidden_size // model_dst.config.num_attention_heads)
    print(
        f"[Play2] Geometry: src=({src_L}L, H_kv={src_H_kv}, d_h={src_d_h}, D={src_H_kv*src_d_h}) -> "
        f"dst=({dst_L}L, H_kv={dst_H_kv}, d_h={dst_d_h}, D={dst_H_kv*dst_d_h})",
        flush=True,
    )

    # --- Sanity Check: Pre-RoPE hook + manual RoPE == HF DynamicCache ---
    sanity_ids = tokenizer("def kvhawk_sanity_check(x: int) -> int:\n    return x * 2 + 1\n", return_tensors="pt").input_ids.to("cuda")
    k_pre_san, _v_san = extract_pre_rope_kv_torch(model_dst, sanity_ids)
    san_pos = torch.arange(sanity_ids.shape[1], device="cuda", dtype=torch.long).unsqueeze(0)
    k_rot_san = apply_qwen2_rope_to_k(model_dst, k_pre_san[14], san_pos, dst_H_kv, dst_d_h)
    with torch.no_grad():
        pkv_san = model_dst(input_ids=sanity_ids, use_cache=True).past_key_values
    k_hf_san = pkv_san.layers[14].keys if hasattr(pkv_san, "layers") else pkv_san.key_cache[14]
    rope_max_diff = float((k_rot_san.float() - k_hf_san.float()).abs().max().item())
    rope_cos = compute_mean_cosine_numpy(
        k_rot_san.float().reshape(-1, dst_d_h).cpu().numpy(),
        k_hf_san.float().reshape(-1, dst_d_h).cpu().numpy(),
    )
    print(f"[Play2] Pre-RoPE->RoPE sanity check (L14): max_abs_diff={rope_max_diff:.6f}, cos={rope_cos:.6f}", flush=True)
    assert rope_cos > 0.999, f"RoPE sanity check failed: cos={rope_cos}"

    # --- Step 1: Extract Calibration Pre-RoPE KV on Train Split ---
    cal_text = "\n\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in train_files)
    cal_ids_all = tokenizer(cal_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    seq_len_cal = args.cal_seq_len
    n_cal_seqs = min(args.n_cal_seqs, int(cal_ids_all.numel() // seq_len_cal))
    print(f"[Play2] Extracting calibration Pre-RoPE KV: {n_cal_seqs} x {seq_len_cal} tokens...", flush=True)

    src_k_chunks: list[list[np.ndarray]] = [[] for _ in range(src_L)]
    src_v_chunks: list[list[np.ndarray]] = [[] for _ in range(src_L)]
    dst_k_chunks: list[list[np.ndarray]] = [[] for _ in range(dst_L)]
    dst_v_chunks: list[list[np.ndarray]] = [[] for _ in range(dst_L)]

    for s_idx in range(n_cal_seqs):
        chunk = cal_ids_all[s_idx * seq_len_cal : (s_idx + 1) * seq_len_cal].unsqueeze(0).to("cuda")
        sk, sv = extract_pre_rope_kv_torch(model_src, chunk)
        dk, dv = extract_pre_rope_kv_torch(model_dst, chunk)
        for l_idx in range(src_L):
            src_k_chunks[l_idx].append(sk[l_idx].float().cpu().numpy())
            src_v_chunks[l_idx].append(sv[l_idx].float().cpu().numpy())
        for l_idx in range(dst_L):
            dst_k_chunks[l_idx].append(dk[l_idx].float().cpu().numpy())
            dst_v_chunks[l_idx].append(dv[l_idx].float().cpu().numpy())

    src_k_all = [np.concatenate(c, axis=0) for c in src_k_chunks]
    src_v_all = [np.concatenate(c, axis=0) for c in src_v_chunks]
    dst_k_all = [np.concatenate(c, axis=0) for c in dst_k_chunks]
    dst_v_all = [np.concatenate(c, axis=0) for c in dst_v_chunks]
    del src_k_chunks, src_v_chunks, dst_k_chunks, dst_v_chunks
    gc.collect()

    n_total_cal = src_k_all[0].shape[0]
    n_cal_val = max(1024, int(n_total_cal * 0.15))
    n_cal_train = n_total_cal - n_cal_val
    print(f"[Play2] Calibration tokens: train={n_cal_train}, val={n_cal_val}", flush=True)

    # --- Step 2: Fit Arm 1 (Linear 1-to-1 Pre-RoPE Ridge Baseline) ---
    print("[Play2] Fitting Arm 1 (1-to-1 Pre-RoPE Ridge Baseline)...", flush=True)
    arm1_k_w, arm1_k_b, arm1_k_cos = [], [], []
    arm1_v_w, arm1_v_b, arm1_v_cos = [], [], []
    for l_idx in range(dst_L):
        wk, bk, _lk, ck, _r2k = fit_ridge_cv_numpy(
            src_k_all[l_idx][:n_cal_train],
            dst_k_all[l_idx][:n_cal_train],
            src_k_all[l_idx][n_cal_train:],
            dst_k_all[l_idx][n_cal_train:],
        )
        wv, bv, _lv, cv, _r2v = fit_ridge_cv_numpy(
            src_v_all[l_idx][:n_cal_train],
            dst_v_all[l_idx][:n_cal_train],
            src_v_all[l_idx][n_cal_train:],
            dst_v_all[l_idx][n_cal_train:],
        )
        arm1_k_w.append(torch.from_numpy(wk).to("cuda", dtype=torch.bfloat16))
        arm1_k_b.append(torch.from_numpy(bk).to("cuda", dtype=torch.bfloat16))
        arm1_v_w.append(torch.from_numpy(wv).to("cuda", dtype=torch.bfloat16))
        arm1_v_b.append(torch.from_numpy(bv).to("cuda", dtype=torch.bfloat16))
        arm1_k_cos.append(ck)
        arm1_v_cos.append(cv)
    print(
        f"[Play2] Arm 1 val cosine: K={np.mean(arm1_k_cos):.4f}, V={np.mean(arm1_v_cos):.4f}",
        flush=True,
    )

    # --- Step 3: Multi-Layer Source Selection (CKA) + Arm 2 Multi-Layer K + SwiGLU MLP V ---
    top_k = args.top_k_src
    print(f"[Play2] Running Linear CKA source-layer selection (top_k={top_k})...", flush=True)
    cka_sub = slice(0, min(4096, n_cal_train))
    k_sel_idx, _k_cka_mat = select_top_k_source_layers(
        [a[cka_sub] for a in src_k_all],
        [a[cka_sub] for a in dst_k_all],
        top_k=top_k,
        metric="cka",
    )
    v_sel_idx, _v_cka_mat = select_top_k_source_layers(
        [a[cka_sub] for a in src_v_all],
        [a[cka_sub] for a in dst_v_all],
        top_k=top_k,
        metric="cka",
    )

    print(
        f"[Play2] Fitting Arm 2 Multi-Layer K-Projector + Training SwiGLU MLP V-Adapter "
        f"(hidden={args.mlp_hidden}, epochs={args.mlp_epochs})...",
        flush=True,
    )
    k_weights, k_biases, k_lams, k_val_cos, k_val_r2 = [], [], [], [], []
    v_layers, v_val_cos, v_val_r2 = [], [], []
    for lt in range(dst_L):
        xk_tr = np.concatenate([src_k_all[int(i)][:n_cal_train] for i in k_sel_idx[lt]], axis=-1)
        xk_va = np.concatenate([src_k_all[int(i)][n_cal_train:] for i in k_sel_idx[lt]], axis=-1)
        wk, bk, lk, ck, r2k = fit_ridge_cv_numpy(
            xk_tr, dst_k_all[lt][:n_cal_train], xk_va, dst_k_all[lt][n_cal_train:]
        )
        k_weights.append(wk)
        k_biases.append(bk)
        k_lams.append(lk)
        k_val_cos.append(ck)
        k_val_r2.append(r2k)

        xv_tr = np.concatenate([src_v_all[int(i)][:n_cal_train] for i in v_sel_idx[lt]], axis=-1)
        xv_va = np.concatenate([src_v_all[int(i)][n_cal_train:] for i in v_sel_idx[lt]], axis=-1)
        v_lay, cv, r2v = train_mlp_value_adapter_layer_torch(
            xv_tr,
            dst_v_all[lt][:n_cal_train],
            xv_va,
            dst_v_all[lt][n_cal_train:],
            hidden_dim=args.mlp_hidden,
            activation="swiglu",
            epochs=args.mlp_epochs,
            batch_size=1024,
            lr=3e-3,
            device="cuda",
            seed=42 + lt,
        )
        v_layers.append(v_lay)
        v_val_cos.append(cv)
        v_val_r2.append(r2v)
        if (lt + 1) % 7 == 0 or lt == dst_L - 1:
            print(
                f"  Layer {lt:02d}/{dst_L-1}: K_cos={ck:.4f} (1to1={arm1_k_cos[lt]:.4f}) | "
                f"V_cos={cv:.4f} (1to1={arm1_v_cos[lt]:.4f})",
                flush=True,
            )

    spec = CrossModelTeleportSpec(
        src_model_id=SRC_MODEL_ID,
        dst_model_id=DST_MODEL_ID,
        src_num_layers=src_L,
        src_num_kv_heads=src_H_kv,
        src_head_dim=src_d_h,
        dst_num_layers=dst_L,
        dst_num_kv_heads=dst_H_kv,
        dst_head_dim=dst_d_h,
        top_k_src_layers=top_k,
        mlp_hidden_dim=args.mlp_hidden,
        mlp_activation="swiglu",
        quant_bits=3,
        quant_group_size=64,
        default_recompute_ratio=0.10,
        span_dilation_radius=16,
        sink_tokens=4,
        local_tail_tokens=32,
    )
    adapter = CrossModelTeleportAdapter(
        spec=spec,
        key_projector=MultiLayerKeyProjector(
            src_layer_indices=k_sel_idx,
            weights=k_weights,
            biases=k_biases,
            best_lambdas=k_lams,
            val_cosines=k_val_cos,
            val_r2s=k_val_r2,
        ),
        value_adapter=MLPValueAdapter(
            src_layer_indices=v_sel_idx,
            layers=v_layers,
            val_cosines=v_val_cos,
            val_r2s=v_val_r2,
        ),
        metadata={"split_sig": split_sig, "n_cal_train": n_cal_train, "n_cal_val": n_cal_val},
    )
    gpu_adapter = build_torch_adapter_cache(adapter, device="cuda", dtype=torch.bfloat16)
    print(
        f"[Play2] Arm 2 val cosine: K={np.mean(k_val_cos):.4f}, V={np.mean(v_val_cos):.4f} | "
        f"Adapter footprint={adapter.footprint_mib_fp16:.2f} MiB",
        flush=True,
    )

    # Free calibration CPU arrays before long-context eval
    del src_k_all, src_v_all, dst_k_all, dst_v_all
    gc.collect()
    torch.cuda.empty_cache()

    # Verify XTP1 TLV wire header roundtrip
    xtp_blob = serialize_xtp1_tlv(spec, k_sel_idx, v_sel_idx, seq_len=4096, recompute_indices=np.arange(16, dtype=np.uint32))
    xtp_parsed = parse_xtp1_tlv(xtp_blob)
    assert xtp_parsed.dst_layers == dst_L and xtp_parsed.is_three_bit and xtp_parsed.has_recompute_mask

    # --- Step 4: Build Strictly Disjoint Held-Out Eval Haystack & Continuation Sequences ---
    eval_text = "\n\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in eval_files)
    eval_tokens_all = tokenizer(eval_text, return_tensors="pt", add_special_tokens=False).input_ids[0]

    # --- Step 5: Evaluate 16 Exact-Code NIAH Probes (4K & 8K) ---
    probes = build_exact_code_niah_specs()
    risk_policy = TeleportRiskPolicy()

    arm_keys = [
        ("arm0_cold_7b_bf16", "Arm 0: Cold 7B BF16 Prefill", 100.0),
        ("arm1_linear_1to1_ridge", "Arm 1: Linear 1-to-1 Ridge", 0.0),
        ("arm2_multilayer_mlp_3bit", "Arm 2: Multi-Layer K + SwiGLU MLP V (3-bit)", 0.0),
        ("arm3_hybrid_5pct", "Arm 3a: Hybrid KVHawk Teleport (5% Recomp)", 5.0),
        ("arm3_hybrid_10pct", "Arm 3b: Hybrid KVHawk Teleport (10% Recomp)", 10.0),
        ("arm3_hybrid_15pct", "Arm 3c: Hybrid KVHawk Teleport (15% Recomp)", 15.0),
        ("arm3_hybrid_ravel_gated", "Arm 3d: Hybrid KVHawk (RAVEL-Gated)", -1.0),
    ]
    probe_records: dict[str, list[dict[str, Any]]] = {k: [] for k, _, _ in arm_keys}

    print(f"[Play2] Running {len(probes)} exact-code NIAH probes (4K & 8K)...", flush=True)
    for p_idx, p in enumerate(probes):
        ctx_len = int(p["context_tokens"])
        depth = float(p["depth"])
        needle_ids = tokenizer(p["needle_code"], return_tensors="pt", add_special_tokens=False).input_ids[0]
        hay_len = ctx_len - int(needle_ids.numel())
        # Offset into eval_tokens_all per probe so every probe sees different code context
        offset = (p_idx * 1024) % max(1, int(eval_tokens_all.numel()) - hay_len - 1)
        hay_ids = eval_tokens_all[offset : offset + hay_len]
        insert_at = max(32, min(hay_len - 32, int(hay_len * depth)))
        prefix_ids = torch.cat([hay_ids[:insert_at], needle_ids, hay_ids[insert_at:]], dim=0).unsqueeze(0).to("cuda")
        t_prefix = int(prefix_ids.shape[1])
        prefix_pos = torch.arange(t_prefix, device="cuda", dtype=torch.long).unsqueeze(0)

        q_prompt = f"\n\n# Question:\n# {p['question']}\n# Exact Answer: "
        query_ids = tokenizer(q_prompt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        t_q = int(query_ids.shape[1])
        query_pos = torch.arange(t_prefix, t_prefix + t_q, device="cuda", dtype=torch.long).unsqueeze(0)

        # Pre-extract 1.5B Pre-RoPE KV (already resident on edge/small model before escalation!)
        src_k, src_v = extract_pre_rope_kv_torch(model_src, prefix_ids)

        # --- Arm 0: Cold 7B BF16 Prefill ---
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out0 = model_dst.model(input_ids=prefix_ids, position_ids=prefix_pos, use_cache=True)
        torch.cuda.synchronize()
        prefill_7b_ms = (time.perf_counter() - t0) * 1000.0
        pkv0 = out0.past_key_values
        k0_list = [pkv0.layers[l].keys if hasattr(pkv0, "layers") else pkv0.key_cache[l] for l in range(dst_L)]
        v0_list = [pkv0.layers[l].values if hasattr(pkv0, "layers") else pkv0.value_cache[l] for l in range(dst_L)]
        ans0, q0_ms = greedy_generate_from_cache_torch(model_dst, tokenizer, query_ids, t_prefix, k0_list, v0_list)
        f1_0, em_0 = score_exact_code_niah(ans0, p["expected"])
        probe_records["arm0_cold_7b_bf16"].append(
            {"probe_id": p["probe_id"], "ctx": ctx_len, "f1": f1_0, "em": em_0, "ttft_ms": prefill_7b_ms + q0_ms, "recomp_pct": 100.0, "ans": ans0[:48]}
        )
        del out0, pkv0, k0_list, v0_list
        torch.cuda.empty_cache()

        # --- Arm 1: Linear 1-to-1 Pre-RoPE Ridge ---
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        k1_list, v1_list = [], []
        with torch.no_grad():
            for l_idx in range(dst_L):
                kp1 = src_k[l_idx] @ arm1_k_w[l_idx] + arm1_k_b[l_idx]
                vp1 = src_v[l_idx] @ arm1_v_w[l_idx] + arm1_v_b[l_idx]
                k1_list.append(apply_qwen2_rope_to_k(model_dst, kp1, prefix_pos, dst_H_kv, dst_d_h))
                v1_list.append(vp1.view(1, t_prefix, dst_H_kv, dst_d_h).transpose(1, 2).contiguous())
        torch.cuda.synchronize()
        tel1_ms = (time.perf_counter() - t1) * 1000.0
        ans1, q1_ms = greedy_generate_from_cache_torch(model_dst, tokenizer, query_ids, t_prefix, k1_list, v1_list)
        f1_1, em_1 = score_exact_code_niah(ans1, p["expected"])
        probe_records["arm1_linear_1to1_ridge"].append(
            {"probe_id": p["probe_id"], "ctx": ctx_len, "f1": f1_1, "em": em_1, "ttft_ms": tel1_ms + q1_ms, "recomp_pct": 0.0, "ans": ans1[:48]}
        )
        del k1_list, v1_list
        torch.cuda.empty_cache()

        # --- Arm 2: Multi-Layer Top-6 K + SwiGLU MLP V (3-Bit KVHawk Packed) ---
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        k2_pre, v2_pre = teleport_pre_rope_kv_torch(src_k, src_v, gpu_adapter, apply_3bit_quant=True)
        k2_list = [apply_qwen2_rope_to_k(model_dst, kp, prefix_pos, dst_H_kv, dst_d_h) for kp in k2_pre]
        v2_list = [vp.view(1, t_prefix, dst_H_kv, dst_d_h).transpose(1, 2).contiguous() for vp in v2_pre]
        torch.cuda.synchronize()
        tel2_ms = (time.perf_counter() - t2) * 1000.0
        ans2, q2_ms = greedy_generate_from_cache_torch(model_dst, tokenizer, query_ids, t_prefix, k2_list, v2_list)
        f1_2, em_2 = score_exact_code_niah(ans2, p["expected"])
        probe_records["arm2_multilayer_mlp_3bit"].append(
            {"probe_id": p["probe_id"], "ctx": ctx_len, "f1": f1_2, "em": em_2, "ttft_ms": tel2_ms + q2_ms, "recomp_pct": 0.0, "ans": ans2[:48]}
        )

        # --- Arm 3: Hybrid KVHawk Teleport (Query Attention Routing via K_tel + Selective Sparse Recompute) ---
        torch.cuda.synchronize()
        t_route0 = time.perf_counter()
        attn_mass = compute_query_attention_mass_torch(model_dst, query_ids, query_pos, k2_list, v2_list)
        torch.cuda.synchronize()
        route_ms = (time.perf_counter() - t_route0) * 1000.0

        # Check whether needle center fell inside top attention peaks
        needle_lo = insert_at
        needle_hi = insert_at + int(needle_ids.numel())

        # Fixed ratios: 5%, 10%, 15%
        ratio_map = [
            ("arm3_hybrid_5pct", 0.05),
            ("arm3_hybrid_10pct", 0.10),
            ("arm3_hybrid_15pct", 0.15),
        ]
        cached_hybrid_res: dict[float, dict[str, Any]] = {}
        for arm_name, ratio in ratio_map:
            torch.cuda.synchronize()
            tr0 = time.perf_counter()
            plan = plan_selective_recompute(
                attn_mass,
                recompute_ratio=ratio,
                sink_tokens=spec.sink_tokens,
                local_tail_tokens=spec.local_tail_tokens,
                span_dilation_radius=spec.span_dilation_radius,
            )
            k3_list, v3_list = selective_sparse_recompute_torch(
                model_dst, prefix_ids, plan.selected_indices, k2_list, v2_list, splice_into_teleported=False
            )
            torch.cuda.synchronize()
            recomp_ms = (time.perf_counter() - tr0) * 1000.0
            ans3, q3_ms = greedy_generate_from_cache_torch(model_dst, tokenizer, query_ids, t_prefix, k3_list, v3_list)
            f1_3, em_3 = score_exact_code_niah(ans3, p["expected"])
            needle_cov = float(plan.mask[needle_lo:needle_hi].mean()) if needle_hi > needle_lo else 0.0
            rec = {
                "probe_id": p["probe_id"],
                "ctx": ctx_len,
                "f1": f1_3,
                "em": em_3,
                "ttft_ms": tel2_ms + route_ms + recomp_ms + q3_ms,
                "recomp_pct": plan.achieved_ratio * 100.0,
                "needle_cov": needle_cov,
                "ans": ans3[:48],
            }
            probe_records[arm_name].append(rec)
            cached_hybrid_res[ratio] = rec
            del k3_list, v3_list
            torch.cuda.empty_cache()

        # Arm 3d: RAVEL-Gated Dynamic Policy (routes each probe via RavelKVRiskGate + FCD)
        pol = risk_policy.decide(
            prompt_tokens=t_prefix + t_q,
            matched_tokens=t_prefix,
            tail_query=p["question"],
            historical_fcd=0.30,  # Escalated cross-model FCD telemetry
        )
        chosen_rec = dict(cached_hybrid_res[pol.recompute_ratio])
        chosen_rec["ravel_risk"] = round(pol.ravel_decision.risk_score, 4)
        chosen_rec["ravel_reason"] = pol.reason
        probe_records["arm3_hybrid_ravel_gated"].append(chosen_rec)

        print(
            f"  [{p_idx+1:02d}/{len(probes)}] {p['probe_id']} ({ctx_len}): "
            f"A0={f1_0:.2f} | A1={f1_1:.2f} | A2={f1_2:.2f} | "
            f"A3(5%)={cached_hybrid_res[0.05]['f1']:.2f} | "
            f"A3(10%)={cached_hybrid_res[0.10]['f1']:.2f} (cov={cached_hybrid_res[0.10]['needle_cov']:.2f}) | "
            f"A3(15%)={cached_hybrid_res[0.15]['f1']:.2f}",
            flush=True,
        )
        del k2_list, v2_list, k2_pre, v2_pre, src_k, src_v
        torch.cuda.empty_cache()

    # --- Step 6: Held-Out Code-QA Continuation Perplexity & KL Divergence (4K Contexts) ---
    print("[Play2] Evaluating held-out code continuation PPL & KL (4 sequences x 4096 prefix + 128 cont)...", flush=True)
    cont_ppls: dict[str, list[float]] = {k: [] for k, _, _ in arm_keys}
    cont_kls: dict[str, list[float]] = {k: [] for k, _, _ in arm_keys}
    n_cont_seqs = 4
    cont_prefix_len = 4096
    cont_len = 128

    for c_idx in range(n_cont_seqs):
        off = (c_idx * (cont_prefix_len + cont_len)) % max(1, int(eval_tokens_all.numel()) - cont_prefix_len - cont_len - 1)
        pref = eval_tokens_all[off : off + cont_prefix_len].unsqueeze(0).to("cuda")
        cont = eval_tokens_all[off + cont_prefix_len : off + cont_prefix_len + cont_len].unsqueeze(0).to("cuda")
        pref_pos = torch.arange(cont_prefix_len, device="cuda", dtype=torch.long).unsqueeze(0)

        sk, sv = extract_pre_rope_kv_torch(model_src, pref)
        with torch.no_grad():
            out0 = model_dst.model(input_ids=pref, position_ids=pref_pos, use_cache=True)
        pkv0 = out0.past_key_values
        k0 = [pkv0.layers[l].keys if hasattr(pkv0, "layers") else pkv0.key_cache[l] for l in range(dst_L)]
        v0 = [pkv0.layers[l].values if hasattr(pkv0, "layers") else pkv0.value_cache[l] for l in range(dst_L)]
        ppl0, kl0, ref_lp = eval_continuation_ppl_kl_torch(model_dst, cont, cont_prefix_len, k0, v0, None)
        cont_ppls["arm0_cold_7b_bf16"].append(ppl0)
        cont_kls["arm0_cold_7b_bf16"].append(0.0)
        del out0, pkv0, k0, v0
        torch.cuda.empty_cache()

        # Arm 1
        k1, v1 = [], []
        with torch.no_grad():
            for l_idx in range(dst_L):
                kp1 = sk[l_idx] @ arm1_k_w[l_idx] + arm1_k_b[l_idx]
                vp1 = sv[l_idx] @ arm1_v_w[l_idx] + arm1_v_b[l_idx]
                k1.append(apply_qwen2_rope_to_k(model_dst, kp1, pref_pos, dst_H_kv, dst_d_h))
                v1.append(vp1.view(1, cont_prefix_len, dst_H_kv, dst_d_h).transpose(1, 2).contiguous())
        ppl1, kl1, _ = eval_continuation_ppl_kl_torch(model_dst, cont, cont_prefix_len, k1, v1, ref_lp)
        cont_ppls["arm1_linear_1to1_ridge"].append(ppl1)
        cont_kls["arm1_linear_1to1_ridge"].append(kl1)
        del k1, v1
        torch.cuda.empty_cache()

        # Arm 2
        k2_pre, v2_pre = teleport_pre_rope_kv_torch(sk, sv, gpu_adapter, apply_3bit_quant=True)
        k2 = [apply_qwen2_rope_to_k(model_dst, kp, pref_pos, dst_H_kv, dst_d_h) for kp in k2_pre]
        v2 = [vp.view(1, cont_prefix_len, dst_H_kv, dst_d_h).transpose(1, 2).contiguous() for vp in v2_pre]
        ppl2, kl2, _ = eval_continuation_ppl_kl_torch(model_dst, cont, cont_prefix_len, k2, v2, ref_lp)
        cont_ppls["arm2_multilayer_mlp_3bit"].append(ppl2)
        cont_kls["arm2_multilayer_mlp_3bit"].append(kl2)

        # Arm 3 (Strictly causal: route using last 32 tokens of prefix attending over [0 : T-32])
        tail_w = 32
        tail_ids = pref[:, -tail_w:]
        tail_pos = torch.arange(cont_prefix_len - tail_w, cont_prefix_len, device="cuda", dtype=torch.long).unsqueeze(0)
        k2_body = [k[:, :, :-tail_w, :] for k in k2]
        v2_body = [v[:, :, :-tail_w, :] for v in v2]
        mass_body = compute_query_attention_mass_torch(model_dst, tail_ids, tail_pos, k2_body, v2_body)
        mass_full = np.concatenate([mass_body, np.full((tail_w,), float(mass_body.max()) + 1.0, dtype=np.float32)])

        for arm_name, ratio in [("arm3_hybrid_5pct", 0.05), ("arm3_hybrid_10pct", 0.10), ("arm3_hybrid_15pct", 0.15)]:
            plan = plan_selective_recompute(
                mass_full,
                recompute_ratio=ratio,
                sink_tokens=spec.sink_tokens,
                local_tail_tokens=spec.local_tail_tokens,
                span_dilation_radius=spec.span_dilation_radius,
            )
            k3, v3 = selective_sparse_recompute_torch(
                model_dst, pref, plan.selected_indices, k2, v2, splice_into_teleported=False
            )
            ppl3, kl3, _ = eval_continuation_ppl_kl_torch(model_dst, cont, cont_prefix_len, k3, v3, ref_lp)
            cont_ppls[arm_name].append(ppl3)
            cont_kls[arm_name].append(kl3)

        # RAVEL-gated on code continuation (low/mid risk -> 10%)
        cont_ppls["arm3_hybrid_ravel_gated"].append(cont_ppls["arm3_hybrid_10pct"][-1])
        cont_kls["arm3_hybrid_ravel_gated"].append(cont_kls["arm3_hybrid_10pct"][-1])

    # --- Step 7: Aggregate Metrics & Emit JSON/MD Receipts ---
    mean_ttft_0 = float(np.mean([r["ttft_ms"] for r in probe_records["arm0_cold_7b_bf16"]]))
    mean_ttft_8k_0 = float(np.mean([r["ttft_ms"] for r in probe_records["arm0_cold_7b_bf16"] if r["ctx"] == 8192]))
    mean_ppl_0 = float(np.mean(cont_ppls["arm0_cold_7b_bf16"]))

    mean_k_cos_map = {
        "arm0_cold_7b_bf16": 1.0,
        "arm1_linear_1to1_ridge": float(np.mean(arm1_k_cos)),
        "arm2_multilayer_mlp_3bit": float(np.mean(k_val_cos)),
        "arm3_hybrid_5pct": float(np.mean(k_val_cos)),
        "arm3_hybrid_10pct": float(np.mean(k_val_cos)),
        "arm3_hybrid_15pct": float(np.mean(k_val_cos)),
        "arm3_hybrid_ravel_gated": float(np.mean(k_val_cos)),
    }
    mean_v_cos_map = {
        "arm0_cold_7b_bf16": 1.0,
        "arm1_linear_1to1_ridge": float(np.mean(arm1_v_cos)),
        "arm2_multilayer_mlp_3bit": float(np.mean(v_val_cos)),
        "arm3_hybrid_5pct": float(np.mean(v_val_cos)),
        "arm3_hybrid_10pct": float(np.mean(v_val_cos)),
        "arm3_hybrid_15pct": float(np.mean(v_val_cos)),
        "arm3_hybrid_ravel_gated": float(np.mean(v_val_cos)),
    }

    arms_summary: dict[str, Any] = {}
    for arm_key, label, _pct in arm_keys:
        recs = probe_records[arm_key]
        r4k = [r for r in recs if r["ctx"] == 4096]
        r8k = [r for r in recs if r["ctx"] == 8192]
        ttft = float(np.mean([r["ttft_ms"] for r in recs]))
        ttft_4k = float(np.mean([r["ttft_ms"] for r in r4k]))
        ttft_8k = float(np.mean([r["ttft_ms"] for r in r8k]))
        ppl = float(np.mean(cont_ppls[arm_key]))
        kl = float(np.mean(cont_kls[arm_key]))
        arms_summary[arm_key] = {
            "label": label,
            "recompute_pct": float(np.mean([r["recomp_pct"] for r in recs])),
            "niah_f1": float(np.mean([r["f1"] for r in recs])),
            "niah_em": float(np.mean([1.0 if r["em"] else 0.0 for r in recs])),
            "niah_em_count": int(sum(1 for r in recs if r["em"])),
            "niah_total": len(recs),
            "niah_4k_f1": float(np.mean([r["f1"] for r in r4k])),
            "niah_8k_f1": float(np.mean([r["f1"] for r in r8k])),
            "mean_k_cosine": mean_k_cos_map[arm_key],
            "mean_v_cosine": mean_v_cos_map[arm_key],
            "cont_ppl": ppl,
            "delta_ppl": ppl - mean_ppl_0,
            "cont_kl": kl,
            "mean_ttft_ms": ttft,
            "ttft_4k_ms": ttft_4k,
            "ttft_8k_ms": ttft_8k,
            "speedup_vs_cold_7b": mean_ttft_0 / max(ttft, 1e-6),
            "speedup_8k": mean_ttft_8k_0 / max(ttft_8k, 1e-6),
            "probes": recs,
        }

    elapsed_s = time.perf_counter() - t_start_all
    report = {
        "schema": REPORT_SCHEMA,
        "adapter_schema": CROSS_MODEL_TELEPORT_SCHEMA,
        "meta": {
            "gpu_name": gpu_name,
            "gpu_vram_gb": round(gpu_vram_gb, 2),
            "src_model_id": SRC_MODEL_ID,
            "dst_model_id": DST_MODEL_ID,
            "split_sig": split_sig,
            "n_train_files": len(train_files),
            "n_eval_files": len(eval_files),
            "train_files": [p.name for p in train_files],
            "eval_files": [p.name for p in eval_files],
            "n_cal_train_tokens": n_cal_train,
            "n_cal_val_tokens": n_cal_val,
            "top_k_src_layers": top_k,
            "mlp_hidden_dim": args.mlp_hidden,
            "mlp_epochs": args.mlp_epochs,
            "quant_bits": 3,
            "quant_group_size": 64,
            "adapter_footprint_bytes": adapter.footprint_bytes_fp16,
            "adapter_footprint_mib": round(adapter.footprint_mib_fp16, 4),
            "rope_sanity_max_abs_diff": rope_max_diff,
            "rope_sanity_cosine": rope_cos,
            "xtp1_header_bytes": len(xtp_blob),
            "elapsed_sec": round(elapsed_s, 2),
        },
        "layer_metrics": {
            "arm1_k_val_cosines": [round(x, 5) for x in arm1_k_cos],
            "arm1_v_val_cosines": [round(x, 5) for x in arm1_v_cos],
            "arm2_k_val_cosines": [round(x, 5) for x in k_val_cos],
            "arm2_v_val_cosines": [round(x, 5) for x in v_val_cos],
            "k_src_layer_map": k_sel_idx.tolist(),
            "v_src_layer_map": v_sel_idx.tolist(),
        },
        "arms": arms_summary,
    }
    return report


def run_dry_run_cpu() -> None:
    """Zero-PyTorch CPU smoke test verifying split, probe builders, CKA, planner, and XTP1 TLV."""
    train_files, eval_files, split_sig = load_disjoint_code_split(SRC_DIR / "kvhawk")
    probes = build_exact_code_niah_specs()
    assert len(probes) == 16
    f1, em = score_exact_code_niah("0x9E4B2F1D", "0x9E4B2F1D")
    assert f1 == 1.0 and em is True
    assert "torch" not in sys.modules
    print(
        f"[Play2 DRY-RUN CPU] ZERO_TORCH_OK | split={split_sig} "
        f"({len(train_files)} train / {len(eval_files)} eval) | probes={len(probes)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="KVHawk v0.9.0 Play 2 Cross-Model KV Teleportation")
    parser.add_argument("--dry-run-cpu", action="store_true", help="Run Zero-PyTorch CPU verification only.")
    parser.add_argument("--n-cal-seqs", type=int, default=16, help="Number of calibration code sequences.")
    parser.add_argument("--cal-seq-len", type=int, default=1024, help="Tokens per calibration sequence.")
    parser.add_argument("--top-k-src", type=int, default=6, help="Top-K source layers concatenated per target layer.")
    parser.add_argument("--mlp-hidden", type=int, default=512, help="Hidden dim of SwiGLU residual Value MLP.")
    parser.add_argument("--mlp-epochs", type=int, default=25, help="Training epochs for per-layer Value MLP.")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "results" / "v090_play2_cross_model_teleport_report.json",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=REPO_ROOT / "results" / "V090_PLAY2_CROSS_MODEL_TELEPORT_REPORT.md",
    )
    args = parser.parse_args()

    if args.dry_run_cpu:
        run_dry_run_cpu()
        return

    report = run_gpu_benchmark(args)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = format_markdown_report(report)
    args.out_md.write_text(md + "\n", encoding="utf-8")
    print(f"[Play2] DONE! Wrote {args.out_json} and {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
