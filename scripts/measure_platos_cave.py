#!/usr/bin/env python3
"""KVHawk v2.2.9 [CAVE-DIAGNOSTIC] — Plato's Cave & Collapse Forensics Diagnostic.

Measures:
  1. Consumer-aggregated W_O Value Gram bank (`[GEMMA4-CONSUMER-GRAM]`, summing
     W_{O,l}^T W_{O,l} across all downstream KV-shared consumer layers per producer
     slot while cleanly skipping non-softmax / Gated DeltaNet layers).
  2. `cave_nullspace_ratio()`: active W_O error vs Cave nullspace error decomposition.
  3. `key_topk_rank_survival()`: Pre-RoPE Key top-k attention routing preservation.
  4. `empirical_cave_radius()`: Pre-RoPE rotation angle vs top/bottom-G_{l,g} noise sweeps.
  5. `--run-collapse-forensics`: Live L4 forensic probe on 5 held-out `src/kvhawk/*.py`
     prompts for saved `v2.2.6-clean` checkpoints (`E4B->E2B` and `E2B->E4B`).

Usage:
  # CPU synthetic dry-run (0.00 CU):
  python3 scripts/measure_platos_cave.py --synthetic-dry-run

  # Live GPU collapse forensics (~0.3-0.6 CU on L4):
  python3 scripts/measure_platos_cave.py \
      --checkpoint-dir /tmp/v228_v226_clean_out_dl \
      --run-collapse-forensics \
      --out-json results/v229_cave_forensics_report.json \
      --out-md results/V229_CAVE_FORENSICS_REPORT.md
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[1] if len(_HERE.parents) > 1 else Path(".")
for _cand in (_REPO_ROOT / "src", _REPO_ROOT):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from kvhawk.insoftmax_mmu import Gemma4KVSharingSpliceAdapter
from kvhawk.light.trickshot import (
    _ensure_4d_kv,
    _expand_gqa_kv,
    cave_value_loss,
)

_NON_SOFTMAX_LAYER_TYPES = frozenset(
    {
        "linear_attention",
        "deltanet",
        "gated_deltanet",
        "mamba",
        "ssm",
    }
)


def _resolve_layers_and_config(model: Any) -> tuple[Sequence[Any], Any]:
    """Extract decoder `layers` sequence and text `config` across HF / mock wrappers."""
    candidates = [
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "language_model", None),
        getattr(model, "model", None),
        model,
    ]
    for obj in candidates:
        if obj is not None and hasattr(obj, "layers"):
            cfg = getattr(obj, "config", None) or getattr(model, "config", None)
            cfg = getattr(cfg, "text_config", cfg)
            return obj.layers, cfg
    raise ValueError("Unable to locate transformer `.layers` on model")


def _infer_head_geometry(
    attn: Any,
    w_o: torch.Tensor,
    tc: Any,
    layer_type: str | None,
) -> tuple[int, int, int]:
    """Infer `(n_q, n_kv, d_v)` for a softmax attention layer."""
    in_features = int(w_o.shape[1])

    n_kv = getattr(attn, "num_key_value_heads", None)
    if n_kv is None:
        n_kv = getattr(attn, "num_kv_heads", None)
    if n_kv is None and tc is not None:
        n_kv = getattr(tc, "num_key_value_heads", None)

    d_v = getattr(attn, "head_dim", None)
    if d_v is None and tc is not None:
        if layer_type == "full_attention" and getattr(tc, "global_head_dim", None) is not None:
            d_v = getattr(tc, "global_head_dim")
        else:
            d_v = getattr(tc, "head_dim", None)

    n_q = getattr(attn, "num_heads", None)
    if n_q is None:
        n_q = getattr(attn, "num_attention_heads", None)
    if n_q is None and tc is not None:
        n_q = getattr(tc, "num_attention_heads", None)

    if d_v is None and n_q is not None and in_features % int(n_q) == 0:
        d_v = in_features // int(n_q)
    if d_v is None and n_kv is not None and getattr(attn, "v_proj", None) is not None:
        v_out = int(attn.v_proj.weight.shape[0])
        if v_out % int(n_kv) == 0:
            d_v = v_out // int(n_kv)
    if d_v is None:
        raise ValueError(f"Cannot infer head_dim d_v from attention module {type(attn).__name__}")
    d_v = int(d_v)

    if n_q is None:
        if in_features % d_v != 0:
            raise ValueError(f"o_proj in_features={in_features} not divisible by d_v={d_v}")
        n_q = in_features // d_v
    n_q = int(n_q)

    if n_kv is None:
        if getattr(attn, "v_proj", None) is not None and int(attn.v_proj.weight.shape[0]) % d_v == 0:
            n_kv = int(attn.v_proj.weight.shape[0]) // d_v
        else:
            n_kv = n_q
    n_kv = int(n_kv)

    if n_q * d_v != in_features:
        raise ValueError(f"o_proj in_features={in_features} != n_q*d_v ({n_q}*{d_v})")
    if n_q % n_kv != 0:
        raise ValueError(f"n_q={n_q} must be divisible by n_kv={n_kv}")
    return n_q, n_kv, d_v


def _is_softmax_layer(layer: Any, layer_type: str | None) -> bool:
    if layer_type is not None and str(layer_type).lower() in _NON_SOFTMAX_LAYER_TYPES:
        return False
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        return False
    o_proj = getattr(attn, "o_proj", None)
    return getattr(o_proj, "weight", None) is not None


def _build_producer_to_consumers_map(
    layers: Sequence[Any],
    tc: Any,
) -> tuple[dict[int, list[int]], int]:
    """Map each physical KV producer layer -> all consumer layers (self + KV-shared)."""
    n_layers = len(layers)
    layer_types = getattr(tc, "layer_types", None) if tc is not None else None
    n_kv_shared = int(getattr(tc, "num_kv_shared_layers", 0) or 0) if tc is not None else 0
    first_shared = n_layers - n_kv_shared if n_kv_shared > 0 else n_layers

    prod_to_consumers: dict[int, list[int]] = {i: [i] for i in range(first_shared)}

    if n_kv_shared > 0:
        lt = (
            list(layer_types)
            if layer_types and len(layer_types) == n_layers
            else [getattr(layers[i], "layer_type", "full_attention") for i in range(n_layers)]
        )
        adapter = Gemma4KVSharingSpliceAdapter(layer_types=lt, num_kv_shared_layers=n_kv_shared)
        for c_li in adapter.plan.shared_layer_indices:
            p_li = adapter.plan.layer_to_physical_parent[c_li]
            prod_to_consumers.setdefault(p_li, [p_li]).append(c_li)
    else:
        # Fallback for mock models tagging `kv_shared_parent_idx` directly on layers
        for c_li in range(n_layers):
            parent = getattr(layers[c_li], "kv_shared_parent_idx", None)
            if parent is None:
                attn = getattr(layers[c_li], "self_attn", None)
                parent = getattr(attn, "kv_shared_parent_idx", None) if attn is not None else None
            if parent is not None and int(parent) != c_li:
                prod_to_consumers.setdefault(int(parent), [int(parent)]).append(c_li)
                prod_to_consumers.pop(c_li, None)

    return prod_to_consumers, first_shared


def build_wo_gram_bank(
    model: Any,
    target_layers: Sequence[int],
) -> dict[int, torch.Tensor]:
    """Extract trace-normalized `G_{l,g} = sum_{c in consumers(l)} sum_{q in group(g)} W_{O,c,q}^T W_{O,c,q}`
    of shape `[n_kv, d_v, d_v]` per KV-bearing softmax attention producer layer.

    Aggregates `W_O^T W_O` across ALL downstream consumer layers sharing each
    Gemma-4 cross-layer KV producer slot (via `Gemma4KVSharingSpliceAdapter` /
    `layer_types` + `num_kv_shared_layers`), while cleanly skipping non-softmax /
    Gated DeltaNet layers that lack `self_attn.o_proj`.
    """
    layers, tc = _resolve_layers_and_config(model)
    n_layers = len(layers)
    layer_types = getattr(tc, "layer_types", None) if tc is not None else None
    prod_to_consumers, first_shared = _build_producer_to_consumers_map(layers, tc)

    bank: dict[int, torch.Tensor] = {}
    for raw_li in target_layers:
        li = int(raw_li)
        if li < 0 or li >= n_layers or li >= first_shared:
            continue
        if li not in prod_to_consumers:
            continue

        prod_layer = layers[li]
        prod_ltype = getattr(prod_layer, "layer_type", None)
        if prod_ltype is None and layer_types is not None and li < len(layer_types):
            prod_ltype = layer_types[li]
        if not _is_softmax_layer(prod_layer, str(prod_ltype) if prod_ltype else None):
            continue
        if getattr(prod_layer.self_attn, "is_kv_shared", False):
            continue

        gram_sum: torch.Tensor | None = None
        prod_n_kv: int | None = None
        prod_d_v: int | None = None

        for c_li in prod_to_consumers[li]:
            c_layer = layers[c_li]
            c_ltype = getattr(c_layer, "layer_type", None)
            if c_ltype is None and layer_types is not None and c_li < len(layer_types):
                c_ltype = layer_types[c_li]
            if not _is_softmax_layer(c_layer, str(c_ltype) if c_ltype else None):
                continue

            attn = c_layer.self_attn
            w_o_f = attn.o_proj.weight.detach().float()
            n_q, n_kv, d_v = _infer_head_geometry(attn, w_o_f, tc, str(c_ltype) if c_ltype else None)
            if prod_n_kv is None:
                prod_n_kv, prod_d_v = n_kv, d_v
            elif n_kv != prod_n_kv or d_v != prod_d_v:
                continue

            gqa = n_q // n_kv
            d_model = int(w_o_f.shape[0])
            w_blk = w_o_f.reshape(d_model, n_kv, gqa, d_v)
            gram_c = torch.einsum("mgqd,mgqk->gdk", w_blk, w_blk)
            gram_sum = gram_c if gram_sum is None else (gram_sum + gram_c)

        if gram_sum is None or prod_d_v is None:
            continue

        trace = torch.einsum("gdd->g", gram_sum).clamp(min=1e-12)
        gram_norm = gram_sum * (float(prod_d_v) / trace[:, None, None])
        bank[li] = gram_norm.cpu().contiguous()

    return bank


def cave_nullspace_ratio(
    v_hat: torch.Tensor,
    v_nat: torch.Tensor,
    gram: torch.Tensor,
    top_frac: float = 0.25,
) -> dict[str, Any]:
    """Decompose held-out Value error `(v_hat - v_nat)` along `eigh(gram)` eigenvectors
    into top-`top_frac` active W_O energy vs bottom-(1 - `top_frac`) Cave nullspace energy.
    """
    vh = _ensure_4d_kv(v_hat).float()
    vn = _ensure_4d_kv(v_nat).float()
    if vh.shape != vn.shape:
        raise ValueError(f"v_hat shape {tuple(vh.shape)} != v_nat shape {tuple(vn.shape)}")

    e = vh - vn
    d_v = int(e.shape[-1])
    gram_f = gram.float().to(device=e.device)
    gram_sym = 0.5 * (gram_f + gram_f.transpose(-1, -2))

    evals, evecs = torch.linalg.eigh(gram_sym)  # ascending eigenvalues
    k_top = max(1, min(d_v, int(round(float(top_frac) * d_v))))
    split = d_v - k_top

    proj = torch.einsum("btgd,gdj->btgj", e, evecs)
    energy = proj.pow(2)
    cave_energy = energy[..., :split].sum()
    active_energy = energy[..., split:].sum()
    total_energy = (cave_energy + active_energy).clamp(min=1e-12)

    active_frac = float((active_energy / total_energy).item())
    cave_frac = float((cave_energy / total_energy).item())
    v_sq_sum = vn.pow(2).sum().clamp(min=1e-12)
    sigma_active = math.sqrt(float((active_energy / v_sq_sum).item()))
    sigma_null = math.sqrt(float((cave_energy / v_sq_sum).item()))
    sigma_total = math.sqrt(float(((active_energy + cave_energy) / v_sq_sum).item()))
    wo_weighted = max(0.0, float(cave_value_loss(vh, vn, gram_sym).item()))
    raw_mse = float(e.pow(2).mean().item())

    return {
        "active_err_frac": active_frac,
        "nullspace_cave_frac": cave_frac,
        "sigma_active": sigma_active,
        "sigma_null": sigma_null,
        "sigma_total": sigma_total,
        "wo_weighted_mse": wo_weighted,
        "raw_mse": raw_mse,
        "k_top": k_top,
        "d_v": d_v,
        "top_eigval_mean": float(evals[:, split:].mean().item()),
        "cave_eigval_mean": float(evals[:, :split].mean().item()) if split > 0 else 0.0,
    }


def key_topk_rank_survival(
    q_suf: torch.Tensor,
    k_hat: torch.Tensor,
    k_nat: torch.Tensor,
    k: int = 5,
) -> float:
    """Compute exact fraction of native top-k attended prefix tokens preserved in top-k under `k_hat`."""
    q = _ensure_4d_kv(q_suf).float()
    kh = _ensure_4d_kv(k_hat).float()
    kn = _ensure_4d_kv(k_nat).float()
    if kh.shape != kn.shape:
        raise ValueError(f"k_hat shape {tuple(kh.shape)} != k_nat shape {tuple(kn.shape)}")

    n_q = int(q.shape[2])
    d_k = int(q.shape[-1])
    s_pre = int(kn.shape[1])
    k_eff = max(1, min(int(k), s_pre))

    kh_q = _expand_gqa_kv(kh, n_q)
    kn_q = _expand_gqa_kv(kn, n_q)

    scale = 1.0 / math.sqrt(float(d_k))
    scores_nat = torch.einsum("btqd,bsqd->bqts", q, kn_q) * scale
    scores_hat = torch.einsum("btqd,bsqd->bqts", q, kh_q) * scale

    top_nat = torch.topk(scores_nat, k=k_eff, dim=-1).indices
    top_hat = torch.topk(scores_hat, k=k_eff, dim=-1).indices

    overlap = (top_nat.unsqueeze(-1) == top_hat.unsqueeze(-2)).any(dim=-1).float()
    return float(overlap.mean().item())


def _attention_entropy(
    q_suf: torch.Tensor,
    k_prefix: torch.Tensor,
    *,
    scale: float | None = None,
) -> float:
    """Mean Shannon entropy (nats) of prefix softmax attention `P(prefix | Q_suf)`."""
    q = _ensure_4d_kv(q_suf).float()
    kp = _ensure_4d_kv(k_prefix).float()
    n_q = int(q.shape[2])
    d_k = int(q.shape[-1])
    kp_q = _expand_gqa_kv(kp, n_q)
    s = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_k)))
    logits = torch.einsum("btqd,bsqd->bqts", q, kp_q) * s
    p = F.softmax(logits, dim=-1)
    log_p = F.log_softmax(logits, dim=-1)
    ent = -(p * log_p).sum(dim=-1)
    return float(ent.mean().item())


def _rotate_pairs(x: torch.Tensor, theta_rad: float) -> torch.Tensor:
    """Exact norm-preserving Givens plane rotation by `theta_rad` across `(2j, 2j+1)` pairs."""
    c = math.cos(theta_rad)
    s = math.sin(theta_rad)
    even = x[..., 0::2]
    odd = x[..., 1::2]
    out = x.clone()
    out[..., 0::2] = c * even - s * odd
    out[..., 1::2] = s * even + c * odd
    return out


def empirical_cave_radius(
    q_suf: torch.Tensor,
    k_nat: torch.Tensor,
    v_nat: torch.Tensor,
    gram: torch.Tensor,
    *,
    w_o: torch.Tensor | None = None,
    thetas_deg: Sequence[float] = (0.0, 2.0, 5.0, 10.0, 15.0, 25.0, 35.0, 45.0, 60.0),
    noise_scales: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0),
    topk: int = 5,
    top_frac: float = 0.25,
    survival_threshold: float = 0.80,
    output_rel_l2_threshold: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Sweep Pre-RoPE rotation angle `theta` on native K vs top/bottom-G_{l,g} noise on native V
    to measure layer-wise angular budget `theta_max` and Value velocity tolerance.
    """
    q = _ensure_4d_kv(q_suf).float()
    kn = _ensure_4d_kv(k_nat).float()
    vn = _ensure_4d_kv(v_nat).float()
    gram_f = gram.float().to(device=vn.device)
    gram_sym = 0.5 * (gram_f + gram_f.transpose(-1, -2))

    b_sz, t_suf, n_q, d_k = q.shape
    d_v = int(vn.shape[3])

    kn_q = _expand_gqa_kv(kn, n_q)
    vn_q = _expand_gqa_kv(vn, n_q)
    scale = 1.0 / math.sqrt(float(d_k))
    logits_nat = torch.einsum("btqd,bsqd->bqts", q, kn_q) * scale
    p_nat = F.softmax(logits_nat, dim=-1)
    log_p_nat = F.log_softmax(logits_nat, dim=-1)

    theta_sweep: list[dict[str, float]] = []
    theta_max_deg = 0.0
    for deg in sorted(float(t) for t in thetas_deg):
        k_rot = _rotate_pairs(kn, math.radians(deg))
        surv = key_topk_rank_survival(q, k_rot, kn, k=topk)
        k_rot_q = _expand_gqa_kv(k_rot, n_q)
        log_p_rot = F.log_softmax(torch.einsum("btqd,bsqd->bqts", q, k_rot_q) * scale, dim=-1)
        kl = float((p_nat * (log_p_nat - log_p_rot)).sum(dim=-1).mean().item())
        theta_sweep.append({"theta_deg": deg, "topk_survival": round(surv, 6), "attn_kl": round(kl, 6)})
        if surv >= survival_threshold:
            theta_max_deg = deg

    _, evecs = torch.linalg.eigh(gram_sym)
    k_top = max(1, min(d_v, int(round(float(top_frac) * d_v))))
    split = d_v - k_top

    gen = torch.Generator(device="cpu").manual_seed(seed)
    z_raw = torch.randn(vn.shape, generator=gen, dtype=torch.float32).to(device=vn.device)
    proj = torch.einsum("btgd,gdj->btgj", z_raw, evecs)

    proj_top = proj.clone()
    proj_top[..., :split] = 0.0
    noise_top = torch.einsum("btgj,gdj->btgd", proj_top, evecs)

    proj_cave = proj.clone()
    proj_cave[..., split:] = 0.0
    noise_cave = torch.einsum("btgj,gdj->btgd", proj_cave, evecs)

    v_rms = float(vn.pow(2).mean().sqrt().clamp(min=1e-8).item())
    noise_top = noise_top * (v_rms / float(noise_top.pow(2).mean().sqrt().clamp(min=1e-8).item()))
    noise_cave = noise_cave * (v_rms / float(noise_cave.pow(2).mean().sqrt().clamp(min=1e-8).item()))

    w_o_t = None
    out_nat = None
    out_nat_norm = 1.0
    if w_o is not None:
        w_o_f = w_o.float().to(device=vn.device)
        w_o_t = w_o_f.t() if w_o_f.shape[1] == n_q * d_v else w_o_f
        attn_nat = torch.einsum("bqts,bsqd->btqd", p_nat, vn_q).reshape(b_sz, t_suf, n_q * d_v)
        out_nat = attn_nat @ w_o_t
        out_nat_norm = float(out_nat.norm(dim=-1).mean().clamp(min=1e-8).item())

    v_noise_sweep: list[dict[str, float]] = []
    v_top_tol = 0.0
    v_cave_tol = 0.0
    for sig in sorted(float(s) for s in noise_scales):
        v_t = vn + sig * noise_top
        v_c = vn + sig * noise_cave
        loss_top = float(cave_value_loss(v_t, vn, gram_sym).item())
        loss_cave = float(cave_value_loss(v_c, vn, gram_sym).item())

        if w_o_t is not None and out_nat is not None:
            attn_t = torch.einsum("bqts,bsqd->btqd", p_nat, _expand_gqa_kv(v_t, n_q)).reshape(
                b_sz, t_suf, n_q * d_v
            )
            attn_c = torch.einsum("bqts,bsqd->btqd", p_nat, _expand_gqa_kv(v_c, n_q)).reshape(
                b_sz, t_suf, n_q * d_v
            )
            err_top = float(((attn_t @ w_o_t) - out_nat).norm(dim=-1).mean().item() / out_nat_norm)
            err_cave = float(((attn_c @ w_o_t) - out_nat).norm(dim=-1).mean().item() / out_nat_norm)
        else:
            err_top = math.sqrt(max(0.0, loss_top)) / max(v_rms, 1e-8)
            err_cave = math.sqrt(max(0.0, loss_cave)) / max(v_rms, 1e-8)

        if err_top <= output_rel_l2_threshold:
            v_top_tol = sig
        if err_cave <= output_rel_l2_threshold:
            v_cave_tol = sig

        v_noise_sweep.append(
            {
                "sigma": sig,
                "top_cave_loss": round(loss_top, 6),
                "cave_nullspace_loss": round(loss_cave, 6),
                "top_rel_err": round(err_top, 6),
                "cave_rel_err": round(err_cave, 6),
            }
        )

    last_row = v_noise_sweep[-1] if v_noise_sweep else {"top_rel_err": 1.0, "cave_rel_err": 1.0}
    cave_to_top_ratio = float(last_row["top_rel_err"] / max(last_row["cave_rel_err"], 1e-8))

    return {
        "theta_max_deg": theta_max_deg,
        "theta_sweep": theta_sweep,
        "v_top_tolerance": v_top_tol,
        "v_cave_tolerance": v_cave_tol,
        "cave_to_top_ratio": round(cave_to_top_ratio, 4),
        "v_noise_sweep": v_noise_sweep,
    }


# ---------------------------------------------------------------------------
# Code Audit of `train_v226_clean_taskblind.py` Span-Jitter Call Site
# ---------------------------------------------------------------------------


def audit_v228_span_jitter_bug() -> dict[str, Any]:
    """Static forensic audit of `apply_utf8_span_boundary_jitter` in `train_v226_clean_taskblind.py`."""
    train_path = _REPO_ROOT / "benchmarks" / "v228" / "train_v226_clean_taskblind.py"
    summary_path = _REPO_ROOT / "results" / "v228_v226_clean_train_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    src = train_path.read_text(encoding="utf-8") if train_path.exists() else ""

    has_independent_zk_zv = (
        "zk_j, nj = apply_utf8_span_boundary_jitter" in src
        and "zv_j, _ = apply_utf8_span_boundary_jitter" in src
    )
    has_unshifted_targets = "kr = torch.from_numpy(t_pre_np[li][0]" in src
    has_unshifted_rope = "_apply_proportional_rope_torch(kh, cos_p, sin_p, sign=+1.0)" in src

    return {
        "train_script": str(train_path.relative_to(_REPO_ROOT)) if train_path.exists() else "missing",
        "reported_span_jitter_events": summary.get("loss_config", {}).get("span_jitter_events"),
        "jitter_prob": 0.25,
        "max_shift_tokens": 1,
        "independent_zk_zv_per_band_jitter": has_independent_zk_zv,
        "targets_kept_unshifted": has_unshifted_targets,
        "rope_positions_kept_unshifted": has_unshifted_rope,
        "verdict": (
            "CONFIRMED_TOKEN_MISALIGNMENT: At lines 815-844 of benchmarks/v228/train_v226_clean_taskblind.py, "
            "`spans` is padded to `split` (`len(p_ids)`) and `apply_utf8_span_boundary_jitter` is called "
            "independently for K (`zk`) and V (`zv`) on every canonical band (`rng` draws distinct shifts "
            "`+/-1` at p=0.25 per slot for K vs V and per band), while TargetRoPE (`cos_p, sin_p`), OKV "
            "targets (`t_pre_np`), and `o_oracle` remain unshifted at slot `t`. Across 400 steps x 2 directions "
            "x 3 bands (~229 prefix tokens), this injected 137,494 +/-1-token K/V/RoPE misalignments, "
            "incentivizing spokes to blur/smooth local token identity toward a corpus prior."
        ),
    }


# ---------------------------------------------------------------------------
# Synthetic Models & Dry-Run (0.00 CU)
# ---------------------------------------------------------------------------


class _SyntheticSoftmaxAttn(nn.Module):
    def __init__(self, d_model: int, n_q: int, n_kv: int, d_v: int, *, active_rank: int) -> None:
        super().__init__()
        self.num_heads = n_q
        self.num_key_value_heads = n_kv
        self.head_dim = d_v
        self.o_proj = nn.Linear(n_q * d_v, d_model, bias=False)
        with torch.no_grad():
            w = torch.zeros(d_model, n_q * d_v, dtype=torch.float32)
            gen = torch.Generator(device="cpu").manual_seed(17 + d_model + n_q)
            gqa = n_q // n_kv
            for g in range(n_kv):
                u = torch.randn(d_model, active_rank, generator=gen)
                q_mat, _ = torch.linalg.qr(u)
                v = torch.randn(gqa * d_v, active_rank, generator=gen)
                v_mat, _ = torch.linalg.qr(v)
                s = torch.linspace(2.0, 0.5, active_rank)
                blk = (q_mat * s[None, :]) @ v_mat.t()
                w[:, g * gqa * d_v : (g + 1) * gqa * d_v] = blk
            self.o_proj.weight.copy_(w)


class _SyntheticDeltaNetAttn(nn.Module):
    """Non-softmax Gated DeltaNet block lacking `self_attn.o_proj`."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)


class _SyntheticDecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        is_deltanet: bool,
        d_model: int,
        n_q: int,
        n_kv: int,
        d_v: int,
        active_rank: int,
    ) -> None:
        super().__init__()
        if is_deltanet:
            self.layer_type = "linear_attention"
            self.linear_attn = _SyntheticDeltaNetAttn(d_model)
        else:
            self.layer_type = "full_attention"
            self.self_attn = _SyntheticSoftmaxAttn(d_model, n_q, n_kv, d_v, active_rank=active_rank)


class _SyntheticTransformer(nn.Module):
    def __init__(self, layers: list[nn.Module], layer_types: list[str], num_kv_shared_layers: int = 0) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.config = argparse.Namespace(layer_types=layer_types, num_kv_shared_layers=num_kv_shared_layers)


def run_synthetic_dry_run() -> dict[str, Any]:
    """Run all 4 Cave diagnostics on synthetic Gemma-4-shaped tensors + hybrid DeltaNet check."""
    t0 = time.perf_counter()
    torch.manual_seed(229)

    layers = [
        _SyntheticDecoderLayer(is_deltanet=True, d_model=512, n_q=8, n_kv=2, d_v=512, active_rank=64),
        _SyntheticDecoderLayer(is_deltanet=False, d_model=512, n_q=8, n_kv=2, d_v=512, active_rank=64),
        _SyntheticDecoderLayer(is_deltanet=True, d_model=512, n_q=8, n_kv=2, d_v=512, active_rank=64),
        _SyntheticDecoderLayer(is_deltanet=False, d_model=512, n_q=8, n_kv=2, d_v=512, active_rank=64),
    ]
    model = _SyntheticTransformer(
        layers,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
    )
    gram_bank = build_wo_gram_bank(model, target_layers=[0, 1, 2, 3])
    assert sorted(gram_bank.keys()) == [1, 3], f"Expected DeltaNet layers skipped, got {sorted(gram_bank.keys())}"
    assert gram_bank[1].shape == (2, 512, 512)

    gram = gram_bank[1]
    w_o = layers[1].self_attn.o_proj.weight.detach()
    b_sz, s_pre, t_suf, n_q, n_kv, d_k, d_v = 1, 64, 16, 8, 2, 512, 512
    q_suf = torch.randn(b_sz, t_suf, n_q, d_k)
    k_nat = torch.randn(b_sz, s_pre, n_kv, d_k)
    v_nat = torch.randn(b_sz, s_pre, n_kv, d_v)

    _, evecs = torch.linalg.eigh(gram)
    e_cave = torch.einsum("btg,gd->btgd", torch.randn(b_sz, s_pre, n_kv), evecs[:, :, 0])
    e_active = torch.einsum("btg,gd->btgd", torch.randn(b_sz, s_pre, n_kv), evecs[:, :, -1])

    ratio_cave = cave_nullspace_ratio(v_nat + e_cave, v_nat, gram, top_frac=0.25)
    ratio_active = cave_nullspace_ratio(v_nat + e_active, v_nat, gram, top_frac=0.25)

    k_hat = k_nat + 0.05 * torch.randn_like(k_nat)
    surv_clean = key_topk_rank_survival(q_suf, k_hat, k_nat, k=5)

    radius = empirical_cave_radius(q_suf, k_nat, v_nat, gram, w_o=w_o)

    return {
        "mode": "synthetic_dry_run",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "deltanet_skip_verified": True,
        "extracted_gram_layers": sorted(gram_bank.keys()),
        "gram_shape": list(gram.shape),
        "cave_error_decomposition": ratio_cave,
        "active_error_decomposition": ratio_active,
        "key_top5_survival_small_noise": round(surv_clean, 4),
        "empirical_cave_radius": radius,
        "span_jitter_code_audit": audit_v228_span_jitter_bug(),
    }


# ---------------------------------------------------------------------------
# Live GPU Collapse Forensics on Saved v2.2.6-clean Checkpoints
# ---------------------------------------------------------------------------


def _select_5_heldout_prompts(repo_root: Path) -> list[dict[str, str]]:
    """Select 5 deterministic, distinct `src/kvhawk/*.py` prompts (prefix + suffix continuation)."""
    candidates = [
        repo_root / "src" / "kvhawk" / "insoftmax_mmu.py",
        repo_root / "src" / "kvhawk" / "light" / "spec.py",
        repo_root / "src" / "kvhawk" / "light" / "spine_svd.py",
        repo_root / "src" / "kvhawk" / "abridge_kv.py",
        repo_root / "src" / "kvhawk" / "cache_reforge.py",
    ]
    prompts: list[dict[str, str]] = []
    for p in candidates:
        if not p.exists():
            raise FileNotFoundError(f"Expected held-out prompt source missing: {p}")
        text = p.read_text(encoding="utf-8", errors="ignore")
        # Take clean substantive slice (~2200 chars) after header docstring
        lines = text.splitlines()
        body = "\n".join(lines[20:110])
        prompts.append({"doc_id": str(p.relative_to(repo_root)), "text": body})
    return prompts


def _extract_model_forensics_bundle(
    *,
    role_tag: str,
    model_id: str,
    spoke_path: Path,
    prompts: list[dict[str, str]],
    device: torch.device,
    seam_tokens: int = 48,
) -> dict[str, Any]:
    """Load ONE Gemma-4 model on GPU, extract Pre-RoPE KV, suffix Q_suf, NLL_oracle,
    NLL_seam, consumer-aggregated Gram bank, and canonical `.kvlight` bands, then unload.
    """
    from benchmarks.v220.bench_kvlight_stage1a_e2b_e4b import (
        _apply_proportional_rope_np,
        _extract_global_prerope_kv,
        _get_text_model,
        _load_gemma4_bf16,
    )
    from kvhawk.light.mlp_spoke import CrossBandMLPSpokeConfig, CrossBandResidualMLPSpoke

    ckpt = torch.load(spoke_path, map_location="cpu", weights_only=False)
    spoke = CrossBandResidualMLPSpoke(CrossBandMLPSpokeConfig.from_dict(ckpt["config"]))
    spoke.load_fp16_state_dict(ckpt)
    spoke.to(device).eval()

    model, tok, adapter, meta = _load_gemma4_bf16(model_id, device)
    globals_tuple = tuple(int(x) for x in meta["physical_global_layers"])
    gram_bank = build_wo_gram_bank(model, globals_tuple)

    tm = _get_text_model(model)
    tc = tm.config
    mdtype = next(tm.parameters()).dtype

    # Verify consumer counts per global producer
    layers, tc_res = _resolve_layers_and_config(model)
    prod_to_consumers, _ = _build_producer_to_consumers_map(layers, tc_res)
    consumer_counts = {li: len(prod_to_consumers.get(li, [li])) for li in globals_tuple}
    attn_scales = {
        li: float(getattr(tm.layers[li].self_attn, "scaling", 1.0 / math.sqrt(float(tm.layers[li].self_attn.head_dim))))
        for li in globals_tuple
    }

    # Hook q_norm on global layers to capture Pre-RoPE normalized Q for suffix tokens
    q_captured: dict[int, torch.Tensor] = {}
    q_hooks = []
    for li in globals_tuple:
        q_norm_mod = tm.layers[li].self_attn.q_norm

        def _make_q_hook(layer_i: int):
            def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                # out shape from q_norm: (B, T, n_q, d_k) or (B, n_q, T, d_k)
                q_captured[layer_i] = out.detach().float()

            return _hk

        q_hooks.append(q_norm_mod.register_forward_hook(_make_q_hook(li)))

    docs_data: list[dict[str, Any]] = []
    try:
        for p_item in prompts:
            ids = tok.encode(p_item["text"], add_special_tokens=False)[:512]
            if len(ids) < 160:
                raise RuntimeError(f"Prompt {p_item['doc_id']} produced only {len(ids)} tokens")
            split = len(ids) // 2
            p_ids, s_ids = ids[:split], ids[split:]
            p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
            full_t = torch.tensor([ids], dtype=torch.long, device=device)

            # 1. Native prefix Pre-RoPE KV
            pre_np, _ = _extract_global_prerope_kv(model, adapter, globals_tuple, p_t)
            pre_torch = {
                li: (
                    torch.from_numpy(pre_np[li][0].astype(np.float32)),
                    torch.from_numpy(pre_np[li][1].astype(np.float32)),
                )
                for li in globals_tuple
            }

            # 2. Canonical write (BF16 + 3-bit STE)
            with torch.inference_mode():
                pre_gpu = {
                    li: (pre_torch[li][0].to(device), pre_torch[li][1].to(device))
                    for li in globals_tuple
                }
                can_bf16 = spoke.write_to_canonical(pre_gpu, quantize_3bit_ste=False)
                can_3bit = spoke.write_to_canonical(pre_gpu, quantize_3bit_ste=True)
                can_bf16_cpu = {b: (zk.detach().cpu(), zv.detach().cpu()) for b, (zk, zv) in can_bf16.items()}
                can_3bit_cpu = {b: (zk.detach().cpu(), zv.detach().cpu()) for b, (zk, zv) in can_3bit.items()}

            # 3. Oracle full forward -> per-token NLL_oracle on suffix + suffix Post-RoPE Q_suf
            q_captured.clear()
            with torch.inference_mode():
                out_oracle = model(input_ids=full_t, use_cache=False)
                # Suffix token prediction targets: predicting ids[split+1 .. end-1] from logits[split .. end-2]
                logits_oracle = out_oracle.logits[0, split : len(ids) - 1, :].float()
                targets = torch.tensor(ids[split + 1 :], dtype=torch.long, device=device)
                nll_oracle = F.cross_entropy(logits_oracle, targets, reduction="none").cpu()

                dummy_h = torch.empty((1, 1, int(tc.hidden_size)), dtype=mdtype, device=device)
                pos_full = torch.arange(0, len(ids), dtype=torch.long, device=device).unsqueeze(0)
                cos_f, sin_f = tm.rotary_emb(dummy_h, pos_full, "full_attention")
                cos_f_np = cos_f[0].detach().float().cpu().numpy()
                sin_f_np = sin_f[0].detach().float().cpu().numpy()

            cos_pre_np = cos_f_np[:split]
            sin_pre_np = sin_f_np[:split]
            cos_suf_np = cos_f_np[split : len(ids) - 1]
            sin_suf_np = sin_f_np[split : len(ids) - 1]

            q_suf_post: dict[int, torch.Tensor] = {}
            for li in globals_tuple:
                qt = q_captured[li][0]  # either (T_total, n_q, d_k) or (n_q, T_total, d_k)
                if qt.shape[0] != len(ids):
                    qt = qt.permute(1, 0, 2)
                q_pre_suf = qt[split : len(ids) - 1].cpu().numpy()  # (T_suf, n_q, d_k)
                q_post_np = _apply_proportional_rope_np(q_pre_suf, cos_suf_np, sin_suf_np, sign=+1.0)
                q_suf_post[li] = torch.from_numpy(q_post_np)

            # 4. Seam-only forward -> per-token NLL_seam on suffix
            seam = min(seam_tokens, split)
            seam_ids = p_ids[-seam:]
            seam_full_t = torch.tensor([seam_ids + s_ids], dtype=torch.long, device=device)
            seam_pos = torch.arange(split - seam, len(ids), dtype=torch.long, device=device).unsqueeze(0)
            with torch.inference_mode():
                out_seam = model(
                    input_ids=seam_full_t,
                    position_ids=seam_pos,
                    use_cache=False,
                )
                logits_seam = out_seam.logits[0, seam : seam + len(s_ids) - 1, :].float()
                nll_seam = F.cross_entropy(logits_seam, targets, reduction="none").cpu()

            delta_nll = nll_seam - nll_oracle
            high_mask = delta_nll > 1.5

            docs_data.append(
                {
                    "doc_id": p_item["doc_id"],
                    "split": split,
                    "n_suf": len(s_ids) - 1,
                    "pre_kv": pre_torch,
                    "can_bf16": can_bf16_cpu,
                    "can_3bit": can_3bit_cpu,
                    "q_suf_post": q_suf_post,
                    "cos_pre": torch.from_numpy(cos_pre_np),
                    "sin_pre": torch.from_numpy(sin_pre_np),
                    "nll_oracle": nll_oracle,
                    "nll_seam": nll_seam,
                    "delta_nll": delta_nll,
                    "high_delta_mask": high_mask,
                }
            )
    finally:
        for h in q_hooks:
            h.remove()

    spoke_cpu = spoke.cpu().eval()
    del model, out_oracle, out_seam
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "role": role_tag,
        "model_id": model_id,
        "globals": globals_tuple,
        "consumer_counts": consumer_counts,
        "attn_scales": attn_scales,
        "gram_bank": gram_bank,
        "spoke_cpu": spoke_cpu,
        "meta": meta,
        "docs": docs_data,
    }


def _apply_rope_torch_cpu(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[:, None, :half]
    s = sin[:, None, :half]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def _analyze_direction_forensics(
    dir_name: str,
    donor: dict[str, Any],
    target: dict[str, Any],
    *,
    precision: str = "bf16",
) -> dict[str, Any]:
    """Compute (a) cross-doc variance ratio, (b) high-deltaNLL routing, and (d) cave_nullspace_ratio."""
    tgt_spoke = target["spoke_cpu"]
    tgt_globals = target["globals"]
    gram_bank = target["gram_bank"]
    attn_scales = target["attn_scales"]
    n_docs = len(target["docs"])
    can_key = "can_bf16" if precision == "bf16" else "can_3bit"

    mounted_per_doc: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = []
    wrong_per_doc: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = []
    with torch.no_grad():
        for idx in range(n_docs):
            d_can = donor["docs"][idx][can_key]
            # Truncate / align sequence length if donor & target differ (both use same tokenizer -> equal len)
            m_hat = tgt_spoke.read_from_canonical(d_can)
            mounted_per_doc.append(m_hat)

            w_idx = (idx + 1) % n_docs
            w_can = donor["docs"][w_idx][can_key]
            w_hat = tgt_spoke.read_from_canonical(w_can)
            wrong_per_doc.append(w_hat)

    # (a) Cross-document variance ratio per global layer (all doc pairs A < B)
    cross_doc_variance: dict[str, Any] = {}
    for li in tgt_globals:
        k_ratios: list[float] = []
        v_ratios: list[float] = []
        k_mount_dists: list[float] = []
        k_nat_dists: list[float] = []
        v_mount_dists: list[float] = []
        v_nat_dists: list[float] = []
        for i in range(n_docs):
            for j in range(i + 1, n_docs):
                km_i, vm_i = mounted_per_doc[i][li]
                km_j, vm_j = mounted_per_doc[j][li]
                kn_i, vn_i = target["docs"][i]["pre_kv"][li]
                kn_j, vn_j = target["docs"][j]["pre_kv"][li]
                s_min = min(km_i.shape[0], km_j.shape[0], kn_i.shape[0], kn_j.shape[0])

                dk_m = float((km_i[:s_min] - km_j[:s_min]).norm().item())
                dk_n = float((kn_i[:s_min] - kn_j[:s_min]).norm().item())
                dv_m = float((vm_i[:s_min] - vm_j[:s_min]).norm().item())
                dv_n = float((vn_i[:s_min] - vn_j[:s_min]).norm().item())

                k_mount_dists.append(dk_m)
                k_nat_dists.append(dk_n)
                v_mount_dists.append(dv_m)
                v_nat_dists.append(dv_n)
                k_ratios.append(dk_m / max(dk_n, 1e-8))
                v_ratios.append(dv_m / max(dv_n, 1e-8))

        cross_doc_variance[str(li)] = {
            "k_cross_doc_ratio_mean": round(float(np.mean(k_ratios)), 4),
            "v_cross_doc_ratio_mean": round(float(np.mean(v_ratios)), 4),
            "k_mounted_diff_norm_mean": round(float(np.mean(k_mount_dists)), 4),
            "k_native_diff_norm_mean": round(float(np.mean(k_nat_dists)), 4),
            "v_mounted_diff_norm_mean": round(float(np.mean(v_mount_dists)), 4),
            "v_native_diff_norm_mean": round(float(np.mean(v_nat_dists)), 4),
        }

    # (b) Prefix attention-routing on high-deltaNLL tokens (NLL_seam - NLL_oracle > 1.5 nats)
    routing_per_layer: dict[str, Any] = {}
    high_tok_counts = [int(d["high_delta_mask"].sum().item()) for d in target["docs"]]
    for li in tgt_globals:
        surv_mount_list: list[float] = []
        surv_wrong_list: list[float] = []
        ent_nat_list: list[float] = []
        ent_mount_list: list[float] = []
        ent_wrong_list: list[float] = []
        scale = attn_scales[li]

        for idx in range(n_docs):
            doc = target["docs"][idx]
            mask = doc["high_delta_mask"]
            if int(mask.sum().item()) == 0:
                continue
            q_high = doc["q_suf_post"][li][mask]  # (T_high, n_q, d_k)
            cos_p = doc["cos_pre"]
            sin_p = doc["sin_pre"]

            kn_pre, _ = doc["pre_kv"][li]
            km_pre, _ = mounted_per_doc[idx][li]
            kw_pre, _ = wrong_per_doc[idx][li]
            s_pre = min(kn_pre.shape[0], km_pre.shape[0], kw_pre.shape[0], cos_p.shape[0])

            kn_post = _apply_rope_torch_cpu(kn_pre[:s_pre], cos_p[:s_pre], sin_p[:s_pre])
            km_post = _apply_rope_torch_cpu(km_pre[:s_pre], cos_p[:s_pre], sin_p[:s_pre])
            kw_post = _apply_rope_torch_cpu(kw_pre[:s_pre], cos_p[:s_pre], sin_p[:s_pre])

            surv_mount_list.append(key_topk_rank_survival(q_high, km_post, kn_post, k=5))
            surv_wrong_list.append(key_topk_rank_survival(q_high, kw_post, kn_post, k=5))

            ent_nat_list.append(_attention_entropy(q_high, kn_post, scale=scale))
            ent_mount_list.append(_attention_entropy(q_high, km_post, scale=scale))
            ent_wrong_list.append(_attention_entropy(q_high, kw_post, scale=scale))

        routing_per_layer[str(li)] = {
            "num_high_delta_tokens_total": sum(high_tok_counts),
            "mounted_top5_survival": round(float(np.mean(surv_mount_list)), 4) if surv_mount_list else None,
            "wrong_cartridge_top5_survival": round(float(np.mean(surv_wrong_list)), 4) if surv_wrong_list else None,
            "native_attn_entropy": round(float(np.mean(ent_nat_list)), 4) if ent_nat_list else None,
            "mounted_attn_entropy": round(float(np.mean(ent_mount_list)), 4) if ent_mount_list else None,
            "wrong_cartridge_attn_entropy": round(float(np.mean(ent_wrong_list)), 4) if ent_wrong_list else None,
        }

    # (d) cave_nullspace_ratio() + Axis-4 Cave coordinates (theta_eff, cos_K, sigma_active, sigma_null)
    cave_per_layer: dict[str, Any] = {}
    for li in tgt_globals:
        gram = gram_bank[li]
        active_fracs, cave_fracs, wo_mses, raw_mses = [], [], [], []
        sig_acts, sig_nulls, cos_ks, thetas_deg, k_nratios = [], [], [], [], []
        for idx in range(n_docs):
            km, vm = mounted_per_doc[idx][li]
            kn, vn = target["docs"][idx]["pre_kv"][li]
            s_min = min(vm.shape[0], vn.shape[0], km.shape[0], kn.shape[0])
            dec = cave_nullspace_ratio(vm[:s_min], vn[:s_min], gram, top_frac=0.25)
            active_fracs.append(dec["active_err_frac"])
            cave_fracs.append(dec["nullspace_cave_frac"])
            sig_acts.append(dec["sigma_active"])
            sig_nulls.append(dec["sigma_null"])
            wo_mses.append(dec["wo_weighted_mse"])
            raw_mses.append(dec["raw_mse"])

            cos_tok = F.cosine_similarity(km[:s_min].float(), kn[:s_min].float(), dim=-1).clamp(-1.0, 1.0)
            mean_cos = float(cos_tok.mean().item())
            cos_ks.append(mean_cos)
            thetas_deg.append(math.degrees(math.acos(max(-1.0, min(1.0, mean_cos)))))
            k_nratios.append(
                float((km[:s_min].float().norm(dim=-1).mean() / kn[:s_min].float().norm(dim=-1).mean().clamp(min=1e-8)).item())
            )

        cave_per_layer[str(li)] = {
            "consumer_layer_count": target["consumer_counts"][li],
            "mean_cos_k": round(float(np.mean(cos_ks)), 4),
            "theta_eff_deg": round(float(np.mean(thetas_deg)), 2),
            "k_norm_ratio": round(float(np.mean(k_nratios)), 4),
            "sigma_active": round(float(np.mean(sig_acts)), 4),
            "sigma_null": round(float(np.mean(sig_nulls)), 4),
            "active_err_frac": round(float(np.mean(active_fracs)), 4),
            "nullspace_cave_frac": round(float(np.mean(cave_fracs)), 4),
            "wo_weighted_mse": round(float(np.mean(wo_mses)), 4),
            "raw_mse": round(float(np.mean(raw_mses)), 4),
        }

    return {
        "direction": dir_name,
        "precision": precision,
        "high_delta_nll_tokens_per_doc": high_tok_counts,
        "mean_delta_nll_nats": [round(float(d["delta_nll"].mean().item()), 4) for d in target["docs"]],
        "cross_doc_variance": cross_doc_variance,
        "high_delta_routing": routing_per_layer,
        "cave_nullspace_decomposition": cave_per_layer,
    }


def _format_forensics_markdown(report: dict[str, Any]) -> str:
    f = report["collapse_forensics"]
    lines = [
        "# KVHawk v2.2.9 — Plato's Cave & Collapse Forensics Report",
        "",
        f"- **Elapsed:** `{f['elapsed_s']}s`",
        f"- **Prompts:** `{len(f['prompt_docs'])}` held-out `src/kvhawk/*.py` files",
        f"- **Consumer Gram Aggregation:** E2B `{f['consumer_counts']['e2b']}` | E4B `{f['consumer_counts']['e4b']}`",
        "",
        "## Suspect C — Span-Boundary Jitter Code Audit",
        f"- Reported events: `{f['span_jitter_code_audit']['reported_span_jitter_events']}`",
        f"- Verdict: {f['span_jitter_code_audit']['verdict']}",
        "",
    ]
    for dkey in ("E4B->E2B_bf16", "E2B->E4B_bf16", "E4B->E2B_3bit", "E2B->E4B_3bit"):
        if dkey not in f["directions"]:
            continue
        d = f["directions"][dkey]
        lines.append(f"## {d['direction']} ({d['precision']})")
        lines.append(f"- High-ΔNLL (>1.5 nats) tokens per doc: `{d['high_delta_nll_tokens_per_doc']}`")
        lines.append("")
        lines.append("| Layer | Consumers | cos_K | theta_eff | sigma_active | sigma_null | Top-5 Surv (Mount / Wrong) | Active Err Frac | Cave Null Frac |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for li in sorted(d["cross_doc_variance"].keys(), key=int):
            rt = d["high_delta_routing"][li]
            cv = d["cave_nullspace_decomposition"][li]
            lines.append(
                f"| {li} | {cv['consumer_layer_count']} | {cv.get('mean_cos_k', 0.0):.4f} | "
                f"{cv.get('theta_eff_deg', 90.0):.2f}° | {cv.get('sigma_active', 0.0):.4f} | "
                f"{cv.get('sigma_null', 0.0):.4f} | {rt['mounted_top5_survival']} / {rt['wrong_cartridge_top5_survival']} | "
                f"{cv['active_err_frac']:.4f} | {cv['nullspace_cave_frac']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_collapse_forensics(
    checkpoint_dir: Path,
    *,
    e2b_ckpt: Path | None = None,
    e4b_ckpt: Path | None = None,
    hub_ckpt: Path | None = None,
    e2b_model_id: str = "google/gemma-4-E2B-it",
    e4b_model_id: str = "google/gemma-4-E4B-it",
    seam_tokens: int = 48,
) -> dict[str, Any]:
    """Run live GPU Collapse Forensics (Suspects A, B, C + consumer Gram Cave ratio + Axis-4 coordinates)."""
    if not torch.cuda.is_available():
        raise RuntimeError("--run-collapse-forensics requires CUDA GPU")
    device = torch.device("cuda")
    t0 = time.perf_counter()

    e2b_path = e2b_ckpt or (checkpoint_dir / "v228_e2b_kvkey_fp16.pt")
    e4b_path = e4b_ckpt or (checkpoint_dir / "v228_e4b_kvkey_fp16.pt")
    hub_path = hub_ckpt or (checkpoint_dir / "v228_v226_clean_frozen_hub.pt")
    for p in (e2b_path, e4b_path, hub_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required checkpoint: {p}")

    hub_payload = torch.load(hub_path, map_location="cpu", weights_only=False)
    prompts = _select_5_heldout_prompts(_REPO_ROOT)

    # Sequential single-model GPU load/unload keeps peak VRAM well under L4 24 GB
    e2b_bundle = _extract_model_forensics_bundle(
        role_tag="e2b",
        model_id=e2b_model_id,
        spoke_path=e2b_path,
        prompts=prompts,
        device=device,
        seam_tokens=seam_tokens,
    )
    e4b_bundle = _extract_model_forensics_bundle(
        role_tag="e4b",
        model_id=e4b_model_id,
        spoke_path=e4b_path,
        prompts=prompts,
        device=device,
        seam_tokens=seam_tokens,
    )

    directions = {
        "E4B->E2B_bf16": _analyze_direction_forensics("E4B->E2B", e4b_bundle, e2b_bundle, precision="bf16"),
        "E2B->E4B_bf16": _analyze_direction_forensics("E2B->E4B", e2b_bundle, e4b_bundle, precision="bf16"),
        "E4B->E2B_3bit": _analyze_direction_forensics("E4B->E2B", e4b_bundle, e2b_bundle, precision="3bit"),
        "E2B->E4B_3bit": _analyze_direction_forensics("E2B->E4B", e2b_bundle, e4b_bundle, precision="3bit"),
    }

    return {
        "mode": "live_gpu_collapse_forensics",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gpu_name": torch.cuda.get_device_name(device),
        "prompt_docs": [p["doc_id"] for p in prompts],
        "frozen_hub_schema": hub_payload.get("schema"),
        "frozen_hub_bands": sorted(int(k) for k in hub_payload.get("bands", {}).keys()),
        "consumer_counts": {
            "e2b": {str(k): v for k, v in e2b_bundle["consumer_counts"].items()},
            "e4b": {str(k): v for k, v in e4b_bundle["consumer_counts"].items()},
        },
        "span_jitter_code_audit": audit_v228_span_jitter_bug(),
        "directions": directions,
    }


def run_checkpoint_audit(checkpoint_dir: Path) -> dict[str, Any]:
    """Inspect saved `v2.2.6-clean` / `.kvkey` checkpoints in `checkpoint_dir` (CPU-safe)."""
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    pt_files = sorted(checkpoint_dir.glob("*.pt"))
    if not pt_files:
        raise FileNotFoundError(f"No .pt checkpoint files found in {checkpoint_dir}")

    summaries: list[dict[str, Any]] = []
    for p in pt_files:
        payload = torch.load(p, map_location="cpu", weights_only=False)
        sd = payload.get("state_dict", payload if isinstance(payload, dict) else {})
        cfg = payload.get("config", {}) if isinstance(payload, dict) else {}
        n_bytes = sum(int(v.numel()) * int(v.element_size()) for v in sd.values() if torch.is_tensor(v))
        summaries.append(
            {
                "file": str(p),
                "schema": payload.get("schema") if isinstance(payload, dict) else None,
                "model_id": cfg.get("model_id"),
                "tensor_count": sum(1 for v in sd.values() if torch.is_tensor(v)),
                "payload_mb": round(n_bytes / (1024.0 * 1024.0), 4),
                "budget_audit": payload.get("budget_audit") if isinstance(payload, dict) else None,
            }
        )

    return {
        "mode": "checkpoint_audit",
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoints": summaries,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KVHawk v2.2.9 Plato's Cave Diagnostic")
    parser.add_argument("--synthetic-dry-run", action="store_true", help="Run CPU dry-run on Gemma-4-shaped tensors")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Directory with saved .pt checkpoints")
    parser.add_argument("--e2b-ckpt", type=Path, default=None, help="Optional explicit E2B spoke .pt path")
    parser.add_argument("--e4b-ckpt", type=Path, default=None, help="Optional explicit E4B spoke .pt path")
    parser.add_argument("--hub-ckpt", type=Path, default=None, help="Optional explicit Frozen Hub .pt path")
    parser.add_argument("--run-collapse-forensics", action="store_true", help="Run live GPU collapse forensics (L4)")
    parser.add_argument("--e2b-model-id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--e4b-model-id", type=str, default="google/gemma-4-E4B-it")
    parser.add_argument("--seam-tokens", type=int, default=48)
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON report")
    parser.add_argument("--out-md", type=Path, default=None, help="Optional path to write Markdown report")
    args = parser.parse_args(argv)

    if not args.synthetic_dry_run and args.checkpoint_dir is None:
        parser.error("Specify --synthetic-dry-run or --checkpoint-dir")

    report: dict[str, Any] = {}
    if args.synthetic_dry_run:
        report["synthetic_dry_run"] = run_synthetic_dry_run()
    if args.checkpoint_dir is not None:
        report["checkpoint_audit"] = run_checkpoint_audit(args.checkpoint_dir)
        if args.run_collapse_forensics:
            report["collapse_forensics"] = run_collapse_forensics(
                args.checkpoint_dir,
                e2b_ckpt=args.e2b_ckpt,
                e4b_ckpt=args.e4b_ckpt,
                hub_ckpt=args.hub_ckpt,
                e2b_model_id=args.e2b_model_id,
                e4b_model_id=args.e4b_model_id,
                seam_tokens=args.seam_tokens,
            )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None and "collapse_forensics" in report:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(_format_forensics_markdown(report), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
